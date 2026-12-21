// Weapon #114 (`v114_ultra_index_route`): Ultra-Fast EP=2 Index Routing (Ascend 910C A3 dav-2201, AIV-only).
//
// 100% BIT-EXACT drop-in replacement for `v3.3` (`index_route_v33`) including IDENTICAL `scratch` layout:
//   - `[0            .. cores*64)`               : `offsets[cores, 64]` (preserves `#82 use_offset_diff=1`!)
//   - `[cores*64     .. 2*cores*64)`             : `counts[cores, 64]`
//   - `[2*cores*64   .. 2*cores*64 + 64*cores*32)`: Expert-Major `bnd[64, cores, 32]`
//
// Upgrades over legacy `-O2` 4-kernel `v3.3` (`v19_ep2_index_routing.cpp`):
//   1. **Eliminates 1-Core Serial `prefix_kernel` completely**:
//      All cores compute `col_pref[cores+1, 64]` in UB via `cores` Vector `Add(..., 64)` instructions (~1 us
//      instead of 2,560-iter 1-core scalar kernel + full-chip launch barrier!), and each core writes its own
//      256B `offsets[core, 64]` row in parallel!
//   2. **Two Same-`.so` Arms**:
//      - `v114_route_3k`: 3-kernel ZERO-FFTS (`hist -> vec_prefix_scatter -> commit_4slot`), 100% concurrent-stream safe!
//      - `v114_route_1k_ffts`: 1-kernel fused FFTS with caller-selected `flag_base` (Route A: 0/1, Route B: 2/3 ->
//        ZERO cross-stream FFTS flag collision + 1x GM read of `idx` + 4->1 launch reduction!).
//   3. **4-Bank Unrolled Histogram** (`h0..h3[64]`): breaks scalar store-load forwarding stalls on repeated experts!
//   4. **Async Double-Buffered Interior Flush** (`flush_ub[2 x 128]`): ZERO mid-loop `WaitFlag<MTE3_S>` stalls!
//   5. **4-Slot Pipelined Commit Ring** (`EVENT_ID2..5`): doubles in-flight 64B boundary line flushes!
//   6. Compiled with `-O3` + `-cce-aicore-dcci-insert-for-scalar=false` + `-cce-aicore-addr-transform`!

#include "v114_ultra_index_route_launch.h"

#ifndef V114_CPU_SIM
#include "kernel_operator.h"
#endif

namespace {

using namespace AscendC;
using namespace v114_route;

constexpr int32_t kChunkRows = 512;
constexpr int32_t kChunkItems = 8 * kChunkRows;        // 4,096 int32 = 16 KiB
constexpr int32_t kCacheRows = 1024;                   // 8,192 int32 = 32 KiB (covers N<=40,960@40c, 49,152@48c)
constexpr int32_t kFlushCap = 128;                     // 128 int32 = 512 B (8 x 64B cachelines)
constexpr int32_t kLineElems = static_cast<int32_t>(kRouteLineElems);  // 16
constexpr int32_t kBndSlot = static_cast<int32_t>(kRouteBndSlotElems); // 32
constexpr int32_t kCommitSlots = 4;                    // 4-slot pipelined 64B commit ring (EVENT_ID2..5)
constexpr int32_t kPackedElems = 10240;                // 40 KiB (>= 8*1024 + 64*30 = 10,112 int32!)

__aicore__ inline int32_t MinI32(int32_t a, int32_t b) { return a < b ? a : b; }
__aicore__ inline int32_t MaxI32(int32_t a, int32_t b) { return a > b ? a : b; }

template <typename T>
__aicore__ inline GlobalTensor<T> GlobalPtr(GM_ADDR p)
{
    GlobalTensor<T> g;
    g.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(p));
    return g;
}

#if defined(__DAV_C220_VEC__)

__aicore__ inline void LoadIdsChunk(
    LocalTensor<int32_t> ids, GlobalTensor<int32_t> idx_gm,
    int32_t start, int32_t stop, int32_t bank)
{
    const event_t ev = (bank == 0) ? EVENT_ID0 : EVENT_ID1;
    WaitFlag<HardEvent::S_MTE2>(ev);
    const int32_t cnt = 8 * MinI32(kChunkRows, stop - start);
    DataCopy(ids[bank * kChunkItems], idx_gm[static_cast<uint64_t>(start) * 8u], static_cast<uint32_t>(cnt));
    SetFlag<HardEvent::MTE2_S>(ev);
}

// 4-bank unrolled histogram accumulation (breaks scalar load-after-store hazards on skewed hot experts!)
__aicore__ inline void AccumulateHist4Bank(
    const LocalTensor<int32_t>& ids, int32_t base, int32_t n_items, int32_t lo,
    int32_t h0[64], int32_t h1[64], int32_t h2[64], int32_t h3[64])
{
    int32_t i = 0;
    const int32_t n8 = n_items & ~7;
    for (; i < n8; i += 8) {
        const int32_t e0 = ids.GetValue(base + i + 0) - lo;
        const int32_t e1 = ids.GetValue(base + i + 1) - lo;
        const int32_t e2 = ids.GetValue(base + i + 2) - lo;
        const int32_t e3 = ids.GetValue(base + i + 3) - lo;
        const int32_t e4 = ids.GetValue(base + i + 4) - lo;
        const int32_t e5 = ids.GetValue(base + i + 5) - lo;
        const int32_t e6 = ids.GetValue(base + i + 6) - lo;
        const int32_t e7 = ids.GetValue(base + i + 7) - lo;
        if (static_cast<uint32_t>(e0) < 64u) ++h0[e0];
        if (static_cast<uint32_t>(e1) < 64u) ++h1[e1];
        if (static_cast<uint32_t>(e2) < 64u) ++h2[e2];
        if (static_cast<uint32_t>(e3) < 64u) ++h3[e3];
        if (static_cast<uint32_t>(e4) < 64u) ++h0[e4];
        if (static_cast<uint32_t>(e5) < 64u) ++h1[e5];
        if (static_cast<uint32_t>(e6) < 64u) ++h2[e6];
        if (static_cast<uint32_t>(e7) < 64u) ++h3[e7];
    }
    for (; i < n_items; ++i) {
        const int32_t e = ids.GetValue(base + i) - lo;
        if (static_cast<uint32_t>(e) < 64u) ++h0[e];
    }
}

// Vectorized O(cores) parallel prefix in UB:
//   Input : cnt_ub[cores, 64] (int32)
//   Output: col_pref[cores+1, 64] where col_pref[c, e] = sum_{k<c} cnt[k, e], col_pref[cores, e] = total[e]
//           exp_base_ub[64] where exp_base[e] = sum_{e'<e} total[e']
//           If build_full_off: off_ub[c, e] = exp_base[e] + col_pref[c, e] (via `cores` Vector Adds!)
//           Else: my_off_ub[e] = exp_base[e] + col_pref[core, e] (1 Vector Add!)
//   Returns total_valid.
__aicore__ inline int32_t VectorizedPrefixInUb(
    const LocalTensor<int32_t>& cnt_ub,
    LocalTensor<int32_t>& col_pref_ub,
    LocalTensor<int32_t>& exp_base_ub,
    LocalTensor<int32_t>& my_off_ub,
    LocalTensor<int64_t>& gl_ub,
    GlobalTensor<int32_t>& scr_gm,
    GlobalTensor<int64_t>& gl_gm,
    int32_t core,
    int32_t cores,
    bool build_full_off_in_col_pref)
{
    // col_pref[0, 0..63] = 0
    Duplicate(col_pref_ub, 0, 64u);
    PipeBarrier<PIPE_V>();
    for (int32_t c = 0; c < cores; ++c) {
        Add(col_pref_ub[(c + 1) * 64], col_pref_ub[c * 64], cnt_ub[c * 64], 64u);
        PipeBarrier<PIPE_V>();
    }
    SetFlag<HardEvent::V_S>(EVENT_ID6);
    WaitFlag<HardEvent::V_S>(EVENT_ID6);

    // 64-element scalar scan over expert totals (col_pref[cores, 0..63])
    const int32_t tot_base = cores * 64;
    int32_t running = 0;
    for (int32_t e = 0; e < 64; ++e) {
        const int32_t t = col_pref_ub.GetValue(tot_base + e);
        exp_base_ub.SetValue(e, running);
        if (core == 0) {
            gl_ub.SetValue(e, static_cast<int64_t>(t));
        }
        running += t;
    }
    const int32_t total_valid = running;

    SetFlag<HardEvent::S_V>(EVENT_ID6);
    WaitFlag<HardEvent::S_V>(EVENT_ID6);

    if (build_full_off_in_col_pref) {
        // Turn col_pref_ub[0..cores-1, 0..63] IN-PLACE into exact offsets[cores, 64] via `cores` Vector Adds!
        for (int32_t c = 0; c < cores; ++c) {
            Add(col_pref_ub[c * 64], col_pref_ub[c * 64], exp_base_ub, 64u);
        }
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID6);
        WaitFlag<HardEvent::V_S>(EVENT_ID6);
        // Write this core's 256B offsets row to scratch[core*64] (for #82 use_offset_diff=1!)
        SetFlag<HardEvent::V_MTE3>(EVENT_ID6);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID6);
        DataCopy(scr_gm[static_cast<uint64_t>(core) * 64u], col_pref_ub[core * 64], 64u);
    } else {
        // Compute ONLY this core's 64-element offset row in 1 Vector Add!
        Add(my_off_ub, col_pref_ub[core * 64], exp_base_ub, 64u);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID6);
        WaitFlag<HardEvent::V_S>(EVENT_ID6);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID6);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID6);
        DataCopy(scr_gm[static_cast<uint64_t>(core) * 64u], my_off_ub, 64u);
    }

    if (core == 0) {
        SetFlag<HardEvent::S_MTE3>(EVENT_ID7);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID7);
        DataCopy(gl_gm, gl_ub, 64u);
    }
    return total_valid;
}

// Async double-buffered interior flush (ZERO WaitFlag<MTE3_S> stall after DataCopy!)
__aicore__ inline void AsyncFlushInterior(
    GlobalTensor<int32_t>& src_tok_gm,
    const LocalTensor<int32_t>& ebuf,
    LocalTensor<int32_t>& flush_ub,
    int32_t e,
    int32_t dst_pos,
    int32_t& flush_bank)
{
    const event_t fev = (flush_bank == 0) ? EVENT_ID4 : EVENT_ID5;
    WaitFlag<HardEvent::MTE3_V>(fev);
    // Copy 128 int32 (512B) from ebuf[e*128] -> flush_ub[flush_bank*128] via 2 Vector Adds/Copy or scalar?
    // Use Vector Adds(..., 0, 128) = 2 vector cycles (much faster than 128 scalar copies and frees ebuf immediately!)
    SetFlag<HardEvent::S_V>(EVENT_ID6);
    WaitFlag<HardEvent::S_V>(EVENT_ID6);
    Adds(flush_ub[flush_bank * kFlushCap], ebuf[e * kFlushCap], 0, static_cast<uint32_t>(kFlushCap));
    SetFlag<HardEvent::V_MTE3>(fev);
    WaitFlag<HardEvent::V_MTE3>(fev);
    DataCopy(src_tok_gm[static_cast<uint64_t>(dst_pos)], flush_ub[flush_bank * kFlushCap], static_cast<uint32_t>(kFlushCap));
    SetFlag<HardEvent::MTE3_V>(fev);
    // Ensure Vector finished reading ebuf[e] before Scalar overwrites ebuf[e] on next hit
    SetFlag<HardEvent::V_S>(EVENT_ID6);
    WaitFlag<HardEvent::V_S>(EVENT_ID6);
    flush_bank = 1 - flush_bank;
}

__aicore__ inline event_t CommitSlotEv(int32_t slot)
{
    if (slot == 0) return EVENT_ID2;
    if (slot == 1) return EVENT_ID3;
    if (slot == 2) return EVENT_ID4;
    return EVENT_ID5;
}

__aicore__ inline void FlushCommitLine4(
    GlobalTensor<int32_t>& src_tok_gm,
    LocalTensor<int32_t>& line_ub,
    int32_t& cur_line,
    int32_t& cur_slot)
{
    const event_t ev = CommitSlotEv(cur_slot);
    SetFlag<HardEvent::S_MTE3>(ev);
    WaitFlag<HardEvent::S_MTE3>(ev);
    DataCopy(src_tok_gm[static_cast<uint64_t>(cur_line) * kLineElems],
             line_ub[cur_slot * kLineElems],
             static_cast<uint32_t>(kLineElems));
    SetFlag<HardEvent::MTE3_S>(ev);
    cur_slot = (cur_slot + 1) & (kCommitSlots - 1);
    cur_line = -1;
}

__aicore__ inline void EmitCommitPiece4(
    GlobalTensor<int32_t>& src_tok_gm,
    LocalTensor<int32_t>& line_ub,
    const LocalTensor<int32_t>& bnd_ub,
    int32_t& cur_line,
    int32_t& cur_slot,
    int32_t base_src_pos,
    int32_t bnd_base_idx,
    int32_t lo_p,
    int32_t hi_p)
{
    for (int32_t p = lo_p; p < hi_p; ++p) {
        const int32_t line_id = p >> 4;
        if (line_id != cur_line) {
            if (cur_line >= 0) {
                FlushCommitLine4(src_tok_gm, line_ub, cur_line, cur_slot);
            }
            const event_t ev = CommitSlotEv(cur_slot);
            WaitFlag<HardEvent::MTE3_S>(ev);
            const int32_t base_u = cur_slot * kLineElems;
            for (int32_t j = 0; j < kLineElems; ++j) {
                line_ub.SetValue(base_u + j, 0);
            }
            cur_line = line_id;
        }
        const int32_t val = bnd_ub.GetValue(bnd_base_idx + (p - base_src_pos));
        line_ub.SetValue(cur_slot * kLineElems + (p & (kLineElems - 1)), val);
    }
}

template <bool PACKED_BND = false>
__aicore__ inline void RunCommitBody(
    const LocalTensor<int32_t>& off_ub,
    const LocalTensor<int32_t>& cnt_ub,
    LocalTensor<int32_t>& bnd_exp_ub,
    LocalTensor<int32_t>& line_ub,
    GlobalTensor<int32_t>& scr_gm,
    GlobalTensor<int32_t>& src_tok_gm,
    uint64_t bnd_root,
    int32_t me,
    int32_t cores,
    int32_t total_valid)
{
    const int32_t total_lines = (total_valid + (kLineElems - 1)) / kLineElems;
    if (total_lines <= 0) {
        return;
    }
    const int32_t line_lo = static_cast<int32_t>((static_cast<int64_t>(total_lines) * me) / cores);
    const int32_t line_hi = static_cast<int32_t>((static_cast<int64_t>(total_lines) * (me + 1)) / cores);
    if (line_lo >= line_hi) {
        return;
    }
    const int32_t pos_lo = line_lo * kLineElems;
    const int32_t pos_hi = line_hi * kLineElems;

    int32_t ov_e[64];
    int32_t n_ov = 0;
    for (int32_t e = 0; e < 64; ++e) {
        const int32_t exp_start = off_ub.GetValue(e);
        if (exp_start >= pos_hi) {
            break;
        }
        const int32_t last_c_idx = (cores - 1) * 64 + e;
        const int32_t exp_end = off_ub.GetValue(last_c_idx) + cnt_ub.GetValue(last_c_idx);
        if (exp_end <= pos_lo) {
            continue;
        }
        ov_e[n_ov++] = e;
    }
    if (n_ov <= 0) {
        return;
    }

    const uint32_t exp_bnd_elems = static_cast<uint32_t>(cores * kBndSlot);
    SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::S_MTE2>(EVENT_ID1);
    for (int32_t s = 0; s < kCommitSlots; ++s) {
        SetFlag<HardEvent::MTE3_S>(CommitSlotEv(s));
    }

    WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
    DataCopy(bnd_exp_ub[0], scr_gm[bnd_root + static_cast<uint64_t>(ov_e[0]) * exp_bnd_elems], exp_bnd_elems);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);

    int32_t cur_line = -1;
    int32_t cur_slot = 0;
    int32_t bank = 0;

    for (int32_t o = 0; o < n_ov; ++o) {
        const int32_t cur_b = bank;
        const int32_t nxt_b = 1 - cur_b;
        const event_t cur_ev = (cur_b == 0) ? EVENT_ID0 : EVENT_ID1;
        const event_t nxt_ev = (nxt_b == 0) ? EVENT_ID0 : EVENT_ID1;

        if (o + 1 < n_ov) {
            WaitFlag<HardEvent::S_MTE2>(nxt_ev);
            DataCopy(bnd_exp_ub[static_cast<uint32_t>(nxt_b) * exp_bnd_elems],
                     scr_gm[bnd_root + static_cast<uint64_t>(ov_e[o + 1]) * exp_bnd_elems],
                     exp_bnd_elems);
            SetFlag<HardEvent::MTE2_S>(nxt_ev);
        }

        WaitFlag<HardEvent::MTE2_S>(cur_ev);
        const int32_t e = ov_e[o];
        const int32_t bank_base = cur_b * static_cast<int32_t>(exp_bnd_elems);
        for (int32_t c = 0; c < cores; ++c) {
            const int32_t idx_c = c * 64 + e;
            const int32_t a = off_ub.GetValue(idx_c);
            const int32_t cnt_val = cnt_ub.GetValue(idx_c);
            if (cnt_val <= 0) {
                continue;
            }
            const int32_t b = a + cnt_val;
            if (b <= pos_lo) {
                continue;
            }
            if (a >= pos_hi) {
                break;
            }
            const int32_t ai = (a + (kLineElems - 1)) & ~(kLineElems - 1);
            const int32_t bi = b & ~(kLineElems - 1);
            const bool has_int = (ai < bi);

            const int32_t p1_lo = MaxI32(a, pos_lo);
            const int32_t p1_hi = MinI32(has_int ? ai : b, pos_hi);
            const int32_t p2_lo = has_int ? MaxI32(bi, pos_lo) : 0;
            const int32_t p2_hi = has_int ? MinI32(b, pos_hi) : 0;
            if (p1_lo < p1_hi) {
                const int32_t p1_off = PACKED_BND ? (a & (kLineElems - 1)) : 0;
                EmitCommitPiece4(src_tok_gm, line_ub, bnd_exp_ub, cur_line, cur_slot,
                                 a, bank_base + c * kBndSlot + p1_off, p1_lo, p1_hi);
            }
            if (p2_lo < p2_hi) {
                EmitCommitPiece4(src_tok_gm, line_ub, bnd_exp_ub, cur_line, cur_slot,
                                 bi, bank_base + c * kBndSlot + kLineElems, p2_lo, p2_hi);
            }
        }
        SetFlag<HardEvent::S_MTE2>(cur_ev);
        bank = nxt_b;
    }

    if (cur_line >= 0) {
        FlushCommitLine4(src_tok_gm, line_ub, cur_line, cur_slot);
    }

    WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE2>(EVENT_ID1);
    for (int32_t s = 0; s < kCommitSlots; ++s) {
        WaitFlag<HardEvent::MTE3_S>(CommitSlotEv(s));
    }
}
#endif

} // namespace

// ==================== ARM 1: 3-KERNEL ZERO-FFTS (`hist -> vec_prefix_scatter -> commit_4slot`) ====================

extern "C" __global__ __aicore__ void v114_hist_kernel(
    GM_ADDR idx_addr,
    GM_ADDR scratch_addr,
    int32_t rows,
    int32_t lo,
    int32_t cores)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__DAV_C220_VEC__)
    const int32_t core = static_cast<int32_t>(GetBlockIdx());
    if (core >= cores) {
        return;
    }
    int32_t start = 0, stop = 0;
    RouteEvenSlice(rows, core, cores, start, stop);
    const int32_t my_rows = (stop > start) ? (stop - start) : 0;

    TPipe pipe;
    TBuf<QuePosition::VECCALC> ids_buf, hist_buf;
    pipe.InitBuffer(ids_buf, static_cast<uint32_t>(2 * kChunkItems * sizeof(int32_t)));
    pipe.InitBuffer(hist_buf, 64u * sizeof(int32_t));

    auto ids = ids_buf.Get<int32_t>();
    auto hist = hist_buf.Get<int32_t>();
    auto idx_gm = GlobalPtr<int32_t>(idx_addr);
    auto scr_gm = GlobalPtr<int32_t>(scratch_addr);

    int32_t h0[64], h1[64], h2[64], h3[64];
    for (int32_t i = 0; i < 64; ++i) {
        h0[i] = 0; h1[i] = 0; h2[i] = 0; h3[i] = 0;
    }

    if (my_rows > 0) {
        if (my_rows <= kCacheRows) {
            DataCopy(ids, idx_gm[static_cast<uint64_t>(start) * 8u], static_cast<uint32_t>(my_rows * 8));
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            AccumulateHist4Bank(ids, 0, my_rows * 8, lo, h0, h1, h2, h3);
        } else {
            SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::S_MTE2>(EVENT_ID1);
            LoadIdsChunk(ids, idx_gm, start, stop, 0);
            int32_t bank = 0;
            for (int32_t cur = start; cur < stop; cur += kChunkRows) {
                const int32_t n = MinI32(kChunkRows, stop - cur) * 8;
                if (cur + kChunkRows < stop) {
                    LoadIdsChunk(ids, idx_gm, cur + kChunkRows, stop, 1 - bank);
                }
                const event_t ev = (bank == 0) ? EVENT_ID0 : EVENT_ID1;
                WaitFlag<HardEvent::MTE2_S>(ev);
                AccumulateHist4Bank(ids, bank * kChunkItems, n, lo, h0, h1, h2, h3);
                SetFlag<HardEvent::S_MTE2>(ev);
                bank = 1 - bank;
            }
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID1);
        }
    }

    for (int32_t i = 0; i < 64; ++i) {
        hist.SetValue(i, h0[i] + h1[i] + h2[i] + h3[i]);
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID2);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID2);
    DataCopy(scr_gm[static_cast<uint64_t>(cores + core) * 64u], hist, 64u);
    PipeBarrier<PIPE_ALL>();
#endif
}

extern "C" __global__ __aicore__ void v114_prefix_scatter_kernel(
    GM_ADDR idx_addr,
    GM_ADDR scratch_addr,
    GM_ADDR src_tok_addr,
    GM_ADDR reverse_addr,
    GM_ADDR gl_addr,
    int32_t rows,
    int32_t lo,
    int32_t cores)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__DAV_C220_VEC__)
    const int32_t core = static_cast<int32_t>(GetBlockIdx());
    if (core >= cores) {
        return;
    }
    int32_t start = 0, stop = 0;
    RouteEvenSlice(rows, core, cores, start, stop);
    const int32_t my_rows = (stop > start) ? (stop - start) : 0;

    const uint32_t meta_elems = static_cast<uint32_t>(64 * cores);
    const uint32_t pref_elems = static_cast<uint32_t>(64 * (cores + 1));

    // UB: ids(32K) + rev(32K) + ebuf(32K) + bnd(8K) + cnt(<=24K) + col_pref(<=24.25K) + flush(1K) + misc(1.5K) <= 155K <= 192K
    TPipe pipe;
    TBuf<QuePosition::VECCALC> ids_buf, rev_buf, ebuf_buf, bnd_buf, cnt_buf, pref_buf, flush_buf, misc_buf;
    pipe.InitBuffer(ids_buf, static_cast<uint32_t>(2 * kChunkItems * sizeof(int32_t)));
    pipe.InitBuffer(rev_buf, static_cast<uint32_t>(2 * kChunkItems * sizeof(int32_t)));
    pipe.InitBuffer(ebuf_buf, static_cast<uint32_t>(64 * kFlushCap * sizeof(int32_t)));
    pipe.InitBuffer(bnd_buf, static_cast<uint32_t>(64 * kBndSlot * sizeof(int32_t)));
    pipe.InitBuffer(cnt_buf, meta_elems * sizeof(int32_t));
    pipe.InitBuffer(pref_buf, pref_elems * sizeof(int32_t));
    pipe.InitBuffer(flush_buf, static_cast<uint32_t>(2 * kFlushCap * sizeof(int32_t)));
    pipe.InitBuffer(misc_buf, 1536u); // [0..255]: exp_base(256B), [256..511]: my_off(256B), [512..1023]: gl(512B)

    auto ids = ids_buf.Get<int32_t>();
    auto rev = rev_buf.Get<int32_t>();
    auto ebuf = ebuf_buf.Get<int32_t>();
    auto bnd = bnd_buf.Get<int32_t>();
    auto cnt_ub = cnt_buf.Get<int32_t>();
    auto pref_ub = pref_buf.Get<int32_t>();
    auto flush_ub = flush_buf.Get<int32_t>();
    auto exp_base_ub = misc_buf.Get<int32_t>();
    auto my_off_ub = exp_base_ub[64];
    auto gl_ub = misc_buf.Get<int64_t>()[64]; // byte offset 512!

    auto idx_gm = GlobalPtr<int32_t>(idx_addr);
    auto scr_gm = GlobalPtr<int32_t>(scratch_addr);
    auto src_tok_gm = GlobalPtr<int32_t>(src_tok_addr);
    auto rev_gm = GlobalPtr<int32_t>(reverse_addr);
    auto gl_gm = GlobalPtr<int64_t>(gl_addr);
    const uint64_t bnd_root = static_cast<uint64_t>(2 * cores) * 64u;

    // 1. Load counts[cores, 64] & run Vectorized Parallel Prefix in UB (ZERO 1-core prefix kernel!)
    DataCopy(cnt_ub, scr_gm[meta_elems], meta_elems);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID6);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID6);

    (void)VectorizedPrefixInUb(cnt_ub, pref_ub, exp_base_ub, my_off_ub, gl_ub, scr_gm, gl_gm, core, cores, false);

    if (my_rows <= 0) {
        PipeBarrier<PIPE_ALL>();
        return;
    }

    // 2. Setup per-expert scatter bounds from my_off_ub & cnt_ub[core]
    int32_t a_off[64], a_in[64], b_in[64], has_int[64], has_bnd[64], cur_off[64], flush_pos[64], ecnt[64];
    const int32_t my_cnt_base = core * 64;
    for (int32_t e = 0; e < 64; ++e) {
        const int32_t a = my_off_ub.GetValue(e);
        const int32_t cv = cnt_ub.GetValue(my_cnt_base + e);
        const int32_t b = a + cv;
        const int32_t ai = (a + (kLineElems - 1)) & ~(kLineElems - 1);
        const int32_t bi = b & ~(kLineElems - 1);
        a_off[e] = a; a_in[e] = ai; b_in[e] = bi;
        has_int[e] = (ai < bi) ? 1 : 0;
        has_bnd[e] = (cv > 0 && (a < ai || bi < b)) ? 1 : 0;
        cur_off[e] = a; flush_pos[e] = ai; ecnt[e] = 0;
    }

    SetFlag<HardEvent::MTE3_V>(EVENT_ID4);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID5);
    int32_t flush_bank = 0;

    if (my_rows <= kCacheRows) {
        DataCopy(ids, idx_gm[static_cast<uint64_t>(start) * 8u], static_cast<uint32_t>(my_rows * 8));
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

        for (int32_t i = 0; i < my_rows; ++i) {
            const int32_t tok_id = start + i;
            const int32_t slot_base = i * 8;
            for (int32_t k = 0; k < 8; ++k) {
                const int32_t slot = slot_base + k;
                const int32_t e = ids.GetValue(slot) - lo;
                int32_t pos = -1;
                if (static_cast<uint32_t>(e) < 64u) {
                    pos = cur_off[e]++;
                    if (has_int[e] && pos >= a_in[e] && pos < b_in[e]) {
                        const int32_t c = ecnt[e]++;
                        ebuf.SetValue(e * kFlushCap + c, tok_id);
                        if (ecnt[e] == kFlushCap) {
                            AsyncFlushInterior(src_tok_gm, ebuf, flush_ub, e, flush_pos[e], flush_bank);
                            flush_pos[e] += kFlushCap;
                            ecnt[e] = 0;
                        }
                    } else {
                        const int32_t bidx = (!has_int[e] || pos < a_in[e])
                            ? (pos - a_off[e])
                            : (kLineElems + (pos - b_in[e]));
                        bnd.SetValue(e * kBndSlot + bidx, tok_id);
                    }
                }
                rev.SetValue(slot, pos);
            }
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID2);
        DataCopy(rev_gm[static_cast<uint64_t>(start) * 8u], rev, static_cast<uint32_t>(8 * my_rows));
    } else {
        SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::S_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID2);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID3);
        LoadIdsChunk(ids, idx_gm, start, stop, 0);
        int32_t chunk = 0;
        for (int32_t cur = start; cur < stop; cur += kChunkRows) {
            const int32_t n = MinI32(kChunkRows, stop - cur);
            if (cur + kChunkRows < stop) {
                LoadIdsChunk(ids, idx_gm, cur + kChunkRows, stop, 1 - chunk);
            }
            const event_t id_ev = (chunk == 0) ? EVENT_ID0 : EVENT_ID1;
            const event_t rv_ev = (chunk == 0) ? EVENT_ID2 : EVENT_ID3;
            WaitFlag<HardEvent::MTE2_S>(id_ev);
            WaitFlag<HardEvent::MTE3_S>(rv_ev);
            const int32_t chunk_base = chunk * kChunkItems;
            for (int32_t i = 0; i < n; ++i) {
                const int32_t tok_id = cur + i;
                const int32_t slot_base = chunk_base + i * 8;
                for (int32_t k = 0; k < 8; ++k) {
                    const int32_t slot = slot_base + k;
                    const int32_t e = ids.GetValue(slot) - lo;
                    int32_t pos = -1;
                    if (static_cast<uint32_t>(e) < 64u) {
                        pos = cur_off[e]++;
                        if (has_int[e] && pos >= a_in[e] && pos < b_in[e]) {
                            const int32_t c = ecnt[e]++;
                            ebuf.SetValue(e * kFlushCap + c, tok_id);
                            if (ecnt[e] == kFlushCap) {
                                AsyncFlushInterior(src_tok_gm, ebuf, flush_ub, e, flush_pos[e], flush_bank);
                                flush_pos[e] += kFlushCap;
                                ecnt[e] = 0;
                            }
                        } else {
                            const int32_t bidx = (!has_int[e] || pos < a_in[e])
                                ? (pos - a_off[e])
                                : (kLineElems + (pos - b_in[e]));
                            bnd.SetValue(e * kBndSlot + bidx, tok_id);
                        }
                    }
                    rev.SetValue(slot, pos);
                }
            }
            SetFlag<HardEvent::S_MTE2>(id_ev);
            SetFlag<HardEvent::S_MTE3>(rv_ev);
            WaitFlag<HardEvent::S_MTE3>(rv_ev);
            DataCopy(rev_gm[static_cast<uint64_t>(cur) * 8u], rev[chunk_base], static_cast<uint32_t>(8 * n));
            SetFlag<HardEvent::MTE3_S>(rv_ev);
            chunk = 1 - chunk;
        }
        WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID3);
    }

    // Flush remaining interiors + Expert-Major boundary slots in ONE uninterrupted MTE3 burst
    SetFlag<HardEvent::S_MTE3>(EVENT_ID7);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID7);
    for (int32_t e = 0; e < 64; ++e) {
        if (ecnt[e] > 0) {
            DataCopy(src_tok_gm[static_cast<uint64_t>(flush_pos[e])], ebuf[e * kFlushCap], static_cast<uint32_t>(ecnt[e]));
        }
        if (has_bnd[e]) {
            const uint64_t dst_bnd = bnd_root + (static_cast<uint64_t>(e) * static_cast<uint64_t>(cores) + static_cast<uint64_t>(core)) * kBndSlot;
            DataCopy(scr_gm[dst_bnd], bnd[e * kBndSlot], static_cast<uint32_t>(kBndSlot));
        }
    }
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID4);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID5);
    PipeBarrier<PIPE_ALL>();
#endif
}

extern "C" __global__ __aicore__ void v114_commit_kernel(
    GM_ADDR scratch_addr,
    GM_ADDR src_tok_addr,
    int32_t cores)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__DAV_C220_VEC__)
    const int32_t me = static_cast<int32_t>(GetBlockIdx());
    if (me >= cores) {
        return;
    }
    const uint32_t meta_elems = static_cast<uint32_t>(64 * cores);
    const uint32_t exp_bnd_elems = static_cast<uint32_t>(cores * kBndSlot);

    TPipe pipe;
    TBuf<QuePosition::VECCALC> off_buf, cnt_buf, bnd_exp_buf, line_buf;
    pipe.InitBuffer(off_buf, meta_elems * sizeof(int32_t));
    pipe.InitBuffer(cnt_buf, meta_elems * sizeof(int32_t));
    pipe.InitBuffer(bnd_exp_buf, 2u * exp_bnd_elems * sizeof(int32_t));
    pipe.InitBuffer(line_buf, static_cast<uint32_t>(kCommitSlots * kLineElems * sizeof(int32_t)));

    auto off_ub = off_buf.Get<int32_t>();
    auto cnt_ub = cnt_buf.Get<int32_t>();
    auto bnd_exp_ub = bnd_exp_buf.Get<int32_t>();
    auto line_ub = line_buf.Get<int32_t>();
    auto scr_gm = GlobalPtr<int32_t>(scratch_addr);
    auto src_tok_gm = GlobalPtr<int32_t>(src_tok_addr);
    const uint64_t bnd_root = static_cast<uint64_t>(2 * cores) * 64u;

    DataCopy(off_ub, scr_gm[0], meta_elems);
    DataCopy(cnt_ub, scr_gm[meta_elems], meta_elems);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID6);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID6);

    const int32_t last_idx = (cores - 1) * 64 + 63;
    const int32_t total_valid = off_ub.GetValue(last_idx) + cnt_ub.GetValue(last_idx);
    RunCommitBody(off_ub, cnt_ub, bnd_exp_ub, line_ub, scr_gm, src_tok_gm, bnd_root, me, cores, total_valid);
    PipeBarrier<PIPE_ALL>();
#endif
}

// ==================== ARM 2: 1-KERNEL FUSED FFTS WITH `flag_base` + `offsets` WRITE-BACK ====================

extern "C" __global__ __aicore__ void v114_fused_ffts_kernel(
    uint64_t ffts_addr,
    GM_ADDR idx_addr,
    GM_ADDR scratch_addr,
    GM_ADDR src_tok_addr,
    GM_ADDR reverse_addr,
    GM_ADDR gl_addr,
    int32_t rows,
    int32_t lo,
    int32_t cores,
    uint32_t flag_base)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::SetSyncBaseAddr(ffts_addr);
#if defined(__DAV_C220_VEC__)
    const int32_t core = static_cast<int32_t>(GetBlockIdx());
    if (core >= cores) {
        return;
    }
    const uint16_t f_hist = static_cast<uint16_t>(flag_base);
    const uint16_t f_scat = static_cast<uint16_t>(flag_base + 1u);

    const uint32_t meta_elems = static_cast<uint32_t>(64 * cores);
    const uint32_t pref_elems = static_cast<uint32_t>(64 * (cores + 1));
    const uint64_t bnd_root = static_cast<uint64_t>(2 * cores) * 64u;

    TPipe pipe;
    TBuf<QuePosition::VECCALC> ids_buf, rev_buf, ebuf_buf, bnd_buf, cnt_buf, pref_buf, flush_buf, misc_buf;
    pipe.InitBuffer(ids_buf, static_cast<uint32_t>(2 * kChunkItems * sizeof(int32_t)));
    pipe.InitBuffer(rev_buf, static_cast<uint32_t>(2 * kChunkItems * sizeof(int32_t)));
    pipe.InitBuffer(ebuf_buf, static_cast<uint32_t>(64 * kFlushCap * sizeof(int32_t)));
    pipe.InitBuffer(bnd_buf, static_cast<uint32_t>(64 * kBndSlot * sizeof(int32_t)));
    pipe.InitBuffer(cnt_buf, meta_elems * sizeof(int32_t));
    pipe.InitBuffer(pref_buf, pref_elems * sizeof(int32_t));
    pipe.InitBuffer(flush_buf, static_cast<uint32_t>(2 * kFlushCap * sizeof(int32_t)));
    pipe.InitBuffer(misc_buf, 1536u);

    auto ids = ids_buf.Get<int32_t>();
    auto rev = rev_buf.Get<int32_t>();
    auto ebuf = ebuf_buf.Get<int32_t>();
    auto bnd = bnd_buf.Get<int32_t>();
    auto cnt_ub = cnt_buf.Get<int32_t>();
    auto pref_ub = pref_buf.Get<int32_t>();
    auto flush_ub = flush_buf.Get<int32_t>();
    auto exp_base_ub = misc_buf.Get<int32_t>();
    auto my_off_ub = exp_base_ub[64];
    auto gl_ub = misc_buf.Get<int64_t>()[64];

    auto idx_gm = GlobalPtr<int32_t>(idx_addr);
    auto scr_gm = GlobalPtr<int32_t>(scratch_addr);
    auto src_tok_gm = GlobalPtr<int32_t>(src_tok_addr);
    auto rev_gm = GlobalPtr<int32_t>(reverse_addr);
    auto gl_gm = GlobalPtr<int64_t>(gl_addr);

    int32_t start = 0, stop = 0;
    RouteEvenSlice(rows, core, cores, start, stop);
    const int32_t my_rows = (stop > start) ? (stop - start) : 0;
    const bool cached_idx = (my_rows <= kCacheRows);

    // Phase 1: 4-Bank Histogram (1x GM read when cached_idx!)
    int32_t h0[64], h1[64], h2[64], h3[64];
    for (int32_t e = 0; e < 64; ++e) {
        h0[e] = 0; h1[e] = 0; h2[e] = 0; h3[e] = 0;
    }
    if (my_rows > 0) {
        if (cached_idx) {
            DataCopy(ids, idx_gm[static_cast<uint64_t>(start) * 8u], static_cast<uint32_t>(my_rows * 8));
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            AccumulateHist4Bank(ids, 0, my_rows * 8, lo, h0, h1, h2, h3);
        } else {
            SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::S_MTE2>(EVENT_ID1);
            LoadIdsChunk(ids, idx_gm, start, stop, 0);
            int32_t bank = 0;
            for (int32_t cur = start; cur < stop; cur += kChunkRows) {
                const int32_t n = MinI32(kChunkRows, stop - cur) * 8;
                if (cur + kChunkRows < stop) {
                    LoadIdsChunk(ids, idx_gm, cur + kChunkRows, stop, 1 - bank);
                }
                const event_t ev = (bank == 0) ? EVENT_ID0 : EVENT_ID1;
                WaitFlag<HardEvent::MTE2_S>(ev);
                AccumulateHist4Bank(ids, bank * kChunkItems, n, lo, h0, h1, h2, h3);
                SetFlag<HardEvent::S_MTE2>(ev);
                bank = 1 - bank;
            }
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID1);
        }
    }
    for (int32_t e = 0; e < 64; ++e) {
        exp_base_ub.SetValue(e, h0[e] + h1[e] + h2[e] + h3[e]);
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID4);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID4);
    DataCopy(scr_gm[static_cast<uint64_t>(cores + core) * 64u], exp_base_ub, 64u);

    PipeBarrier<PIPE_ALL>();
    if (cores > 1) {
        CrossCoreSetFlag<0x0, PIPE_MTE3>(f_hist);
        CrossCoreWaitFlag(f_hist);
        PipeBarrier<PIPE_ALL>();
    }

    // Phase 2: Vectorized Prefix in UB -> pref_ub becomes full offsets[cores, 64] AND writes scratch[core*64]!
    DataCopy(cnt_ub, scr_gm[meta_elems], meta_elems);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID6);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID6);
    const int32_t total_valid =
        VectorizedPrefixInUb(cnt_ub, pref_ub, exp_base_ub, my_off_ub, gl_ub, scr_gm, gl_gm, core, cores, true);

    // Phase 3: Non-Stalling Scatter (reuses UB-cached `ids`!)
    if (my_rows > 0) {
        int32_t a_off[64], a_in[64], b_in[64], has_int[64], has_bnd[64], cur_off[64], flush_pos[64], ecnt[64];
        const int32_t my_base = core * 64;
        for (int32_t e = 0; e < 64; ++e) {
            const int32_t a = pref_ub.GetValue(my_base + e);
            const int32_t cv = cnt_ub.GetValue(my_base + e);
            const int32_t b = a + cv;
            const int32_t ai = (a + (kLineElems - 1)) & ~(kLineElems - 1);
            const int32_t bi = b & ~(kLineElems - 1);
            a_off[e] = a; a_in[e] = ai; b_in[e] = bi;
            has_int[e] = (ai < bi) ? 1 : 0;
            has_bnd[e] = (cv > 0 && (a < ai || bi < b)) ? 1 : 0;
            cur_off[e] = a; flush_pos[e] = ai; ecnt[e] = 0;
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID4);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID5);
        int32_t flush_bank = 0;

        if (cached_idx) {
            for (int32_t i = 0; i < my_rows; ++i) {
                const int32_t tok_id = start + i;
                const int32_t slot_base = i * 8;
                for (int32_t k = 0; k < 8; ++k) {
                    const int32_t slot = slot_base + k;
                    const int32_t e = ids.GetValue(slot) - lo;
                    int32_t pos = -1;
                    if (static_cast<uint32_t>(e) < 64u) {
                        pos = cur_off[e]++;
                        if (has_int[e] && pos >= a_in[e] && pos < b_in[e]) {
                            const int32_t c = ecnt[e]++;
                            ebuf.SetValue(e * kFlushCap + c, tok_id);
                            if (ecnt[e] == kFlushCap) {
                                AsyncFlushInterior(src_tok_gm, ebuf, flush_ub, e, flush_pos[e], flush_bank);
                                flush_pos[e] += kFlushCap;
                                ecnt[e] = 0;
                            }
                        } else {
                            const int32_t bidx = (!has_int[e] || pos < a_in[e])
                                ? (pos - a_off[e])
                                : (kLineElems + (pos - b_in[e]));
                            bnd.SetValue(e * kBndSlot + bidx, tok_id);
                        }
                    }
                    rev.SetValue(slot, pos);
                }
            }
            SetFlag<HardEvent::S_MTE3>(EVENT_ID2);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID2);
            DataCopy(rev_gm[static_cast<uint64_t>(start) * 8u], rev, static_cast<uint32_t>(8 * my_rows));
        } else {
            SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::S_MTE2>(EVENT_ID1);
            SetFlag<HardEvent::MTE3_S>(EVENT_ID2);
            SetFlag<HardEvent::MTE3_S>(EVENT_ID3);
            LoadIdsChunk(ids, idx_gm, start, stop, 0);
            int32_t chunk = 0;
            for (int32_t cur = start; cur < stop; cur += kChunkRows) {
                const int32_t n = MinI32(kChunkRows, stop - cur);
                if (cur + kChunkRows < stop) {
                    LoadIdsChunk(ids, idx_gm, cur + kChunkRows, stop, 1 - chunk);
                }
                const event_t id_ev = (chunk == 0) ? EVENT_ID0 : EVENT_ID1;
                const event_t rv_ev = (chunk == 0) ? EVENT_ID2 : EVENT_ID3;
                WaitFlag<HardEvent::MTE2_S>(id_ev);
                WaitFlag<HardEvent::MTE3_S>(rv_ev);
                const int32_t chunk_base = chunk * kChunkItems;
                for (int32_t i = 0; i < n; ++i) {
                    const int32_t tok_id = cur + i;
                    const int32_t slot_base = chunk_base + i * 8;
                    for (int32_t k = 0; k < 8; ++k) {
                        const int32_t slot = slot_base + k;
                        const int32_t e = ids.GetValue(slot) - lo;
                        int32_t pos = -1;
                        if (static_cast<uint32_t>(e) < 64u) {
                            pos = cur_off[e]++;
                            if (has_int[e] && pos >= a_in[e] && pos < b_in[e]) {
                                const int32_t c = ecnt[e]++;
                                ebuf.SetValue(e * kFlushCap + c, tok_id);
                                if (ecnt[e] == kFlushCap) {
                                    AsyncFlushInterior(src_tok_gm, ebuf, flush_ub, e, flush_pos[e], flush_bank);
                                    flush_pos[e] += kFlushCap;
                                    ecnt[e] = 0;
                                }
                            } else {
                                const int32_t bidx = (!has_int[e] || pos < a_in[e])
                                    ? (pos - a_off[e])
                                    : (kLineElems + (pos - b_in[e]));
                                bnd.SetValue(e * kBndSlot + bidx, tok_id);
                            }
                        }
                        rev.SetValue(slot, pos);
                    }
                }
                SetFlag<HardEvent::S_MTE2>(id_ev);
                SetFlag<HardEvent::S_MTE3>(rv_ev);
                WaitFlag<HardEvent::S_MTE3>(rv_ev);
                DataCopy(rev_gm[static_cast<uint64_t>(cur) * 8u], rev[chunk_base], static_cast<uint32_t>(8 * n));
                SetFlag<HardEvent::MTE3_S>(rv_ev);
                chunk = 1 - chunk;
            }
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID3);
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID7);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID7);
        for (int32_t e = 0; e < 64; ++e) {
            if (ecnt[e] > 0) {
                DataCopy(src_tok_gm[static_cast<uint64_t>(flush_pos[e])], ebuf[e * kFlushCap], static_cast<uint32_t>(ecnt[e]));
            }
            if (has_bnd[e]) {
                const uint64_t dst_bnd = bnd_root + (static_cast<uint64_t>(e) * static_cast<uint64_t>(cores) + static_cast<uint64_t>(core)) * kBndSlot;
                DataCopy(scr_gm[dst_bnd], bnd[e * kBndSlot], static_cast<uint32_t>(kBndSlot));
            }
        }
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID4);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID5);
    }

    PipeBarrier<PIPE_ALL>();
    if (cores > 1) {
        CrossCoreSetFlag<0x0, PIPE_MTE3>(f_scat);
        CrossCoreWaitFlag(f_scat);
        PipeBarrier<PIPE_ALL>();
    }

    // Phase 4: 4-Slot Pipelined Commit (pref_ub ALREADY holds offsets[cores,64] & cnt_ub holds counts[cores,64]!)
    // Reuse dead ids_buf (32 KiB) as bnd_exp_ub (2*cores*32<=24 KiB) & misc_buf as 4-slot line_ub (256 B)!
    auto line_ub = misc_buf.Get<int32_t>();
    RunCommitBody(pref_ub, cnt_ub, ids, line_ub, scr_gm, src_tok_gm, bnd_root, core, cores, total_valid);
    PipeBarrier<PIPE_ALL>();
#endif
}


// ==================== WEAPON #134-MoE-A: PACKED STABLE UB SCATTER + PAIRED COMMIT ====================

#if defined(__DAV_C220_VEC__)
__aicore__ inline void RunPackedScatterAndFlush(
    const LocalTensor<int32_t>& ids,
    LocalTensor<int32_t>& rev,
    LocalTensor<int32_t>& packed,
    const LocalTensor<int32_t>& my_off_ub,
    const LocalTensor<int32_t>& cnt_ub,
    GlobalTensor<int32_t>& scr_gm,
    GlobalTensor<int32_t>& src_tok_gm,
    GlobalTensor<int32_t>& rev_gm,
    uint64_t bnd_root,
    int32_t core,
    int32_t cores,
    int32_t start,
    int32_t my_rows,
    int32_t lo,
    int32_t my_off_base)
{
    int32_t seg_base[64], seg_len[64], ptr[64], bias[64], a_arr[64], c_arr[64];
    int32_t base = 0;
    const int32_t my_cnt_base = core * 64;
    for (int32_t e = 0; e < 64; ++e) {
        const int32_t a = my_off_ub.GetValue(my_off_base + e);
        const int32_t cv = cnt_ub.GetValue(my_cnt_base + e);
        a_arr[e] = a;
        c_arr[e] = cv;
        if (cv > 0) {
            const int32_t lo16 = a & (kLineElems - 1);
            const int32_t slen = (lo16 + cv + (kLineElems - 1)) & ~(kLineElems - 1);
            seg_base[e] = base;
            seg_len[e] = slen;
            ptr[e] = base + lo16;
            bias[e] = a - (base + lo16);
            base += slen;
        } else {
            seg_base[e] = 0;
            seg_len[e] = 0;
            ptr[e] = 0;
            bias[e] = 0;
        }
    }

    if (base > 0) {
        Duplicate(packed, 0, static_cast<uint32_t>(base));
        SetFlag<HardEvent::V_S>(EVENT_ID5);
        WaitFlag<HardEvent::V_S>(EVENT_ID5);
    }

    // Ultra-lean branchless inner loop: ZERO interior/boundary/flush branches per token!
    for (int32_t i = 0; i < my_rows; ++i) {
        const int32_t tok_id = start + i;
        const int32_t slot_base = i * 8;
        for (int32_t k = 0; k < 8; ++k) {
            const int32_t slot = slot_base + k;
            const int32_t e = ids.GetValue(slot) - lo;
            int32_t pos = -1;
            if (static_cast<uint32_t>(e) < 64u) {
                const int32_t u = ptr[e]++;
                packed.SetValue(u, tok_id);
                pos = u + bias[e];
            }
            rev.SetValue(slot, pos);
        }
    }

    SetFlag<HardEvent::S_MTE3>(EVENT_ID2);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID2);
    DataCopy(rev_gm[static_cast<uint64_t>(start) * 8u], rev, static_cast<uint32_t>(8 * my_rows));

    for (int32_t e = 0; e < 64; ++e) {
        const int32_t cv = c_arr[e];
        if (cv <= 0) {
            continue;
        }
        const int32_t a = a_arr[e];
        const int32_t b = a + cv;
        const int32_t lo16 = a & (kLineElems - 1);
        const int32_t ai = (a + (kLineElems - 1)) & ~(kLineElems - 1);
        const int32_t bi = b & ~(kLineElems - 1);
        const int32_t sb = seg_base[e];
        const uint64_t dst_bnd =
            bnd_root + (static_cast<uint64_t>(e) * static_cast<uint64_t>(cores) + static_cast<uint64_t>(core)) * kBndSlot;

        if (ai < bi) {
            const int32_t u_ai = sb + ((lo16 > 0) ? kLineElems : 0);
            DataCopy(src_tok_gm[static_cast<uint64_t>(ai)], packed[u_ai], static_cast<uint32_t>(bi - ai));
            if (lo16 > 0) {
                DataCopy(scr_gm[dst_bnd], packed[sb], static_cast<uint32_t>(kLineElems));
            }
            if (bi < b) {
                const int32_t u_bi = sb + (bi - (a & ~(kLineElems - 1)));
                DataCopy(scr_gm[dst_bnd + kLineElems], packed[u_bi], static_cast<uint32_t>(kLineElems));
            }
        } else {
            // Entire [a, b) spans 1 or 2 cachelines (seg_len is 16 or 32 int32s), aligned at offset lo16 inside dst_bnd!
            DataCopy(scr_gm[dst_bnd], packed[sb], static_cast<uint32_t>(seg_len[e]));
        }
    }
}
#endif

extern "C" __global__ __aicore__ void v114_prefix_scatter_packed_kernel(
    GM_ADDR idx_addr,
    GM_ADDR scratch_addr,
    GM_ADDR src_tok_addr,
    GM_ADDR reverse_addr,
    GM_ADDR gl_addr,
    int32_t rows,
    int32_t lo,
    int32_t cores)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__DAV_C220_VEC__)
    const int32_t core = static_cast<int32_t>(GetBlockIdx());
    if (core >= cores) {
        return;
    }
    int32_t start = 0, stop = 0;
    RouteEvenSlice(rows, core, cores, start, stop);
    const int32_t my_rows = (stop > start) ? (stop - start) : 0;

    const uint32_t meta_elems = static_cast<uint32_t>(64 * cores);
    const uint32_t pref_elems = static_cast<uint32_t>(64 * (cores + 1));

    // UB: ids(32K) + rev(32K) + packed(40K) + cnt(<=24K) + pref(<=24.25K) + misc(1.5K) <= 153.75K <= 192K!
    TPipe pipe;
    TBuf<QuePosition::VECCALC> ids_buf, rev_buf, packed_buf, cnt_buf, pref_buf, misc_buf;
    pipe.InitBuffer(ids_buf, static_cast<uint32_t>(2 * kChunkItems * sizeof(int32_t)));
    pipe.InitBuffer(rev_buf, static_cast<uint32_t>(2 * kChunkItems * sizeof(int32_t)));
    pipe.InitBuffer(packed_buf, static_cast<uint32_t>(kPackedElems * sizeof(int32_t)));
    pipe.InitBuffer(cnt_buf, meta_elems * sizeof(int32_t));
    pipe.InitBuffer(pref_buf, pref_elems * sizeof(int32_t));
    pipe.InitBuffer(misc_buf, 1536u);

    auto ids = ids_buf.Get<int32_t>();
    auto rev = rev_buf.Get<int32_t>();
    auto packed = packed_buf.Get<int32_t>();
    auto cnt_ub = cnt_buf.Get<int32_t>();
    auto pref_ub = pref_buf.Get<int32_t>();
    auto exp_base_ub = misc_buf.Get<int32_t>();
    auto my_off_ub = exp_base_ub[64];
    auto gl_ub = misc_buf.Get<int64_t>()[64];

    auto idx_gm = GlobalPtr<int32_t>(idx_addr);
    auto scr_gm = GlobalPtr<int32_t>(scratch_addr);
    auto src_tok_gm = GlobalPtr<int32_t>(src_tok_addr);
    auto rev_gm = GlobalPtr<int32_t>(reverse_addr);
    auto gl_gm = GlobalPtr<int64_t>(gl_addr);
    const uint64_t bnd_root = static_cast<uint64_t>(2 * cores) * 64u;

    DataCopy(cnt_ub, scr_gm[meta_elems], meta_elems);
    if (my_rows > 0) {
        DataCopy(ids, idx_gm[static_cast<uint64_t>(start) * 8u], static_cast<uint32_t>(my_rows * 8));
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID6);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID6);

    (void)VectorizedPrefixInUb(cnt_ub, pref_ub, exp_base_ub, my_off_ub, gl_ub, scr_gm, gl_gm, core, cores, false);

    if (my_rows <= 0) {
        PipeBarrier<PIPE_ALL>();
        return;
    }

    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    RunPackedScatterAndFlush(
        ids, rev, packed, my_off_ub, cnt_ub, scr_gm, src_tok_gm, rev_gm,
        bnd_root, core, cores, start, my_rows, lo, 0);
    PipeBarrier<PIPE_ALL>();
#endif
}

extern "C" __global__ __aicore__ void v114_commit_packed_kernel(
    GM_ADDR scratch_addr,
    GM_ADDR src_tok_addr,
    int32_t cores)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__DAV_C220_VEC__)
    const int32_t me = static_cast<int32_t>(GetBlockIdx());
    if (me >= cores) {
        return;
    }
    const uint32_t meta_elems = static_cast<uint32_t>(64 * cores);
    const uint32_t exp_bnd_elems = static_cast<uint32_t>(cores * kBndSlot);

    TPipe pipe;
    TBuf<QuePosition::VECCALC> off_buf, cnt_buf, bnd_exp_buf, line_buf;
    pipe.InitBuffer(off_buf, meta_elems * sizeof(int32_t));
    pipe.InitBuffer(cnt_buf, meta_elems * sizeof(int32_t));
    pipe.InitBuffer(bnd_exp_buf, 2u * exp_bnd_elems * sizeof(int32_t));
    pipe.InitBuffer(line_buf, static_cast<uint32_t>(kCommitSlots * kLineElems * sizeof(int32_t)));

    auto off_ub = off_buf.Get<int32_t>();
    auto cnt_ub = cnt_buf.Get<int32_t>();
    auto bnd_exp_ub = bnd_exp_buf.Get<int32_t>();
    auto line_ub = line_buf.Get<int32_t>();
    auto scr_gm = GlobalPtr<int32_t>(scratch_addr);
    auto src_tok_gm = GlobalPtr<int32_t>(src_tok_addr);
    const uint64_t bnd_root = static_cast<uint64_t>(2 * cores) * 64u;

    DataCopy(off_ub, scr_gm[0], meta_elems);
    DataCopy(cnt_ub, scr_gm[meta_elems], meta_elems);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID6);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID6);

    const int32_t last_idx = (cores - 1) * 64 + 63;
    const int32_t total_valid = off_ub.GetValue(last_idx) + cnt_ub.GetValue(last_idx);
    RunCommitBody<true>(off_ub, cnt_ub, bnd_exp_ub, line_ub, scr_gm, src_tok_gm, bnd_root, me, cores, total_valid);
    PipeBarrier<PIPE_ALL>();
#endif
}

extern "C" __global__ __aicore__ void v114_fused_ffts_packed_kernel(
    uint64_t ffts_addr,
    GM_ADDR idx_addr,
    GM_ADDR scratch_addr,
    GM_ADDR src_tok_addr,
    GM_ADDR reverse_addr,
    GM_ADDR gl_addr,
    int32_t rows,
    int32_t lo,
    int32_t cores,
    uint32_t flag_base)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::SetSyncBaseAddr(ffts_addr);
#if defined(__DAV_C220_VEC__)
    const int32_t core = static_cast<int32_t>(GetBlockIdx());
    if (core >= cores) {
        return;
    }
    const uint16_t f_hist = static_cast<uint16_t>(flag_base);
    const uint16_t f_scat = static_cast<uint16_t>(flag_base + 1u);

    const uint32_t meta_elems = static_cast<uint32_t>(64 * cores);
    const uint32_t pref_elems = static_cast<uint32_t>(64 * (cores + 1));
    const uint64_t bnd_root = static_cast<uint64_t>(2 * cores) * 64u;

    // UB: ids(32K) + rev(32K) + packed(40K) + cnt(<=24K) + pref(<=24.25K) + misc(1.5K) <= 153.75K <= 192K!
    TPipe pipe;
    TBuf<QuePosition::VECCALC> ids_buf, rev_buf, packed_buf, cnt_buf, pref_buf, misc_buf;
    pipe.InitBuffer(ids_buf, static_cast<uint32_t>(2 * kChunkItems * sizeof(int32_t)));
    pipe.InitBuffer(rev_buf, static_cast<uint32_t>(2 * kChunkItems * sizeof(int32_t)));
    pipe.InitBuffer(packed_buf, static_cast<uint32_t>(kPackedElems * sizeof(int32_t)));
    pipe.InitBuffer(cnt_buf, meta_elems * sizeof(int32_t));
    pipe.InitBuffer(pref_buf, pref_elems * sizeof(int32_t));
    pipe.InitBuffer(misc_buf, 1536u);

    auto ids = ids_buf.Get<int32_t>();
    auto rev = rev_buf.Get<int32_t>();
    auto packed = packed_buf.Get<int32_t>();
    auto cnt_ub = cnt_buf.Get<int32_t>();
    auto pref_ub = pref_buf.Get<int32_t>();
    auto exp_base_ub = misc_buf.Get<int32_t>();
    auto my_off_ub = exp_base_ub[64];
    auto gl_ub = misc_buf.Get<int64_t>()[64];

    auto idx_gm = GlobalPtr<int32_t>(idx_addr);
    auto scr_gm = GlobalPtr<int32_t>(scratch_addr);
    auto src_tok_gm = GlobalPtr<int32_t>(src_tok_addr);
    auto rev_gm = GlobalPtr<int32_t>(reverse_addr);
    auto gl_gm = GlobalPtr<int64_t>(gl_addr);

    int32_t start = 0, stop = 0;
    RouteEvenSlice(rows, core, cores, start, stop);
    const int32_t my_rows = (stop > start) ? (stop - start) : 0;

    int32_t h0[64], h1[64], h2[64], h3[64];
    for (int32_t e = 0; e < 64; ++e) {
        h0[e] = 0; h1[e] = 0; h2[e] = 0; h3[e] = 0;
    }
    if (my_rows > 0) {
        DataCopy(ids, idx_gm[static_cast<uint64_t>(start) * 8u], static_cast<uint32_t>(my_rows * 8));
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        AccumulateHist4Bank(ids, 0, my_rows * 8, lo, h0, h1, h2, h3);
    }
    for (int32_t e = 0; e < 64; ++e) {
        exp_base_ub.SetValue(e, h0[e] + h1[e] + h2[e] + h3[e]);
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID4);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID4);
    DataCopy(scr_gm[static_cast<uint64_t>(cores + core) * 64u], exp_base_ub, 64u);

    PipeBarrier<PIPE_ALL>();
    if (cores > 1) {
        CrossCoreSetFlag<0x0, PIPE_MTE3>(f_hist);
        CrossCoreWaitFlag(f_hist);
        PipeBarrier<PIPE_ALL>();
    }

    DataCopy(cnt_ub, scr_gm[meta_elems], meta_elems);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID6);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID6);
    const int32_t total_valid =
        VectorizedPrefixInUb(cnt_ub, pref_ub, exp_base_ub, my_off_ub, gl_ub, scr_gm, gl_gm, core, cores, true);

    if (my_rows > 0) {
        RunPackedScatterAndFlush(
            ids, rev, packed, pref_ub, cnt_ub, scr_gm, src_tok_gm, rev_gm,
            bnd_root, core, cores, start, my_rows, lo, core * 64);
    }

    PipeBarrier<PIPE_ALL>();
    if (cores > 1) {
        CrossCoreSetFlag<0x0, PIPE_MTE3>(f_scat);
        CrossCoreWaitFlag(f_scat);
        PipeBarrier<PIPE_ALL>();
    }

    auto line_ub = misc_buf.Get<int32_t>();
    RunCommitBody<true>(pref_ub, cnt_ub, ids, line_ub, scr_gm, src_tok_gm, bnd_root, core, cores, total_valid);
    PipeBarrier<PIPE_ALL>();
#endif
}

#ifndef V114_CPU_SIM
extern "C" void launch_v114_route_3k(
    void* stream, const void* idx_i32, void* src_tok_i32, void* reverse_i32,
    void* gl_i64, void* scratch_i32, int32_t rows, int32_t lo, int32_t vec_cores)
{
    auto p_idx = reinterpret_cast<uint8_t*>(const_cast<void*>(idx_i32));
    auto p_tok = reinterpret_cast<uint8_t*>(src_tok_i32);
    auto p_rev = reinterpret_cast<uint8_t*>(reverse_i32);
    auto p_gl  = reinterpret_cast<uint8_t*>(gl_i64);
    auto p_scr = reinterpret_cast<uint8_t*>(scratch_i32);

    v114_hist_kernel<<<vec_cores, nullptr, stream>>>(p_idx, p_scr, rows, lo, vec_cores);
    v114_prefix_scatter_kernel<<<vec_cores, nullptr, stream>>>(p_idx, p_scr, p_tok, p_rev, p_gl, rows, lo, vec_cores);
    v114_commit_kernel<<<vec_cores, nullptr, stream>>>(p_scr, p_tok, vec_cores);
}

extern "C" void launch_v114_route_1k_ffts(
    void* stream, uint64_t ffts_addr, const void* idx_i32, void* src_tok_i32, void* reverse_i32,
    void* gl_i64, void* scratch_i32, int32_t rows, int32_t lo, int32_t vec_cores, uint32_t flag_base)
{
    auto p_idx = reinterpret_cast<uint8_t*>(const_cast<void*>(idx_i32));
    auto p_tok = reinterpret_cast<uint8_t*>(src_tok_i32);
    auto p_rev = reinterpret_cast<uint8_t*>(reverse_i32);
    auto p_gl  = reinterpret_cast<uint8_t*>(gl_i64);
    auto p_scr = reinterpret_cast<uint8_t*>(scratch_i32);

    v114_fused_ffts_kernel<<<vec_cores, nullptr, stream>>>(
        ffts_addr, p_idx, p_scr, p_tok, p_rev, p_gl, rows, lo, vec_cores, flag_base);
}

extern "C" void launch_v114_route_3k_packed(
    void* stream, const void* idx_i32, void* src_tok_i32, void* reverse_i32,
    void* gl_i64, void* scratch_i32, int32_t rows, int32_t lo, int32_t vec_cores)
{
    const int64_t pairs = (static_cast<int64_t>(rows) + 1) / 2;
    const int64_t max_my_rows = ((pairs + vec_cores - 1) / vec_cores) * 2;
    if (max_my_rows > kCacheRows) {
        launch_v114_route_3k(stream, idx_i32, src_tok_i32, reverse_i32, gl_i64, scratch_i32, rows, lo, vec_cores);
        return;
    }
    auto p_idx = reinterpret_cast<uint8_t*>(const_cast<void*>(idx_i32));
    auto p_tok = reinterpret_cast<uint8_t*>(src_tok_i32);
    auto p_rev = reinterpret_cast<uint8_t*>(reverse_i32);
    auto p_gl  = reinterpret_cast<uint8_t*>(gl_i64);
    auto p_scr = reinterpret_cast<uint8_t*>(scratch_i32);

    v114_hist_kernel<<<vec_cores, nullptr, stream>>>(p_idx, p_scr, rows, lo, vec_cores);
    v114_prefix_scatter_packed_kernel<<<vec_cores, nullptr, stream>>>(p_idx, p_scr, p_tok, p_rev, p_gl, rows, lo, vec_cores);
    v114_commit_packed_kernel<<<vec_cores, nullptr, stream>>>(p_scr, p_tok, vec_cores);
}

extern "C" void launch_v114_route_1k_ffts_packed(
    void* stream, uint64_t ffts_addr, const void* idx_i32, void* src_tok_i32, void* reverse_i32,
    void* gl_i64, void* scratch_i32, int32_t rows, int32_t lo, int32_t vec_cores, uint32_t flag_base)
{
    const int64_t pairs = (static_cast<int64_t>(rows) + 1) / 2;
    const int64_t max_my_rows = ((pairs + vec_cores - 1) / vec_cores) * 2;
    if (max_my_rows > kCacheRows) {
        launch_v114_route_1k_ffts(stream, ffts_addr, idx_i32, src_tok_i32, reverse_i32, gl_i64, scratch_i32, rows, lo, vec_cores, flag_base);
        return;
    }
    auto p_idx = reinterpret_cast<uint8_t*>(const_cast<void*>(idx_i32));
    auto p_tok = reinterpret_cast<uint8_t*>(src_tok_i32);
    auto p_rev = reinterpret_cast<uint8_t*>(reverse_i32);
    auto p_gl  = reinterpret_cast<uint8_t*>(gl_i64);
    auto p_scr = reinterpret_cast<uint8_t*>(scratch_i32);

    v114_fused_ffts_packed_kernel<<<vec_cores, nullptr, stream>>>(
        ffts_addr, p_idx, p_scr, p_tok, p_rev, p_gl, rows, lo, vec_cores, flag_base);
}
#endif
