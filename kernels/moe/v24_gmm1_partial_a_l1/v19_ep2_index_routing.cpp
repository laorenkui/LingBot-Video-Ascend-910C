// Zero-exp_x EP=2 Index-Only Routing Kernel v3.3 (Ascend 910C A3 dav-2201, AIV-only).
// 100% 64B Cacheline Race-Free (Zero `MindStudio Sanitizer racecheck` hazards, ZERO DataCopyPad!):
//   - Phase 1 (hist)   : Even-row slicing (2 rows = 64B) -> 256B-isolated per-core counts[cores, 64]
//   - Phase 2 (prefix) : 1-core exclusive prefix -> offsets[cores, 64] + gl[64] (preserves counts[cores, 64])
//   - Phase 3 (scatter): Even-row reverse writes (64B-isolated across cores) + 64B-aligned interior
//                        DataCopy to src_tok[A_in .. B_in) + Expert-Major 128B-isolated bnd[64, cores, 32]
//   - Phase 4 (commit) : Parallel disjoint-64B-cacheline commit loading 1 contiguous 5-6 KiB burst per
//                        overlapping expert (2-3 bursts/core vs ~70 random 128B DMAs in v3.2)!
// Proof of zero cacheline races: every 64B cacheline L of src_tok is EITHER 100% interior (written solely by
// one scatter core) OR 100% boundary (never touched by scatter, assembled & written solely by one commit core).

#include "v19_moe_index_gmm1_launch.h"
#include "kernel_operator.h"

namespace {

using namespace AscendC;
using namespace v19_moe_idx;

constexpr int32_t kHistChunkRows = 512;
constexpr int32_t kHistChunkItems = 8 * kHistChunkRows; // 4096 int32 = 16 KiB

constexpr int32_t kScatChunkRows = 512;
constexpr int32_t kScatChunkItems = 8 * kScatChunkRows; // 4096 int32 = 16 KiB
constexpr int32_t kFlushCap = 128;                      // 128 int32 = 512 B (8 x 64B cachelines; 32 KiB total UB)
constexpr int32_t kLineElems = static_cast<int32_t>(kRouteLineElems);       // 16
constexpr int32_t kBndSlot = static_cast<int32_t>(kRouteBndSlotElems);      // 32

__aicore__ inline int32_t MinI32(int32_t a, int32_t b)
{
    return a < b ? a : b;
}

__aicore__ inline int32_t MaxI32(int32_t a, int32_t b)
{
    return a > b ? a : b;
}

template <typename T>
__aicore__ inline GlobalTensor<T> GlobalPtr(GM_ADDR p)
{
    GlobalTensor<T> g;
    g.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(p));
    return g;
}

template <int32_t ChunkRows>
__aicore__ inline void LoadIds(LocalTensor<int32_t> ids, GlobalTensor<int32_t> idx_gm,
                               int32_t start, int32_t stop, int32_t bank)
{
    const event_t ev = (bank == 0) ? EVENT_ID0 : EVENT_ID1;
    WaitFlag<HardEvent::S_MTE2>(ev);
    const int32_t cnt = 8 * MinI32(ChunkRows, stop - start);
    DataCopy(ids[bank * 8 * ChunkRows], idx_gm[static_cast<uint64_t>(start) * 8u], static_cast<uint32_t>(cnt));
    SetFlag<HardEvent::MTE2_S>(ev);
}

#if defined(__DAV_C220_VEC__)
__aicore__ inline void FlushCommitLine(
    GlobalTensor<int32_t>& src_tok_gm,
    LocalTensor<int32_t>& line_ub,
    int32_t& cur_line,
    int32_t& cur_slot)
{
    const event_t ev = (cur_slot == 0) ? EVENT_ID2 : EVENT_ID3;
    SetFlag<HardEvent::S_MTE3>(ev);
    WaitFlag<HardEvent::S_MTE3>(ev);
    DataCopy(src_tok_gm[static_cast<uint64_t>(cur_line) * kLineElems],
             line_ub[cur_slot * kLineElems],
             static_cast<uint32_t>(kLineElems));
    SetFlag<HardEvent::MTE3_S>(ev);
    cur_slot = 1 - cur_slot;
    cur_line = -1;
}

__aicore__ inline void EmitCommitPiece(
    GlobalTensor<int32_t>& src_tok_gm,
    LocalTensor<int32_t>& line_ub,
    LocalTensor<int32_t>& bnd_ub,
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
                FlushCommitLine(src_tok_gm, line_ub, cur_line, cur_slot);
            }
            const event_t ev = (cur_slot == 0) ? EVENT_ID2 : EVENT_ID3;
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
#endif

} // namespace

// Scratch layout (all int32, 128B/256B-aligned sections):
//   [0                       .. cores * 64)                : offsets[cores, 64]
//   [cores * 64              .. 2 * cores * 64)            : counts[cores, 64]
//   [2 * cores * 64          .. 2 * cores * 64 + 64*cores*32): Expert-Major bnd[64, cores, 32]

extern "C" __global__ __aicore__ void v19_idx_route_hist_kernel(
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
    int32_t start = 0;
    int32_t stop = 0;
    RouteEvenSlice(rows, core, cores, start, stop);

    TPipe pipe;
    TBuf<QuePosition::VECCALC> ids_buf, hist_buf;
    pipe.InitBuffer(ids_buf, static_cast<uint32_t>(2 * kHistChunkItems * sizeof(int32_t)));
    pipe.InitBuffer(hist_buf, 64u * sizeof(int32_t));

    auto ids = ids_buf.Get<int32_t>();
    auto hist = hist_buf.Get<int32_t>();
    auto idx_gm = GlobalPtr<int32_t>(idx_addr);
    auto scr_gm = GlobalPtr<int32_t>(scratch_addr);

    SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::S_MTE2>(EVENT_ID1);

    if (start < stop) {
        LoadIds<kHistChunkRows>(ids, idx_gm, start, stop, 0);
    }

    int32_t h[64];
    for (int32_t i = 0; i < 64; ++i) {
        h[i] = 0;
    }

    int32_t bank = 0;
    for (; start < stop; start += kHistChunkRows) {
        const int32_t n = MinI32(kHistChunkRows, stop - start) * 8;
        if (start + kHistChunkRows < stop) {
            LoadIds<kHistChunkRows>(ids, idx_gm, start + kHistChunkRows, stop, 1 - bank);
        }
        const event_t ev = (bank == 0) ? EVENT_ID0 : EVENT_ID1;
        WaitFlag<HardEvent::MTE2_S>(ev);
        const int32_t base = bank * kHistChunkItems;
        for (int32_t i = 0; i < n; ++i) {
            const int32_t e = ids.GetValue(base + i) - lo;
            if (static_cast<uint32_t>(e) < 64u) {
                ++h[e];
            }
        }
        SetFlag<HardEvent::S_MTE2>(ev);
        bank = 1 - bank;
    }

    for (int32_t i = 0; i < 64; ++i) {
        hist.SetValue(i, h[i]);
    }
    WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::S_MTE3>(EVENT_ID2);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID2);
    // Write counts directly into scratch[cores * 64 + core * 64] (256B-isolated per core)
    DataCopy(scr_gm[static_cast<uint64_t>(cores + core) * 64u], hist, 64u);
    PipeBarrier<PIPE_ALL>();
#endif
}

extern "C" __global__ __aicore__ void v19_idx_route_prefix_kernel(
    GM_ADDR scratch_addr,
    GM_ADDR gl_addr,
    int32_t cores)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__DAV_C220_VEC__)
    if (GetBlockIdx() != 0u) {
        return;
    }
    const uint32_t total_elems = static_cast<uint32_t>(64 * cores);
    TPipe pipe;
    TBuf<QuePosition::VECCALC> cnt_buf, off_buf, sz_buf;
    pipe.InitBuffer(cnt_buf, total_elems * sizeof(int32_t));
    pipe.InitBuffer(off_buf, total_elems * sizeof(int32_t));
    pipe.InitBuffer(sz_buf, 64u * sizeof(int64_t));

    auto counts = cnt_buf.Get<int32_t>();
    auto offsets = off_buf.Get<int32_t>();
    auto sizes = sz_buf.Get<int64_t>();
    auto slab = GlobalPtr<int32_t>(scratch_addr);
    auto gl_gm = GlobalPtr<int64_t>(gl_addr);

    DataCopy(counts, slab[total_elems], total_elems);
    PipeBarrier<PIPE_ALL>();

    int32_t next = 0;
    for (int32_t e = 0; e < 64; ++e) {
        const int32_t first = next;
        for (int32_t c = 0; c < cores; ++c) {
            const int32_t idx = c * 64 + e;
            offsets.SetValue(idx, next);
            next += counts.GetValue(idx);
        }
        sizes.SetValue(e, static_cast<int64_t>(next - first));
    }
    PipeBarrier<PIPE_ALL>();

    // Write offsets to [0..total_elems); counts at [total_elems..2*total_elems) remain intact!
    DataCopy(slab[0], offsets, total_elems);
    DataCopy(gl_gm, sizes, 64u);
    PipeBarrier<PIPE_ALL>();
#endif
}

extern "C" __global__ __aicore__ void v19_idx_route_scatter_kernel(
    GM_ADDR idx_addr,
    GM_ADDR scratch_addr,
    GM_ADDR src_tok_addr,
    GM_ADDR reverse_addr,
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
    int32_t start = 0;
    int32_t stop = 0;
    RouteEvenSlice(rows, core, cores, start, stop);
    if (start >= stop) {
        return;
    }

    // UB layout: ids (32 KiB) + rev (32 KiB) + off (256 B) + cnt (256 B) + ebuf (32 KiB) + bnd (8 KiB) = 104.5 KiB <= 192 KiB.
    TPipe pipe;
    TBuf<QuePosition::VECCALC> ids_buf, rev_buf, off_buf, cnt_buf, ebuf_buf, bnd_buf;
    pipe.InitBuffer(ids_buf, static_cast<uint32_t>(2 * kScatChunkItems * sizeof(int32_t)));
    pipe.InitBuffer(rev_buf, static_cast<uint32_t>(2 * kScatChunkItems * sizeof(int32_t)));
    pipe.InitBuffer(off_buf, 64u * sizeof(int32_t));
    pipe.InitBuffer(cnt_buf, 64u * sizeof(int32_t));
    pipe.InitBuffer(ebuf_buf, static_cast<uint32_t>(64 * kFlushCap * sizeof(int32_t)));
    pipe.InitBuffer(bnd_buf, static_cast<uint32_t>(64 * kBndSlot * sizeof(int32_t)));

    auto ids = ids_buf.Get<int32_t>();
    auto rev = rev_buf.Get<int32_t>();
    auto off = off_buf.Get<int32_t>();
    auto cnt = cnt_buf.Get<int32_t>();
    auto ebuf = ebuf_buf.Get<int32_t>();
    auto bnd = bnd_buf.Get<int32_t>();

    auto idx_gm = GlobalPtr<int32_t>(idx_addr);
    auto scr_gm = GlobalPtr<int32_t>(scratch_addr);
    auto src_tok_gm = GlobalPtr<int32_t>(src_tok_addr);
    auto rev_gm = GlobalPtr<int32_t>(reverse_addr);
    const uint64_t bnd_root = static_cast<uint64_t>(2 * cores) * 64u;

    SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::S_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID2);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID3);

    // Load per-core expert start offsets & counts
    DataCopy(off, scr_gm[static_cast<uint64_t>(core) * 64u], 64u);
    DataCopy(cnt, scr_gm[static_cast<uint64_t>(cores + core) * 64u], 64u);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID5);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID5);

    int32_t a_off[64];
    int32_t a_in[64];
    int32_t b_in[64];
    int32_t has_int[64];
    int32_t has_bnd[64];
    int32_t cur_off[64];
    int32_t flush_pos[64];
    int32_t ecnt[64];
    for (int32_t e = 0; e < 64; ++e) {
        const int32_t a = off.GetValue(e);
        const int32_t cv = cnt.GetValue(e);
        const int32_t b = a + cv;
        const int32_t ai = (a + (kLineElems - 1)) & ~(kLineElems - 1);
        const int32_t bi = b & ~(kLineElems - 1);
        a_off[e] = a;
        a_in[e] = ai;
        b_in[e] = bi;
        has_int[e] = (ai < bi) ? 1 : 0;
        has_bnd[e] = (cv > 0 && (a < ai || bi < b)) ? 1 : 0;
        cur_off[e] = a;
        flush_pos[e] = ai;
        ecnt[e] = 0;
    }

    LoadIds<kScatChunkRows>(ids, idx_gm, start, stop, 0);
    int32_t chunk = 0;

    for (; start < stop; start += kScatChunkRows) {
        const int32_t n = MinI32(kScatChunkRows, stop - start);
        if (start + kScatChunkRows < stop) {
            LoadIds<kScatChunkRows>(ids, idx_gm, start + kScatChunkRows, stop, 1 - chunk);
        }
        const event_t id_ev = (chunk == 0) ? EVENT_ID0 : EVENT_ID1;
        const event_t rv_ev = (chunk == 0) ? EVENT_ID2 : EVENT_ID3;
        WaitFlag<HardEvent::MTE2_S>(id_ev);
        WaitFlag<HardEvent::MTE3_S>(rv_ev);

        const int32_t chunk_base = chunk * kScatChunkItems;
        for (int32_t i = 0; i < n; ++i) {
            const int32_t tok_id = start + i;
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
                            SetFlag<HardEvent::S_MTE3>(EVENT_ID4);
                            WaitFlag<HardEvent::S_MTE3>(EVENT_ID4);
                            // 100% 64B-aligned, core-exclusive interior DataCopy (512B)
                            DataCopy(src_tok_gm[static_cast<uint64_t>(flush_pos[e])], ebuf[e * kFlushCap], static_cast<uint32_t>(kFlushCap));
                            SetFlag<HardEvent::MTE3_S>(EVENT_ID4);
                            WaitFlag<HardEvent::MTE3_S>(EVENT_ID4);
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
        DataCopy(rev_gm[static_cast<uint64_t>(start) * 8u], rev[chunk_base], static_cast<uint32_t>(8 * n));
        SetFlag<HardEvent::MTE3_S>(rv_ev);
        chunk = 1 - chunk;
    }

    // Flush all remaining 64B-aligned interiors + Expert-Major 128B-isolated boundary slots bnd[e, core, 32]!
    SetFlag<HardEvent::S_MTE3>(EVENT_ID4);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID4);
    for (int32_t e = 0; e < 64; ++e) {
        if (ecnt[e] > 0) {
            // ecnt[e] == b_in[e] - flush_pos[e], guaranteed multiple of 16 (64B)!
            DataCopy(src_tok_gm[static_cast<uint64_t>(flush_pos[e])], ebuf[e * kFlushCap], static_cast<uint32_t>(ecnt[e]));
        }
        if (has_bnd[e]) {
            const uint64_t dst_bnd = bnd_root + (static_cast<uint64_t>(e) * static_cast<uint64_t>(cores) + static_cast<uint64_t>(core)) * kBndSlot;
            DataCopy(scr_gm[dst_bnd], bnd[e * kBndSlot], static_cast<uint32_t>(kBndSlot));
        }
    }

    WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID3);
    PipeBarrier<PIPE_ALL>();
#endif
}

extern "C" __global__ __aicore__ void v19_idx_route_commit_kernel(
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

    // UB layout: offsets (<=12 KiB) + counts (<=12 KiB) + 2-bank bnd_exp (<=12 KiB @ 48c) + line_ub (128 B) <= 36.2 KiB.
    TPipe pipe;
    TBuf<QuePosition::VECCALC> off_buf, cnt_buf, bnd_exp_buf, line_buf;
    pipe.InitBuffer(off_buf, meta_elems * sizeof(int32_t));
    pipe.InitBuffer(cnt_buf, meta_elems * sizeof(int32_t));
    pipe.InitBuffer(bnd_exp_buf, 2u * exp_bnd_elems * sizeof(int32_t));
    pipe.InitBuffer(line_buf, static_cast<uint32_t>(2 * kLineElems * sizeof(int32_t)));

    auto off_ub = off_buf.Get<int32_t>();
    auto cnt_ub = cnt_buf.Get<int32_t>();
    auto bnd_exp_ub = bnd_exp_buf.Get<int32_t>();
    auto line_ub = line_buf.Get<int32_t>();

    auto scr_gm = GlobalPtr<int32_t>(scratch_addr);
    auto src_tok_gm = GlobalPtr<int32_t>(src_tok_addr);
    const uint64_t bnd_root = static_cast<uint64_t>(2 * cores) * 64u;

    DataCopy(off_ub, scr_gm[0], meta_elems);
    DataCopy(cnt_ub, scr_gm[meta_elems], meta_elems);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID5);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID5);

    const int32_t last_idx = (cores - 1) * 64 + 63;
    const int32_t total_valid = off_ub.GetValue(last_idx) + cnt_ub.GetValue(last_idx);
    const int32_t total_lines = (total_valid + (kLineElems - 1)) / kLineElems;
    if (total_lines <= 0) {
        return;
    }

    // Disjoint 64B cacheline partition [line_lo, line_hi) across cores
    const int32_t line_lo = static_cast<int32_t>((static_cast<int64_t>(total_lines) * me) / cores);
    const int32_t line_hi = static_cast<int32_t>((static_cast<int64_t>(total_lines) * (me + 1)) / cores);
    if (line_lo >= line_hi) {
        return;
    }
    const int32_t pos_lo = line_lo * kLineElems;
    const int32_t pos_hi = line_hi * kLineElems;

    // Collect only the 2-3 experts overlapping [pos_lo, pos_hi) in O(64) scalar ops!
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

    SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::S_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID2);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID3);

    // Prologue: load first overlapping expert's entire contiguous [cores, 32] boundary slab in 1 burst (5-6 KiB)!
    WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
    DataCopy(bnd_exp_ub[0],
             scr_gm[bnd_root + static_cast<uint64_t>(ov_e[0]) * exp_bnd_elems],
             exp_bnd_elems);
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
            const int32_t idx = c * 64 + e;
            const int32_t a = off_ub.GetValue(idx);
            const int32_t cnt_val = cnt_ub.GetValue(idx);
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
                EmitCommitPiece(src_tok_gm, line_ub, bnd_exp_ub, cur_line, cur_slot,
                                a, bank_base + c * kBndSlot, p1_lo, p1_hi);
            }
            if (p2_lo < p2_hi) {
                EmitCommitPiece(src_tok_gm, line_ub, bnd_exp_ub, cur_line, cur_slot,
                                bi, bank_base + c * kBndSlot + kLineElems, p2_lo, p2_hi);
            }
        }
        SetFlag<HardEvent::S_MTE2>(cur_ev);
        bank = nxt_b;
    }

    if (cur_line >= 0) {
        FlushCommitLine(src_tok_gm, line_ub, cur_line, cur_slot);
    }

    WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID3);
    PipeBarrier<PIPE_ALL>();
#endif
}

extern "C" __global__ __aicore__ void v19_idx_route_fused_kernel(
    uint64_t ffts_addr,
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
    AscendC::SetSyncBaseAddr(ffts_addr);
#if defined(__DAV_C220_VEC__)
    const int32_t core = static_cast<int32_t>(GetBlockIdx());
    if (core >= cores) {
        return;
    }

    constexpr int32_t kCacheRows = 1024; // 1024 * 8 * 4B = 32 KiB (covers 100% of N=24704..40960 @ 40c, 49152 @ 48c!)
    constexpr uint16_t kFlagHistDone = 0u;
    constexpr uint16_t kFlagScatDone = 1u;

    const uint32_t meta_elems = static_cast<uint32_t>(64 * cores);
    const uint32_t exp_bnd_elems = static_cast<uint32_t>(cores * kBndSlot);

    // Single-kernel UB layout (<= 129 KiB @ 48 cores, <= 153 KiB @ 96 cores, well under 192 KiB):
    //   ids_buf  (32 KiB) : cached idx[start..stop) in Phases 1 & 3 (or 2x512 stream); reused as bnd_exp (2*cores*32<=24K) in Phase 4!
    //   rev_buf  (32 KiB) : bulk rev[start..stop) in Phase 3 (or 2x512 stream)
    //   ebuf_buf (32 KiB) : 64 x 128 interior staging
    //   bnd_buf  ( 8 KiB) : 64 x 32 per-core boundary staging
    //   cnt_buf  (<=12K)  : counts[cores, 64]
    //   off_buf  (<=12K)  : offsets[cores, 64] (computed in parallel in UB — ZERO GM offsets write/read!)
    //   misc_buf ( 1 KiB) : hist[64] (P1) -> gl[64] (P2 Core 0) -> line_ub[32] (P4)
    TPipe pipe;
    TBuf<QuePosition::VECCALC> ids_buf, rev_buf, ebuf_buf, bnd_buf, cnt_buf, off_buf, misc_buf;
    pipe.InitBuffer(ids_buf, static_cast<uint32_t>(2 * kScatChunkItems * sizeof(int32_t)));
    pipe.InitBuffer(rev_buf, static_cast<uint32_t>(2 * kScatChunkItems * sizeof(int32_t)));
    pipe.InitBuffer(ebuf_buf, static_cast<uint32_t>(64 * kFlushCap * sizeof(int32_t)));
    pipe.InitBuffer(bnd_buf, static_cast<uint32_t>(64 * kBndSlot * sizeof(int32_t)));
    pipe.InitBuffer(cnt_buf, meta_elems * sizeof(int32_t));
    pipe.InitBuffer(off_buf, meta_elems * sizeof(int32_t));
    pipe.InitBuffer(misc_buf, 1024u);

    auto ids = ids_buf.Get<int32_t>();
    auto rev = rev_buf.Get<int32_t>();
    auto ebuf = ebuf_buf.Get<int32_t>();
    auto bnd = bnd_buf.Get<int32_t>();
    auto cnt_ub = cnt_buf.Get<int32_t>();
    auto off_ub = off_buf.Get<int32_t>();

    auto idx_gm = GlobalPtr<int32_t>(idx_addr);
    auto scr_gm = GlobalPtr<int32_t>(scratch_addr);
    auto src_tok_gm = GlobalPtr<int32_t>(src_tok_addr);
    auto rev_gm = GlobalPtr<int32_t>(reverse_addr);
    auto gl_gm = GlobalPtr<int64_t>(gl_addr);

    // Scratch layout (v3.4):
    //   [0            .. cores * 64)               : counts[cores, 64]
    //   [cores * 64   .. cores * 64 + 64*cores*32) : Expert-Major bnd[64, cores, 32]
    const uint64_t bnd_root = static_cast<uint64_t>(meta_elems);

    int32_t start = 0;
    int32_t stop = 0;
    RouteEvenSlice(rows, core, cores, start, stop);
    const int32_t my_rows = (stop > start) ? (stop - start) : 0;
    const bool cached_idx = (my_rows <= kCacheRows);

    // ---- PHASE 1: Histogram (1x GM read of idx when my_rows <= 1024!) ----
    int32_t h[64];
    for (int32_t e = 0; e < 64; ++e) {
        h[e] = 0;
    }

    if (my_rows > 0) {
        if (cached_idx) {
            const uint32_t my_items = static_cast<uint32_t>(my_rows * 8);
            DataCopy(ids, idx_gm[static_cast<uint64_t>(start) * 8u], my_items);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            const int32_t n_it = my_rows * 8;
            for (int32_t i = 0; i < n_it; ++i) {
                const int32_t e = ids.GetValue(i) - lo;
                if (static_cast<uint32_t>(e) < 64u) {
                    ++h[e];
                }
            }
        } else {
            SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::S_MTE2>(EVENT_ID1);
            LoadIds<kHistChunkRows>(ids, idx_gm, start, stop, 0);
            int32_t bank = 0;
            for (int32_t cur = start; cur < stop; cur += kHistChunkRows) {
                const int32_t n_it = MinI32(kHistChunkRows, stop - cur) * 8;
                if (cur + kHistChunkRows < stop) {
                    LoadIds<kHistChunkRows>(ids, idx_gm, cur + kHistChunkRows, stop, 1 - bank);
                }
                const event_t ev = (bank == 0) ? EVENT_ID0 : EVENT_ID1;
                WaitFlag<HardEvent::MTE2_S>(ev);
                const int32_t base = bank * kHistChunkItems;
                for (int32_t i = 0; i < n_it; ++i) {
                    const int32_t e = ids.GetValue(base + i) - lo;
                    if (static_cast<uint32_t>(e) < 64u) {
                        ++h[e];
                    }
                }
                SetFlag<HardEvent::S_MTE2>(ev);
                bank = 1 - bank;
            }
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID1);
        }
    }

    auto hist_ub = misc_buf.Get<int32_t>();
    for (int32_t e = 0; e < 64; ++e) {
        hist_ub.SetValue(e, h[e]);
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID4);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID4);
    DataCopy(scr_gm[static_cast<uint64_t>(core) * 64u], hist_ub, 64u);

    // Hardware FFTS Barrier #1: all cores have written counts[core, 64] to L2/GM!
    PipeBarrier<PIPE_ALL>();
    if (cores > 1) {
        CrossCoreSetFlag<0x0, PIPE_MTE3>(kFlagHistDone);
        CrossCoreWaitFlag(kFlagHistDone);
        PipeBarrier<PIPE_ALL>();
    }

    // ---- PHASE 2: Parallel Local Prefix in UB (ZERO extra barrier, ZERO GM offsets write/read!) ----
    DataCopy(cnt_ub, scr_gm[0], meta_elems);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID5);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID5);

    auto gl_ub = misc_buf.Get<int64_t>();
    int32_t next_off = 0;
    for (int32_t e = 0; e < 64; ++e) {
        const int32_t first = next_off;
        for (int32_t c = 0; c < cores; ++c) {
            const int32_t idx_c = c * 64 + e;
            off_ub.SetValue(idx_c, next_off);
            next_off += cnt_ub.GetValue(idx_c);
        }
        if (core == 0) {
            gl_ub.SetValue(e, static_cast<int64_t>(next_off - first));
        }
    }
    const int32_t total_valid = next_off;
    if (core == 0) {
        SetFlag<HardEvent::S_MTE3>(EVENT_ID4);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID4);
        DataCopy(gl_gm, gl_ub, 64u);
    }

    // ---- PHASE 3: Scatter (reuses UB-resident ids when cached_idx!) ----
    if (my_rows > 0) {
        int32_t a_off[64];
        int32_t a_in[64];
        int32_t b_in[64];
        int32_t has_int[64];
        int32_t has_bnd[64];
        int32_t cur_off[64];
        int32_t flush_pos[64];
        int32_t ecnt[64];
        for (int32_t e = 0; e < 64; ++e) {
            const int32_t idx_me = core * 64 + e;
            const int32_t a = off_ub.GetValue(idx_me);
            const int32_t cv = cnt_ub.GetValue(idx_me);
            const int32_t b = a + cv;
            const int32_t ai = (a + (kLineElems - 1)) & ~(kLineElems - 1);
            const int32_t bi = b & ~(kLineElems - 1);
            a_off[e] = a;
            a_in[e] = ai;
            b_in[e] = bi;
            has_int[e] = (ai < bi) ? 1 : 0;
            has_bnd[e] = (cv > 0 && (a < ai || bi < b)) ? 1 : 0;
            cur_off[e] = a;
            flush_pos[e] = ai;
            ecnt[e] = 0;
        }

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
                                SetFlag<HardEvent::S_MTE3>(EVENT_ID4);
                                WaitFlag<HardEvent::S_MTE3>(EVENT_ID4);
                                DataCopy(src_tok_gm[static_cast<uint64_t>(flush_pos[e])], ebuf[e * kFlushCap], static_cast<uint32_t>(kFlushCap));
                                SetFlag<HardEvent::MTE3_S>(EVENT_ID4);
                                WaitFlag<HardEvent::MTE3_S>(EVENT_ID4);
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
            // Single uninterrupted MTE3 burst: bulk rev + interior tails + Expert-Major bnd!
            SetFlag<HardEvent::S_MTE3>(EVENT_ID4);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID4);
            DataCopy(rev_gm[static_cast<uint64_t>(start) * 8u], rev, static_cast<uint32_t>(8 * my_rows));
        } else {
            SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::S_MTE2>(EVENT_ID1);
            SetFlag<HardEvent::MTE3_S>(EVENT_ID2);
            SetFlag<HardEvent::MTE3_S>(EVENT_ID3);
            LoadIds<kScatChunkRows>(ids, idx_gm, start, stop, 0);
            int32_t chunk = 0;
            for (int32_t cur = start; cur < stop; cur += kScatChunkRows) {
                const int32_t n = MinI32(kScatChunkRows, stop - cur);
                if (cur + kScatChunkRows < stop) {
                    LoadIds<kScatChunkRows>(ids, idx_gm, cur + kScatChunkRows, stop, 1 - chunk);
                }
                const event_t id_ev = (chunk == 0) ? EVENT_ID0 : EVENT_ID1;
                const event_t rv_ev = (chunk == 0) ? EVENT_ID2 : EVENT_ID3;
                WaitFlag<HardEvent::MTE2_S>(id_ev);
                WaitFlag<HardEvent::MTE3_S>(rv_ev);
                const int32_t chunk_base = chunk * kScatChunkItems;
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
                                    SetFlag<HardEvent::S_MTE3>(EVENT_ID4);
                                    WaitFlag<HardEvent::S_MTE3>(EVENT_ID4);
                                    DataCopy(src_tok_gm[static_cast<uint64_t>(flush_pos[e])], ebuf[e * kFlushCap], static_cast<uint32_t>(kFlushCap));
                                    SetFlag<HardEvent::MTE3_S>(EVENT_ID4);
                                    WaitFlag<HardEvent::MTE3_S>(EVENT_ID4);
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
            SetFlag<HardEvent::S_MTE3>(EVENT_ID4);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID4);
        }

        for (int32_t e = 0; e < 64; ++e) {
            if (ecnt[e] > 0) {
                DataCopy(src_tok_gm[static_cast<uint64_t>(flush_pos[e])], ebuf[e * kFlushCap], static_cast<uint32_t>(ecnt[e]));
            }
            if (has_bnd[e]) {
                const uint64_t dst_bnd = bnd_root + (static_cast<uint64_t>(e) * static_cast<uint64_t>(cores) + static_cast<uint64_t>(core)) * kBndSlot;
                DataCopy(scr_gm[dst_bnd], bnd[e * kBndSlot], static_cast<uint32_t>(kBndSlot));
            }
        }
    }

    // Hardware FFTS Barrier #2: all cores have flushed interior src_tok + bnd[64, cores, 32]!
    PipeBarrier<PIPE_ALL>();
    if (cores > 1) {
        CrossCoreSetFlag<0x0, PIPE_MTE3>(kFlagScatDone);
        CrossCoreWaitFlag(kFlagScatDone);
        PipeBarrier<PIPE_ALL>();
    }

    // ---- PHASE 4: Parallel Disjoint-64B-Cacheline Commit (off_ub & cnt_ub ALREADY in UB!) ----
    const int32_t total_lines = (total_valid + (kLineElems - 1)) / kLineElems;
    if (total_lines <= 0) {
        return;
    }
    const int32_t line_lo = static_cast<int32_t>((static_cast<int64_t>(total_lines) * core) / cores);
    const int32_t line_hi = static_cast<int32_t>((static_cast<int64_t>(total_lines) * (core + 1)) / cores);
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

    // Reuse dead ids_buf (32 KiB) as 2-bank bnd_exp_ub (2 * cores * 32 <= 24 KiB @ 96c)!
    auto bnd_exp_ub = ids;
    auto line_ub = misc_buf.Get<int32_t>();

    SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::S_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID2);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID3);

    WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
    DataCopy(bnd_exp_ub[0],
             scr_gm[bnd_root + static_cast<uint64_t>(ov_e[0]) * exp_bnd_elems],
             exp_bnd_elems);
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
                EmitCommitPiece(src_tok_gm, line_ub, bnd_exp_ub, cur_line, cur_slot,
                                a, bank_base + c * kBndSlot, p1_lo, p1_hi);
            }
            if (p2_lo < p2_hi) {
                EmitCommitPiece(src_tok_gm, line_ub, bnd_exp_ub, cur_line, cur_slot,
                                bi, bank_base + c * kBndSlot + kLineElems, p2_lo, p2_hi);
            }
        }
        SetFlag<HardEvent::S_MTE2>(cur_ev);
        bank = nxt_b;
    }

    if (cur_line >= 0) {
        FlushCommitLine(src_tok_gm, line_ub, cur_line, cur_slot);
    }

    WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID3);
    PipeBarrier<PIPE_ALL>();
#endif
}

extern "C" void launch_v19_ep2_index_routing(
    void* stream,
    const void* idx_i32,
    void* src_tok_i32,
    void* reverse_i32,
    void* gl_i64,
    void* scratch_i32,
    int32_t rows,
    int32_t lo,
    int32_t vec_cores)
{
    auto p_idx = reinterpret_cast<uint8_t*>(const_cast<void*>(idx_i32));
    auto p_tok = reinterpret_cast<uint8_t*>(src_tok_i32);
    auto p_rev = reinterpret_cast<uint8_t*>(reverse_i32);
    auto p_gl = reinterpret_cast<uint8_t*>(gl_i64);
    auto p_scr = reinterpret_cast<uint8_t*>(scratch_i32);

    v19_idx_route_hist_kernel<<<vec_cores, nullptr, stream>>>(p_idx, p_scr, rows, lo, vec_cores);
    v19_idx_route_prefix_kernel<<<1, nullptr, stream>>>(p_scr, p_gl, vec_cores);
    v19_idx_route_scatter_kernel<<<vec_cores, nullptr, stream>>>(p_idx, p_scr, p_tok, p_rev, rows, lo, vec_cores);
    v19_idx_route_commit_kernel<<<vec_cores, nullptr, stream>>>(p_scr, p_tok, vec_cores);
}

extern "C" void launch_v19_ep2_index_routing_v34(
    void* stream,
    uint64_t ffts_addr,
    const void* idx_i32,
    void* src_tok_i32,
    void* reverse_i32,
    void* gl_i64,
    void* scratch_i32,
    int32_t rows,
    int32_t lo,
    int32_t vec_cores)
{
    auto p_idx = reinterpret_cast<uint8_t*>(const_cast<void*>(idx_i32));
    auto p_tok = reinterpret_cast<uint8_t*>(src_tok_i32);
    auto p_rev = reinterpret_cast<uint8_t*>(reverse_i32);
    auto p_gl = reinterpret_cast<uint8_t*>(gl_i64);
    auto p_scr = reinterpret_cast<uint8_t*>(scratch_i32);

    v19_idx_route_fused_kernel<<<vec_cores, nullptr, stream>>>(
        ffts_addr, p_idx, p_scr, p_tok, p_rev, p_gl, rows, lo, vec_cores);
}
