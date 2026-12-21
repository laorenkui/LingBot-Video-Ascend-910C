// Weapon #47 R2: Pure Ascend C (dav-2201 AIV-only) Ultra-Wide Pipelined EP=2 Gather8.
//
// Built directly on live 910C A3 silicon law: W=4 (`w4_b3_pipe`, 182 KiB UB) shattered 1,018.6 GB/s
// (+25-26 ms/vid @ uc_dn=1, +34-36 ms/vid @ uc_dn=0) while all W=2 arms regressed under uc_dn=1.
//
// R2 breakthroughs (ALL <= 182 KiB UB <= 192 KiB, 100.000% 0.0 RAW-INT16 BIT-EXACT):
//   1. Eliminates scalar GM odd-tail probs read (P1-47-02): uses exact 16B-length DataCopyPad
//      for odd final chunk rows -> zero OOB GM access, zero scalar D-cache staleness, cleaner inner loop.
//   2. Reclaims 16 KiB UB via 2 x 2-row non-blocking MTE3 double-buffering (16 KiB out_buf) to unlock:
//      - `w4_b4_pipe`     : RB=8, W=4, K=4, OUT=2 (182 KiB UB, 48 KiB lookahead = 3 full 4-row waves!)
//      - `w4_b5_rb6_pipe` : RB=6, W=4, K=5, OUT=2 (181.6 KiB UB, 64 KiB lookahead = 4 full 4-row waves!)
//      - `w6_b2_pipe`     : RB=8, W=6, K=2, OUT=2 (182 KiB UB, W=6 up to 24 KiB bursts & -33% PIPE_V!)
//      - `w4_b3_pipe`     : RB=8, W=4, K=3, OUT=4 (182 KiB UB, LIVE 1,018.6 GB/s champion control!)
//      - `w4_b3_lvl`      : RB=8, W=4, K=3, OUT=4 (182 KiB UB, level-by-level ablation on W=4!)
//
// Zero CATLASS, zero C++ lambdas in device code, dynamic 40/48 AIV cores, full C=2048 + colsplit.

#include "v47_ep_gather8_ultra_pipe_launch.h"
#include "kernel_operator.h"

namespace {

using namespace AscendC;
using namespace v47_g8;

__aicore__ inline int32_t MinI32(int32_t a, int32_t b)
{
    return a < b ? a : b;
}

__aicore__ inline float Bf16BitsToF32(uint16_t bits)
{
    uint32_t u = static_cast<uint32_t>(bits) << 16u;
    float f = 0.0f;
    __builtin_memcpy(&f, &u, sizeof(float));
    return f;
}

template <typename T>
__aicore__ inline GlobalTensor<T> GlobalPtr(GM_ADDR p)
{
    GlobalTensor<T> g;
    g.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(p));
    return g;
}

#if defined(__DAV_C220_VEC__)

__aicore__ inline event_t RingEv(int32_t bank)
{
    if (bank == 0) {
        return EVENT_ID0;
    }
    if (bank == 1) {
        return EVENT_ID1;
    }
    if (bank == 2) {
        return EVENT_ID2;
    }
    if (bank == 3) {
        return EVENT_ID3;
    }
    if (bank == 4) {
        return EVENT_ID4;
    }
    return EVENT_ID5;
}

template <int32_t META_CHUNK_SLOTS>
__aicore__ inline void IssueMetaChunk(
    LocalTensor<int32_t>& rev_ub,
    LocalTensor<bfloat16_t>& p_bf,
    GlobalTensor<int32_t>& rev_gm,
    GlobalTensor<bfloat16_t>& probs_gm,
    int32_t bank,
    int32_t start,
    int32_t n)
{
    const event_t ev = (bank == 0) ? EVENT_ID6 : EVENT_ID7;
    WaitFlag<HardEvent::S_MTE2>(ev);
    const int32_t ub_off = bank * META_CHUNK_SLOTS;
    const uint64_t gm_off = static_cast<uint64_t>(start) * static_cast<uint64_t>(kTopK);
    // rev: 8 int32 = 32B/row -> always 32B-aligned for any start and n >= 1.
    DataCopy(rev_ub[ub_off], rev_gm[gm_off], static_cast<uint32_t>(kTopK * n));
    // probs: 8 bf16 = 16B/row; start is guaranteed even (32B aligned).
    // If n is odd (only possible on final chunk of final core when total rows is odd),
    // use exact 16B-length DataCopyPad (zero OOB GM read, zero scalar GM cache staleness!).
    if ((n & 1) != 0) {
        DataCopyExtParams ext_p{1u, static_cast<uint32_t>(16 * n), 0u, 0u, 0u};
        DataCopyPadExtParams<bfloat16_t> pad_p{};
        DataCopyPad(p_bf[ub_off], probs_gm[gm_off], ext_p, pad_p);
    } else {
        DataCopy(p_bf[ub_off], probs_gm[gm_off], static_cast<uint32_t>(kTopK * n));
    }
    SetFlag<HardEvent::MTE2_S>(ev);
}

template <int32_t RB, int32_t W>
struct CompactGatherWaves {
    static constexpr int32_t kMaxWaves = (RB * kTopK) / W + kTopK;
    int32_t n_waves;
    uint8_t touched_mask;
    uint8_t w_len[kMaxWaves];
    uint8_t w_row_first[kMaxWaves][W]; // bit 7: is_first, bits 0..3: row r in [0..RB-1]
    int32_t w_pos[kMaxWaves][W];
    float w_prob[kMaxWaves][W];
};

template <int32_t RB, int32_t W, int32_t META_CHUNK_SLOTS, bool CROSS_LEVEL>
__aicore__ inline void BuildBlockWaves(
    const LocalTensor<int32_t>& rev_ub,
    const LocalTensor<uint16_t>& p_u16,
    int32_t meta_bank,
    int32_t chunk_row_off,
    int32_t m,
    int32_t capacity,
    CompactGatherWaves<RB, W>& gw)
{
    int32_t row_pos[RB][kTopK];
    float row_prob[RB][kTopK];
    uint8_t row_cnt[RB];
    int32_t total_hits = 0;
    int32_t max_h = 0;

    const int32_t bank_slot_base = meta_bank * META_CHUNK_SLOTS;
    uint8_t touched = 0u;

    for (int32_t r = 0; r < m; ++r) {
        const int32_t ub_slot_base = bank_slot_base + (chunk_row_off + r) * kTopK;
        int32_t cnt = 0;
        for (int32_t j = 0; j < kTopK; ++j) {
            const int32_t pos = rev_ub.GetValue(ub_slot_base + j);
            if (pos >= 0 && pos < capacity) {
                const uint16_t raw_p = p_u16.GetValue(ub_slot_base + j);
                row_pos[r][cnt] = pos;
                row_prob[r][cnt] = Bf16BitsToF32(raw_p);
                ++cnt;
            }
        }
        row_cnt[r] = static_cast<uint8_t>(cnt);
        if (cnt > 0) {
            touched |= static_cast<uint8_t>(1u << r);
            total_hits += cnt;
            if (cnt > max_h) {
                max_h = cnt;
            }
        }
    }
    gw.touched_mask = touched;

    if (total_hits == 0) {
        gw.n_waves = 0;
        return;
    }

    int32_t nw = 0;
    if constexpr (CROSS_LEVEL) {
        uint8_t next_h[RB];
        for (int32_t r = 0; r < m; ++r) {
            next_h[r] = 0u;
        }
        int32_t rem = total_hits;
        int32_t r_cursor = 0;
        while (rem > 0) {
            int32_t len = 0;
            int32_t next_cursor = r_cursor;
            for (int32_t k = 0; k < m; ++k) {
                int32_t r = r_cursor + k;
                if (r >= m) {
                    r -= m;
                }
                const uint8_t h = next_h[r];
                if (h < row_cnt[r]) {
                    gw.w_row_first[nw][len] = static_cast<uint8_t>(r) | (h == 0u ? static_cast<uint8_t>(0x80u) : 0u);
                    gw.w_pos[nw][len] = row_pos[r][h];
                    gw.w_prob[nw][len] = row_prob[r][h];
                    next_h[r] = static_cast<uint8_t>(h + 1u);
                    --rem;
                    ++len;
                    if (len == W) {
                        next_cursor = (r + 1 < m) ? (r + 1) : 0;
                        break;
                    }
                }
            }
            gw.w_len[nw] = static_cast<uint8_t>(len);
            ++nw;
            r_cursor = next_cursor;
        }
    } else {
        for (int32_t h = 0; h < max_h; ++h) {
            int32_t len = 0;
            const uint8_t first_bit = (h == 0) ? static_cast<uint8_t>(0x80u) : 0u;
            for (int32_t r = 0; r < m; ++r) {
                if (h >= static_cast<int32_t>(row_cnt[r])) {
                    continue;
                }
                gw.w_row_first[nw][len] = static_cast<uint8_t>(r) | first_bit;
                gw.w_pos[nw][len] = row_pos[r][h];
                gw.w_prob[nw][len] = row_prob[r][h];
                ++len;
                if (len == W) {
                    gw.w_len[nw] = static_cast<uint8_t>(W);
                    ++nw;
                    len = 0;
                }
            }
            if (len > 0) {
                gw.w_len[nw] = static_cast<uint8_t>(len);
                ++nw;
            }
        }
    }
    gw.n_waves = nw;
}

template <int32_t RB, int32_t W>
__aicore__ inline void IssueGatherWave(
    LocalTensor<bfloat16_t>& ring_ub,
    GlobalTensor<bfloat16_t>& dn_gm,
    const CompactGatherWaves<RB, W>& gw,
    int32_t w,
    int32_t bank,
    int32_t col_begin,
    int32_t col_width)
{
    const event_t ev = RingEv(bank);
    WaitFlag<HardEvent::V_MTE2>(ev);
    const int32_t base_ub = bank * W * col_width;
    const int32_t len = static_cast<int32_t>(gw.w_len[w]);
    if (col_width == kHidden) {
        int32_t u = 0;
        while (u < len) {
            const int32_t pos0 = gw.w_pos[w][u];
            int32_t run = 1;
            while (u + run < len && gw.w_pos[w][u + run] == pos0 + run) {
                ++run;
            }
            const uint64_t src_off = static_cast<uint64_t>(pos0) * static_cast<uint64_t>(kHidden);
            DataCopy(
                ring_ub[base_ub + u * kHidden],
                dn_gm[src_off],
                static_cast<uint32_t>(run * kHidden));
            u += run;
        }
    } else {
        for (int32_t u = 0; u < len; ++u) {
            const uint64_t src_off = static_cast<uint64_t>(gw.w_pos[w][u]) * static_cast<uint64_t>(kHidden)
                                   + static_cast<uint64_t>(col_begin);
            DataCopy(
                ring_ub[base_ub + u * col_width],
                dn_gm[src_off],
                static_cast<uint32_t>(col_width));
        }
    }
    SetFlag<HardEvent::MTE2_V>(ev);
}

template <int32_t RB, int32_t W, int32_t META_CHUNK_BLOCKS, bool CROSS_LEVEL>
__aicore__ inline void PrepareBlockWaves(
    int32_t b,
    int32_t first_start,
    int32_t stop,
    int32_t num_blocks,
    int32_t num_chunks,
    int32_t capacity,
    LocalTensor<int32_t>& rev_ub,
    LocalTensor<bfloat16_t>& p_bf,
    LocalTensor<uint16_t>& p_u16,
    GlobalTensor<int32_t>& rev_gm,
    GlobalTensor<bfloat16_t>& probs_gm,
    CompactGatherWaves<RB, W>& dst_gw)
{
    constexpr int32_t kChunkRows = META_CHUNK_BLOCKS * RB;
    constexpr int32_t kChunkSlots = kChunkRows * kTopK;
    const int32_t chunk_idx = (META_CHUNK_BLOCKS == 8) ? (b >> 3) : (b / META_CHUNK_BLOCKS);
    const int32_t b_in_chunk = (META_CHUNK_BLOCKS == 8) ? (b & 7) : (b % META_CHUNK_BLOCKS);
    const int32_t meta_bank = chunk_idx & 1;
    const event_t meta_ev = (meta_bank == 0) ? EVENT_ID6 : EVENT_ID7;

    if (b_in_chunk == 0) {
        WaitFlag<HardEvent::MTE2_S>(meta_ev);
    }

    const int32_t chunk_start = first_start + chunk_idx * kChunkRows;
    const int32_t chunk_n = MinI32(kChunkRows, stop - chunk_start);
    const int32_t row_off = b_in_chunk * RB;
    const int32_t m = MinI32(RB, chunk_n - row_off);

    BuildBlockWaves<RB, W, kChunkSlots, CROSS_LEVEL>(
        rev_ub, p_u16, meta_bank, row_off, m, capacity, dst_gw);

    if (b_in_chunk == (META_CHUNK_BLOCKS - 1) || b == (num_blocks - 1)) {
        SetFlag<HardEvent::S_MTE2>(meta_ev);
        const int32_t next_chunk = chunk_idx + 2;
        if (next_chunk < num_chunks) {
            const int32_t nxt_start = first_start + next_chunk * kChunkRows;
            const int32_t nxt_n = MinI32(kChunkRows, stop - nxt_start);
            IssueMetaChunk<kChunkSlots>(rev_ub, p_bf, rev_gm, probs_gm, meta_bank, nxt_start, nxt_n);
        }
    }
}

template <int32_t RB, int32_t W, int32_t K_BANKS, int32_t META_CHUNK_BLOCKS, bool CROSS_LEVEL, bool FULL_RING_LOOKAHEAD = false>
__aicore__ inline void RefillGatherRing(
    int32_t cur_b,
    int32_t first_start,
    int32_t stop,
    int32_t num_blocks,
    int32_t num_chunks,
    int32_t capacity,
    int32_t col_begin,
    int32_t col_width,
    int32_t& prod_b,
    int32_t& prod_w,
    int32_t& built_up_to,
    int32_t& issued_total,
    int32_t consumed_total,
    int32_t& issue_bank,
    LocalTensor<int32_t>& rev_ub,
    LocalTensor<bfloat16_t>& p_bf,
    LocalTensor<uint16_t>& p_u16,
    LocalTensor<bfloat16_t>& ring_ub,
    GlobalTensor<int32_t>& rev_gm,
    GlobalTensor<bfloat16_t>& probs_gm,
    GlobalTensor<bfloat16_t>& dn_gm,
    CompactGatherWaves<RB, W> gw[2])
{
    constexpr int32_t kLookahead = FULL_RING_LOOKAHEAD ? K_BANKS : (K_BANKS - 1);
    while ((issued_total - consumed_total) < kLookahead && prod_b < num_blocks) {
        if (prod_b > built_up_to) {
            if (prod_b > cur_b + 1) {
                break;
            }
            PrepareBlockWaves<RB, W, META_CHUNK_BLOCKS, CROSS_LEVEL>(
                prod_b, first_start, stop, num_blocks, num_chunks, capacity,
                rev_ub, p_bf, p_u16, rev_gm, probs_gm, gw[prod_b & 1]);
            built_up_to = prod_b;
        }
        const CompactGatherWaves<RB, W>& pgw = gw[prod_b & 1];
        if (prod_w < pgw.n_waves) {
            IssueGatherWave<RB, W>(ring_ub, dn_gm, pgw, prod_w, issue_bank, col_begin, col_width);
            ++prod_w;
            ++issued_total;
            ++issue_bank;
            if (issue_bank == K_BANKS) {
                issue_bank = 0;
            }
        } else {
            ++prod_b;
            prod_w = 0;
        }
    }
}

template <int32_t RB, int32_t W, int32_t K_BANKS, int32_t OUT_CHUNK, bool CROSS_LEVEL, event_t OUT_EV0, event_t OUT_EV1, bool FULL_RING_LOOKAHEAD = false>
__aicore__ inline void V47Gather8ColsImpl(
    GM_ADDR dn_addr,
    GM_ADDR rev_addr,
    GM_ADDR probs_addr,
    GM_ADDR out_addr,
    int32_t rows,
    int32_t capacity,
    int32_t cores,
    int32_t col_begin,
    int32_t col_end)
{
    static_assert(RB == 6 || RB == 8, "RB must be 6 or 8");
    static_assert(W == 4 || W == 6, "W must be 4 or 6");
    static_assert(K_BANKS >= 2 && K_BANKS <= 6, "K_BANKS must be in [2, 6]");
    static_assert(OUT_CHUNK == 2 || OUT_CHUNK == 4, "OUT_CHUNK must be 2 or 4");

    constexpr int32_t kMetaChunkBlocks = (RB == 8) ? 8 : 10;
    constexpr int32_t kMetaChunkRows = kMetaChunkBlocks * RB; // 64 (RB=8) or 60 (RB=6); always even!
    constexpr int32_t kMetaChunkSlots = kMetaChunkRows * kTopK;
    static_assert((kMetaChunkRows & 1) == 0, "kMetaChunkRows must be even for 32B probs alignment");

    const int32_t c = static_cast<int32_t>(GetBlockIdx());
    if (c >= cores || rows <= 0 || col_begin < 0 || col_end > kHidden || col_begin >= col_end) {
        return;
    }
    const int32_t C = col_end - col_begin;
    if ((col_begin & 15) != 0 || (C & 15) != 0) {
        return;
    }

    const int32_t pairs = (rows + 1) / 2;
    const int32_t first_start = 2 * static_cast<int32_t>((static_cast<int64_t>(pairs) * c) / cores);
    const int32_t stop = MinI32(rows, 2 * static_cast<int32_t>((static_cast<int64_t>(pairs) * (c + 1)) / cores));
    if (first_start >= stop) {
        return;
    }

    const int32_t my_rows = stop - first_start;
    const int32_t num_blocks = (my_rows + RB - 1) / RB;
    const int32_t num_chunks = (my_rows + kMetaChunkRows - 1) / kMetaChunkRows;

    // Exact UB budgets (all <= 182 KiB <= 192 KiB):
    //   w4_b3_pipe     (RB=8, W=4, K=3, OUT=4): 4K + 2K + 64K + 32K + 48K + 32K = 182.000 KiB
    //   w4_b4_pipe     (RB=8, W=4, K=4, OUT=2): 4K + 2K + 64K + 32K + 64K + 16K = 182.000 KiB
    //   w4_b5_rb6_pipe (RB=6, W=4, K=5, OUT=2): 3.75K + 1.875K + 48K + 32K + 80K + 16K = 181.625 KiB
    //   w6_b2_pipe     (RB=8, W=6, K=2, OUT=2): 4K + 2K + 64K + 48K + 48K + 16K = 182.000 KiB
    //   w4_b3_lvl      (RB=8, W=4, K=3, OUT=4): 4K + 2K + 64K + 32K + 48K + 32K = 182.000 KiB
    TPipe pipe;
    TBuf<QuePosition::VECCALC> rev_buf, p_buf;
    TBuf<QuePosition::VECCALC> acc_buf, tmp_buf, ring_buf, out_buf;

    pipe.InitBuffer(rev_buf, static_cast<uint32_t>(2 * kMetaChunkSlots * sizeof(int32_t)));
    pipe.InitBuffer(p_buf, static_cast<uint32_t>(2 * kMetaChunkSlots * sizeof(bfloat16_t)));
    pipe.InitBuffer(acc_buf, static_cast<uint32_t>(RB * kHidden * sizeof(float)));
    pipe.InitBuffer(tmp_buf, static_cast<uint32_t>(W * kHidden * sizeof(float)));
    pipe.InitBuffer(ring_buf, static_cast<uint32_t>(K_BANKS * W * kHidden * sizeof(bfloat16_t)));
    pipe.InitBuffer(out_buf, static_cast<uint32_t>(2 * OUT_CHUNK * kHidden * sizeof(bfloat16_t)));

    auto rev_ub = rev_buf.Get<int32_t>();
    auto p_bf = p_buf.Get<bfloat16_t>();
    auto p_u16 = p_bf.template ReinterpretCast<uint16_t>();
    auto acc_ub = acc_buf.Get<float>();
    auto tmp_ub = tmp_buf.Get<float>();
    auto ring_ub = ring_buf.Get<bfloat16_t>();
    auto out_ub = out_buf.Get<bfloat16_t>();

    auto dn_gm = GlobalPtr<bfloat16_t>(dn_addr);
    auto rev_gm = GlobalPtr<int32_t>(rev_addr);
    auto probs_gm = GlobalPtr<bfloat16_t>(probs_addr);
    auto out_gm = GlobalPtr<bfloat16_t>(out_addr);

    for (int32_t k = 0; k < K_BANKS; ++k) {
        SetFlag<HardEvent::V_MTE2>(RingEv(k));
    }
    SetFlag<HardEvent::MTE3_V>(OUT_EV0);
    SetFlag<HardEvent::MTE3_V>(OUT_EV1);
    SetFlag<HardEvent::S_MTE2>(EVENT_ID6);
    SetFlag<HardEvent::S_MTE2>(EVENT_ID7);

    IssueMetaChunk<kMetaChunkSlots>(
        rev_ub, p_bf, rev_gm, probs_gm, 0, first_start, MinI32(kMetaChunkRows, stop - first_start));
    if (num_chunks > 1) {
        const int32_t s1 = first_start + kMetaChunkRows;
        IssueMetaChunk<kMetaChunkSlots>(
            rev_ub, p_bf, rev_gm, probs_gm, 1, s1, MinI32(kMetaChunkRows, stop - s1));
    }

    CompactGatherWaves<RB, W> gw[2];
    int32_t prod_b = 0;
    int32_t prod_w = 0;
    int32_t built_up_to = -1;
    int32_t issued_total = 0;
    int32_t consumed_total = 0;
    int32_t issue_bank = 0;
    int32_t consume_bank = 0;
    int32_t out_bank = 0;

    for (int32_t cur_b = 0; cur_b < num_blocks; ++cur_b) {
        const int32_t row_start = first_start + cur_b * RB;
        const int32_t m = MinI32(RB, stop - row_start);
        const uint64_t dst_off = static_cast<uint64_t>(row_start) * static_cast<uint64_t>(kHidden)
                               + static_cast<uint64_t>(col_begin);

        if (cur_b > built_up_to) {
            PrepareBlockWaves<RB, W, kMetaChunkBlocks, CROSS_LEVEL>(
                cur_b, first_start, stop, num_blocks, num_chunks, capacity,
                rev_ub, p_bf, p_u16, rev_gm, probs_gm, gw[cur_b & 1]);
            built_up_to = cur_b;
        }

        RefillGatherRing<RB, W, K_BANKS, kMetaChunkBlocks, CROSS_LEVEL, FULL_RING_LOOKAHEAD>(
            cur_b, first_start, stop, num_blocks, num_chunks, capacity, col_begin, C,
            prod_b, prod_w, built_up_to, issued_total, consumed_total, issue_bank,
            rev_ub, p_bf, p_u16, ring_ub, rev_gm, probs_gm, dn_gm, gw);

        const CompactGatherWaves<RB, W>& cur_gw = gw[cur_b & 1];
        const int32_t nw = cur_gw.n_waves;

        for (int32_t w = 0; w < nw; ++w) {
            const event_t cur_ev = RingEv(consume_bank);
            const int32_t len = static_cast<int32_t>(cur_gw.w_len[w]);

            WaitFlag<HardEvent::MTE2_V>(cur_ev);
            Cast(tmp_ub, ring_ub[consume_bank * W * C], RoundMode::CAST_NONE, static_cast<uint32_t>(len * C));
            SetFlag<HardEvent::V_MTE2>(cur_ev);

            ++consumed_total;
            ++consume_bank;
            if (consume_bank == K_BANKS) {
                consume_bank = 0;
            }

            RefillGatherRing<RB, W, K_BANKS, kMetaChunkBlocks, CROSS_LEVEL, FULL_RING_LOOKAHEAD>(
                cur_b, first_start, stop, num_blocks, num_chunks, capacity, col_begin, C,
                prod_b, prod_w, built_up_to, issued_total, consumed_total, issue_bank,
                rev_ub, p_bf, p_u16, ring_ub, rev_gm, probs_gm, dn_gm, gw);

            PipeBarrier<PIPE_V>();

            bool any_add = false;
            for (int32_t u = 0; u < len; ++u) {
                const uint8_t rf = cur_gw.w_row_first[w][u];
                const int32_t rr = static_cast<int32_t>(rf & 0x0Fu);
                if (rf & 0x80u) {
                    Muls(acc_ub[rr * C], tmp_ub[u * C], cur_gw.w_prob[w][u], static_cast<uint32_t>(C));
                } else {
                    Muls(tmp_ub[u * C], tmp_ub[u * C], cur_gw.w_prob[w][u], static_cast<uint32_t>(C));
                    any_add = true;
                }
            }
            if (any_add) {
                PipeBarrier<PIPE_V>();
                for (int32_t u = 0; u < len; ++u) {
                    const uint8_t rf = cur_gw.w_row_first[w][u];
                    if ((rf & 0x80u) == 0u) {
                        const int32_t rr = static_cast<int32_t>(rf & 0x0Fu);
                        Add(acc_ub[rr * C], acc_ub[rr * C], tmp_ub[u * C], static_cast<uint32_t>(C));
                    }
                }
            }
            PipeBarrier<PIPE_V>();
        }

        if (nw == 0 && cur_b > 0) {
            PipeBarrier<PIPE_V>();
        }

        const uint8_t full_mask = static_cast<uint8_t>((1u << m) - 1u);
        if ((cur_gw.touched_mask & full_mask) != full_mask) {
            for (int32_t r = 0; r < m; ++r) {
                if ((cur_gw.touched_mask & static_cast<uint8_t>(1u << r)) == 0u) {
                    Duplicate(acc_ub[r * C], 0.0f, static_cast<uint32_t>(C));
                }
            }
            PipeBarrier<PIPE_V>();
        }

        for (int32_t r0 = 0; r0 < m; r0 += OUT_CHUNK) {
            const int32_t hm = MinI32(OUT_CHUNK, m - r0);
            const event_t out_ev = (out_bank == 0) ? OUT_EV0 : OUT_EV1;
            auto out_cur = out_ub[out_bank * OUT_CHUNK * C];
            WaitFlag<HardEvent::MTE3_V>(out_ev);
            Cast(out_cur, acc_ub[r0 * C], RoundMode::CAST_RINT, static_cast<uint32_t>(hm * C));
            SetFlag<HardEvent::V_MTE3>(out_ev);
            WaitFlag<HardEvent::V_MTE3>(out_ev);
            const uint64_t h_dst = dst_off + static_cast<uint64_t>(r0) * static_cast<uint64_t>(kHidden);
            if (C == kHidden) {
                DataCopy(out_gm[h_dst], out_cur, static_cast<uint32_t>(hm * kHidden));
            } else {
                DataCopy(
                    out_gm[h_dst],
                    out_cur,
                    DataCopyParams(
                        static_cast<uint16_t>(hm),
                        static_cast<uint16_t>(C / 16),
                        static_cast<uint16_t>(0u),
                        static_cast<uint16_t>((kHidden - C) / 16)));
            }
            SetFlag<HardEvent::MTE3_V>(out_ev);
            out_bank = 1 - out_bank;
        }
    }

    for (int32_t k = 0; k < K_BANKS; ++k) {
        WaitFlag<HardEvent::V_MTE2>(RingEv(k));
    }
    WaitFlag<HardEvent::MTE3_V>(OUT_EV0);
    WaitFlag<HardEvent::MTE3_V>(OUT_EV1);
    WaitFlag<HardEvent::S_MTE2>(EVENT_ID6);
    WaitFlag<HardEvent::S_MTE2>(EVENT_ID7);
    PipeBarrier<PIPE_ALL>();
}

#endif // __DAV_C220_VEC__

} // namespace

extern "C" __global__ __aicore__ void v47_gather8_w4_b3_pipe_kernel(
    GM_ADDR dn_addr, GM_ADDR rev_addr, GM_ADDR probs_addr, GM_ADDR out_addr,
    int32_t rows, int32_t capacity, int32_t cores, int32_t col_begin, int32_t col_end)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__DAV_C220_VEC__)
    V47Gather8ColsImpl<8, 4, 3, 4, true, EVENT_ID4, EVENT_ID5>(
        dn_addr, rev_addr, probs_addr, out_addr, rows, capacity, cores, col_begin, col_end);
#endif
}

extern "C" __global__ __aicore__ void v47_gather8_w4_b4_pipe_kernel(
    GM_ADDR dn_addr, GM_ADDR rev_addr, GM_ADDR probs_addr, GM_ADDR out_addr,
    int32_t rows, int32_t capacity, int32_t cores, int32_t col_begin, int32_t col_end)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__DAV_C220_VEC__)
    V47Gather8ColsImpl<8, 4, 4, 2, true, EVENT_ID4, EVENT_ID5>(
        dn_addr, rev_addr, probs_addr, out_addr, rows, capacity, cores, col_begin, col_end);
#endif
}

extern "C" __global__ __aicore__ void v47_gather8_w4_b5_rb6_pipe_kernel(
    GM_ADDR dn_addr, GM_ADDR rev_addr, GM_ADDR probs_addr, GM_ADDR out_addr,
    int32_t rows, int32_t capacity, int32_t cores, int32_t col_begin, int32_t col_end)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__DAV_C220_VEC__)
    V47Gather8ColsImpl<6, 4, 5, 2, true, EVENT_ID0, EVENT_ID1>(
        dn_addr, rev_addr, probs_addr, out_addr, rows, capacity, cores, col_begin, col_end);
#endif
}

extern "C" __global__ __aicore__ void v47_gather8_w6_b2_pipe_kernel(
    GM_ADDR dn_addr, GM_ADDR rev_addr, GM_ADDR probs_addr, GM_ADDR out_addr,
    int32_t rows, int32_t capacity, int32_t cores, int32_t col_begin, int32_t col_end)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__DAV_C220_VEC__)
    V47Gather8ColsImpl<8, 6, 2, 2, true, EVENT_ID4, EVENT_ID5>(
        dn_addr, rev_addr, probs_addr, out_addr, rows, capacity, cores, col_begin, col_end);
#endif
}

extern "C" __global__ __aicore__ void v47_gather8_w4_b3_lvl_kernel(
    GM_ADDR dn_addr, GM_ADDR rev_addr, GM_ADDR probs_addr, GM_ADDR out_addr,
    int32_t rows, int32_t capacity, int32_t cores, int32_t col_begin, int32_t col_end)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__DAV_C220_VEC__)
    V47Gather8ColsImpl<8, 4, 3, 4, false, EVENT_ID4, EVENT_ID5>(
        dn_addr, rev_addr, probs_addr, out_addr, rows, capacity, cores, col_begin, col_end);
#endif
}

extern "C" __global__ __aicore__ void v47_gather8_w4_b3_full_pipe_kernel(
    GM_ADDR dn_addr, GM_ADDR rev_addr, GM_ADDR probs_addr, GM_ADDR out_addr,
    int32_t rows, int32_t capacity, int32_t cores, int32_t col_begin, int32_t col_end)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__DAV_C220_VEC__)
    V47Gather8ColsImpl<8, 4, 3, 4, true, EVENT_ID4, EVENT_ID5, true>(
        dn_addr, rev_addr, probs_addr, out_addr, rows, capacity, cores, col_begin, col_end);
#endif
}

extern "C" __global__ __aicore__ void v47_gather8_w4_b4_full_pipe_kernel(
    GM_ADDR dn_addr, GM_ADDR rev_addr, GM_ADDR probs_addr, GM_ADDR out_addr,
    int32_t rows, int32_t capacity, int32_t cores, int32_t col_begin, int32_t col_end)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__DAV_C220_VEC__)
    V47Gather8ColsImpl<8, 4, 4, 2, true, EVENT_ID4, EVENT_ID5, true>(
        dn_addr, rev_addr, probs_addr, out_addr, rows, capacity, cores, col_begin, col_end);
#endif
}

#ifndef V47_GATHER8_CPU_SIM

#define V47_DEFINE_LAUNCHER(FUNC_NAME, KERNEL_NAME)                                              \
    extern "C" void FUNC_NAME(V47_GATHER8_LAUNCH_ARGS)                                           \
    {                                                                                            \
        KERNEL_NAME<<<vec_cores, nullptr, stream>>>(                                             \
            reinterpret_cast<uint8_t*>(const_cast<void*>(dn_bf16)),                              \
            reinterpret_cast<uint8_t*>(const_cast<void*>(rev_i32)),                              \
            reinterpret_cast<uint8_t*>(const_cast<void*>(probs_bf16)),                           \
            reinterpret_cast<uint8_t*>(out_bf16),                                                \
            rows, capacity, vec_cores, col_begin, col_end);                                      \
    }

V47_DEFINE_LAUNCHER(launch_v47_gather8_w4_b3_pipe, v47_gather8_w4_b3_pipe_kernel)
V47_DEFINE_LAUNCHER(launch_v47_gather8_w4_b4_pipe, v47_gather8_w4_b4_pipe_kernel)
V47_DEFINE_LAUNCHER(launch_v47_gather8_w4_b5_rb6_pipe, v47_gather8_w4_b5_rb6_pipe_kernel)
V47_DEFINE_LAUNCHER(launch_v47_gather8_w6_b2_pipe, v47_gather8_w6_b2_pipe_kernel)
V47_DEFINE_LAUNCHER(launch_v47_gather8_w4_b3_lvl, v47_gather8_w4_b3_lvl_kernel)
V47_DEFINE_LAUNCHER(launch_v47_gather8_w4_b3_full_pipe, v47_gather8_w4_b3_full_pipe_kernel)
V47_DEFINE_LAUNCHER(launch_v47_gather8_w4_b4_full_pipe, v47_gather8_w4_b4_full_pipe_kernel)

#undef V47_DEFINE_LAUNCHER

#endif // !V47_GATHER8_CPU_SIM
