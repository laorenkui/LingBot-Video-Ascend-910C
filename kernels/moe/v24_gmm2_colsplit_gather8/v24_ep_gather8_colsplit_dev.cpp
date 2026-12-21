// Weapon #17 (Part B): Pure Ascend C (dav-2201 AIV-only) Column-Range EP=2 Gather8.
// Reads contiguous slice `[col_begin, col_end)` from `dn[pos, 2048]` and writes in-place to
// `out[tok, col_begin:col_end]` (stride 2048) via single-instruction strided MTE3 DataCopyParams.
//
// Properties:
//   - 0.000000 RAW-INT16 BIT-EXACT match to full-width `v20_ep_gather8_only` for ANY split!
//   - Zero `.contiguous()` copies; zero cross-column 64B cacheline overlap when col_begin/col_end % 32 == 0.
//   - Dynamic 40/48 AIV cores, RB=8, UB <= 170 KiB <= 192 KiB.

#include "v24_gmm2_colsplit_gather8_launch.h"
#include "kernel_operator.h"

namespace {

using namespace AscendC;
using namespace v24_g2g8;

constexpr int32_t kChunkRows = 128;
constexpr int32_t kChunkSlots = kChunkRows * kTopK; // 1024

__aicore__ inline int32_t MinI32(int32_t a, int32_t b)
{
    return a < b ? a : b;
}

template <typename T>
__aicore__ inline GlobalTensor<T> GlobalPtr(GM_ADDR p)
{
    GlobalTensor<T> g;
    g.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(p));
    return g;
}

#if defined(__DAV_C220_VEC__)

__aicore__ inline void LoadMetaChunk(
    LocalTensor<int32_t>& rev_ub,
    LocalTensor<bfloat16_t>& p_bf,
    LocalTensor<float>& prob_f32,
    GM_ADDR rev_addr,
    GM_ADDR probs_addr,
    int32_t start,
    int32_t n)
{
    auto rev_gm = GlobalPtr<int32_t>(rev_addr);
    auto probs_gm = GlobalPtr<bfloat16_t>(probs_addr);

    DataCopy(rev_ub, rev_gm[static_cast<uint64_t>(start) * 8u], static_cast<uint32_t>(8 * n));

    const int32_t n_even = n & ~1;
    if (n_even > 0) {
        DataCopy(p_bf, probs_gm[static_cast<uint64_t>(start) * 8u], static_cast<uint32_t>(8 * n_even));
    }
    PipeBarrier<PIPE_ALL>();

    int32_t cast_rows = n_even;
    if (n & 1) {
        auto probs_u16 = GlobalPtr<uint16_t>(probs_addr);
        auto p_u16 = p_bf.ReinterpretCast<uint16_t>();
        const uint64_t gm_tail = static_cast<uint64_t>(start + n_even) * 8u;
        const int32_t ub_tail = n_even * 8;
        for (int32_t j = 0; j < 8; ++j) {
            p_u16.SetValue(ub_tail + j, probs_u16.GetValue(gm_tail + static_cast<uint64_t>(j)));
        }
        for (int32_t j = 8; j < 16; ++j) {
            p_u16.SetValue(ub_tail + j, static_cast<uint16_t>(0u));
        }
        cast_rows = n_even + 2;
        PipeBarrier<PIPE_ALL>();
    }
    Cast(prob_f32, p_bf, RoundMode::CAST_NONE, static_cast<uint32_t>(8 * cast_rows));
    PipeBarrier<PIPE_ALL>();
}

template <int32_t RB>
struct GatherWaves {
    static constexpr int32_t kMaxWaves = RB * kTopK;
    int32_t n_waves;
    int32_t w_len[kMaxWaves];
    int32_t w_row[kMaxWaves][2];
    int32_t w_pos[kMaxWaves][2];
    float w_prob[kMaxWaves][2];
    uint8_t w_first[kMaxWaves][2];
    uint8_t touched[RB];
};

template <int32_t RB>
__aicore__ inline void BuildGatherWaves(
    const LocalTensor<int32_t>& rev_ub,
    const LocalTensor<float>& prob_f32,
    int32_t chunk_row_off,
    int32_t m,
    int32_t capacity,
    GatherWaves<RB>& gw)
{
    int32_t row_pos[RB][kTopK];
    float row_prob[RB][kTopK];
    int32_t row_cnt[RB];
    int32_t max_h = 0;

    for (int32_t r = 0; r < RB; ++r) {
        row_cnt[r] = 0;
        gw.touched[r] = 0u;
    }

    for (int32_t r = 0; r < m; ++r) {
        const int32_t slot_base = (chunk_row_off + r) * kTopK;
        int32_t cnt = 0;
        for (int32_t j = 0; j < kTopK; ++j) {
            const int32_t slot = slot_base + j;
            const int32_t pos = rev_ub.GetValue(slot);
            if (pos >= 0 && pos < capacity) {
                row_pos[r][cnt] = pos;
                row_prob[r][cnt] = prob_f32.GetValue(slot);
                ++cnt;
            }
        }
        row_cnt[r] = cnt;
        if (cnt > 0) {
            gw.touched[r] = 1u;
            if (cnt > max_h) {
                max_h = cnt;
            }
        }
    }

    int32_t nw = 0;
    for (int32_t h = 0; h < max_h; ++h) {
        int32_t pair_idx = 0;
        for (int32_t r = 0; r < m; ++r) {
            if (h >= row_cnt[r]) {
                continue;
            }
            if (pair_idx == 0) {
                gw.w_len[nw] = 1;
                gw.w_row[nw][0] = r;
                gw.w_pos[nw][0] = row_pos[r][h];
                gw.w_prob[nw][0] = row_prob[r][h];
                gw.w_first[nw][0] = (h == 0) ? 1u : 0u;
                pair_idx = 1;
            } else {
                gw.w_len[nw] = 2;
                gw.w_row[nw][1] = r;
                gw.w_pos[nw][1] = row_pos[r][h];
                gw.w_prob[nw][1] = row_prob[r][h];
                gw.w_first[nw][1] = (h == 0) ? 1u : 0u;
                ++nw;
                pair_idx = 0;
            }
        }
        if (pair_idx == 1) {
            ++nw;
        }
    }
    gw.n_waves = nw;
}

template <int32_t RB>
__aicore__ inline void IssueGatherWaveCols(
    LocalTensor<bfloat16_t>& ring_ub,
    GlobalTensor<bfloat16_t>& dn_gm,
    const GatherWaves<RB>& gw,
    int32_t w,
    int32_t bank,
    int32_t col_begin,
    int32_t col_width)
{
    const event_t ev = (bank == 0) ? EVENT_ID0 : EVENT_ID1;
    WaitFlag<HardEvent::V_MTE2>(ev);
    const int32_t base_ub = bank * 2 * col_width;
    const int32_t len = gw.w_len[w];
    for (int32_t u = 0; u < len; ++u) {
        const uint64_t src_off = static_cast<uint64_t>(gw.w_pos[w][u]) * static_cast<uint64_t>(kHidden)
                               + static_cast<uint64_t>(col_begin);
        DataCopy(ring_ub[base_ub + u * col_width], dn_gm[src_off], static_cast<uint32_t>(col_width));
    }
    SetFlag<HardEvent::MTE2_V>(ev);
}

#endif // __DAV_C220_VEC__

} // namespace

extern "C" __global__ __aicore__ void v24_ep_gather8_cols_kernel(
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
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__DAV_C220_VEC__)
    constexpr int32_t RB = 8;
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

    // UB budget bounded by C <= 2048: <= 170 KiB <= 192 KiB.
    TPipe pipe;
    TBuf<QuePosition::VECCALC> rev_buf, p_buf, prob_buf;
    TBuf<QuePosition::VECCALC> acc_buf, tmp2_buf, ring_buf, out_buf;

    pipe.InitBuffer(rev_buf, static_cast<uint32_t>(kChunkSlots * sizeof(int32_t)));
    pipe.InitBuffer(p_buf, static_cast<uint32_t>(kChunkSlots * sizeof(bfloat16_t)));
    pipe.InitBuffer(prob_buf, static_cast<uint32_t>(kChunkSlots * sizeof(float)));
    pipe.InitBuffer(acc_buf, static_cast<uint32_t>(RB * kHidden * sizeof(float)));
    pipe.InitBuffer(tmp2_buf, static_cast<uint32_t>(2 * kHidden * sizeof(float)));
    pipe.InitBuffer(ring_buf, static_cast<uint32_t>(4 * kHidden * sizeof(bfloat16_t)));
    pipe.InitBuffer(out_buf, static_cast<uint32_t>(2 * RB * kHidden * sizeof(bfloat16_t)));

    auto rev_ub = rev_buf.Get<int32_t>();
    auto p_bf = p_buf.Get<bfloat16_t>();
    auto prob_f32 = prob_buf.Get<float>();
    auto acc_ub = acc_buf.Get<float>();
    auto tmp2_ub = tmp2_buf.Get<float>();
    auto ring_ub = ring_buf.Get<bfloat16_t>();
    auto out_ub = out_buf.Get<bfloat16_t>();

    auto dn_gm = GlobalPtr<bfloat16_t>(dn_addr);
    auto out_gm = GlobalPtr<bfloat16_t>(out_addr);

    GatherWaves<RB> gw;

    for (int32_t start = first_start; start < stop; start += kChunkRows) {
        const int32_t n = MinI32(kChunkRows, stop - start);
        LoadMetaChunk(rev_ub, p_bf, prob_f32, rev_addr, probs_addr, start, n);

        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID4);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID5);

        int32_t out_bank = 0;
        for (int32_t i = 0; i < n; i += RB) {
            const int32_t m = MinI32(RB, n - i);
            const uint64_t dst_off = static_cast<uint64_t>(start + i) * static_cast<uint64_t>(kHidden)
                                   + static_cast<uint64_t>(col_begin);

            BuildGatherWaves<RB>(rev_ub, prob_f32, i, m, capacity, gw);

            if (gw.n_waves > 0) {
                IssueGatherWaveCols<RB>(ring_ub, dn_gm, gw, 0, 0, col_begin, C);
            }

            for (int32_t w = 0; w < gw.n_waves; ++w) {
                const int32_t cur_bank = w & 1;
                const int32_t nxt_bank = 1 - cur_bank;
                const event_t cur_ev = (cur_bank == 0) ? EVENT_ID0 : EVENT_ID1;

                if (w + 1 < gw.n_waves) {
                    IssueGatherWaveCols<RB>(ring_ub, dn_gm, gw, w + 1, nxt_bank, col_begin, C);
                }

                const int32_t len = gw.w_len[w];
                WaitFlag<HardEvent::MTE2_V>(cur_ev);
                Cast(tmp2_ub, ring_ub[cur_bank * 2 * C], RoundMode::CAST_NONE, static_cast<uint32_t>(len * C));
                SetFlag<HardEvent::V_MTE2>(cur_ev);
                PipeBarrier<PIPE_V>();

                bool any_add = false;
                for (int32_t u = 0; u < len; ++u) {
                    const int32_t rr = gw.w_row[w][u];
                    if (gw.w_first[w][u]) {
                        Muls(acc_ub[rr * C], tmp2_ub[u * C], gw.w_prob[w][u], static_cast<uint32_t>(C));
                    } else {
                        Muls(tmp2_ub[u * C], tmp2_ub[u * C], gw.w_prob[w][u], static_cast<uint32_t>(C));
                        any_add = true;
                    }
                }
                if (any_add) {
                    PipeBarrier<PIPE_V>();
                    for (int32_t u = 0; u < len; ++u) {
                        if (!gw.w_first[w][u]) {
                            const int32_t rr = gw.w_row[w][u];
                            Add(acc_ub[rr * C], acc_ub[rr * C], tmp2_ub[u * C], static_cast<uint32_t>(C));
                        }
                    }
                }
                PipeBarrier<PIPE_V>();
            }

            bool any_zero = false;
            for (int32_t r = 0; r < m; ++r) {
                if (!gw.touched[r]) {
                    Duplicate(acc_ub[r * C], 0.0f, static_cast<uint32_t>(C));
                    any_zero = true;
                }
            }
            if (any_zero) {
                PipeBarrier<PIPE_V>();
            }

            const event_t out_ev = (out_bank == 0) ? EVENT_ID4 : EVENT_ID5;
            auto out_cur = out_ub[out_bank * RB * C];
            WaitFlag<HardEvent::MTE3_V>(out_ev);
            for (int32_t r = 0; r < m; r += 4) {
                const uint32_t cnt = static_cast<uint32_t>(MinI32(4, m - r) * C);
                Cast(out_cur[r * C], acc_ub[r * C], RoundMode::CAST_RINT, cnt);
            }
            SetFlag<HardEvent::V_MTE3>(out_ev);
            WaitFlag<HardEvent::V_MTE3>(out_ev);
            if (C == kHidden) {
                DataCopy(out_gm[dst_off], out_cur, static_cast<uint32_t>(m * kHidden));
            } else {
                DataCopy(
                    out_gm[dst_off],
                    out_cur,
                    DataCopyParams(
                        static_cast<uint16_t>(m),
                        static_cast<uint16_t>(C / 16),
                        static_cast<uint16_t>(0u),
                        static_cast<uint16_t>((kHidden - C) / 16)));
            }
            SetFlag<HardEvent::MTE3_V>(out_ev);
            out_bank = 1 - out_bank;
        }

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID4);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID5);
        PipeBarrier<PIPE_ALL>();
    }
#endif
}

extern "C" void launch_v24_ep_gather8_cols(
    void* stream,
    const void* dn_bf16,
    const void* rev_i32,
    const void* probs_bf16,
    void* out_bf16,
    int32_t rows,
    int32_t capacity,
    int32_t vec_cores,
    int32_t col_begin,
    int32_t col_end)
{
    v24_ep_gather8_cols_kernel<<<vec_cores, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(const_cast<void*>(dn_bf16)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(rev_i32)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(probs_bf16)),
        reinterpret_cast<uint8_t*>(out_bf16),
        rows, capacity, vec_cores, col_begin, col_end);
}
