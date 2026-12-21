// Weapon #51A: Pure Ascend-C (dav-2201 AIV-only) Native NDC1HWC0 VAE Vector Ops
//   1. ndc_rmsnorm_silu_tpad: Single-pass UB double-buffered (Add +) WanRMSNorm(C in {96,192,384}) + SiLU
//      + contiguous-D causal T-pad + fused cache_in/cache_out in physical [D, C1, H, W, 16] NDC1HWC0.
//   2. ndc_upsample2x_crop: Bit-exact 1-pass [D, C1, H, W_in, 16] (+ h) -> [D, C1, 2*H, 2*W_crop, 16].
//   3. ndc_ti_upsample2x: Bit-exact 1-pass [D, 2*C1, H, W, 16] -> [2*D, C1, 2*H, 2*W, 16].
//   4. ndc_add_inplace / ndc_tpad_cache: Zero-TransData NDC1HWC0 helpers.
//   5. ndc_rgb_crop_u8: Bit-exact 1-pass [T, 1, H, W_in, 16] BF16 -> [T, H, W_out, 3] NHWC uint8 (0 permute!).
//
// Zero weight edits, zero quantization, dynamic 40/48 AIV cores, ZERO RPATH/RUNPATH.

#include "v51a_vae_ndc1hwc0_launch.h"
#include "kernel_operator.h"

namespace {

using namespace AscendC;

__aicore__ inline int32_t MinI32(int32_t a, int32_t b)
{
    return a < b ? a : b;
}

__aicore__ inline int64_t MinI64(int64_t a, int64_t b)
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

// Copy [n_elems] (multiple of 16 BF16 = 32B) in chunks of up to chunk_elems via UB
__aicore__ inline void CopyFramesSlice(
    GlobalTensor<bfloat16_t>& dst_gm,
    uint64_t dst_off,
    GlobalTensor<bfloat16_t>& src_gm,
    uint64_t src_off,
    int64_t n_elems,
    LocalTensor<bfloat16_t>& buf0,
    LocalTensor<bfloat16_t>& buf1,
    int32_t chunk_elems,
    bool is_zero,
    bool has_cache_out,
    GlobalTensor<bfloat16_t>& cache_out_gm,
    uint64_t cache_out_off)
{
    if (n_elems <= 0) {
        return;
    }
    if (is_zero) {
        Duplicate(buf0.template ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0u), chunk_elems);
        PipeBarrier<PIPE_ALL>();
        for (int64_t off = 0; off < n_elems; off += chunk_elems) {
            const int32_t m = static_cast<int32_t>(MinI64(static_cast<int64_t>(chunk_elems), n_elems - off));
            DataCopy(dst_gm[dst_off + static_cast<uint64_t>(off)], buf0, static_cast<uint32_t>(m));
            if (has_cache_out) {
                DataCopy(cache_out_gm[cache_out_off + static_cast<uint64_t>(off)], buf0, static_cast<uint32_t>(m));
            }
        }
        PipeBarrier<PIPE_ALL>();
        return;
    }

    int32_t bank = 0;
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    for (int64_t off = 0; off < n_elems; off += chunk_elems) {
        const int32_t m = static_cast<int32_t>(MinI64(static_cast<int64_t>(chunk_elems), n_elems - off));
        const event_t ev = (bank == 0) ? EVENT_ID0 : EVENT_ID1;
        auto cur = (bank == 0) ? buf0 : buf1;
        WaitFlag<HardEvent::MTE3_MTE2>(ev);
        DataCopy(cur, src_gm[src_off + static_cast<uint64_t>(off)], static_cast<uint32_t>(m));
        SetFlag<HardEvent::MTE2_MTE3>(ev);
        WaitFlag<HardEvent::MTE2_MTE3>(ev);
        DataCopy(dst_gm[dst_off + static_cast<uint64_t>(off)], cur, static_cast<uint32_t>(m));
        if (has_cache_out) {
            DataCopy(cache_out_gm[cache_out_off + static_cast<uint64_t>(off)], cur, static_cast<uint32_t>(m));
        }
        SetFlag<HardEvent::MTE3_MTE2>(ev);
        bank = 1 - bank;
    }
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    PipeBarrier<PIPE_ALL>();
}

template <int32_t C1, int32_t BP, bool HAS_ADD, bool WRITE_SUM, bool DO_SILU>
__aicore__ inline void NdcRmsNormImpl(
    GM_ADDR x_addr,
    GM_ADDR h_addr,
    GM_ADDR gamma_addr,
    GM_ADDR out_addr,
    GM_ADDR sum_out_addr,
    GM_ADDR cache_in_addr,
    GM_ADDR cache_out_addr,
    int32_t D,
    int32_t HW,
    int32_t pad_t_left,
    int32_t ct_in,
    int32_t ct_out,
    float scale,
    int32_t cores)
{
    const int32_t core_id = static_cast<int32_t>(GetBlockIdx());
    if (core_id >= cores || D <= 0 || HW <= 0) {
        return;
    }

    constexpr int32_t kC = C1 * 16;
    constexpr int32_t kTileElems = BP * 16;
    constexpr int32_t kVecRepeats = kTileElems / 64; // 16 (BP=64), 8 (BP=32), 4 (BP=16)
    constexpr int32_t kBlkRepeats = BP / 8;          // 8, 4, 2
    constexpr int32_t kAllElems = C1 * kTileElems;   // 6144 (C=96,BP=64 / C=192,BP=32 / C=384,BP=16)

    // Total UB budget (all <= 165 KiB << 192 KiB):
    //   x_bf:    2 * 6144 * 2B = 24 KiB
    //   h_bf:    HAS_ADD ? 24 KiB : 64 B
    //   s_f32:   6144 * 4B     = 24 KiB
    //   tmp_all: 6144 * 4B     = 24 KiB  (batched kAllElems PIPE_V — 7.5x fewer PipeBarriers!)
    //   y_bf:    2 * 6144 * 2B = 24 KiB
    //   sum_bf:  WRITE_SUM ? 24 KiB : 64 B
    //   sq16/8:  (kTileElems + BP*8) * 4B <= 6 KiB
    //   inv16:   kTileElems * 4B <= 4 KiB
    //   ss/ones/inv: 3 * BP * 4B <= 768 B
    //   g64:     C1 * 64 * 4B <= 6 KiB
    //   g_bf/f32: C * (2 + 4)B <= 2.3 KiB
    TPipe pipe;
    TBuf<QuePosition::VECCALC> x_buf, h_buf, s_buf, tmp_all_buf, y_buf, sum_buf;
    TBuf<QuePosition::VECCALC> sq16_buf, sq8_buf, inv16_buf;
    TBuf<QuePosition::VECCALC> ss_buf, ones_buf, inv_buf, g64_buf, gbf_buf, gf32_buf;

    pipe.InitBuffer(x_buf, static_cast<uint32_t>(2 * kAllElems * sizeof(bfloat16_t)));
    pipe.InitBuffer(h_buf, static_cast<uint32_t>(HAS_ADD ? (2 * kAllElems * sizeof(bfloat16_t)) : 64u));
    pipe.InitBuffer(s_buf, static_cast<uint32_t>(kAllElems * sizeof(float)));
    pipe.InitBuffer(tmp_all_buf, static_cast<uint32_t>(kAllElems * sizeof(float)));
    pipe.InitBuffer(y_buf, static_cast<uint32_t>(2 * kAllElems * sizeof(bfloat16_t)));
    pipe.InitBuffer(sum_buf, static_cast<uint32_t>(WRITE_SUM ? (2 * kAllElems * sizeof(bfloat16_t)) : 64u));
    pipe.InitBuffer(sq16_buf, static_cast<uint32_t>(kTileElems * sizeof(float)));
    pipe.InitBuffer(sq8_buf, static_cast<uint32_t>(BP * 8 * sizeof(float)));
    pipe.InitBuffer(inv16_buf, static_cast<uint32_t>(kTileElems * sizeof(float)));
    pipe.InitBuffer(ss_buf, static_cast<uint32_t>(BP * sizeof(float)));
    pipe.InitBuffer(ones_buf, static_cast<uint32_t>(BP * sizeof(float)));
    pipe.InitBuffer(inv_buf, static_cast<uint32_t>(BP * sizeof(float)));
    pipe.InitBuffer(g64_buf, static_cast<uint32_t>(C1 * 64 * sizeof(float)));
    pipe.InitBuffer(gbf_buf, static_cast<uint32_t>(kC * sizeof(bfloat16_t)));
    pipe.InitBuffer(gf32_buf, static_cast<uint32_t>(kC * sizeof(float)));

    auto x_ub = x_buf.Get<bfloat16_t>();
    auto h_ub = h_buf.Get<bfloat16_t>();
    auto s_f32 = s_buf.Get<float>();
    auto tmp_all = tmp_all_buf.Get<float>();
    auto y_ub = y_buf.Get<bfloat16_t>();
    auto sum_ub = sum_buf.Get<bfloat16_t>();
    auto sq16 = sq16_buf.Get<float>();
    auto sq8 = sq8_buf.Get<float>();
    auto inv16 = inv16_buf.Get<float>();
    auto ss = ss_buf.Get<float>();
    auto ones = ones_buf.Get<float>();
    auto inv = inv_buf.Get<float>();
    auto g64 = g64_buf.Get<float>();
    auto g_bf = gbf_buf.Get<bfloat16_t>();
    auto g_f32 = gf32_buf.Get<float>();

    auto x_gm = GlobalPtr<bfloat16_t>(x_addr);
    auto h_gm = GlobalPtr<bfloat16_t>(h_addr);
    auto gamma_gm = GlobalPtr<bfloat16_t>(gamma_addr);
    auto out_gm = GlobalPtr<bfloat16_t>(out_addr);
    auto sum_out_gm = GlobalPtr<bfloat16_t>(sum_out_addr);
    auto cache_in_gm = GlobalPtr<bfloat16_t>(cache_in_addr);
    auto cache_out_gm = GlobalPtr<bfloat16_t>(cache_out_addr);

    const int32_t D_out = D + pad_t_left;
    const int64_t frame_elems = static_cast<int64_t>(C1) * static_cast<int64_t>(HW) * 16;
    const int64_t c1_stride = static_cast<int64_t>(HW) * 16;
    const int32_t cache_start_d = D_out - ct_out;

    // Step 0: Fill prefix frames d_out in [0 .. pad_t_left - 1] (zero + cache_in) across all cores!
    if (pad_t_left > 0) {
        const int32_t copy_ct = (ct_in < pad_t_left) ? ct_in : pad_t_left;
        const int32_t zero_frames = pad_t_left - copy_ct;
        const int32_t src_base_frame = (ct_in > pad_t_left) ? (ct_in - pad_t_left) : 0;
        const int64_t chunks16 = frame_elems / 16;
        const int64_t my_p0 = (chunks16 * core_id) / cores;
        const int64_t my_p1 = (chunks16 * (core_id + 1)) / cores;
        const int64_t my_off = my_p0 * 16;
        const int64_t my_len = (my_p1 - my_p0) * 16;

        auto b0 = x_ub[0];
        auto b1 = x_ub[kAllElems];
        for (int32_t df = 0; df < pad_t_left; ++df) {
            const uint64_t dst_off = static_cast<uint64_t>(df) * static_cast<uint64_t>(frame_elems) + static_cast<uint64_t>(my_off);
            const bool write_co = (ct_out > 0 && df >= cache_start_d);
            const uint64_t co_off = write_co
                ? static_cast<uint64_t>(df - cache_start_d) * static_cast<uint64_t>(frame_elems) + static_cast<uint64_t>(my_off)
                : 0u;
            if (df < zero_frames) {
                CopyFramesSlice(out_gm, dst_off, cache_in_gm, 0u, my_len, b0, b1, kAllElems, true, write_co, cache_out_gm, co_off);
            } else {
                const int32_t sf = src_base_frame + (df - zero_frames);
                const uint64_t src_off = static_cast<uint64_t>(sf) * static_cast<uint64_t>(frame_elems) + static_cast<uint64_t>(my_off);
                CopyFramesSlice(out_gm, dst_off, cache_in_gm, src_off, my_len, b0, b1, kAllElems, false, write_co, cache_out_gm, co_off);
            }
        }
    }

    // Step 1: Load gamma[0..C-1], scale, and tile 4x into g64[C1 * 64]
    DataCopy(g_bf, gamma_gm, static_cast<uint32_t>(kC));
    SetFlag<HardEvent::MTE2_V>(EVENT_ID6);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID6);
    Cast(g_f32, g_bf, RoundMode::CAST_NONE, kC);
    PipeBarrier<PIPE_V>();
    Muls(g_f32, g_f32, scale, kC);
    PipeBarrier<PIPE_V>();
    for (int32_t c1 = 0; c1 < C1; ++c1) {
        for (int32_t rep = 0; rep < 4; ++rep) {
            Adds(g64[c1 * 64 + rep * 16], g_f32[c1 * 16], 0.0f, 16);
        }
    }
    Duplicate(ones, 1.0f, BP);
    PipeBarrier<PIPE_V>();

    // Step 2: Partition all (d, spatial_tile) pairs across cores
    const int32_t tiles_per_frame = (HW + BP - 1) / BP;
    const int64_t total_tiles = static_cast<int64_t>(D) * static_cast<int64_t>(tiles_per_frame);
    const int64_t t_start = (total_tiles * core_id) / cores;
    const int64_t t_end = (total_tiles * (core_id + 1)) / cores;
    if (t_start >= t_end) {
        PipeBarrier<PIPE_ALL>();
        return;
    }

    // Double-buffered pipeline:
    //   EVENT_ID0/1: x/h MTE2 <-> V
    //   EVENT_ID2/3: y/sum V <-> MTE3
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID3);

    // Pre-issue tile t_start into bank 0
    {
        const int32_t d0 = static_cast<int32_t>(t_start / tiles_per_frame);
        const int32_t st0 = static_cast<int32_t>(t_start % tiles_per_frame);
        const int32_t p0 = st0 * BP;
        const int32_t m0 = MinI32(BP, HW - p0);
        const uint32_t cnt = static_cast<uint32_t>(m0 * 16);
        const uint64_t base_in = static_cast<uint64_t>(d0) * static_cast<uint64_t>(frame_elems) + static_cast<uint64_t>(p0) * 16u;
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        for (int32_t c1 = 0; c1 < C1; ++c1) {
            const uint64_t off = base_in + static_cast<uint64_t>(c1) * static_cast<uint64_t>(c1_stride);
            DataCopy(x_ub[c1 * kTileElems], x_gm[off], cnt);
            if constexpr (HAS_ADD) {
                DataCopy(h_ub[c1 * kTileElems], h_gm[off], cnt);
            }
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }

    for (int64_t t = t_start; t < t_end; ++t) {
        const int32_t bank = static_cast<int32_t>((t - t_start) & 1);
        const event_t in_ev = (bank == 0) ? EVENT_ID0 : EVENT_ID1;
        const event_t out_ev = (bank == 0) ? EVENT_ID2 : EVENT_ID3;

        // Pre-issue next tile t+1 into (1 - bank)
        if (t + 1 < t_end) {
            const int32_t nbank = 1 - bank;
            const event_t nin_ev = (nbank == 0) ? EVENT_ID0 : EVENT_ID1;
            const int64_t tn = t + 1;
            const int32_t dn = static_cast<int32_t>(tn / tiles_per_frame);
            const int32_t stn = static_cast<int32_t>(tn % tiles_per_frame);
            const int32_t pn = stn * BP;
            const int32_t mn = MinI32(BP, HW - pn);
            const uint32_t ncnt = static_cast<uint32_t>(mn * 16);
            const uint64_t nbase = static_cast<uint64_t>(dn) * static_cast<uint64_t>(frame_elems) + static_cast<uint64_t>(pn) * 16u;
            WaitFlag<HardEvent::V_MTE2>(nin_ev);
            for (int32_t c1 = 0; c1 < C1; ++c1) {
                const uint64_t off = nbase + static_cast<uint64_t>(c1) * static_cast<uint64_t>(c1_stride);
                DataCopy(x_ub[nbank * kAllElems + c1 * kTileElems], x_gm[off], ncnt);
                if constexpr (HAS_ADD) {
                    DataCopy(h_ub[nbank * kAllElems + c1 * kTileElems], h_gm[off], ncnt);
                }
            }
            SetFlag<HardEvent::MTE2_V>(nin_ev);
        }

        const int32_t d = static_cast<int32_t>(t / tiles_per_frame);
        const int32_t st = static_cast<int32_t>(t % tiles_per_frame);
        const int32_t p0 = st * BP;
        const int32_t m = MinI32(BP, HW - p0);
        const int32_t valid_elems = m * 16;
        const uint32_t cnt = static_cast<uint32_t>(valid_elems);

        WaitFlag<HardEvent::MTE2_V>(in_ev);
        WaitFlag<HardEvent::MTE3_V>(out_ev);

        auto x_cur = x_ub[bank * kAllElems];
        auto h_cur = h_ub[bank * kAllElems];
        auto y_cur = y_ub[bank * kAllElems];
        auto sum_cur = sum_ub[bank * kAllElems];

        // 1. Batched kAllElems Cast (+ optional exact BF16-rounded x+h) and sq16 reduction!
        if constexpr (HAS_ADD) {
            Cast(s_f32, x_cur, RoundMode::CAST_NONE, kAllElems);
            Cast(tmp_all, h_cur, RoundMode::CAST_NONE, kAllElems);
            PipeBarrier<PIPE_V>();
            Add(s_f32, s_f32, tmp_all, kAllElems);
            PipeBarrier<PIPE_V>();
            if constexpr (WRITE_SUM) {
                Cast(sum_cur, s_f32, RoundMode::CAST_RINT, kAllElems);
                PipeBarrier<PIPE_V>();
                Cast(s_f32, sum_cur, RoundMode::CAST_NONE, kAllElems);
            } else {
                Cast(y_cur, s_f32, RoundMode::CAST_RINT, kAllElems);
                PipeBarrier<PIPE_V>();
                Cast(s_f32, y_cur, RoundMode::CAST_NONE, kAllElems);
            }
        } else {
            Cast(s_f32, x_cur, RoundMode::CAST_NONE, kAllElems);
        }
        SetFlag<HardEvent::V_MTE2>(in_ev);
        PipeBarrier<PIPE_V>();

        if (m < BP) {
            for (int32_t c1 = 0; c1 < C1; ++c1) {
                Duplicate(s_f32[c1 * kTileElems + valid_elems], 0.0f, kTileElems - valid_elems);
            }
            PipeBarrier<PIPE_V>();
        }

        // Batched square across ALL C1 at once!
        Mul(tmp_all, s_f32, s_f32, kAllElems);
        PipeBarrier<PIPE_V>();
        // Tree-style accumulate across C1 into sq16 (only C1-1 Adds!)
        Add(sq16, tmp_all[0], tmp_all[kTileElems], kTileElems);
        PipeBarrier<PIPE_V>();
        for (int32_t c1 = 2; c1 < C1; ++c1) {
            Add(sq16, sq16, tmp_all[c1 * kTileElems], kTileElems);
            PipeBarrier<PIPE_V>();
        }

        // 2. Collapse [BP, 16] -> [BP, 8] -> [BP], compute inv = 1 / max(sqrt(ss), 1e-12), broadcast -> [BP, 16]
        Add<float, true>(
            sq8, sq16, sq16[8],
            static_cast<uint64_t>(64),
            static_cast<uint8_t>(kBlkRepeats),
            BinaryRepeatParams(1, 2, 2, 8, 16, 16));
        PipeBarrier<PIPE_V>();
        BlockReduceSum<float, true>(ss, sq8, kBlkRepeats, 64, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        Sqrt(ss, ss, BP);
        PipeBarrier<PIPE_V>();
        Maxs(ss, ss, 1e-12f, BP);
        PipeBarrier<PIPE_V>();
        Div(inv, ones, ss, BP);
        PipeBarrier<PIPE_V>();
        Brcb(inv16.template ReinterpretCast<uint32_t>(),
             inv.template ReinterpretCast<uint32_t>(),
             static_cast<uint8_t>(kBlkRepeats),
             BrcbRepeatParams(2, 16));
        Brcb(inv16[8].template ReinterpretCast<uint32_t>(),
             inv.template ReinterpretCast<uint32_t>(),
             static_cast<uint8_t>(kBlkRepeats),
             BrcbRepeatParams(2, 16));
        PipeBarrier<PIPE_V>();

        // 3. Apply gamma * inv across C1 (no PipeBarrier needed between independent c1 slices!), then batched SiLU + Cast!
        for (int32_t c1 = 0; c1 < C1; ++c1) {
            Mul<float, true>(
                s_f32[c1 * kTileElems], s_f32[c1 * kTileElems], g64[c1 * 64],
                static_cast<uint64_t>(64),
                static_cast<uint8_t>(kVecRepeats),
                BinaryRepeatParams(1, 1, 1, 8, 8, 0));
        }
        PipeBarrier<PIPE_V>();
        for (int32_t c1 = 0; c1 < C1; ++c1) {
            Mul(s_f32[c1 * kTileElems], s_f32[c1 * kTileElems], inv16, kTileElems);
        }
        PipeBarrier<PIPE_V>();
        if constexpr (DO_SILU) {
            Muls(tmp_all, s_f32, -1.0f, kAllElems);
            PipeBarrier<PIPE_V>();
            Exp(tmp_all, tmp_all, kAllElems);
            PipeBarrier<PIPE_V>();
            Adds(tmp_all, tmp_all, 1.0f, kAllElems);
            PipeBarrier<PIPE_V>();
            Div(s_f32, s_f32, tmp_all, kAllElems);
            PipeBarrier<PIPE_V>();
        }
        Cast(y_cur, s_f32, RoundMode::CAST_RINT, kAllElems);
        PipeBarrier<PIPE_V>();

        SetFlag<HardEvent::V_MTE3>(out_ev);
        WaitFlag<HardEvent::V_MTE3>(out_ev);

        // 4. Grouped MTE3 stores (out_gm, then sum_out_gm, then cache_out_gm)
        const int32_t d_out = d + pad_t_left;
        const uint64_t base_out = static_cast<uint64_t>(d_out) * static_cast<uint64_t>(frame_elems) + static_cast<uint64_t>(p0) * 16u;
        const bool write_co = (ct_out > 0 && d_out >= cache_start_d);
        const uint64_t base_co = write_co
            ? static_cast<uint64_t>(d_out - cache_start_d) * static_cast<uint64_t>(frame_elems) + static_cast<uint64_t>(p0) * 16u
            : 0u;
        const uint64_t base_sum = static_cast<uint64_t>(d) * static_cast<uint64_t>(frame_elems) + static_cast<uint64_t>(p0) * 16u;

        for (int32_t c1 = 0; c1 < C1; ++c1) {
            const uint64_t c_off = static_cast<uint64_t>(c1) * static_cast<uint64_t>(c1_stride);
            DataCopy(out_gm[base_out + c_off], y_cur[c1 * kTileElems], cnt);
        }
        if constexpr (HAS_ADD && WRITE_SUM) {
            for (int32_t c1 = 0; c1 < C1; ++c1) {
                const uint64_t c_off = static_cast<uint64_t>(c1) * static_cast<uint64_t>(c1_stride);
                DataCopy(sum_out_gm[base_sum + c_off], sum_cur[c1 * kTileElems], cnt);
            }
        }
        if (write_co) {
            for (int32_t c1 = 0; c1 < C1; ++c1) {
                const uint64_t c_off = static_cast<uint64_t>(c1) * static_cast<uint64_t>(c1_stride);
                DataCopy(cache_out_gm[base_co + c_off], y_cur[c1 * kTileElems], cnt);
            }
        }
        SetFlag<HardEvent::MTE3_V>(out_ev);
    }

    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
    PipeBarrier<PIPE_ALL>();
}

// Helper: horizontally duplicate [W] 16-BF16 blocks into [2*W] 16-BF16 blocks (bit-exact via Or<uint16_t>)
__aicore__ inline void DupHoriz16(
    LocalTensor<bfloat16_t>& dst_bf,
    LocalTensor<bfloat16_t>& src_bf,
    int32_t W)
{
    auto dst_u16 = dst_bf.template ReinterpretCast<uint16_t>();
    auto src_u16 = src_bf.template ReinterpretCast<uint16_t>();
    const int32_t full_rep = W / 8;
    const int32_t rem_px = W % 8;
    if (full_rep > 0) {
        Or<uint16_t, true>(dst_u16, src_u16, src_u16, static_cast<uint64_t>(128),
                           static_cast<uint8_t>(full_rep), BinaryRepeatParams(2, 1, 1, 16, 8, 8));
        Or<uint16_t, true>(dst_u16[16], src_u16, src_u16, static_cast<uint64_t>(128),
                           static_cast<uint8_t>(full_rep), BinaryRepeatParams(2, 1, 1, 16, 8, 8));
    }
    if (rem_px > 0) {
        const int32_t s_off = full_rep * 8 * 16;
        const int32_t d_off = full_rep * 16 * 16;
        const uint64_t mask = static_cast<uint64_t>(rem_px * 16);
        Or<uint16_t, true>(dst_u16[d_off], src_u16[s_off], src_u16[s_off], mask, 1, BinaryRepeatParams(2, 1, 1, 16, 8, 8));
        Or<uint16_t, true>(dst_u16[d_off + 16], src_u16[s_off], src_u16[s_off], mask, 1, BinaryRepeatParams(2, 1, 1, 16, 8, 8));
    }
    PipeBarrier<PIPE_V>();
}

template <bool HAS_ADD>
__aicore__ inline void NdcUpsample2xCropImpl(
    GM_ADDR x_addr,
    GM_ADDR h_addr,
    GM_ADDR out_addr,
    int32_t D,
    int32_t C1,
    int32_t H,
    int32_t W_in,
    int32_t W_crop,
    int32_t w_start,
    int32_t cores)
{
    const int32_t core_id = static_cast<int32_t>(GetBlockIdx());
    const int64_t n_rows = static_cast<int64_t>(D) * static_cast<int64_t>(C1) * static_cast<int64_t>(H);
    if (core_id >= cores || n_rows <= 0 || W_crop <= 0) {
        return;
    }

    constexpr int32_t kMaxW = 256; // W_crop <= 224
    constexpr int32_t kMaxInElems = kMaxW * 16;      // 4096 BF16 = 8 KiB
    constexpr int32_t kMaxOutElems = kMaxW * 2 * 16; // 8192 BF16 = 16 KiB

    TPipe pipe;
    TBuf<QuePosition::VECCALC> x_buf, h_buf, y_buf, f1_buf, f2_buf;
    pipe.InitBuffer(x_buf, static_cast<uint32_t>(2 * kMaxInElems * sizeof(bfloat16_t)));
    pipe.InitBuffer(h_buf, static_cast<uint32_t>(HAS_ADD ? (2 * kMaxInElems * sizeof(bfloat16_t)) : 64u));
    pipe.InitBuffer(y_buf, static_cast<uint32_t>(2 * kMaxOutElems * sizeof(bfloat16_t)));
    pipe.InitBuffer(f1_buf, static_cast<uint32_t>(HAS_ADD ? (kMaxInElems * sizeof(float)) : 64u));
    pipe.InitBuffer(f2_buf, static_cast<uint32_t>(HAS_ADD ? (kMaxInElems * sizeof(float)) : 64u));

    auto x_ub = x_buf.Get<bfloat16_t>();
    auto h_ub = h_buf.Get<bfloat16_t>();
    auto y_ub = y_buf.Get<bfloat16_t>();
    auto f1 = f1_buf.Get<float>();
    auto f2 = f2_buf.Get<float>();

    auto x_gm = GlobalPtr<bfloat16_t>(x_addr);
    auto h_gm = GlobalPtr<bfloat16_t>(h_addr);
    auto out_gm = GlobalPtr<bfloat16_t>(out_addr);

    const int64_t r_start = (n_rows * core_id) / cores;
    const int64_t r_end = (n_rows * (core_id + 1)) / cores;
    if (r_start >= r_end) {
        return;
    }

    const int32_t W2 = W_crop * 2;
    const uint32_t in_cnt = static_cast<uint32_t>(W_crop * 16);
    const uint32_t out_cnt = static_cast<uint32_t>(W2 * 16);

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID3);

    // Pre-load first row into bank 0
    {
        const uint64_t in_off = (static_cast<uint64_t>(r_start) * static_cast<uint64_t>(W_in) + static_cast<uint64_t>(w_start)) * 16u;
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        DataCopy(x_ub[0], x_gm[in_off], in_cnt);
        if constexpr (HAS_ADD) {
            DataCopy(h_ub[0], h_gm[in_off], in_cnt);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }

    for (int64_t r = r_start; r < r_end; ++r) {
        const int32_t bank = static_cast<int32_t>((r - r_start) & 1);
        const event_t in_ev = (bank == 0) ? EVENT_ID0 : EVENT_ID1;
        const event_t out_ev = (bank == 0) ? EVENT_ID2 : EVENT_ID3;

        if (r + 1 < r_end) {
            const int32_t nb = 1 - bank;
            const event_t nev = (nb == 0) ? EVENT_ID0 : EVENT_ID1;
            const uint64_t nin_off = (static_cast<uint64_t>(r + 1) * static_cast<uint64_t>(W_in) + static_cast<uint64_t>(w_start)) * 16u;
            WaitFlag<HardEvent::V_MTE2>(nev);
            DataCopy(x_ub[nb * kMaxInElems], x_gm[nin_off], in_cnt);
            if constexpr (HAS_ADD) {
                DataCopy(h_ub[nb * kMaxInElems], h_gm[nin_off], in_cnt);
            }
            SetFlag<HardEvent::MTE2_V>(nev);
        }

        WaitFlag<HardEvent::MTE2_V>(in_ev);
        WaitFlag<HardEvent::MTE3_V>(out_ev);
        auto x_cur = x_ub[bank * kMaxInElems];
        auto y_cur = y_ub[bank * kMaxOutElems];
        if constexpr (HAS_ADD) {
            auto h_cur = h_ub[bank * kMaxInElems];
            Cast(f1, x_cur, RoundMode::CAST_NONE, static_cast<int32_t>(in_cnt));
            Cast(f2, h_cur, RoundMode::CAST_NONE, static_cast<int32_t>(in_cnt));
            PipeBarrier<PIPE_V>();
            Add(f1, f1, f2, static_cast<int32_t>(in_cnt));
            PipeBarrier<PIPE_V>();
            Cast(x_cur, f1, RoundMode::CAST_RINT, static_cast<int32_t>(in_cnt));
            PipeBarrier<PIPE_V>();
        }
        DupHoriz16(y_cur, x_cur, W_crop);
        SetFlag<HardEvent::V_MTE2>(in_ev);

        SetFlag<HardEvent::V_MTE3>(out_ev);
        WaitFlag<HardEvent::V_MTE3>(out_ev);
        const uint64_t dc = static_cast<uint64_t>(r / H);
        const uint64_t hr = static_cast<uint64_t>(r % H);
        const uint64_t o0 = (dc * static_cast<uint64_t>(2 * H) + (2u * hr)) * static_cast<uint64_t>(out_cnt);
        const uint64_t o1 = o0 + static_cast<uint64_t>(out_cnt);
        DataCopy(out_gm[o0], y_cur, out_cnt);
        DataCopy(out_gm[o1], y_cur, out_cnt);
        SetFlag<HardEvent::MTE3_V>(out_ev);
    }

    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void NdcTiUpsample2xImpl(
    GM_ADDR x_addr,
    GM_ADDR out_addr,
    int32_t D,
    int32_t C1_out,
    int32_t H,
    int32_t W,
    int32_t cores)
{
    const int32_t core_id = static_cast<int32_t>(GetBlockIdx());
    const int32_t C1_in = C1_out * 2;
    const int64_t n_rows = static_cast<int64_t>(D) * static_cast<int64_t>(C1_in) * static_cast<int64_t>(H);
    if (core_id >= cores || n_rows <= 0 || W <= 0) {
        return;
    }

    constexpr int32_t kMaxW = 256;
    constexpr int32_t kMaxInElems = kMaxW * 16;
    constexpr int32_t kMaxOutElems = kMaxW * 2 * 16;

    TPipe pipe;
    TBuf<QuePosition::VECCALC> x_buf, y_buf;
    pipe.InitBuffer(x_buf, static_cast<uint32_t>(2 * kMaxInElems * sizeof(bfloat16_t)));
    pipe.InitBuffer(y_buf, static_cast<uint32_t>(2 * kMaxOutElems * sizeof(bfloat16_t)));
    auto x_ub = x_buf.Get<bfloat16_t>();
    auto y_ub = y_buf.Get<bfloat16_t>();

    auto x_gm = GlobalPtr<bfloat16_t>(x_addr);
    auto out_gm = GlobalPtr<bfloat16_t>(out_addr);

    const int64_t r_start = (n_rows * core_id) / cores;
    const int64_t r_end = (n_rows * (core_id + 1)) / cores;
    if (r_start >= r_end) {
        return;
    }

    const uint32_t in_cnt = static_cast<uint32_t>(W * 16);
    const uint32_t out_cnt = static_cast<uint32_t>(W * 2 * 16);

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID3);

    {
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        DataCopy(x_ub[0], x_gm[static_cast<uint64_t>(r_start) * static_cast<uint64_t>(in_cnt)], in_cnt);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }

    for (int64_t r = r_start; r < r_end; ++r) {
        const int32_t bank = static_cast<int32_t>((r - r_start) & 1);
        const event_t in_ev = (bank == 0) ? EVENT_ID0 : EVENT_ID1;
        const event_t out_ev = (bank == 0) ? EVENT_ID2 : EVENT_ID3;

        if (r + 1 < r_end) {
            const int32_t nb = 1 - bank;
            const event_t nev = (nb == 0) ? EVENT_ID0 : EVENT_ID1;
            WaitFlag<HardEvent::V_MTE2>(nev);
            DataCopy(x_ub[nb * kMaxInElems], x_gm[static_cast<uint64_t>(r + 1) * static_cast<uint64_t>(in_cnt)], in_cnt);
            SetFlag<HardEvent::MTE2_V>(nev);
        }

        WaitFlag<HardEvent::MTE2_V>(in_ev);
        WaitFlag<HardEvent::MTE3_V>(out_ev);
        auto x_cur = x_ub[bank * kMaxInElems];
        auto y_cur = y_ub[bank * kMaxOutElems];
        DupHoriz16(y_cur, x_cur, W);
        SetFlag<HardEvent::V_MTE2>(in_ev);

        SetFlag<HardEvent::V_MTE3>(out_ev);
        WaitFlag<HardEvent::V_MTE3>(out_ev);
        const int64_t plane = r / H;
        const int64_t hr = r % H;
        const int64_t d = plane / C1_in;
        const int64_t c_in = plane % C1_in;
        const int64_t half = c_in / C1_out; // 0 or 1
        const int64_t c_out = c_in % C1_out;
        const int64_t d_out = 2 * d + half;
        const uint64_t dc_out = static_cast<uint64_t>(d_out * C1_out + c_out);
        const uint64_t o0 = (dc_out * static_cast<uint64_t>(2 * H) + static_cast<uint64_t>(2 * hr)) * static_cast<uint64_t>(out_cnt);
        const uint64_t o1 = o0 + static_cast<uint64_t>(out_cnt);
        DataCopy(out_gm[o0], y_cur, out_cnt);
        DataCopy(out_gm[o1], y_cur, out_cnt);
        SetFlag<HardEvent::MTE3_V>(out_ev);
    }

    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void NdcAddInplaceImpl(
    GM_ADDR x_addr,
    GM_ADDR h_addr,
    int64_t total_elems,
    int32_t cores)
{
    const int32_t core_id = static_cast<int32_t>(GetBlockIdx());
    if (core_id >= cores || total_elems <= 0) {
        return;
    }
    const int64_t chunks16 = total_elems / 16;
    const int64_t p0 = (chunks16 * core_id) / cores;
    const int64_t p1 = (chunks16 * (core_id + 1)) / cores;
    const int64_t start = p0 * 16;
    const int64_t end = p1 * 16;
    if (start >= end) {
        return;
    }

    constexpr int32_t kChunk = 8192; // 16 KiB BF16, 32 KiB FP32
    TPipe pipe;
    TBuf<QuePosition::VECCALC> xb, hb, yb, f1b, f2b;
    pipe.InitBuffer(xb, static_cast<uint32_t>(2 * kChunk * sizeof(bfloat16_t)));
    pipe.InitBuffer(hb, static_cast<uint32_t>(2 * kChunk * sizeof(bfloat16_t)));
    pipe.InitBuffer(yb, static_cast<uint32_t>(2 * kChunk * sizeof(bfloat16_t)));
    pipe.InitBuffer(f1b, static_cast<uint32_t>(kChunk * sizeof(float)));
    pipe.InitBuffer(f2b, static_cast<uint32_t>(kChunk * sizeof(float)));
    auto x_ub = xb.Get<bfloat16_t>();
    auto h_ub = hb.Get<bfloat16_t>();
    auto y_ub = yb.Get<bfloat16_t>();
    auto f1 = f1b.Get<float>();
    auto f2 = f2b.Get<float>();

    auto x_gm = GlobalPtr<bfloat16_t>(x_addr);
    auto h_gm = GlobalPtr<bfloat16_t>(h_addr);

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID3);

    int32_t bank = 0;
    for (int64_t off = start; off < end; off += kChunk) {
        const int32_t m = static_cast<int32_t>(MinI64(static_cast<int64_t>(kChunk), end - off));
        const event_t in_ev = (bank == 0) ? EVENT_ID0 : EVENT_ID1;
        const event_t out_ev = (bank == 0) ? EVENT_ID2 : EVENT_ID3;
        WaitFlag<HardEvent::V_MTE2>(in_ev);
        DataCopy(x_ub[bank * kChunk], x_gm[static_cast<uint64_t>(off)], static_cast<uint32_t>(m));
        DataCopy(h_ub[bank * kChunk], h_gm[static_cast<uint64_t>(off)], static_cast<uint32_t>(m));
        SetFlag<HardEvent::MTE2_V>(in_ev);

        WaitFlag<HardEvent::MTE2_V>(in_ev);
        WaitFlag<HardEvent::MTE3_V>(out_ev);
        Cast(f1, x_ub[bank * kChunk], RoundMode::CAST_NONE, m);
        Cast(f2, h_ub[bank * kChunk], RoundMode::CAST_NONE, m);
        PipeBarrier<PIPE_V>();
        Add(f1, f1, f2, m);
        PipeBarrier<PIPE_V>();
        Cast(y_ub[bank * kChunk], f1, RoundMode::CAST_RINT, m);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(in_ev);

        SetFlag<HardEvent::V_MTE3>(out_ev);
        WaitFlag<HardEvent::V_MTE3>(out_ev);
        DataCopy(x_gm[static_cast<uint64_t>(off)], y_ub[bank * kChunk], static_cast<uint32_t>(m));
        SetFlag<HardEvent::MTE3_V>(out_ev);
        bank = 1 - bank;
    }

    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void NdcTpadCacheImpl(
    GM_ADDR x_addr,
    GM_ADDR cache_in_addr,
    GM_ADDR out_addr,
    GM_ADDR cache_out_addr,
    int32_t D,
    int32_t frame_elems,
    int32_t pad_t_left,
    int32_t ct_in,
    int32_t ct_out,
    int32_t cores)
{
    const int32_t core_id = static_cast<int32_t>(GetBlockIdx());
    if (core_id >= cores || D < 0 || (D + pad_t_left) <= 0 || frame_elems <= 0) {
        return;
    }

    constexpr int32_t kChunk = 16384; // 32 KiB x2 = 64 KiB UB
    TPipe pipe;
    TBuf<QuePosition::VECCALC> b0_buf, b1_buf;
    pipe.InitBuffer(b0_buf, static_cast<uint32_t>(kChunk * sizeof(bfloat16_t)));
    pipe.InitBuffer(b1_buf, static_cast<uint32_t>(kChunk * sizeof(bfloat16_t)));
    auto b0 = b0_buf.Get<bfloat16_t>();
    auto b1 = b1_buf.Get<bfloat16_t>();

    auto x_gm = GlobalPtr<bfloat16_t>(x_addr);
    auto ci_gm = GlobalPtr<bfloat16_t>(cache_in_addr);
    auto out_gm = GlobalPtr<bfloat16_t>(out_addr);
    auto co_gm = GlobalPtr<bfloat16_t>(cache_out_addr);

    const int32_t D_out = D + pad_t_left;
    const int32_t cache_start_d = D_out - ct_out;
    const int32_t copy_ct = (ct_in < pad_t_left) ? ct_in : pad_t_left;
    const int32_t zero_frames = pad_t_left - copy_ct;
    const int32_t src_base_frame = (ct_in > pad_t_left) ? (ct_in - pad_t_left) : 0;

    const int64_t chunks16 = static_cast<int64_t>(frame_elems) / 16;
    const int64_t my_p0 = (chunks16 * core_id) / cores;
    const int64_t my_p1 = (chunks16 * (core_id + 1)) / cores;
    const int64_t my_off = my_p0 * 16;
    const int64_t my_len = (my_p1 - my_p0) * 16;

    for (int32_t df = 0; df < D_out; ++df) {
        const uint64_t dst_off = static_cast<uint64_t>(df) * static_cast<uint64_t>(frame_elems) + static_cast<uint64_t>(my_off);
        const bool write_co = (ct_out > 0 && df >= cache_start_d);
        const uint64_t co_off = write_co
            ? static_cast<uint64_t>(df - cache_start_d) * static_cast<uint64_t>(frame_elems) + static_cast<uint64_t>(my_off)
            : 0u;
        if (df < zero_frames) {
            CopyFramesSlice(out_gm, dst_off, ci_gm, 0u, my_len, b0, b1, kChunk, true, write_co, co_gm, co_off);
        } else if (df < pad_t_left) {
            const int32_t sf = src_base_frame + (df - zero_frames);
            const uint64_t src_off = static_cast<uint64_t>(sf) * static_cast<uint64_t>(frame_elems) + static_cast<uint64_t>(my_off);
            CopyFramesSlice(out_gm, dst_off, ci_gm, src_off, my_len, b0, b1, kChunk, false, write_co, co_gm, co_off);
        } else {
            const int32_t sf = df - pad_t_left;
            const uint64_t src_off = static_cast<uint64_t>(sf) * static_cast<uint64_t>(frame_elems) + static_cast<uint64_t>(my_off);
            CopyFramesSlice(out_gm, dst_off, x_gm, src_off, my_len, b0, b1, kChunk, false, write_co, co_gm, co_off);
        }
    }
}

__aicore__ inline void NdcRgbCropU8Impl(
    GM_ADDR dec_addr,
    GM_ADDR out_addr,
    int32_t TH,
    int32_t W_in,
    int32_t W_out,
    int32_t w_start,
    int32_t cores)
{
    const int32_t core_id = static_cast<int32_t>(GetBlockIdx());
    if (core_id >= cores || TH <= 0 || W_out <= 0) {
        return;
    }

    const int32_t r_start = static_cast<int32_t>((static_cast<int64_t>(TH) * core_id) / cores);
    const int32_t r_end = static_cast<int32_t>((static_cast<int64_t>(TH) * (core_id + 1)) / cores);
    if (r_start >= r_end) {
        return;
    }

    constexpr int32_t kMaxW = 512; // W_out <= 448
    constexpr int32_t kMaxInElems = kMaxW * 16;     // 8192 BF16 = 16 KiB
    constexpr int32_t kMaxOutBytes = kMaxW * 3 + 64; // <= 1600 B

    TPipe pipe;
    TBuf<QuePosition::VECCALC> in_buf, f_buf, i_buf, out_buf;
    pipe.InitBuffer(in_buf, static_cast<uint32_t>(2 * kMaxInElems * sizeof(bfloat16_t)));
    pipe.InitBuffer(f_buf, static_cast<uint32_t>(kMaxInElems * sizeof(float)));
    pipe.InitBuffer(i_buf, static_cast<uint32_t>(kMaxInElems * sizeof(int32_t)));
    pipe.InitBuffer(out_buf, static_cast<uint32_t>(2 * kMaxOutBytes));

    auto in_ub = in_buf.Get<bfloat16_t>();
    auto f_ub = f_buf.Get<float>();
    auto i_ub = i_buf.Get<int32_t>();
    auto out_ub = out_buf.Get<uint8_t>();

    auto dec_gm = GlobalPtr<bfloat16_t>(dec_addr);
    auto out_gm = GlobalPtr<uint8_t>(out_addr);

    const uint32_t in_cnt = static_cast<uint32_t>(W_out * 16);
    const int32_t out_bytes = W_out * 3;
    const bool aligned_32 = ((out_bytes & 31) == 0);

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID2);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID3);

    {
        const uint64_t in_off = (static_cast<uint64_t>(r_start) * static_cast<uint64_t>(W_in) + static_cast<uint64_t>(w_start)) * 16u;
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        DataCopy(in_ub[0], dec_gm[in_off], in_cnt);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }

    for (int32_t r = r_start; r < r_end; ++r) {
        const int32_t bank = (r - r_start) & 1;
        const event_t in_ev = (bank == 0) ? EVENT_ID0 : EVENT_ID1;
        const event_t out_ev = (bank == 0) ? EVENT_ID2 : EVENT_ID3;

        if (r + 1 < r_end) {
            const int32_t nb = 1 - bank;
            const event_t nev = (nb == 0) ? EVENT_ID0 : EVENT_ID1;
            const uint64_t nin_off = (static_cast<uint64_t>(r + 1) * static_cast<uint64_t>(W_in) + static_cast<uint64_t>(w_start)) * 16u;
            WaitFlag<HardEvent::V_MTE2>(nev);
            DataCopy(in_ub[nb * kMaxInElems], dec_gm[nin_off], in_cnt);
            SetFlag<HardEvent::MTE2_V>(nev);
        }

        WaitFlag<HardEvent::MTE2_V>(in_ev);
        auto x_cur = in_ub[bank * kMaxInElems];
        // Exact PyTorch BF16 chain: clamp(-1,1) -> add(1) -> bf16 -> mul(127.5) -> bf16 -> round_to_even -> int32
        Cast(f_ub, x_cur, RoundMode::CAST_NONE, static_cast<int32_t>(in_cnt));
        PipeBarrier<PIPE_V>();
        Maxs(f_ub, f_ub, -1.0f, static_cast<int32_t>(in_cnt));
        PipeBarrier<PIPE_V>();
        Mins(f_ub, f_ub, 1.0f, static_cast<int32_t>(in_cnt));
        PipeBarrier<PIPE_V>();
        Adds(f_ub, f_ub, 1.0f, static_cast<int32_t>(in_cnt));
        PipeBarrier<PIPE_V>();
        Cast(x_cur, f_ub, RoundMode::CAST_RINT, static_cast<int32_t>(in_cnt));
        PipeBarrier<PIPE_V>();
        Cast(f_ub, x_cur, RoundMode::CAST_NONE, static_cast<int32_t>(in_cnt));
        PipeBarrier<PIPE_V>();
        Muls(f_ub, f_ub, 127.5f, static_cast<int32_t>(in_cnt));
        PipeBarrier<PIPE_V>();
        Cast(x_cur, f_ub, RoundMode::CAST_RINT, static_cast<int32_t>(in_cnt));
        PipeBarrier<PIPE_V>();
        Cast(f_ub, x_cur, RoundMode::CAST_NONE, static_cast<int32_t>(in_cnt));
        PipeBarrier<PIPE_V>();
        Cast(i_ub, f_ub, RoundMode::CAST_RINT, static_cast<int32_t>(in_cnt));
        SetFlag<HardEvent::V_MTE2>(in_ev);
        SetFlag<HardEvent::V_S>(EVENT_ID4);

        WaitFlag<HardEvent::V_S>(EVENT_ID4);
        WaitFlag<HardEvent::MTE3_S>(out_ev);
        auto o_cur = out_ub[bank * kMaxOutBytes];
        for (int32_t w = 0; w < W_out; ++w) {
            const int32_t base = w * 16;
            const int32_t d = w * 3;
            o_cur.SetValue(d + 0, static_cast<uint8_t>(i_ub.GetValue(base + 0)));
            o_cur.SetValue(d + 1, static_cast<uint8_t>(i_ub.GetValue(base + 1)));
            o_cur.SetValue(d + 2, static_cast<uint8_t>(i_ub.GetValue(base + 2)));
        }
        SetFlag<HardEvent::S_MTE3>(out_ev);
        WaitFlag<HardEvent::S_MTE3>(out_ev);

        const uint64_t dst_off = static_cast<uint64_t>(r) * static_cast<uint64_t>(out_bytes);
        if (aligned_32) {
            DataCopy(out_gm[dst_off], o_cur, static_cast<uint32_t>(out_bytes));
        } else {
            DataCopyExtParams ext{1u, static_cast<uint32_t>(out_bytes), 0u, 0u, 0u};
            DataCopyPad(out_gm[dst_off], o_cur, ext);
        }
        SetFlag<HardEvent::MTE3_S>(out_ev);
    }

    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID3);
    PipeBarrier<PIPE_ALL>();
}

#endif // __DAV_C220_VEC__

} // namespace

// --- Global Kernel Entry Points ---

#if defined(__DAV_C220_VEC__)
#define V51A_CALL_RMS(C1_V, BP_V, HA_V, WS_V, DS_V) \
    NdcRmsNormImpl<C1_V, BP_V, HA_V, WS_V, DS_V>(x, h, g, out, sum_out, ci, co, D, HW, pad_t_left, ct_in, ct_out, scale, cores)
#else
#define V51A_CALL_RMS(C1_V, BP_V, HA_V, WS_V, DS_V) \
    do { (void)x; (void)h; (void)g; (void)out; (void)sum_out; (void)ci; (void)co; \
         (void)D; (void)HW; (void)pad_t_left; (void)ct_in; (void)ct_out; (void)scale; (void)cores; } while (0)
#endif

#define V51A_RMS_ENTRY(NAME, C1_V, BP_V, HA_V, WS_V, DS_V) \
extern "C" __global__ __aicore__ void NAME( \
    GM_ADDR x, GM_ADDR h, GM_ADDR g, GM_ADDR out, GM_ADDR sum_out, GM_ADDR ci, GM_ADDR co, \
    int32_t D, int32_t HW, int32_t pad_t_left, int32_t ct_in, int32_t ct_out, float scale, int32_t cores) \
{ \
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY); \
    V51A_CALL_RMS(C1_V, BP_V, HA_V, WS_V, DS_V); \
}

// C=96 (C1=6, BP=64)
V51A_RMS_ENTRY(v51a_rms_c96_silu,         6, 64, false, false, true)
V51A_RMS_ENTRY(v51a_rms_c96_add_wsum,     6, 64, true,  true,  true)
V51A_RMS_ENTRY(v51a_rms_c96_add_nowsum,   6, 64, true,  false, true)
V51A_RMS_ENTRY(v51a_rms_c96_nosilu,       6, 64, false, false, false)

// C=192 (C1=12, BP=32)
V51A_RMS_ENTRY(v51a_rms_c192_silu,       12, 32, false, false, true)
V51A_RMS_ENTRY(v51a_rms_c192_add_wsum,   12, 32, true,  true,  true)
V51A_RMS_ENTRY(v51a_rms_c192_add_nowsum, 12, 32, true,  false, true)
V51A_RMS_ENTRY(v51a_rms_c192_nosilu,     12, 32, false, false, false)

// C=384 (C1=24, BP=16)
V51A_RMS_ENTRY(v51a_rms_c384_silu,       24, 16, false, false, true)
V51A_RMS_ENTRY(v51a_rms_c384_add_wsum,   24, 16, true,  true,  true)
V51A_RMS_ENTRY(v51a_rms_c384_add_nowsum, 24, 16, true,  false, true)
V51A_RMS_ENTRY(v51a_rms_c384_nosilu,     24, 16, false, false, false)

extern "C" __global__ __aicore__ void v51a_up2x_crop_noadd_kernel(
    GM_ADDR x, GM_ADDR h, GM_ADDR out,
    int32_t D, int32_t C1, int32_t H, int32_t W_in, int32_t W_crop, int32_t w_start, int32_t cores)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__DAV_C220_VEC__)
    NdcUpsample2xCropImpl<false>(x, h, out, D, C1, H, W_in, W_crop, w_start, cores);
#endif
}

extern "C" __global__ __aicore__ void v51a_up2x_crop_add_kernel(
    GM_ADDR x, GM_ADDR h, GM_ADDR out,
    int32_t D, int32_t C1, int32_t H, int32_t W_in, int32_t W_crop, int32_t w_start, int32_t cores)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__DAV_C220_VEC__)
    NdcUpsample2xCropImpl<true>(x, h, out, D, C1, H, W_in, W_crop, w_start, cores);
#endif
}

extern "C" __global__ __aicore__ void v51a_ti_up2x_kernel(
    GM_ADDR x, GM_ADDR out,
    int32_t D, int32_t C1_out, int32_t H, int32_t W, int32_t cores)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__DAV_C220_VEC__)
    NdcTiUpsample2xImpl(x, out, D, C1_out, H, W, cores);
#endif
}

extern "C" __global__ __aicore__ void v51a_add_inplace_kernel(
    GM_ADDR x, GM_ADDR h, int64_t total_elems, int32_t cores)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__DAV_C220_VEC__)
    NdcAddInplaceImpl(x, h, total_elems, cores);
#endif
}

extern "C" __global__ __aicore__ void v51a_tpad_cache_kernel(
    GM_ADDR x, GM_ADDR ci, GM_ADDR out, GM_ADDR co,
    int32_t D, int32_t frame_elems, int32_t pad_t_left, int32_t ct_in, int32_t ct_out, int32_t cores)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__DAV_C220_VEC__)
    NdcTpadCacheImpl(x, ci, out, co, D, frame_elems, pad_t_left, ct_in, ct_out, cores);
#endif
}

extern "C" __global__ __aicore__ void v51a_rgb_crop_u8_kernel(
    GM_ADDR dec, GM_ADDR out, int32_t TH, int32_t W_in, int32_t W_out, int32_t w_start, int32_t cores)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__DAV_C220_VEC__)
    NdcRgbCropU8Impl(dec, out, TH, W_in, W_out, w_start, cores);
#endif
}

extern "C" void launch_v51a_ndc_rmsnorm(
    void* stream,
    const void* x_bf16,
    const void* h_bf16,
    const void* gamma_bf16,
    void* out_bf16,
    void* sum_out_bf16,
    const void* cache_in_bf16,
    void* cache_out_bf16,
    int32_t C1,
    int32_t D,
    int32_t HW,
    int32_t pad_t_left,
    int32_t ct_in,
    int32_t ct_out,
    float scale,
    int32_t flags,
    int32_t vec_cores)
{
    auto* px = reinterpret_cast<uint8_t*>(const_cast<void*>(x_bf16));
    auto* ph = reinterpret_cast<uint8_t*>(const_cast<void*>(h_bf16));
    auto* pg = reinterpret_cast<uint8_t*>(const_cast<void*>(gamma_bf16));
    auto* po = reinterpret_cast<uint8_t*>(out_bf16);
    auto* ps = reinterpret_cast<uint8_t*>(sum_out_bf16);
    auto* pci = reinterpret_cast<uint8_t*>(const_cast<void*>(cache_in_bf16));
    auto* pco = reinterpret_cast<uint8_t*>(cache_out_bf16);

    const bool has_add = (flags & 1) != 0;
    const bool write_sum = (flags & 2) != 0;
    const bool do_silu = (flags & 4) != 0;

#define DISPATCH_C1(C1_VAL, PFX) \
    if (C1 == C1_VAL) { \
        if (has_add && write_sum && do_silu) { \
            PFX##_add_wsum<<<vec_cores, nullptr, stream>>>(px, ph, pg, po, ps, pci, pco, D, HW, pad_t_left, ct_in, ct_out, scale, vec_cores); \
        } else if (has_add && !write_sum && do_silu) { \
            PFX##_add_nowsum<<<vec_cores, nullptr, stream>>>(px, ph, pg, po, ps, pci, pco, D, HW, pad_t_left, ct_in, ct_out, scale, vec_cores); \
        } else if (!has_add && do_silu) { \
            PFX##_silu<<<vec_cores, nullptr, stream>>>(px, ph, pg, po, ps, pci, pco, D, HW, pad_t_left, ct_in, ct_out, scale, vec_cores); \
        } else { \
            PFX##_nosilu<<<vec_cores, nullptr, stream>>>(px, ph, pg, po, ps, pci, pco, D, HW, pad_t_left, ct_in, ct_out, scale, vec_cores); \
        } \
        return; \
    }

    DISPATCH_C1(6, v51a_rms_c96)
    DISPATCH_C1(12, v51a_rms_c192)
    DISPATCH_C1(24, v51a_rms_c384)
#undef DISPATCH_C1
}

extern "C" void launch_v51a_ndc_upsample2x_crop(
    void* stream,
    const void* x_bf16,
    const void* h_bf16,
    void* out_bf16,
    int32_t D,
    int32_t C1,
    int32_t H,
    int32_t W_in,
    int32_t W_crop,
    int32_t w_start,
    int32_t has_add,
    int32_t vec_cores)
{
    auto* px = reinterpret_cast<uint8_t*>(const_cast<void*>(x_bf16));
    auto* ph = reinterpret_cast<uint8_t*>(const_cast<void*>(h_bf16));
    auto* po = reinterpret_cast<uint8_t*>(out_bf16);
    if (has_add) {
        v51a_up2x_crop_add_kernel<<<vec_cores, nullptr, stream>>>(px, ph, po, D, C1, H, W_in, W_crop, w_start, vec_cores);
    } else {
        v51a_up2x_crop_noadd_kernel<<<vec_cores, nullptr, stream>>>(px, ph, po, D, C1, H, W_in, W_crop, w_start, vec_cores);
    }
}

extern "C" void launch_v51a_ndc_ti_upsample2x(
    void* stream,
    const void* x_bf16,
    void* out_bf16,
    int32_t D,
    int32_t C1_out,
    int32_t H,
    int32_t W,
    int32_t vec_cores)
{
    v51a_ti_up2x_kernel<<<vec_cores, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(const_cast<void*>(x_bf16)),
        reinterpret_cast<uint8_t*>(out_bf16),
        D, C1_out, H, W, vec_cores);
}

extern "C" void launch_v51a_ndc_add_inplace(
    void* stream,
    void* x_bf16,
    const void* h_bf16,
    int64_t total_elems,
    int32_t vec_cores)
{
    v51a_add_inplace_kernel<<<vec_cores, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x_bf16),
        reinterpret_cast<uint8_t*>(const_cast<void*>(h_bf16)),
        total_elems, vec_cores);
}

extern "C" void launch_v51a_ndc_tpad_cache(
    void* stream,
    const void* x_bf16,
    const void* cache_in_bf16,
    void* out_bf16,
    void* cache_out_bf16,
    int32_t D,
    int32_t frame_elems,
    int32_t pad_t_left,
    int32_t ct_in,
    int32_t ct_out,
    int32_t vec_cores)
{
    v51a_tpad_cache_kernel<<<vec_cores, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(const_cast<void*>(x_bf16)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(cache_in_bf16)),
        reinterpret_cast<uint8_t*>(out_bf16),
        reinterpret_cast<uint8_t*>(cache_out_bf16),
        D, frame_elems, pad_t_left, ct_in, ct_out, vec_cores);
}

extern "C" void launch_v51a_ndc_rgb_crop_u8(
    void* stream,
    const void* dec_ndc_bf16,
    void* out_u8_nhwc,
    int32_t TH,
    int32_t W_in,
    int32_t W_out,
    int32_t w_start,
    int32_t vec_cores)
{
    v51a_rgb_crop_u8_kernel<<<vec_cores, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(const_cast<void*>(dec_ndc_bf16)),
        reinterpret_cast<uint8_t*>(out_u8_nhwc),
        TH, W_in, W_out, w_start, vec_cores);
}
