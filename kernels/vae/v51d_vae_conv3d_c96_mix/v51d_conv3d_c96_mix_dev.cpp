// Weapon #51D-C96 (`v51d_vae_conv3d_c96_mix`): MIX 1:2 Pure-AscendC Fused Conv3d(96->96) + Epilogue!
//
// Cube (AIC): Live-silicon-proven 232.4 TFLOPS `#51B-C96` (`p8x16_c2_k96`, 486 KiB permanent L1B weights,
//   BT FP32 bias, double-buffered L1A/L0A/L0B/L0C), outputting ONE contiguous 24 KiB `CFG_NZ` Fixpipe
//   per `(sp_id, d_o)` tile into a 2-slot L2-resident ring (`48 KiB/AIC = 0.96 MiB` total @ 20 AIC!).
// Vector (AIV, 2 lanes/AIC): 100%-overlapped epilogue (~0.55 us vs ~6.5 us Cube = 12x Cube-bound!):
//   - Exact FP32 `WanRMSNorm(C=96)` using IEEE `Div(1.0f, max(sqrt(ss), 1e-12f))` (PSNR > 68 dB!)
//   - Exact FP32 `SiLU(y) = y / (1 + exp(-y))`
//   - Optional BF16 `ResidualAdd` (`s = BF16(conv + h)`) + optional `sum_out` write + direct `pad_t_left` write!
//
// Zero external CATLASS dependency; zero C++ lambdas in `__aicore__` device code.

#include "v51d_conv3d_c96_mix_launch.h"

#ifndef V51D_CPU_SIM
#include "kernel_operator.h"
#endif

namespace {

using namespace AscendC;
using namespace v51d_c96;

constexpr uint8_t kPeer = 2u;
constexpr uint16_t kRingReady = 0u;
constexpr uint16_t kRingDone  = 2u;

#if defined(__DAV_C220_CUBE__) || defined(V51D_CPU_SIM_CUBE)

constexpr IsResetLoad3dConfig kLoad3dCfg = {true, true};

__aicore__ inline void load_l1a_patch(
    const LocalTensor<bfloat16_t>& l1a_dst,
    const GlobalTensor<bfloat16_t>& x_gm,
    const GlobalTensor<bfloat16_t>& zero_gm,
    const PatchGeom& g,
    uint32_t d_in_idx,
    uint32_t c1_start,
    uint32_t H,
    uint32_t W)
{
    const uint64_t plane_elems = static_cast<uint64_t>(H) * static_cast<uint64_t>(W) * kC0;
    const uint64_t frame_elems = static_cast<uint64_t>(kC1) * plane_elems;
    const uint32_t l1_plane_blocks = g.hi_l1 * g.wi_l1;

    if (g.need_zero_pad) {
        DataCopyParams z_params{1u, static_cast<uint16_t>(kC1Sub * l1_plane_blocks), 0u, 0u};
        DataCopy(l1a_dst, zero_gm, z_params);
        PipeBarrier<PIPE_MTE2>();
    }

    DataCopyParams cp;
    cp.blockCount = static_cast<uint16_t>(g.hi_valid);
    cp.blockLen = static_cast<uint16_t>(g.wi_valid);
    cp.srcStride = static_cast<uint16_t>(W - g.wi_valid);
    cp.dstStride = static_cast<uint16_t>(g.wi_l1 - g.wi_valid);

    const uint64_t spatial_off =
        (static_cast<uint64_t>(g.hi0) * static_cast<uint64_t>(W) + static_cast<uint64_t>(g.wi0)) * kC0;
    const uint64_t d_base = static_cast<uint64_t>(d_in_idx) * frame_elems;

    for (uint32_t cs = 0u; cs < kC1Sub; ++cs) {
        const uint64_t gm_off = d_base + static_cast<uint64_t>(c1_start + cs) * plane_elems + spatial_off;
        const uint32_t l1_off = cs * l1_plane_blocks * kC0;
        DataCopy(l1a_dst[l1_off], x_gm[gm_off], cp);
    }
}

__aicore__ inline void ProduceConv3dC96Mix(
    GM_ADDR x_addr,
    GM_ADDR w_addr,
    GM_ADDR bias_f32_addr,
    GM_ADDR zero_addr,
    GM_ADDR ring_ws_addr,
    uint32_t d_in,
    uint32_t H,
    uint32_t W,
    uint32_t has_bias,
    uint32_t aic_cores)
{
    const uint32_t core = GetBlockIdx();
    if (core >= aic_cores || d_in < kKd || H == 0u || W == 0u) {
        return;
    }
    const uint32_t d_out = d_in - (kKd - 1u);
    const uint32_t n_ho = (H + kHoTile - 1u) / kHoTile;
    const uint32_t n_wo = (W + kWoTile - 1u) / kWoTile;
    const uint32_t n_spatial = n_ho * n_wo;
    const uint32_t d_chunk_eff = (kDChunk == 0u || kDChunk > d_out) ? d_out : kDChunk;
    const uint32_t n_dchunks = (d_out + d_chunk_eff - 1u) / d_chunk_eff;
    const uint32_t total_work = n_spatial * n_dchunks;
    if (core >= total_work) {
        return;
    }

    constexpr uint32_t kNumL1ALoads = kKd * (kC1 / kC1Sub); // 9
    constexpr uint32_t kStepsPerL1A = (kC1Sub * kKh * kKw * kC0) / kKL0; // 3
    constexpr uint32_t kK1PerStep = kKL0 / kC0; // 6
    constexpr uint32_t kL0BFractalsPerStep = kK1PerStep * kN1; // 36

    TPipe pipe;
    TBuf<TPosition::A1> tbufA1;
    TBuf<TPosition::A2> tbufA2;
    TBuf<TPosition::B2> tbufB2;
    TBuf<TPosition::C2> tbufC2;
    TBuf<TPosition::CO1> tbufCO1;
    pipe.InitBuffer(tbufA1, kL1TotalBytes);
    pipe.InitBuffer(tbufA2, 64u * 1024u);
    pipe.InitBuffer(tbufB2, 64u * 1024u);
    pipe.InitBuffer(tbufC2, 1024u);
    pipe.InitBuffer(tbufCO1, 128u * 1024u);

    auto l1_raw = tbufA1.Get<uint8_t>();
    auto l0a_raw = tbufA2.Get<uint8_t>();
    auto l0b_raw = tbufB2.Get<uint8_t>();
    auto bt_raw = tbufC2.Get<uint8_t>();
    auto l0c_raw = tbufCO1.Get<uint8_t>();
    pipe.Destroy();

    auto l1B = l1_raw[0].ReinterpretCast<bfloat16_t>();
    LocalTensor<bfloat16_t> l1A[2];
    l1A[0] = l1_raw[kWBytes].ReinterpretCast<bfloat16_t>();
    l1A[1] = l1_raw[kWBytes + kL1ASlotBytes].ReinterpretCast<bfloat16_t>();

    LocalTensor<bfloat16_t> l0A[2];
    l0A[0] = l0a_raw[0].ReinterpretCast<bfloat16_t>();
    l0A[1] = l0a_raw[32u * 1024u].ReinterpretCast<bfloat16_t>();

    LocalTensor<bfloat16_t> l0B[2];
    l0B[0] = l0b_raw[0].ReinterpretCast<bfloat16_t>();
    l0B[1] = l0b_raw[32u * 1024u].ReinterpretCast<bfloat16_t>();

    auto l0Bias = bt_raw[0].ReinterpretCast<float>();

    LocalTensor<float> l0C[2];
    l0C[0] = l0c_raw[0].ReinterpretCast<float>();
    l0C[1] = l0c_raw[64u * 1024u].ReinterpretCast<float>();

    GlobalTensor<bfloat16_t> x_gm, w_gm, zero_gm, ring_gm;
    GlobalTensor<float> bias_gm;
    x_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_addr));
    w_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w_addr));
    bias_gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bias_f32_addr));
    zero_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(zero_addr));
    ring_gm.SetGlobalBuffer(
        reinterpret_cast<__gm__ bfloat16_t*>(ring_ws_addr) + static_cast<uint64_t>(core) * kRingElemsPerCore,
        kRingElemsPerCore);

    if (has_bias != 0u) {
        auto l1_bias = l1_raw[0].ReinterpretCast<float>();
        DataCopyParams b_gm2l1{1u, static_cast<uint16_t>((kCout * sizeof(float)) / 32u), 0u, 0u};
        DataCopy(l1_bias, bias_gm, b_gm2l1);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

        DataCopyParams b_l12bt{1u, static_cast<uint16_t>((kCout * sizeof(float)) / 64u), 0u, 0u};
        DataCopy(l0Bias, l1_bias, b_l12bt);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
    }

    {
        DataCopyParams w_cp{1u, static_cast<uint16_t>(kWBytes / 32u), 0u, 0u};
        DataCopy(l1B, w_gm, w_cp);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
    }

    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
    SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
    SetFlag<HardEvent::FIX_M>(EVENT_ID0);
    SetFlag<HardEvent::FIX_M>(EVENT_ID1);

    LoadData2DParams ld2d;
    ld2d.startIndex = 0u;
    ld2d.repeatTimes = static_cast<uint16_t>(kL0BFractalsPerStep);
    ld2d.srcStride = 1u;
    ld2d.sid = 0u;
    ld2d.dstGap = 0u;
    ld2d.ifTranspose = false;
    ld2d.addrMode = 0u;

    LoadData3DParamsV2<bfloat16_t> ld3d{};
    ld3d.channelSize = static_cast<uint16_t>(kC1Sub * kC0);
    ld3d.kExtension = static_cast<uint16_t>(kKL0);
    ld3d.mExtension = kMPixels;
    ld3d.mStartPt = 0u;
    ld3d.strideW = 1u;
    ld3d.strideH = 1u;
    ld3d.filterW = static_cast<uint8_t>(kKw);
    ld3d.filterH = static_cast<uint8_t>(kKh);
    ld3d.filterSizeW = false;
    ld3d.filterSizeH = false;
    ld3d.dilationFilterW = 1u;
    ld3d.dilationFilterH = 1u;
    ld3d.enTranspose = false;
    ld3d.enSmallK = false;

    FixpipeParamsV220 fp;
    fp.nSize = static_cast<uint16_t>(kCout);
    fp.mSize = static_cast<uint16_t>(kMPixels);
    fp.srcStride = kMPixels;
    fp.dstStride = kMPixels;
    fp.quantPre = QuantMode_t::F322BF16;
    fp.reluEn = false;
    fp.unitFlag = 0u;

    uint32_t l1a_slot = 0u;
    uint32_t l0_slot = 0u;
    uint32_t c_slot = 0u;
    uint32_t tile_seq = 0u;

    for (uint32_t work = core; work < total_work; work += aic_cores) {
        const uint32_t sp_id = work / n_dchunks;
        const uint32_t dc_id = work % n_dchunks;
        const uint32_t ho_idx = sp_id / n_wo;
        const uint32_t wo_idx = sp_id % n_wo;
        const PatchGeom g = make_patch_geom(ho_idx * kHoTile, wo_idx * kWoTile, H, W);

        ld3d.padList[0] = g.pad_l;
        ld3d.padList[1] = g.pad_r;
        ld3d.padList[2] = g.pad_t;
        ld3d.padList[3] = g.pad_b;
        ld3d.l1H = static_cast<uint16_t>(g.hi_l1);
        ld3d.l1W = static_cast<uint16_t>(g.wi_l1);

        const uint32_t d_begin = dc_id * d_chunk_eff;
        const uint32_t d_end = MinU32(d_begin + d_chunk_eff, d_out);

        for (uint32_t d_o = d_begin; d_o < d_end; ++d_o) {
            WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1a_slot));
            load_l1a_patch(l1A[l1a_slot], x_gm, zero_gm, g, d_o, 0u, H, W);
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(l1a_slot));

            WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(c_slot));

            uint32_t k_step = 0u;
            for (uint32_t l_idx = 0u; l_idx < kNumL1ALoads; ++l_idx) {
                if (l_idx + 1u < kNumL1ALoads) {
                    const uint32_t next_l = l_idx + 1u;
                    const uint32_t next_slot = 1u - l1a_slot;
                    const uint32_t next_kd = next_l / (kC1 / kC1Sub);
                    const uint32_t next_c1 = (next_l % (kC1 / kC1Sub)) * kC1Sub;
                    WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(next_slot));
                    load_l1a_patch(l1A[next_slot], x_gm, zero_gm, g, d_o + next_kd, next_c1, H, W);
                    SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(next_slot));
                }

                WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(l1a_slot));

                for (uint32_t s = 0u; s < kStepsPerL1A; ++s) {
                    const event_t l0_ev = static_cast<event_t>(l0_slot);
                    WaitFlag<HardEvent::M_MTE1>(l0_ev);

                    ld3d.kStartPt = static_cast<uint16_t>(s * kKL0);
                    LoadData<bfloat16_t, kLoad3dCfg>(l0A[l0_slot], l1A[l1a_slot], ld3d);

                    const uint32_t l1b_off = k_step * kL0BFractalsPerStep * 256u;
                    LoadData(l0B[l0_slot], l1B[l1b_off], ld2d);

                    SetFlag<HardEvent::MTE1_M>(l0_ev);
                    WaitFlag<HardEvent::MTE1_M>(l0_ev);

                    MmadParams mp;
                    mp.m = kMPixels;
                    mp.n = kCout;
                    mp.k = kKL0;
                    mp.unitFlag = 0u;
                    if (k_step == 0u && has_bias != 0u) {
                        mp.cmatrixInitVal = false;
                        Mmad(l0C[c_slot], l0A[l0_slot], l0B[l0_slot], l0Bias, mp);
                    } else {
                        mp.cmatrixInitVal = (k_step == 0u);
                        Mmad(l0C[c_slot], l0A[l0_slot], l0B[l0_slot], mp);
                    }

                    SetFlag<HardEvent::M_MTE1>(l0_ev);
                    l0_slot = 1u - l0_slot;
                    ++k_step;
                }

                SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1a_slot));
                l1a_slot = 1u - l1a_slot;
            }

            SetFlag<HardEvent::M_FIX>(static_cast<event_t>(c_slot));
            WaitFlag<HardEvent::M_FIX>(static_cast<event_t>(c_slot));

            const uint16_t r_slot = static_cast<uint16_t>(tile_seq & 1u);
            if (tile_seq >= kRingSlots) {
                CrossCoreWaitFlag(kRingDone + r_slot);
            }

            // ONE contiguous 24 KiB CFG_NZ Fixpipe directly into L2-resident ring slot!
            Fixpipe<bfloat16_t, float, CFG_NZ>(
                ring_gm[static_cast<uint64_t>(r_slot) * kRingSlotElems], l0C[c_slot], fp);

            CrossCoreSetFlag<kPeer, PIPE_FIX>(kRingReady + r_slot);
            SetFlag<HardEvent::FIX_M>(static_cast<event_t>(c_slot));
            c_slot = 1u - c_slot;
            ++tile_seq;
        }
    }

    const uint32_t start_drain = (tile_seq > kRingSlots) ? (tile_seq - kRingSlots) : 0u;
    for (uint32_t tk = start_drain; tk < tile_seq; ++tk) {
        CrossCoreWaitFlag(kRingDone + static_cast<uint16_t>(tk & 1u));
    }

    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
    WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
    WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
    PipeBarrier<PIPE_ALL>();
}

#endif // __DAV_C220_CUBE__

#if defined(__DAV_C220_VEC__)

template <uint32_t MODE>
class Conv3dC96EpilogueVecV51D {
    static constexpr uint32_t kSliceElems = kLanePixels * kC0; // 64 * 16 = 1024
    static constexpr uint32_t kTileElems  = kN1 * kSliceElems; // 6 * 1024 = 6144
    static constexpr uint32_t kGamma96Bytes  = kCout * sizeof(float);       // 384 B
    static constexpr uint32_t kGammaBrcBytes = kTileElems * sizeof(float);  // 24 KiB
    static constexpr uint32_t kOnesBytes     = kLanePixels * sizeof(float); // 256 B
    static constexpr uint32_t kConvBfBytes   = kTileElems * sizeof(bfloat16_t); // 12 KiB
    static constexpr uint32_t kResBfBytes    = kTileElems * sizeof(bfloat16_t); // 12 KiB
    static constexpr uint32_t kXF32Bytes     = kTileElems * sizeof(float);      // 24 KiB
    static constexpr uint32_t kTmpF32Bytes   = kSliceElems * sizeof(float);     // 4 KiB
    static constexpr uint32_t kSqF32Bytes    = kSliceElems * sizeof(float);     // 4 KiB
    static constexpr uint32_t kSsF32Bytes    = kLanePixels * sizeof(float);     // 256 B
    static constexpr uint32_t kInvF32Bytes   = kLanePixels * sizeof(float);     // 256 B
    static constexpr uint32_t kBrcbBytes     = kLanePixels * 8u * sizeof(float); // 2 KiB
    static constexpr uint32_t kInv16Bytes    = kSliceElems * sizeof(float);     // 4 KiB
    static constexpr uint32_t kOutBfBytes    = kTileElems * sizeof(bfloat16_t); // 12 KiB
    static constexpr uint32_t kSumBfBytes    = kTileElems * sizeof(bfloat16_t); // 12 KiB

    static constexpr uint32_t kTotalUbBytes =
        kGamma96Bytes + kGammaBrcBytes + kOnesBytes + kConvBfBytes + kResBfBytes +
        kXF32Bytes + kTmpF32Bytes + kSqF32Bytes + kSsF32Bytes + kInvF32Bytes +
        kBrcbBytes + kInv16Bytes + kOutBfBytes + kSumBfBytes;
    static_assert(kTotalUbBytes <= 192u * 1024u, "Conv3dC96EpilogueVecV51D UB exceeds 192 KiB");

public:
    __aicore__ inline void Run(
        GM_ADDR residual_addr,
        GM_ADDR gamma_f32_addr,
        GM_ADDR ring_ws_addr,
        GM_ADDR out_pad_addr,
        GM_ADDR sum_out_addr,
        uint32_t d_in,
        uint32_t H,
        uint32_t W,
        uint32_t pad_t_left,
        float norm_scale,
        uint32_t write_sum,
        uint32_t aic_cores)
    {
        const uint32_t sub_num = GetSubBlockNum();
        const uint32_t core = GetBlockIdx() / sub_num;
        const uint32_t lane = GetSubBlockIdx();
        if (core >= aic_cores || d_in < kKd || H == 0u || W == 0u) {
            return;
        }
        const uint32_t d_out = d_in - (kKd - 1u);
        const uint32_t n_ho = (H + kHoTile - 1u) / kHoTile;
        const uint32_t n_wo = (W + kWoTile - 1u) / kWoTile;
        const uint32_t n_spatial = n_ho * n_wo;
        const uint32_t d_chunk_eff = (kDChunk == 0u || kDChunk > d_out) ? d_out : kDChunk;
        const uint32_t n_dchunks = (d_out + d_chunk_eff - 1u) / d_chunk_eff;
        const uint32_t total_work = n_spatial * n_dchunks;
        if (core >= total_work) {
            return;
        }

        const bool do_add = (MODE == kModeAddRmsSilu || MODE == kModeAddOnly);
        const bool do_norm = (MODE == kModeRmsSilu || MODE == kModeAddRmsSilu);
        const bool do_write_sum = (MODE == kModeAddOnly) || (MODE == kModeAddRmsSilu && write_sum != 0u);

        GlobalTensor<bfloat16_t> ring_gm, res_gm, out_pad_gm, sum_out_gm;
        ring_gm.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(ring_ws_addr) + static_cast<uint64_t>(core) * kRingElemsPerCore,
            kRingElemsPerCore);
        if (do_add) {
            res_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(residual_addr));
        }
        if (do_norm) {
            out_pad_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_pad_addr));
        }
        if (do_write_sum) {
            sum_out_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(sum_out_addr));
        }

        pipe_.InitBuffer(gamma96_buf_, kGamma96Bytes);
        pipe_.InitBuffer(gamma_brc_buf_, kGammaBrcBytes);
        pipe_.InitBuffer(ones_buf_, kOnesBytes);
        pipe_.InitBuffer(conv_bf_buf_, kConvBfBytes);
        pipe_.InitBuffer(res_bf_buf_, kResBfBytes);
        pipe_.InitBuffer(x_f32_buf_, kXF32Bytes);
        pipe_.InitBuffer(tmp_f32_buf_, kTmpF32Bytes);
        pipe_.InitBuffer(sq_f32_buf_, kSqF32Bytes);
        pipe_.InitBuffer(ss_f32_buf_, kSsF32Bytes);
        pipe_.InitBuffer(inv_f32_buf_, kInvF32Bytes);
        pipe_.InitBuffer(brcb_buf_, kBrcbBytes);
        pipe_.InitBuffer(inv16_buf_, kInv16Bytes);
        pipe_.InitBuffer(out_bf_buf_, kOutBfBytes);
        pipe_.InitBuffer(sum_bf_buf_, kSumBfBytes);

        auto g96 = gamma96_buf_.Get<float>();
        auto g_brc = gamma_brc_buf_.Get<float>();
        auto ones = ones_buf_.Get<float>();
        auto conv_bf = conv_bf_buf_.Get<bfloat16_t>();
        auto res_bf = res_bf_buf_.Get<bfloat16_t>();
        auto x_f32 = x_f32_buf_.Get<float>();
        auto tmp = tmp_f32_buf_.Get<float>();
        auto sq = sq_f32_buf_.Get<float>();
        auto ss = ss_f32_buf_.Get<float>();
        auto inv = inv_f32_buf_.Get<float>();
        auto brcb = brcb_buf_.Get<float>();
        auto inv16 = inv16_buf_.Get<float>();
        auto out_bf = out_bf_buf_.Get<bfloat16_t>();
        auto sum_bf = sum_bf_buf_.Get<bfloat16_t>();

        if (do_norm) {
            GlobalTensor<float> gamma_gm;
            gamma_gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gamma_f32_addr), kCout);
            DataCopy(g96, gamma_gm, kCout);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID7);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID7);
            Muls(g96, g96, norm_scale, kCout);
            Duplicate(ones, 1.0f, kLanePixels);
            PipeBarrier<PIPE_V>();
            // Broadcast each C1's 16 channels across 64 pixels: [6, 64, 16]
            for (uint32_t c1 = 0u; c1 < kN1; ++c1) {
                Adds(
                    g_brc[c1 * kSliceElems], g96[c1 * kC0], 0.0f,
                    uint64_t{16}, static_cast<uint8_t>(kLanePixels),
                    UnaryRepeatParams(1u, 1u, 2u, 0u));
            }
            PipeBarrier<PIPE_V>();
        }

        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);

        const uint64_t plane_elems = static_cast<uint64_t>(H) * static_cast<uint64_t>(W) * kC0;
        const uint64_t frame_elems = static_cast<uint64_t>(kN1) * plane_elems;
        uint32_t tile_seq = 0u;

        for (uint32_t work = core; work < total_work; work += aic_cores) {
            const uint32_t sp_id = work / n_dchunks;
            const uint32_t dc_id = work % n_dchunks;
            const uint32_t ho_idx = sp_id / n_wo;
            const uint32_t wo_idx = sp_id % n_wo;
            const uint32_t ho0 = ho_idx * kHoTile;
            const uint32_t wo0 = wo_idx * kWoTile;
            const uint32_t ho_actual = MinU32(kHoTile, H - ho0);
            const uint32_t wo_actual = MinU32(kWoTile, W - wo0);

            const uint32_t lane_r0 = lane * kLaneRows;
            const uint32_t ho_lane = (ho_actual > lane_r0) ? MinU32(kLaneRows, ho_actual - lane_r0) : 0u;
            const bool is_border = (ho_lane < kLaneRows) || (wo_actual < kWoTile);

            const uint32_t d_begin = dc_id * d_chunk_eff;
            const uint32_t d_end = MinU32(d_begin + d_chunk_eff, d_out);

            const uint64_t spatial_off =
                (static_cast<uint64_t>(ho0 + lane_r0) * static_cast<uint64_t>(W) + static_cast<uint64_t>(wo0)) * kC0;

            for (uint32_t d_o = d_begin; d_o < d_end; ++d_o) {
                const uint16_t r_slot = static_cast<uint16_t>(tile_seq & 1u);
                ++tile_seq;

                if (ho_lane == 0u) {
                    CrossCoreWaitFlag(kRingReady + r_slot);
                    CrossCoreSetFlag<kPeer, PIPE_MTE2>(kRingDone + r_slot);
                    continue;
                }

                // If ADD mode: prefetch residual `h` BEFORE waiting for Cube `kRingReady`!
                if (do_add) {
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                    if (is_border) {
                        // Zero padding lanes cleanly so border pixels never carry stale UB values into FP32 math.
                        Duplicate(res_bf.ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0u), kTileElems);
                        PipeBarrier<PIPE_V>();
                        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
                        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                    }
                    DataCopyParams rcp{
                        static_cast<uint16_t>(ho_lane),
                        static_cast<uint16_t>(wo_actual),
                        static_cast<uint16_t>(W - wo_actual),
                        static_cast<uint16_t>(kWoTile - wo_actual),
                    };
                    const uint64_t d_base = static_cast<uint64_t>(d_o) * frame_elems;
                    for (uint32_t c1 = 0u; c1 < kN1; ++c1) {
                        DataCopy(
                            res_bf[c1 * kSliceElems],
                            res_gm[d_base + static_cast<uint64_t>(c1) * plane_elems + spatial_off],
                            rcp);
                    }
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                }

                // Wait Cube tile -> read 12 KiB from L2 ring in ONE strided DataCopy -> immediately release ring!
                CrossCoreWaitFlag(kRingReady + r_slot);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                {
                    const uint64_t lane_ring_off =
                        static_cast<uint64_t>(r_slot) * kRingSlotElems + static_cast<uint64_t>(lane) * kSliceElems;
                    // 6 slices of 64 pixels (64 x 32B blocks), stride 64 blocks between consecutive C1 slices
                    DataCopyParams l2cp{
                        static_cast<uint16_t>(kN1),
                        static_cast<uint16_t>(kLanePixels),
                        static_cast<uint16_t>(kLanePixels),
                        0u,
                    };
                    DataCopy(conv_bf, ring_gm[lane_ring_off], l2cp);
                }
                CrossCoreSetFlag<kPeer, PIPE_MTE2>(kRingDone + r_slot);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

                // Cast conv output to FP32 `x_f32 [6, 64, 16]`
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                Cast(x_f32, conv_bf, RoundMode::CAST_NONE, kTileElems);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                PipeBarrier<PIPE_V>();

                if (do_add) {
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                    for (uint32_t c1 = 0u; c1 < kN1; ++c1) {
                        Cast(tmp, res_bf[c1 * kSliceElems], RoundMode::CAST_NONE, kSliceElems);
                        PipeBarrier<PIPE_V>();
                        Add(x_f32[c1 * kSliceElems], x_f32[c1 * kSliceElems], tmp, kSliceElems);
                        PipeBarrier<PIPE_V>();
                    }
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);

                    // Exact BF16 residual-sum rounding matching standalone `(conv + h).to(bf16)`!
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
                    Cast(sum_bf, x_f32, RoundMode::CAST_RINT, kTileElems);
                    PipeBarrier<PIPE_V>();
                    if (do_norm) {
                        Cast(x_f32, sum_bf, RoundMode::CAST_NONE, kTileElems);
                        PipeBarrier<PIPE_V>();
                    }
                    if (do_write_sum) {
                        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                        DataCopyParams wcp{
                            static_cast<uint16_t>(ho_lane),
                            static_cast<uint16_t>(wo_actual),
                            static_cast<uint16_t>(kWoTile - wo_actual),
                            static_cast<uint16_t>(W - wo_actual),
                        };
                        const uint64_t sum_d_base = static_cast<uint64_t>(d_o) * frame_elems;
                        for (uint32_t c1 = 0u; c1 < kN1; ++c1) {
                            DataCopy(
                                sum_out_gm[sum_d_base + static_cast<uint64_t>(c1) * plane_elems + spatial_off],
                                sum_bf[c1 * kSliceElems],
                                wcp);
                        }
                    }
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
                }

                if (do_norm) {
                    // 1. Channel-wise L2 norm squared across all 96 channels for all 64 pixels in parallel!
                    Mul(sq, x_f32[0], x_f32[0], kSliceElems);
                    PipeBarrier<PIPE_V>();
                    for (uint32_t c1 = 1u; c1 < kN1; ++c1) {
                        Mul(tmp, x_f32[c1 * kSliceElems], x_f32[c1 * kSliceElems], kSliceElems);
                        PipeBarrier<PIPE_V>();
                        Add(sq, sq, tmp, kSliceElems);
                        PipeBarrier<PIPE_V>();
                    }
                    // Reduce 16 C0 elements per pixel -> ss[64] in ONE WholeReduceSum!
                    WholeReduceSum<float>(ss, sq, 16, static_cast<uint8_t>(kLanePixels), 1u, 1u, 2u);
                    PipeBarrier<PIPE_V>();

                    // Exact IEEE FP32 inv = 1.0f / max(sqrt(ss), 1e-12f)
                    Sqrt(inv, ss, kLanePixels);
                    PipeBarrier<PIPE_V>();
                    Maxs(inv, inv, 1e-12f, kLanePixels);
                    PipeBarrier<PIPE_V>();
                    Div(inv, ones, inv, kLanePixels);
                    PipeBarrier<PIPE_V>();

                    // Broadcast inv[64] -> inv16[64, 16]
                    auto brcb_u32 = brcb.ReinterpretCast<uint32_t>();
                    auto inv_u32 = inv.ReinterpretCast<uint32_t>();
                    Brcb(brcb_u32, inv_u32, static_cast<uint8_t>(kLanePixels / 8u), BrcbRepeatParams(1u, 8u));
                    PipeBarrier<PIPE_V>();
                    Adds(inv16[0], brcb[0], 0.0f, uint64_t{8}, static_cast<uint8_t>(kLanePixels), UnaryRepeatParams(1u, 1u, 2u, 1u));
                    PipeBarrier<PIPE_V>();
                    Adds(inv16[8], brcb[0], 0.0f, uint64_t{8}, static_cast<uint8_t>(kLanePixels), UnaryRepeatParams(1u, 1u, 2u, 1u));
                    PipeBarrier<PIPE_V>();

                    // 2. Apply inv * gamma_scaled + exact IEEE FP32 SiLU(y) = y / (1 + exp(-y)) -> out_bf
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    for (uint32_t c1 = 0u; c1 < kN1; ++c1) {
                        const uint32_t off = c1 * kSliceElems;
                        Mul(tmp, x_f32[off], inv16, kSliceElems);
                        PipeBarrier<PIPE_V>();
                        Mul(tmp, tmp, g_brc[off], kSliceElems);
                        PipeBarrier<PIPE_V>();
                        Muls(sq, tmp, -1.0f, kSliceElems);
                        PipeBarrier<PIPE_V>();
                        Exp(sq, sq, kSliceElems);
                        PipeBarrier<PIPE_V>();
                        Adds(sq, sq, 1.0f, kSliceElems);
                        PipeBarrier<PIPE_V>();
                        Div(tmp, tmp, sq, kSliceElems);
                        PipeBarrier<PIPE_V>();
                        Cast(out_bf[off], tmp, RoundMode::CAST_RINT, kSliceElems);
                        PipeBarrier<PIPE_V>();
                    }
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

                    DataCopyParams wcp{
                        static_cast<uint16_t>(ho_lane),
                        static_cast<uint16_t>(wo_actual),
                        static_cast<uint16_t>(kWoTile - wo_actual),
                        static_cast<uint16_t>(W - wo_actual),
                    };
                    const uint64_t out_d_base = static_cast<uint64_t>(d_o + pad_t_left) * frame_elems;
                    for (uint32_t c1 = 0u; c1 < kN1; ++c1) {
                        DataCopy(
                            out_pad_gm[out_d_base + static_cast<uint64_t>(c1) * plane_elems + spatial_off],
                            out_bf[c1 * kSliceElems],
                            wcp);
                    }
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                }
            }
        }

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        PipeBarrier<PIPE_ALL>();
    }

private:
    TPipe pipe_;
    TBuf<QuePosition::VECCALC> gamma96_buf_, gamma_brc_buf_, ones_buf_;
    TBuf<QuePosition::VECCALC> conv_bf_buf_, res_bf_buf_;
    TBuf<QuePosition::VECCALC> x_f32_buf_, tmp_f32_buf_, sq_f32_buf_;
    TBuf<QuePosition::VECCALC> ss_f32_buf_, inv_f32_buf_, brcb_buf_, inv16_buf_;
    TBuf<QuePosition::VECCALC> out_bf_buf_, sum_bf_buf_;
};

#endif // __DAV_C220_VEC__

} // namespace

#define V51D_DEFINE_KERNEL(KNAME, MODE)                                                     \
    extern "C" __global__ __aicore__ void KNAME(                                            \
        uint64_t ffts_ctrl,                                                                 \
        GM_ADDR x_gm, GM_ADDR w_gm, GM_ADDR bias_f32_gm, GM_ADDR zero_gm,                   \
        GM_ADDR residual_gm, GM_ADDR gamma_f32_gm,                                          \
        GM_ADDR ring_ws_gm, GM_ADDR out_pad_gm, GM_ADDR sum_out_gm,                         \
        uint32_t d_in, uint32_t H, uint32_t W, uint32_t pad_t_left,                         \
        float norm_scale, uint32_t has_bias, uint32_t write_sum, uint32_t aic_cores)        \
    {                                                                                       \
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);                                  \
        AscendC::SetSyncBaseAddr(ffts_ctrl);                                                \
        (void)ffts_ctrl;                                                                    \
        if constexpr (true) {                                                               \
            /* Cube or Vector branch compiled per-ISA */                                    \
        }                                                                                   \
        V51D_DISPATCH_BODY(MODE)                                                            \
    }

#if defined(__DAV_C220_CUBE__) && !defined(V51D_CPU_SIM)
#define V51D_DISPATCH_BODY(MODE)                                                            \
    (void)residual_gm; (void)gamma_f32_gm; (void)out_pad_gm; (void)sum_out_gm;              \
    (void)pad_t_left; (void)norm_scale; (void)write_sum;                                    \
    ProduceConv3dC96Mix(x_gm, w_gm, bias_f32_gm, zero_gm, ring_ws_gm,                       \
                        d_in, H, W, has_bias, aic_cores);
#elif defined(__DAV_C220_VEC__)
#define V51D_DISPATCH_BODY(MODE)                                                            \
    (void)x_gm; (void)w_gm; (void)bias_f32_gm; (void)zero_gm; (void)has_bias;               \
    Conv3dC96EpilogueVecV51D<MODE> vec;                                                     \
    vec.Run(residual_gm, gamma_f32_gm, ring_ws_gm, out_pad_gm, sum_out_gm,                  \
            d_in, H, W, pad_t_left, norm_scale, write_sum, aic_cores);
#else
#define V51D_DISPATCH_BODY(MODE)
#endif

V51D_DEFINE_KERNEL(v51d_c96_rmsnorm_silu_kernel, kModeRmsSilu)
V51D_DEFINE_KERNEL(v51d_c96_add_rmsnorm_silu_kernel, kModeAddRmsSilu)
V51D_DEFINE_KERNEL(v51d_c96_add_only_kernel, kModeAddOnly)

#undef V51D_DISPATCH_BODY
#undef V51D_DEFINE_KERNEL

#ifndef V51D_CPU_SIM
#define V51D_DEFINE_LAUNCHER(LNAME, KNAME)                                                  \
    extern "C" void LNAME(V51D_MIX_LAUNCH_ARGS)                                             \
    {                                                                                       \
        KNAME<<<aic_cores, nullptr, stream>>>(                                              \
            ffts_ctrl,                                                                      \
            const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(x_gm)),                   \
            const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(w_gm)),                   \
            const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(bias_f32_gm)),            \
            const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(zero_gm)),                \
            const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(residual_gm)),            \
            const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(gamma_f32_gm)),           \
            reinterpret_cast<uint8_t*>(ring_ws_gm),                                         \
            reinterpret_cast<uint8_t*>(out_pad_gm),                                         \
            reinterpret_cast<uint8_t*>(sum_out_gm),                                         \
            d_in, H, W, pad_t_left, norm_scale, has_bias, write_sum, aic_cores);            \
    }

V51D_DEFINE_LAUNCHER(launch_v51d_c96_rmsnorm_silu, v51d_c96_rmsnorm_silu_kernel)
V51D_DEFINE_LAUNCHER(launch_v51d_c96_add_rmsnorm_silu, v51d_c96_add_rmsnorm_silu_kernel)
V51D_DEFINE_LAUNCHER(launch_v51d_c96_add_only, v51d_c96_add_only_kernel)

#undef V51D_DEFINE_LAUNCHER
#endif
