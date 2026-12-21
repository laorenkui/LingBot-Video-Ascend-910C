// Weapon #84-C384 (`v84_vae_c384_vec6144`): MIX 1:2 Pure-AscendC Fused Conv3d(384->384)
// + Full-6144 Vectorized WanRMSNorm + SiLU + ResidualAdd + Causal T-Pad + Fused `cache_out`!
//
// Zero external CATLASS dependency; zero C++ lambdas in `__aicore__` device code; 0.0 RAW-BIT EQUAL vs #51D-C384.

#include "v84_c384_launch.h"

#ifndef V84C384_CPU_SIM
#include "kernel_operator.h"
#endif

namespace {

using namespace AscendC;
using namespace v84_c384;

constexpr uint8_t kPeer = 2u;
constexpr uint16_t kRingReady = 0u;
constexpr uint16_t kRingDone  = 2u;

#if defined(__DAV_C220_CUBE__) || defined(V84C384_CPU_SIM_CUBE)

constexpr IsResetLoad3dConfig kLoad3dCfg = {true, true};

__aicore__ inline void load_l1a_and_l1b(
    const LocalTensor<bfloat16_t>& l1a_dst,
    const LocalTensor<bfloat16_t>& l1b_dst,
    const GlobalTensor<bfloat16_t>& x_gm,
    const GlobalTensor<bfloat16_t>& cache_in_gm,
    const GlobalTensor<bfloat16_t>& w_gm,
    const GlobalTensor<bfloat16_t>& zero_gm,
    const PatchGeom& g,
    uint32_t d_o,
    uint32_t n_half,
    uint32_t l_idx,
    uint32_t H,
    uint32_t W,
    uint32_t in_pad_t,
    uint32_t cache_in_t)
{
    constexpr uint32_t kC1Groups = kC1 / kC1Sub; // 6
    const uint32_t kd = l_idx / kC1Groups;
    const uint32_t c1_start = (l_idx % kC1Groups) * kC1Sub;
    const uint64_t plane_elems = static_cast<uint64_t>(H) * static_cast<uint64_t>(W) * kC0;
    const uint64_t frame_elems = static_cast<uint64_t>(kC1) * plane_elems;
    const uint32_t l1_plane_blocks = g.hi_l1 * g.wi_l1;

    const uint32_t t_virt = d_o + kd;
    const uint32_t zero_lead = in_pad_t - cache_in_t;
    if (t_virt < zero_lead) {
        DataCopyParams z_params(1u, static_cast<uint16_t>(kC1Sub * l1_plane_blocks), 0u, 0u);
        DataCopy(l1a_dst, zero_gm, z_params);
    } else {
        if (g.need_zero_pad) {
            DataCopyParams z_params(1u, static_cast<uint16_t>(kC1Sub * l1_plane_blocks), 0u, 0u);
            DataCopy(l1a_dst, zero_gm, z_params);
            PipeBarrier<PIPE_MTE2>();
        }
        DataCopyParams cp(
            static_cast<uint16_t>(g.hi_valid),
            static_cast<uint16_t>(g.wi_valid),
            static_cast<uint16_t>(W - g.wi_valid),
            static_cast<uint16_t>(g.wi_l1 - g.wi_valid));
        const uint64_t spatial_off =
            (static_cast<uint64_t>(g.hi0) * static_cast<uint64_t>(W) + static_cast<uint64_t>(g.wi0)) * kC0;
        if (t_virt < in_pad_t) {
            const uint64_t d_base = static_cast<uint64_t>(t_virt - zero_lead) * frame_elems;
            for (uint32_t cs = 0u; cs < kC1Sub; ++cs) {
                const uint64_t gm_off = d_base + static_cast<uint64_t>(c1_start + cs) * plane_elems + spatial_off;
                const uint32_t l1_off = cs * l1_plane_blocks * kC0;
                DataCopy(l1a_dst[l1_off], cache_in_gm[gm_off], cp);
            }
        } else {
            const uint64_t d_base = static_cast<uint64_t>(t_virt - in_pad_t) * frame_elems;
            for (uint32_t cs = 0u; cs < kC1Sub; ++cs) {
                const uint64_t gm_off = d_base + static_cast<uint64_t>(c1_start + cs) * plane_elems + spatial_off;
                const uint32_t l1_off = cs * l1_plane_blocks * kC0;
                DataCopy(l1a_dst[l1_off], x_gm[gm_off], cp);
            }
        }
    }

    const uint64_t k1_base = static_cast<uint64_t>(l_idx) * kK1PerL1;
    const uint64_t w_off = (k1_base * kN1 + static_cast<uint64_t>(n_half) * kN1Half) * 256u;
    constexpr uint16_t kHalfRowBlocks = static_cast<uint16_t>(kN1Half * 16u); // 192 x 32B blocks
    DataCopyParams w_cp(static_cast<uint16_t>(kK1PerL1), kHalfRowBlocks, kHalfRowBlocks, 0u);
    DataCopy(l1b_dst, w_gm[w_off], w_cp);
}

template <bool USE_CTRL51>
__aicore__ inline void ProduceConv3dC384V84(
    GM_ADDR x_addr,
    GM_ADDR w_addr,
    GM_ADDR bias_f32_addr,
    GM_ADDR zero_addr,
    GM_ADDR ring_ws_addr,
    uint32_t d_in,
    uint32_t H,
    uint32_t W,
    uint32_t has_bias,
    uint32_t aic_cores,
    GM_ADDR cache_in_addr,
    uint32_t in_pad_t,
    uint32_t cache_in_t)
{
    const uint32_t core = GetBlockIdx();
    if (core >= aic_cores || d_in < kKd || H == 0u || W == 0u) {
        return;
    }
    const uint32_t d_out = d_in - (kKd - 1u);
    const uint32_t n_ho = (H + kHoTile - 1u) / kHoTile;
    const uint32_t n_wo = (W + kWoTile - 1u) / kWoTile;
    const uint32_t n_spatial = n_ho * n_wo;
    const uint32_t total_work = d_out * n_spatial;
    if (core >= total_work) {
        return;
    }

#if !defined(V84C384_CPU_SIM) && defined(V84_HAS_CTRL51) && V84_HAS_CTRL51
    if constexpr (USE_CTRL51) {
        AscendC::SetMMLayoutTransform(true);
    }
#endif

    constexpr uint32_t kNumL1Loads = kKd * (kC1 / kC1Sub);        // 18
    constexpr uint32_t kStepsPerL1 = kKL1 / kKL0;                 // 9
    constexpr uint32_t kK1PerStep = kKL0 / kC0;                   // 4
    constexpr uint32_t kL0BFractalsPerStep = kK1PerStep * kN1Half; // 48
    static_assert(kL0BFractalsPerStep == 48u, "48 fractals per LoadData2D");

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

    LocalTensor<bfloat16_t> l1B[2];
    l1B[0] = l1_raw[0].ReinterpretCast<bfloat16_t>();
    l1B[1] = l1_raw[kL1BSlotBytes].ReinterpretCast<bfloat16_t>();

    LocalTensor<bfloat16_t> l1A[2];
    l1A[0] = l1_raw[2u * kL1BSlotBytes].ReinterpretCast<bfloat16_t>();
    l1A[1] = l1_raw[2u * kL1BSlotBytes + kL1ASlotBytes].ReinterpretCast<bfloat16_t>();

    auto l1BiasAll = l1_raw[2u * kL1BSlotBytes + 2u * kL1ASlotBytes].ReinterpretCast<float>();

    LocalTensor<bfloat16_t> l0A[2];
    l0A[0] = l0a_raw[0].ReinterpretCast<bfloat16_t>();
    l0A[1] = l0a_raw[32u * 1024u].ReinterpretCast<bfloat16_t>();

    LocalTensor<bfloat16_t> l0B[2];
    l0B[0] = l0b_raw[0].ReinterpretCast<bfloat16_t>();
    l0B[1] = l0b_raw[32u * 1024u].ReinterpretCast<bfloat16_t>();

    auto l0Bias = bt_raw[0].ReinterpretCast<float>();
    auto l0C = l0c_raw[0].ReinterpretCast<float>();

    GlobalTensor<bfloat16_t> x_gm, cache_in_gm, w_gm, zero_gm, ring_gm;
    GlobalTensor<float> bias_gm;
    x_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_addr));
    cache_in_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(cache_in_addr));
    w_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w_addr));
    bias_gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bias_f32_addr));
    zero_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(zero_addr));
    ring_gm.SetGlobalBuffer(
        reinterpret_cast<__gm__ bfloat16_t*>(ring_ws_addr) + static_cast<uint64_t>(core) * kRingElemsPerCore,
        kRingElemsPerCore);

    if (has_bias != 0u) {
        DataCopyParams b_gm2l1(1u, static_cast<uint16_t>((kCout * sizeof(float)) / 32u), 0u, 0u);
        DataCopy(l1BiasAll, bias_gm, b_gm2l1);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID2);
    }

    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
    SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
    SetFlag<HardEvent::FIX_M>(EVENT_ID0);

    DataCopyParams b_l12bt(1u, static_cast<uint16_t>((kCoutHalf * sizeof(float)) / 64u), 0u, 0u);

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
    fp.nSize = static_cast<uint16_t>(kCoutHalf);
    fp.mSize = static_cast<uint16_t>(kMPixels);
    fp.srcStride = kMPixels;
    fp.dstStride = kMPixels;
    fp.quantPre = QuantMode_t::F322BF16;
    fp.reluEn = false;
    fp.unitFlag = 0u;

    uint32_t l1_slot = 0u;
    uint32_t l0_slot = 0u;
    uint32_t tile_seq = 0u;

    // #133A-VAE-C384: Preload the very first (work=core, n_half=0, l_idx=0) ONCE per core;
    // every subsequent n_half & work is prefetched seamlessly during l_idx == kNumL1Loads - 1!
    {
        const uint32_t d0 = core / n_spatial;
        const uint32_t sp0 = core % n_spatial;
        const PatchGeom g0 = make_patch_geom((sp0 / n_wo) * kHoTile, (sp0 % n_wo) * kWoTile, H, W);
        WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1_slot));
        load_l1a_and_l1b(l1A[l1_slot], l1B[l1_slot], x_gm, cache_in_gm, w_gm, zero_gm, g0, d0, 0u, 0u, H, W, in_pad_t, cache_in_t);
        SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(l1_slot));
    }

    for (uint32_t work = core; work < total_work; work += aic_cores) {
        const uint32_t d_o = work / n_spatial;
        const uint32_t sp_id = work % n_spatial;
        const uint32_t ho_idx = sp_id / n_wo;
        const uint32_t wo_idx = sp_id % n_wo;
        const PatchGeom g = make_patch_geom(ho_idx * kHoTile, wo_idx * kWoTile, H, W);

        ld3d.padList[0] = g.pad_l;
        ld3d.padList[1] = g.pad_r;
        ld3d.padList[2] = g.pad_t;
        ld3d.padList[3] = g.pad_b;
        ld3d.l1H = static_cast<uint16_t>(g.hi_l1);
        ld3d.l1W = static_cast<uint16_t>(g.wi_l1);

        const uint16_t r_slot = static_cast<uint16_t>(tile_seq & 1u);

        for (uint32_t n_half = 0u; n_half < kNHalves; ++n_half) {
            if (has_bias != 0u) {
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
                DataCopy(l0Bias, l1BiasAll[n_half * kCoutHalf], b_l12bt);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID2);
            }

            uint32_t k_step = 0u;
            for (uint32_t l_idx = 0u; l_idx < kNumL1Loads; ++l_idx) {
                const uint32_t next_slot = 1u - l1_slot;
                if (l_idx + 1u < kNumL1Loads) {
                    WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(next_slot));
                    load_l1a_and_l1b(
                        l1A[next_slot], l1B[next_slot], x_gm, cache_in_gm, w_gm, zero_gm, g, d_o, n_half, l_idx + 1u, H, W, in_pad_t, cache_in_t);
                    SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(next_slot));
                } else if (n_half + 1u < kNHalves) {
                    // Seamless Cross-n_half L1A/L1B lookahead prefetch!
                    WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(next_slot));
                    load_l1a_and_l1b(
                        l1A[next_slot], l1B[next_slot], x_gm, cache_in_gm, w_gm, zero_gm, g, d_o, n_half + 1u, 0u, H, W, in_pad_t, cache_in_t);
                    SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(next_slot));
                } else if (work + aic_cores < total_work) {
                    // Seamless Cross-Work L1A/L1B lookahead prefetch!
                    const uint32_t nwork = work + aic_cores;
                    const uint32_t nd_o = nwork / n_spatial;
                    const uint32_t nsp = nwork % n_spatial;
                    const PatchGeom ng = make_patch_geom((nsp / n_wo) * kHoTile, (nsp % n_wo) * kWoTile, H, W);
                    WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(next_slot));
                    load_l1a_and_l1b(
                        l1A[next_slot], l1B[next_slot], x_gm, cache_in_gm, w_gm, zero_gm, ng, nd_o, 0u, 0u, H, W, in_pad_t, cache_in_t);
                    SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(next_slot));
                }

                WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(l1_slot));

                for (uint32_t s = 0u; s < kStepsPerL1; ++s) {
                    const event_t l0_ev = static_cast<event_t>(l0_slot);
                    WaitFlag<HardEvent::M_MTE1>(l0_ev);

                    ld3d.kStartPt = static_cast<uint16_t>(s * kKL0);
                    LoadData<bfloat16_t, kLoad3dCfg>(l0A[l0_slot], l1A[l1_slot], ld3d);

                    const uint32_t l1b_off = s * kL0BFractalsPerStep * 256u;
                    LoadData(l0B[l0_slot], l1B[l1_slot][l1b_off], ld2d);

                    SetFlag<HardEvent::MTE1_M>(l0_ev);
                    WaitFlag<HardEvent::MTE1_M>(l0_ev);

                    // Deferred FIX_M wait: overlaps previous n_half FixPipe behind l_idx=1 MTE2 + L0A/L0B MTE1 + BT load!
                    if (k_step == 0u) {
                        WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
                    }

                    MmadParams mp;
                    mp.m = kMPixels;
                    mp.n = kCoutHalf;
                    mp.k = kKL0;
                    mp.unitFlag = 0u;
                    if (k_step == 0u && has_bias != 0u) {
                        WaitFlag<HardEvent::MTE1_M>(EVENT_ID2);
                        mp.cmatrixInitVal = false;
                        Mmad(l0C, l0A[l0_slot], l0B[l0_slot], l0Bias, mp);
                        SetFlag<HardEvent::M_MTE1>(EVENT_ID2);
                    } else {
                        mp.cmatrixInitVal = (k_step == 0u);
                        Mmad(l0C, l0A[l0_slot], l0B[l0_slot], mp);
                    }

                    SetFlag<HardEvent::M_MTE1>(l0_ev);
                    l0_slot = 1u - l0_slot;
                    ++k_step;
                }

                SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1_slot));
                l1_slot = 1u - l1_slot;
            }

            SetFlag<HardEvent::M_FIX>(EVENT_ID0);
            WaitFlag<HardEvent::M_FIX>(EVENT_ID0);

            if (n_half == 0u && tile_seq >= kRingSlots) {
                CrossCoreWaitFlag(kRingDone + r_slot);
            }

            const uint64_t half_off =
                static_cast<uint64_t>(r_slot) * kRingSlotElems + static_cast<uint64_t>(n_half) * kHalfSlotElems;
            Fixpipe<bfloat16_t, float, CFG_NZ>(ring_gm[half_off], l0C, fp);

            if (n_half + 1u == kNHalves) {
                CrossCoreSetFlag<kPeer, PIPE_FIX>(kRingReady + r_slot);
            }
            SetFlag<HardEvent::FIX_M>(EVENT_ID0);
        }

        ++tile_seq;
    }

    const uint32_t start_drain = (tile_seq > kRingSlots) ? (tile_seq - kRingSlots) : 0u;
    for (uint32_t tk = start_drain; tk < tile_seq; ++tk) {
        CrossCoreWaitFlag(kRingDone + static_cast<uint16_t>(tk & 1u));
    }

    if (has_bias != 0u) {
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
    }
    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
    WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
    PipeBarrier<PIPE_ALL>();
#if !defined(V84C384_CPU_SIM) && defined(V84_HAS_CTRL51) && V84_HAS_CTRL51
    if constexpr (USE_CTRL51) {
        AscendC::SetMMLayoutTransform(false);
    }
#endif
}

#endif // __DAV_C220_CUBE__

#if defined(__DAV_C220_VEC__) || defined(V84C384_CPU_SIM_VEC)

template <uint32_t MODE, bool USE_DMA24 = false>
class Conv3dC384EpilogueVecV84 {
    static constexpr uint32_t kSliceElems = kSubPixels * kC0; // 16 * 16 = 256
    static constexpr uint32_t kTileElems  = kN1 * kSliceElems; // 24 * 256 = 6144
    static constexpr uint32_t kGamma384Bytes = kCout * sizeof(float);           //  1,536 B
    static constexpr uint32_t kGammaBrcBytes = kTileElems * sizeof(float);      // 24,576 B (24 KiB)
    static constexpr uint32_t kOnesBytes     = kSubPixels * sizeof(float);      //     64 B
    static constexpr uint32_t kConvBfBytes   = kTileElems * sizeof(bfloat16_t); // 12,288 B (12 KiB)
    static constexpr uint32_t kResBfBytes    = kTileElems * sizeof(bfloat16_t); // 12,288 B (12 KiB)
    static constexpr uint32_t kXF32Bytes     = kTileElems * sizeof(float);      // 24,576 B (24 KiB)
    static constexpr uint32_t kTmpF32Bytes   = kTileElems * sizeof(float);      // 24,576 B (24 KiB FULL-6144!)
    static constexpr uint32_t kSsF32Bytes    = kSubPixels * sizeof(float);      //     64 B
    static constexpr uint32_t kInvF32Bytes   = kSubPixels * sizeof(float);      //     64 B
    static constexpr uint32_t kBrcbBytes     = kSubPixels * 8u * sizeof(float); //    512 B
    static constexpr uint32_t kInv16Bytes    = kSliceElems * sizeof(float);     //  1,024 B
    static constexpr uint32_t kOutBfBytes    = kTileElems * sizeof(bfloat16_t); // 12,288 B (12 KiB)
    static constexpr uint32_t kSumBfBytes    = kTileElems * sizeof(bfloat16_t); // 12,288 B (12 KiB)

    static constexpr uint32_t kTotalUbBytes =
        kGamma384Bytes + kGammaBrcBytes + kOnesBytes + kConvBfBytes + kResBfBytes +
        kXF32Bytes + kTmpF32Bytes + kSsF32Bytes + kInvF32Bytes +
        kBrcbBytes + kInv16Bytes + kOutBfBytes + kSumBfBytes;
    static_assert(kTotalUbBytes == 126144u, "Conv3dC384EpilogueVecV84 UB ledger must be 126,144 B (123.19 KiB)");
    static_assert(kTotalUbBytes <= 192u * 1024u, "Conv3dC384EpilogueVecV84 UB exceeds 192 KiB");

public:
    __aicore__ inline void Run(
        GM_ADDR residual_addr,
        GM_ADDR gamma_f32_addr,
        GM_ADDR ring_ws_addr,
        GM_ADDR out_pad_addr,
        GM_ADDR sum_out_addr,
        GM_ADDR cache_out_addr,
        uint32_t d_in,
        uint32_t H,
        uint32_t W,
        uint32_t pad_t_left,
        uint32_t save_t,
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
        const uint32_t total_work = d_out * n_spatial;
        if (core >= total_work) {
            return;
        }

        const bool do_add = (MODE == kModeAddRmsSilu || MODE == kModeAddOnly);
        const bool do_norm = (MODE == kModeRmsSilu || MODE == kModeAddRmsSilu);
        const bool do_write_sum = (MODE == kModeAddOnly) || (MODE == kModeAddRmsSilu && write_sum != 0u);
        const uint32_t eff_save_t = (do_norm && save_t > 0u && save_t <= d_out) ? save_t : 0u;
        const uint32_t cache_d_start = (eff_save_t > 0u) ? (d_out - eff_save_t) : d_out;

        GlobalTensor<bfloat16_t> ring_gm, res_gm, out_pad_gm, sum_out_gm, cache_out_gm;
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
        if (eff_save_t > 0u) {
            cache_out_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(cache_out_addr));
        }

        pipe_.InitBuffer(gamma384_buf_, kGamma384Bytes);
        pipe_.InitBuffer(gamma_brc_buf_, kGammaBrcBytes);
        pipe_.InitBuffer(ones_buf_, kOnesBytes);
        pipe_.InitBuffer(conv_bf_buf_, kConvBfBytes);
        pipe_.InitBuffer(res_bf_buf_, kResBfBytes);
        pipe_.InitBuffer(x_f32_buf_, kXF32Bytes);
        pipe_.InitBuffer(tmp_f32_buf_, kTmpF32Bytes);
        pipe_.InitBuffer(ss_f32_buf_, kSsF32Bytes);
        pipe_.InitBuffer(inv_f32_buf_, kInvF32Bytes);
        pipe_.InitBuffer(brcb_buf_, kBrcbBytes);
        pipe_.InitBuffer(inv16_buf_, kInv16Bytes);
        pipe_.InitBuffer(out_bf_buf_, kOutBfBytes);
        pipe_.InitBuffer(sum_bf_buf_, kSumBfBytes);

        auto g384 = gamma384_buf_.Get<float>();
        auto g_brc = gamma_brc_buf_.Get<float>();
        auto ones = ones_buf_.Get<float>();
        auto conv_bf = conv_bf_buf_.Get<bfloat16_t>();
        auto res_bf = res_bf_buf_.Get<bfloat16_t>();
        auto x_f32 = x_f32_buf_.Get<float>();
        auto tmp = tmp_f32_buf_.Get<float>();
        auto ss = ss_f32_buf_.Get<float>();
        auto inv = inv_f32_buf_.Get<float>();
        auto brcb = brcb_buf_.Get<float>();
        auto inv16 = inv16_buf_.Get<float>();
        auto out_bf = out_bf_buf_.Get<bfloat16_t>();
        auto sum_bf = sum_bf_buf_.Get<bfloat16_t>();

        if (do_norm) {
            GlobalTensor<float> gamma_gm;
            gamma_gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gamma_f32_addr), kCout);
            DataCopy(g384, gamma_gm, kCout);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID7);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID7);
            Muls(g384, g384, norm_scale, kCout);
            Duplicate(ones, 1.0f, kSubPixels);
            PipeBarrier<PIPE_V>();
            for (uint32_t c1 = 0u; c1 < kN1; ++c1) {
                Adds(
                    g_brc[c1 * kSliceElems], g384[c1 * kC0], 0.0f,
                    uint64_t{16}, static_cast<uint8_t>(kSubPixels),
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
            const uint32_t d_o = work / n_spatial;
            const uint32_t sp_id = work % n_spatial;
            const uint32_t ho_idx = sp_id / n_wo;
            const uint32_t wo_idx = sp_id % n_wo;
            const uint32_t ho0 = ho_idx * kHoTile;
            const uint32_t wo0 = wo_idx * kWoTile;
            const uint32_t ho_actual = MinU32(kHoTile, H - ho0);
            const uint32_t wo_actual = MinU32(kWoTile, W - wo0);

            const uint32_t lane_r0 = lane * kLaneRows;
            const uint32_t n_subs = (ho_actual > lane_r0) ? MinU32(kLaneRows, ho_actual - lane_r0) : 0u;

            const uint16_t r_slot = static_cast<uint16_t>(tile_seq & 1u);
            ++tile_seq;

            if (n_subs == 0u) {
                CrossCoreWaitFlag(kRingReady + r_slot);
                CrossCoreSetFlag<kPeer, PIPE_MTE2>(kRingDone + r_slot);
                continue;
            }

            const bool is_border = (wo_actual < kWoTile);
            const DataCopyParams row_cp(1u, static_cast<uint16_t>(wo_actual), 0u, 0u);
            const uint64_t pitch_blks = static_cast<uint64_t>(H) * static_cast<uint64_t>(W);
            const bool can_dma24 = USE_DMA24 && (pitch_blks >= wo_actual) && ((pitch_blks - wo_actual) <= 65535u);
            const uint16_t gm_gap = can_dma24 ? static_cast<uint16_t>(pitch_blks - wo_actual) : 0u;
            const uint16_t ub_gap = static_cast<uint16_t>(kWoTile - wo_actual);
            const DataCopyParams dma24_rd(static_cast<uint16_t>(kN1), static_cast<uint16_t>(wo_actual), gm_gap, ub_gap);
            const DataCopyParams dma24_wr(static_cast<uint16_t>(kN1), static_cast<uint16_t>(wo_actual), ub_gap, gm_gap);
            const bool write_cache = (eff_save_t > 0u) && (d_o >= cache_d_start);

            bool waited_cube = false;
            for (uint32_t sub = 0u; sub < n_subs; ++sub) {
                const uint32_t sub_r0 = lane_r0 + sub;
                const bool is_last_sub = (sub + 1u == n_subs);

                const uint64_t spatial_off =
                    (static_cast<uint64_t>(ho0 + sub_r0) * static_cast<uint64_t>(W) + static_cast<uint64_t>(wo0)) * kC0;

                if (do_add) {
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                    if (is_border) {
                        Duplicate(res_bf.ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0u), kTileElems);
                        PipeBarrier<PIPE_V>();
                        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
                        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                    }
                    const uint64_t d_base = static_cast<uint64_t>(d_o) * frame_elems;
                    if (can_dma24) {
                        DataCopy(res_bf, res_gm[d_base + spatial_off], dma24_rd);
                    } else {
                        for (uint32_t c1 = 0u; c1 < kN1; ++c1) {
                            DataCopy(
                                res_bf[c1 * kSliceElems],
                                res_gm[d_base + static_cast<uint64_t>(c1) * plane_elems + spatial_off],
                                row_cp);
                        }
                    }
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                }

                if (!waited_cube) {
                    CrossCoreWaitFlag(kRingReady + r_slot);
                    waited_cube = true;
                }

                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                {
                    const uint64_t sub_ring_off =
                        static_cast<uint64_t>(r_slot) * kRingSlotElems +
                        static_cast<uint64_t>(lane * kLanePixels + sub * kSubPixels) * kC0;
                    DataCopyParams l2cp(
                        static_cast<uint16_t>(kN1),
                        static_cast<uint16_t>(kSubPixels),
                        static_cast<uint16_t>(kMPixels - kSubPixels),
                        0u);
                    DataCopy(conv_bf, ring_gm[sub_ring_off], l2cp);
                }
                if (is_last_sub) {
                    CrossCoreSetFlag<kPeer, PIPE_MTE2>(kRingDone + r_slot);
                }
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                Cast(x_f32, conv_bf, RoundMode::CAST_NONE, kTileElems);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                PipeBarrier<PIPE_V>();

                // Step 1 (#84 Full-6144 Residual Add: 48 -> 2 PIPE_V barriers!)
                if (do_add) {
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                    Cast(tmp, res_bf, RoundMode::CAST_NONE, kTileElems);
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                    PipeBarrier<PIPE_V>();

                    Add(x_f32, x_f32, tmp, kTileElems);
                    PipeBarrier<PIPE_V>();

                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
                    Cast(sum_bf, x_f32, RoundMode::CAST_RINT, kTileElems);
                    if (do_write_sum) {
                        // Fire sum_out MTE3 immediately while PIPE_V reads sum_bf back into x_f32 (hazard-free RAR!).
                        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                        const uint64_t sum_d_base = static_cast<uint64_t>(d_o) * frame_elems;
                        if (can_dma24) {
                            DataCopy(sum_out_gm[sum_d_base + spatial_off], sum_bf, dma24_wr);
                        } else {
                            for (uint32_t c1 = 0u; c1 < kN1; ++c1) {
                                DataCopy(
                                    sum_out_gm[sum_d_base + static_cast<uint64_t>(c1) * plane_elems + spatial_off],
                                    sum_bf[c1 * kSliceElems],
                                    row_cp);
                            }
                        }
                    }
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
                    if (do_norm) {
                        PipeBarrier<PIPE_V>();
                        Cast(x_f32, sum_bf, RoundMode::CAST_NONE, kTileElems);
                        PipeBarrier<PIPE_V>();
                    }
                }

                if (do_norm) {
                    // Step 2 (#84 Full-6144 Square + exact c1=0..23 ordered sum: 47 -> 24 PIPE_V barriers!)
                    Mul(tmp, x_f32, x_f32, kTileElems);
                    PipeBarrier<PIPE_V>();
                    for (uint32_t c1 = 1u; c1 < kN1; ++c1) {
                        Add(tmp, tmp, tmp[c1 * kSliceElems], kSliceElems);
                        PipeBarrier<PIPE_V>();
                    }
                    WholeReduceSum<float>(ss, tmp, 16, static_cast<uint8_t>(kSubPixels), 1u, 1u, 2u);
                    PipeBarrier<PIPE_V>();

                    Sqrt(inv, ss, kSubPixels);
                    PipeBarrier<PIPE_V>();
                    Maxs(inv, inv, 1e-12f, kSubPixels);
                    PipeBarrier<PIPE_V>();
                    Div(inv, ones, inv, kSubPixels);
                    PipeBarrier<PIPE_V>();

                    auto brcb_u32 = brcb.ReinterpretCast<uint32_t>();
                    auto inv_u32 = inv.ReinterpretCast<uint32_t>();
                    Brcb(brcb_u32, inv_u32, static_cast<uint8_t>(kSubPixels / 8u), BrcbRepeatParams(1u, 8u));
                    PipeBarrier<PIPE_V>();
                    Adds(inv16[0], brcb[0], 0.0f, uint64_t{8}, static_cast<uint8_t>(kSubPixels), UnaryRepeatParams(1u, 1u, 2u, 1u));
                    PipeBarrier<PIPE_V>();
                    Adds(inv16[8], brcb[0], 0.0f, uint64_t{8}, static_cast<uint8_t>(kSubPixels), UnaryRepeatParams(1u, 1u, 2u, 1u));
                    PipeBarrier<PIPE_V>();

                    // Step 3 (#84 Full-6144 SiLU: 168 -> 7 PIPE_V barriers, overlapping prior out_bf MTE3!)
                    for (uint32_t c1 = 0u; c1 < kN1; ++c1) {
                        const uint32_t off = c1 * kSliceElems;
                        Mul(x_f32[off], x_f32[off], inv16, kSliceElems);
                    }
                    PipeBarrier<PIPE_V>();
                    Mul(x_f32, x_f32, g_brc, kTileElems);
                    PipeBarrier<PIPE_V>();
                    Muls(tmp, x_f32, -1.0f, kTileElems);
                    PipeBarrier<PIPE_V>();
                    Exp(tmp, tmp, kTileElems);
                    PipeBarrier<PIPE_V>();
                    Adds(tmp, tmp, 1.0f, kTileElems);
                    PipeBarrier<PIPE_V>();
                    Div(x_f32, x_f32, tmp, kTileElems);
                    PipeBarrier<PIPE_V>();

                    // Deferred MTE3_V wait right before writing out_bf!
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    Cast(out_bf, x_f32, RoundMode::CAST_RINT, kTileElems);
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

                    const uint64_t out_d_base = static_cast<uint64_t>(d_o + pad_t_left) * frame_elems;
                    if (can_dma24) {
                        DataCopy(out_pad_gm[out_d_base + spatial_off], out_bf, dma24_wr);
                    } else {
                        for (uint32_t c1 = 0u; c1 < kN1; ++c1) {
                            DataCopy(
                                out_pad_gm[out_d_base + static_cast<uint64_t>(c1) * plane_elems + spatial_off],
                                out_bf[c1 * kSliceElems],
                                row_cp);
                        }
                    }
                    // Optional Fused `cache_out` write directly from UB (eliminates standalone `ndc_copy_tail`!)
                    if (write_cache) {
                        const uint64_t co_d_base = static_cast<uint64_t>(d_o - cache_d_start) * frame_elems;
                        if (can_dma24) {
                            DataCopy(cache_out_gm[co_d_base + spatial_off], out_bf, dma24_wr);
                        } else {
                            for (uint32_t c1 = 0u; c1 < kN1; ++c1) {
                                DataCopy(
                                    cache_out_gm[co_d_base + static_cast<uint64_t>(c1) * plane_elems + spatial_off],
                                    out_bf[c1 * kSliceElems],
                                    row_cp);
                            }
                        }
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
    TBuf<QuePosition::VECCALC> gamma384_buf_, gamma_brc_buf_, ones_buf_;
    TBuf<QuePosition::VECCALC> conv_bf_buf_, res_bf_buf_;
    TBuf<QuePosition::VECCALC> x_f32_buf_, tmp_f32_buf_;
    TBuf<QuePosition::VECCALC> ss_f32_buf_, inv_f32_buf_, brcb_buf_, inv16_buf_;
    TBuf<QuePosition::VECCALC> out_bf_buf_, sum_bf_buf_;
};

#endif // __DAV_C220_VEC__

} // namespace

#ifndef V84C384_CPU_SIM

#define V84_C384_DEFINE_KERNEL(KNAME, LNAME, MODE, CTRL51, DMA24)                           \
    extern "C" __global__ __aicore__ void KNAME(                                            \
        uint64_t ffts_ctrl,                                                                 \
        GM_ADDR x_gm, GM_ADDR w_gm, GM_ADDR bias_f32_gm, GM_ADDR zero_gm,                   \
        GM_ADDR residual_gm, GM_ADDR gamma_f32_gm,                                          \
        GM_ADDR ring_ws_gm, GM_ADDR out_pad_gm, GM_ADDR sum_out_gm, GM_ADDR cache_out_gm,   \
        uint32_t d_in, uint32_t H, uint32_t W, uint32_t pad_t_left, uint32_t save_t,        \
        float norm_scale, uint32_t has_bias, uint32_t write_sum, uint32_t aic_cores,        \
        GM_ADDR cache_in_gm, uint32_t in_pad_t, uint32_t cache_in_t)                        \
    {                                                                                       \
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);                                  \
        AscendC::SetSyncBaseAddr(ffts_ctrl);                                                \
        (void)ffts_ctrl;                                                                    \
        V84_C384_DISPATCH(MODE, CTRL51, DMA24)                                              \
    }                                                                                       \
    extern "C" void LNAME(V84_C384_LAUNCH_ARGS)                                             \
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
            reinterpret_cast<uint8_t*>(cache_out_gm),                                       \
            d_in, H, W, pad_t_left, save_t, norm_scale, has_bias, write_sum, aic_cores,     \
            const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(cache_in_gm)),            \
            in_pad_t, cache_in_t);                                                          \
    }

#ifdef __DAV_C220_CUBE__
#define V84_C384_DISPATCH(MODE, CTRL51, DMA24)                                              \
    (void)residual_gm; (void)gamma_f32_gm; (void)out_pad_gm; (void)sum_out_gm;              \
    (void)cache_out_gm; (void)pad_t_left; (void)save_t; (void)norm_scale; (void)write_sum;  \
    ProduceConv3dC384V84<CTRL51>(x_gm, w_gm, bias_f32_gm, zero_gm, ring_ws_gm,              \
                                 d_in, H, W, has_bias, aic_cores,                           \
                                 cache_in_gm, in_pad_t, cache_in_t);
#elif defined(__DAV_C220_VEC__)
#define V84_C384_DISPATCH(MODE, CTRL51, DMA24)                                              \
    (void)x_gm; (void)w_gm; (void)bias_f32_gm; (void)zero_gm; (void)has_bias;               \
    (void)cache_in_gm; (void)in_pad_t; (void)cache_in_t;                                    \
    Conv3dC384EpilogueVecV84<MODE, DMA24> vec;                                              \
    vec.Run(residual_gm, gamma_f32_gm, ring_ws_gm, out_pad_gm, sum_out_gm, cache_out_gm,    \
            d_in, H, W, pad_t_left, save_t, norm_scale, write_sum, aic_cores);
#else
#define V84_C384_DISPATCH(MODE, CTRL51, DMA24)
#endif

V84_C384_DEFINE_KERNEL(v84_c384_rms_k,     launch_v84_c384_rmsnorm_silu,            kModeRmsSilu,    false, false)
V84_C384_DEFINE_KERNEL(v84_c384_add_rms_k, launch_v84_c384_add_rmsnorm_silu,        kModeAddRmsSilu, false, false)
V84_C384_DEFINE_KERNEL(v84_c384_add_k,     launch_v84_c384_add_only,                kModeAddOnly,    false, false)

V84_C384_DEFINE_KERNEL(v84_c384_rms_c51_k,     launch_v84_c384_rmsnorm_silu_ctrl51,     kModeRmsSilu,    true,  false)
V84_C384_DEFINE_KERNEL(v84_c384_add_rms_c51_k, launch_v84_c384_add_rmsnorm_silu_ctrl51, kModeAddRmsSilu, true,  false)
V84_C384_DEFINE_KERNEL(v84_c384_add_c51_k,     launch_v84_c384_add_only_ctrl51,         kModeAddOnly,    true,  false)

V84_C384_DEFINE_KERNEL(v84_c384_rms_d24_k,     launch_v84_c384_rmsnorm_silu_dma24,      kModeRmsSilu,    false, true)
V84_C384_DEFINE_KERNEL(v84_c384_add_rms_d24_k, launch_v84_c384_add_rmsnorm_silu_dma24,  kModeAddRmsSilu, false, true)
V84_C384_DEFINE_KERNEL(v84_c384_add_d24_k,     launch_v84_c384_add_only_dma24,          kModeAddOnly,    false, true)

V84_C384_DEFINE_KERNEL(v84_c384_rms_d24_c51_k,     launch_v84_c384_rmsnorm_silu_dma24_ctrl51,     kModeRmsSilu,    true, true)
V84_C384_DEFINE_KERNEL(v84_c384_add_rms_d24_c51_k, launch_v84_c384_add_rmsnorm_silu_dma24_ctrl51, kModeAddRmsSilu, true, true)
V84_C384_DEFINE_KERNEL(v84_c384_add_d24_c51_k,     launch_v84_c384_add_only_dma24_ctrl51,         kModeAddOnly,    true, true)

#undef V84_C384_DISPATCH
#undef V84_C384_DEFINE_KERNEL

#endif // !V84C384_CPU_SIM
