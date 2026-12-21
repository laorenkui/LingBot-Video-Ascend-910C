// Weapon #75-R5 (`v75_r5_vae_up2_2x_mix`): Direct-Fixpipe + 4-Slot 1-Way Ring + True L1A Prefetch + Frame-Outer!
//
// Zero external CATLASS dependency; zero C++ lambdas in `__aicore__` device code.
// Hardware FFTS flag partition (ALL 8 flags 0..7 dedicated to 4-slot 1-way `in_ring`):
//   - kInReady (0..3): AIV (PIPE_MTE3) -> AIC (wait): in_ring[slot] 68 KiB expanded patch ready
//   - kInDone  (4..7): AIC (PIPE_MTE2) -> AIV (wait): in_ring[slot] copied to L1A, safe to refill
//   - ZERO `out_ring`, ZERO `ScatterOne`, ZERO `kOutReady/kOutDone` — Cube writes `out_gm` directly via Fixpipe!

#include "v75_r5_launch.h"

#ifndef V75_CPU_SIM
#include "kernel_operator.h"
#endif

#ifndef V75_CTRL51
#define V75_CTRL51 0
#endif

namespace {

using namespace AscendC;
using namespace v75_r5;

constexpr uint8_t kPeer = 2u;
constexpr uint16_t kInReady = 0u;  // 0, 1, 2, 3
constexpr uint16_t kInDone  = 4u;  // 4, 5, 6, 7

__aicore__ inline uint32_t aligned_grp_blocks(uint32_t plane_blocks)
{
    return ((kC1Sub * plane_blocks + 15u) / 16u) * 16u;
}

template <uint32_t D_CHUNK, bool FRAME_OUTER>
struct TileIterR5 {
    uint32_t core;
    uint32_t aic_cores;
    uint32_t n_wo;
    uint32_t n_spatial;
    uint32_t n_dchunks;
    uint32_t total_work;
    uint32_t d_chunk_eff;
    uint32_t T;
    uint32_t H_out;
    uint32_t W_out;
    uint32_t crop_ws;

    uint32_t work;
    uint32_t d_o;
    uint32_t d_end;
    uint32_t ho0;
    uint32_t wo0;
    PatchGeom2x geom;

    __aicore__ inline bool init(
        uint32_t c, uint32_t cores, uint32_t t_len, uint32_t h_in, uint32_t ws, uint32_t wc)
    {
        if (c >= cores || cores == 0u || t_len == 0u || h_in == 0u || wc == 0u) {
            return false;
        }
        core = c;
        aic_cores = cores;
        T = t_len;
        H_out = 2u * h_in;
        W_out = 2u * wc;
        crop_ws = ws;
        const uint32_t n_ho = (H_out + kHoTile - 1u) / kHoTile;
        n_wo = (W_out + kWoTile - 1u) / kWoTile;
        n_spatial = n_ho * n_wo;
        if constexpr (FRAME_OUTER) {
            d_chunk_eff = 1u;
            n_dchunks = T;
            total_work = T * n_spatial;
        } else {
            d_chunk_eff = (D_CHUNK == 0u || D_CHUNK > T) ? T : D_CHUNK;
            n_dchunks = (T + d_chunk_eff - 1u) / d_chunk_eff;
            total_work = n_spatial * n_dchunks;
        }
        if (core >= total_work) {
            return false;
        }
        work = core;
        load_work();
        return true;
    }

    __aicore__ inline void load_work()
    {
        uint32_t sp_id = 0u;
        if constexpr (FRAME_OUTER) {
            d_o = work / n_spatial;
            sp_id = work % n_spatial;
            d_end = d_o + 1u;
        } else {
            sp_id = work / n_dchunks;
            const uint32_t dc_id = work % n_dchunks;
            d_o = dc_id * d_chunk_eff;
            d_end = MinU32(d_o + d_chunk_eff, T);
        }
        const uint32_t ho_idx = sp_id / n_wo;
        const uint32_t wo_idx = sp_id % n_wo;
        ho0 = ho_idx * kHoTile;
        wo0 = wo_idx * kWoTile;
        geom = make_patch_geom_2x(ho0, wo0, H_out, W_out, crop_ws);
    }

    __aicore__ inline bool advance()
    {
        if constexpr (!FRAME_OUTER) {
            ++d_o;
            if (d_o < d_end) {
                return true;
            }
        }
        work += aic_cores;
        if (work >= total_work) {
            return false;
        }
        load_work();
        return true;
    }
};

#if defined(__DAV_C220_CUBE__) || defined(V75_CPU_SIM_CUBE)

constexpr IsResetLoad3dConfig kLoad3dCfg = {true, true};

template <uint32_t D_CHUNK, bool FRAME_OUTER, bool L1A_PREFETCH>
__aicore__ inline void RunCubeUp2R5(
    GM_ADDR w_addr,
    GM_ADDR bias_f32_addr,
    GM_ADDR ring_ws_addr,
    GM_ADDR out_addr,
    uint32_t T,
    uint32_t H_in,
    uint32_t crop_ws,
    uint32_t crop_wc,
    uint32_t has_bias,
    uint32_t aic_cores)
{
    const uint32_t core = GetBlockIdx();
    TileIterR5<D_CHUNK, FRAME_OUTER> it;
    if (!it.init(core, aic_cores, T, H_in, crop_ws, crop_wc)) {
        return;
    }

    const uint32_t H_out = 2u * H_in;
    const uint32_t W_out = 2u * crop_wc;
    const uint64_t out_plane_elems = static_cast<uint64_t>(H_out) * static_cast<uint64_t>(W_out) * kC0;
    const uint64_t out_frame_elems = static_cast<uint64_t>(kN1) * out_plane_elems;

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

    LocalTensor<bfloat16_t> l1B = l1_raw[0].ReinterpretCast<bfloat16_t>();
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

    GlobalTensor<bfloat16_t> w_gm, in_ring_gm, out_gm;
    GlobalTensor<float> bias_gm;
    w_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w_addr));
    bias_gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bias_f32_addr));
    __gm__ bfloat16_t* core_ring =
        reinterpret_cast<__gm__ bfloat16_t*>(ring_ws_addr) + static_cast<uint64_t>(core) * kInRingElemsPerCore;
    in_ring_gm.SetGlobalBuffer(core_ring, kInRingElemsPerCore);
    out_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_addr));

    if (has_bias != 0u) {
        auto l1_bias = l1A[0].ReinterpretCast<float>();
        DataCopyParams b_gm2l1(1u, static_cast<uint16_t>((kCout * sizeof(float)) / 32u), 0u, 0u);
        DataCopy(l1_bias, bias_gm, b_gm2l1);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

        DataCopyParams b_l12bt(1u, static_cast<uint16_t>((kCout * sizeof(float)) / 64u), 0u, 0u);
        DataCopy(l0Bias, l1_bias, b_l12bt);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
    }

    {
        DataCopyParams w_cp(1u, static_cast<uint16_t>(kWBytes / 32u), 0u, 0u);
        DataCopy(l1B, w_gm, w_cp);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
    }

#if V75_CTRL51
    AscendC::SetMMLayoutTransform(true);
#endif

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
    fp.srcStride = static_cast<uint16_t>(kMPixels);
    fp.dstStride = static_cast<uint32_t>(H_out * W_out);
    fp.quantPre = QuantMode_t::F322BF16;
    fp.reluEn = false;
    fp.unitFlag = 0u;

    uint32_t l0_slot = 0u;
    uint32_t tile_seq = 0u;

    if constexpr (L1A_PREFETCH) {
        // True non-blocking double-buffered L1A prefetch over a 4-slot 1-way in_ring!
        // AIV runs 2-4 tiles ahead with ZERO circular wait -> MTE2(k+1) || Mmad(k) || Fixpipe(k-1)!
        TileIterR5<D_CHUNK, FRAME_OUTER> it_next = it;
        bool has_next = it_next.advance();

        {
            const PatchGeom2x& g0 = it.geom;
            const uint32_t tb0 = kC1Groups * aligned_grp_blocks(g0.hy_l1 * g0.wx_l1);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            CrossCoreWaitFlag(kInReady + 0u);
            DataCopyParams in_cp0(1u, static_cast<uint16_t>(tb0), 0u, 0u);
            DataCopy(l1A[0], in_ring_gm[0], in_cp0);
            CrossCoreSetFlag<kPeer, PIPE_MTE2>(kInDone + 0u);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        }

        while (true) {
            const uint32_t l1_slot = tile_seq & 1u;
            const event_t slot_ev = static_cast<event_t>(l1_slot);
            const PatchGeom2x g = it.geom;
            const uint32_t cur_d = it.d_o;
            const uint32_t grp_blocks = aligned_grp_blocks(g.hy_l1 * g.wx_l1);

            if (has_next) {
                const uint32_t n_l1 = (tile_seq + 1u) & 1u;
                const event_t n_ev = static_cast<event_t>(n_l1);
                const uint16_t n_ring = static_cast<uint16_t>((tile_seq + 1u) & kRingMask);
                const PatchGeom2x& gn = it_next.geom;
                const uint32_t tbn = kC1Groups * aligned_grp_blocks(gn.hy_l1 * gn.wx_l1);
                WaitFlag<HardEvent::MTE1_MTE2>(n_ev);
                CrossCoreWaitFlag(kInReady + n_ring);
                DataCopyParams in_cpn(1u, static_cast<uint16_t>(tbn), 0u, 0u);
                DataCopy(l1A[n_l1], in_ring_gm[static_cast<uint64_t>(n_ring) * kInRingSlotElems], in_cpn);
                CrossCoreSetFlag<kPeer, PIPE_MTE2>(kInDone + n_ring);
                SetFlag<HardEvent::MTE2_MTE1>(n_ev);
            }

            ld3d.padList[0] = g.pad_l;
            ld3d.padList[1] = g.pad_r;
            ld3d.padList[2] = g.pad_t;
            ld3d.padList[3] = g.pad_b;
            ld3d.l1H = static_cast<uint16_t>(g.hy_l1);
            ld3d.l1W = static_cast<uint16_t>(g.wx_l1);

            WaitFlag<HardEvent::MTE2_MTE1>(slot_ev);
            WaitFlag<HardEvent::FIX_M>(slot_ev);

            uint32_t k_step = 0u;
            for (uint32_t grp = 0u; grp < kC1Groups; ++grp) {
                const uint32_t l1a_grp_off = grp * grp_blocks * kC0;
                for (uint32_t s = 0u; s < kStepsPerGrp; ++s) {
                    const event_t l0_ev = static_cast<event_t>(l0_slot);
                    WaitFlag<HardEvent::M_MTE1>(l0_ev);

                    ld3d.kStartPt = static_cast<uint16_t>(s * kKL0);
                    LoadData<bfloat16_t, kLoad3dCfg>(l0A[l0_slot], l1A[l1_slot][l1a_grp_off], ld3d);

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
                        Mmad(l0C[l1_slot], l0A[l0_slot], l0B[l0_slot], l0Bias, mp);
                    } else {
                        mp.cmatrixInitVal = (k_step == 0u);
                        Mmad(l0C[l1_slot], l0A[l0_slot], l0B[l0_slot], mp);
                    }

                    SetFlag<HardEvent::M_MTE1>(l0_ev);
                    l0_slot = 1u - l0_slot;
                    ++k_step;
                }
            }
            SetFlag<HardEvent::MTE1_MTE2>(slot_ev);

            SetFlag<HardEvent::M_FIX>(slot_ev);
            WaitFlag<HardEvent::M_FIX>(slot_ev);
            fp.mSize = static_cast<uint16_t>(g.wo_actual);
            const uint64_t out_base =
                static_cast<uint64_t>(cur_d) * out_frame_elems +
                (static_cast<uint64_t>(g.ho0) * static_cast<uint64_t>(W_out) + static_cast<uint64_t>(g.wo0)) * kC0;
            for (uint32_t r = 0u; r < g.ho_actual; ++r) {
                const uint64_t gm_row_off = out_base + static_cast<uint64_t>(r) * static_cast<uint64_t>(W_out) * kC0;
                const uint32_t l0c_row_off = r * kWoTile * kC0;
                Fixpipe<bfloat16_t, float, CFG_NZ>(out_gm[gm_row_off], l0C[l1_slot][l0c_row_off], fp);
            }
            SetFlag<HardEvent::FIX_M>(slot_ev);

            ++tile_seq;
            if (!has_next) {
                break;
            }
            it = it_next;
            has_next = it_next.advance();
        }
    } else {
        do {
            const uint32_t l1_slot = tile_seq & 1u;
            const event_t slot_ev = static_cast<event_t>(l1_slot);
            const uint16_t r_slot = static_cast<uint16_t>(tile_seq & kRingMask);
            const PatchGeom2x& g = it.geom;
            const uint32_t grp_blocks = aligned_grp_blocks(g.hy_l1 * g.wx_l1);
            const uint32_t total_blocks = kC1Groups * grp_blocks;

            WaitFlag<HardEvent::MTE1_MTE2>(slot_ev);
            CrossCoreWaitFlag(kInReady + r_slot);
            DataCopyParams in_cp(1u, static_cast<uint16_t>(total_blocks), 0u, 0u);
            DataCopy(l1A[l1_slot], in_ring_gm[static_cast<uint64_t>(r_slot) * kInRingSlotElems], in_cp);
            CrossCoreSetFlag<kPeer, PIPE_MTE2>(kInDone + r_slot);
            SetFlag<HardEvent::MTE2_MTE1>(slot_ev);

            ld3d.padList[0] = g.pad_l;
            ld3d.padList[1] = g.pad_r;
            ld3d.padList[2] = g.pad_t;
            ld3d.padList[3] = g.pad_b;
            ld3d.l1H = static_cast<uint16_t>(g.hy_l1);
            ld3d.l1W = static_cast<uint16_t>(g.wx_l1);

            WaitFlag<HardEvent::MTE2_MTE1>(slot_ev);
            WaitFlag<HardEvent::FIX_M>(slot_ev);

            uint32_t k_step = 0u;
            for (uint32_t grp = 0u; grp < kC1Groups; ++grp) {
                const uint32_t l1a_grp_off = grp * grp_blocks * kC0;
                for (uint32_t s = 0u; s < kStepsPerGrp; ++s) {
                    const event_t l0_ev = static_cast<event_t>(l0_slot);
                    WaitFlag<HardEvent::M_MTE1>(l0_ev);

                    ld3d.kStartPt = static_cast<uint16_t>(s * kKL0);
                    LoadData<bfloat16_t, kLoad3dCfg>(l0A[l0_slot], l1A[l1_slot][l1a_grp_off], ld3d);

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
                        Mmad(l0C[l1_slot], l0A[l0_slot], l0B[l0_slot], l0Bias, mp);
                    } else {
                        mp.cmatrixInitVal = (k_step == 0u);
                        Mmad(l0C[l1_slot], l0A[l0_slot], l0B[l0_slot], mp);
                    }

                    SetFlag<HardEvent::M_MTE1>(l0_ev);
                    l0_slot = 1u - l0_slot;
                    ++k_step;
                }
            }
            SetFlag<HardEvent::MTE1_MTE2>(slot_ev);

            SetFlag<HardEvent::M_FIX>(slot_ev);
            WaitFlag<HardEvent::M_FIX>(slot_ev);
            fp.mSize = static_cast<uint16_t>(g.wo_actual);
            const uint64_t out_base =
                static_cast<uint64_t>(it.d_o) * out_frame_elems +
                (static_cast<uint64_t>(g.ho0) * static_cast<uint64_t>(W_out) + static_cast<uint64_t>(g.wo0)) * kC0;
            for (uint32_t r = 0u; r < g.ho_actual; ++r) {
                const uint64_t gm_row_off = out_base + static_cast<uint64_t>(r) * static_cast<uint64_t>(W_out) * kC0;
                const uint32_t l0c_row_off = r * kWoTile * kC0;
                Fixpipe<bfloat16_t, float, CFG_NZ>(out_gm[gm_row_off], l0C[l1_slot][l0c_row_off], fp);
            }
            SetFlag<HardEvent::FIX_M>(slot_ev);

            ++tile_seq;
        } while (it.advance());
    }

    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
    WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
    WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
    PipeBarrier<PIPE_ALL>();
#if V75_CTRL51
    AscendC::SetMMLayoutTransform(false);
#endif
}

#endif // __DAV_C220_CUBE__

#if defined(__DAV_C220_VEC__) || defined(V75_CPU_SIM_VEC)

template <uint32_t D_CHUNK, bool FRAME_OUTER>
class Up2ExpandOnlyVecR5 {
    static constexpr uint32_t kBanks = 2u;
    static constexpr uint32_t kSrcPlaneMaxElems = kMaxSrcH * kMaxSrcW * kC0;     // 960
    static constexpr uint32_t kSrcTotalElems = kC1PerLane * kSrcPlaneMaxElems;   // 5,760
    static constexpr uint32_t kExpPlaneMaxElems = kMaxExpH * kMaxExpW * kC0;     // 2,880
    static constexpr uint32_t kExpTotalElems = kC1PerLane * kExpPlaneMaxElems;   // 17,280

    static constexpr uint32_t kSrcBytes = kSrcTotalElems * sizeof(bfloat16_t);   // 11,520 B
    static constexpr uint32_t kAddBytes = kSrcTotalElems * sizeof(bfloat16_t);   // 11,520 B
    static constexpr uint32_t kTmpF32Bytes = kSrcPlaneMaxElems * sizeof(float);  // 3,840 B
    static constexpr uint32_t kExpBytes = kExpTotalElems * sizeof(bfloat16_t);   // 34,560 B
    static_assert(kBanks * (kSrcBytes + kAddBytes + kExpBytes) + 2u * kTmpF32Bytes == 122880u,
                  "Up2ExpandOnlyVecR5 UB expected 120 KiB");
    static_assert(kBanks * (kSrcBytes + kAddBytes + kExpBytes) + 2u * kTmpF32Bytes <= 192u * 1024u,
                  "Up2ExpandOnlyVecR5 UB exceeds 192 KiB");

public:
    __aicore__ inline void ExpandOne(const TileIterR5<D_CHUNK, FRAME_OUTER>& ti, uint16_t r_slot, bool wait_in_done)
    {
        const uint32_t bank = static_cast<uint32_t>(r_slot) & 1u;
        const event_t ev = static_cast<event_t>(bank);
        const LocalTensor<bfloat16_t>& src_bf = src_bf_[bank];
        const LocalTensor<bfloat16_t>& add_bf = add_bf_[bank];
        const LocalTensor<bfloat16_t>& exp_bf = exp_bf_[bank];

        const PatchGeom2x& g = ti.geom;
        const uint32_t src_row_elems = g.wi_src * kC0;
        const uint32_t src_plane_elems = g.hi_src * src_row_elems;
        const uint32_t plane_blocks = g.hy_l1 * g.wx_l1;
        const uint32_t exp_row_elems = g.wx_l1 * kC0;
        const uint32_t exp_plane_elems = plane_blocks * kC0;
        const uint32_t grp_blocks = aligned_grp_blocks(plane_blocks);
        const uint64_t d_base = static_cast<uint64_t>(ti.d_o) * in_frame_elems_;
        const uint64_t sp_off =
            (static_cast<uint64_t>(g.iy0) * static_cast<uint64_t>(W_in_) + static_cast<uint64_t>(g.ix0)) * kC0;

        WaitFlag<HardEvent::V_MTE2>(ev);
        DataCopyParams rcp(
            static_cast<uint16_t>(g.hi_src),
            static_cast<uint16_t>(g.wi_src),
            static_cast<uint16_t>(W_in_ - g.wi_src),
            0u);
        for (uint32_t cs = 0u; cs < kC1PerLane; ++cs) {
            const uint64_t gm_off = d_base + static_cast<uint64_t>(c1_base_ + cs) * in_plane_elems_ + sp_off;
            DataCopy(src_bf[cs * src_plane_elems], x_gm_[gm_off], rcp);
            if (has_add_ != 0u) {
                DataCopy(add_bf[cs * src_plane_elems], h_add_gm_[gm_off], rcp);
            }
        }
        SetFlag<HardEvent::MTE2_V>(ev);
        WaitFlag<HardEvent::MTE2_V>(ev);

        if (has_add_ != 0u) {
            for (uint32_t cs = 0u; cs < kC1PerLane; ++cs) {
                const uint32_t off = cs * src_plane_elems;
                Cast(tmp1_f32_, src_bf[off], RoundMode::CAST_NONE, src_plane_elems);
                Cast(tmp2_f32_, add_bf[off], RoundMode::CAST_NONE, src_plane_elems);
                PipeBarrier<PIPE_V>();
                Add(tmp1_f32_, tmp1_f32_, tmp2_f32_, src_plane_elems);
                PipeBarrier<PIPE_V>();
                Cast(src_bf[off], tmp1_f32_, RoundMode::CAST_RINT, src_plane_elems);
                PipeBarrier<PIPE_V>();
            }
        }

        WaitFlag<HardEvent::MTE3_V>(ev);

        auto src_u16 = src_bf.ReinterpretCast<uint16_t>();
        auto exp_u16 = exp_bf.ReinterpretCast<uint16_t>();
        if (g.need_zero_pad) {
            Duplicate(exp_u16, static_cast<uint16_t>(0u), kC1PerLane * exp_plane_elems);
            PipeBarrier<PIPE_V>();
        }

        const bool full_inner =
            !g.need_zero_pad &&
            g.hy_valid == 10u && g.wx_valid == 18u &&
            g.hy_l1 == 10u && g.wx_l1 == 18u &&
            g.hi_src == 6u && g.wi_src == 10u &&
            ((g.uy0 & 1u) != 0u) && ((g.ux0 & 1u) != 0u);

        if (full_inner) {
            // Wide-Or fast path (89.51% interior tiles): 180 -> 36 Or calls/lane!
            const BinaryRepeatParams wide(2u, 1u, 1u, 36u, 10u, 10u);
            const BinaryRepeatParams tail(1u, 1u, 1u, 36u, 10u, 10u);
            for (uint32_t cs = 0u; cs < kC1PerLane; ++cs) {
                const uint32_t d_cs = cs * (10u * 18u * 16u);
                const uint32_t s_cs = cs * (6u * 10u * 16u);
                for (uint32_t p = 0u; p < 2u; ++p) {
                    const uint32_t d = d_cs + p * (18u * 16u);
                    const uint32_t s = s_cs + p * (10u * 16u);
                    Or(exp_u16[d], src_u16[s], src_u16[s], uint64_t{128}, uint8_t{5}, wide);
                    Or(exp_u16[d + 16u], src_u16[s + 16u], src_u16[s + 16u], uint64_t{128}, uint8_t{5}, wide);
                    Or(exp_u16[d + 256u], src_u16[s + 128u], src_u16[s + 128u], uint64_t{32}, uint8_t{5}, tail);
                }
            }
        } else {
            const bool ux0_odd = (g.ux0 & 1u) != 0u;
            const BinaryRepeatParams rep_1to2(1u, 1u, 1u, 2u, 1u, 1u);
            const BinaryRepeatParams rep_1to1(1u, 1u, 1u, 1u, 1u, 1u);

            for (uint32_t cs = 0u; cs < kC1PerLane; ++cs) {
                const uint32_t s_base = cs * src_plane_elems;
                const uint32_t e_base = cs * exp_plane_elems;
                for (uint32_t dy = 0u; dy < g.hy_valid; ++dy) {
                    const uint32_t sy = ((g.uy0 + dy) >> 1u) - g.iy0;
                    const uint32_t s_off = s_base + sy * src_row_elems;
                    const uint32_t d_off = e_base + dy * exp_row_elems;
                    if (!ux0_odd) {
                        const uint32_t n_even = (g.wx_valid + 1u) >> 1u;
                        const uint32_t n_odd = g.wx_valid >> 1u;
                        Or(exp_u16[d_off], src_u16[s_off], src_u16[s_off],
                           uint64_t{16}, static_cast<uint8_t>(n_even), rep_1to2);
                        if (n_odd > 0u) {
                            Or(exp_u16[d_off + kC0], src_u16[s_off], src_u16[s_off],
                               uint64_t{16}, static_cast<uint8_t>(n_odd), rep_1to2);
                        }
                    } else {
                        const uint32_t n_odd = g.wx_valid >> 1u;
                        const uint32_t n_even2 = (g.wx_valid - 1u) >> 1u;
                        Or(exp_u16[d_off], src_u16[s_off], src_u16[s_off],
                           uint64_t{16}, static_cast<uint8_t>(1u), rep_1to1);
                        if (n_odd > 0u) {
                            Or(exp_u16[d_off + kC0], src_u16[s_off + kC0], src_u16[s_off + kC0],
                               uint64_t{16}, static_cast<uint8_t>(n_odd), rep_1to2);
                        }
                        if (n_even2 > 0u) {
                            Or(exp_u16[d_off + 2u * kC0], src_u16[s_off + kC0], src_u16[s_off + kC0],
                               uint64_t{16}, static_cast<uint8_t>(n_even2), rep_1to2);
                        }
                    }
                }
            }
        }
        SetFlag<HardEvent::V_MTE2>(ev);
        SetFlag<HardEvent::V_MTE3>(ev);

        // Deferred wait: GM read + Wide-Or already finished before checking Cube's kInDone!
        if (wait_in_done) {
            CrossCoreWaitFlag(kInDone + r_slot);
        }
        WaitFlag<HardEvent::V_MTE3>(ev);

        const uint64_t slot_base = static_cast<uint64_t>(r_slot) * kInRingSlotElems;
        if (lane_ == 0u) {
            DataCopyParams w0(1u, static_cast<uint16_t>(4u * plane_blocks), 0u, 0u);
            DataCopy(in_ring_gm_[slot_base], exp_bf[0], w0);
            DataCopyParams w1(1u, static_cast<uint16_t>(2u * plane_blocks), 0u, 0u);
            DataCopy(in_ring_gm_[slot_base + static_cast<uint64_t>(grp_blocks) * kC0],
                     exp_bf[4u * exp_plane_elems], w1);
        } else {
            DataCopyParams w1(1u, static_cast<uint16_t>(2u * plane_blocks), 0u, 0u);
            DataCopy(in_ring_gm_[slot_base + static_cast<uint64_t>(grp_blocks + 2u * plane_blocks) * kC0],
                     exp_bf[0], w1);
            DataCopyParams w2(1u, static_cast<uint16_t>(4u * plane_blocks), 0u, 0u);
            DataCopy(in_ring_gm_[slot_base + static_cast<uint64_t>(2u * grp_blocks) * kC0],
                     exp_bf[2u * exp_plane_elems], w2);
        }
        CrossCoreSetFlag<kPeer, PIPE_MTE3>(kInReady + r_slot);
        SetFlag<HardEvent::MTE3_V>(ev);
    }

    __aicore__ inline void Run(
        GM_ADDR x_addr,
        GM_ADDR h_add_addr,
        GM_ADDR ring_ws_addr,
        uint32_t T,
        uint32_t H_in,
        uint32_t W_in,
        uint32_t crop_ws,
        uint32_t crop_wc,
        uint32_t has_add,
        uint32_t aic_cores)
    {
        const uint32_t sub_num = GetSubBlockNum();
        const uint32_t core = GetBlockIdx() / sub_num;
        lane_ = GetSubBlockIdx();
        TileIterR5<D_CHUNK, FRAME_OUTER> it;
        if (!it.init(core, aic_cores, T, H_in, crop_ws, crop_wc)) {
            return;
        }

        W_in_ = W_in;
        has_add_ = has_add;
        c1_base_ = lane_ * kC1PerLane;
        in_plane_elems_ = static_cast<uint64_t>(H_in) * static_cast<uint64_t>(W_in) * kC0;
        in_frame_elems_ = static_cast<uint64_t>(kC1) * in_plane_elems_;

        x_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_addr));
        if (has_add_ != 0u) {
            h_add_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(h_add_addr));
        }
        __gm__ bfloat16_t* core_ring =
            reinterpret_cast<__gm__ bfloat16_t*>(ring_ws_addr) + static_cast<uint64_t>(core) * kInRingElemsPerCore;
        in_ring_gm_.SetGlobalBuffer(core_ring, kInRingElemsPerCore);

        for (uint32_t b = 0u; b < kBanks; ++b) {
            pipe_.InitBuffer(src_buf_[b], kSrcBytes);
            pipe_.InitBuffer(add_buf_[b], kAddBytes);
            pipe_.InitBuffer(exp_buf_[b], kExpBytes);
            src_bf_[b] = src_buf_[b].template Get<bfloat16_t>();
            add_bf_[b] = add_buf_[b].template Get<bfloat16_t>();
            exp_bf_[b] = exp_buf_[b].template Get<bfloat16_t>();
        }
        pipe_.InitBuffer(tmp1_buf_, kTmpF32Bytes);
        pipe_.InitBuffer(tmp2_buf_, kTmpF32Bytes);
        tmp1_f32_ = tmp1_buf_.Get<float>();
        tmp2_f32_ = tmp2_buf_.Get<float>();

        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);

        uint32_t prod_seq = 0u;
        do {
            const uint16_t r_slot = static_cast<uint16_t>(prod_seq & kRingMask);
            ExpandOne(it, r_slot, prod_seq >= kRingSlots);
            ++prod_seq;
        } while (it.advance());

        const uint32_t drain_begin = (prod_seq > kRingSlots) ? (prod_seq - kRingSlots) : 0u;
        for (uint32_t tk = drain_begin; tk < prod_seq; ++tk) {
            CrossCoreWaitFlag(kInDone + static_cast<uint16_t>(tk & kRingMask));
        }

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        PipeBarrier<PIPE_ALL>();
    }

private:
    TPipe pipe_;
    TBuf<QuePosition::VECCALC> src_buf_[kBanks], add_buf_[kBanks], exp_buf_[kBanks];
    TBuf<QuePosition::VECCALC> tmp1_buf_, tmp2_buf_;
    LocalTensor<bfloat16_t> src_bf_[kBanks], add_bf_[kBanks], exp_bf_[kBanks];
    LocalTensor<float> tmp1_f32_, tmp2_f32_;
    GlobalTensor<bfloat16_t> x_gm_, h_add_gm_, in_ring_gm_;
    uint32_t lane_ = 0u;
    uint32_t W_in_ = 0u;
    uint32_t has_add_ = 0u;
    uint32_t c1_base_ = 0u;
    uint64_t in_plane_elems_ = 0u;
    uint64_t in_frame_elems_ = 0u;
};

#endif // __DAV_C220_VEC__

} // namespace

#ifndef V75_CPU_SIM

#define V75_R5_DEFINE_KERNEL(KNAME, LNAME, D_CHUNK, FRAME_OUTER, L1A_PREFETCH)              \
    extern "C" __global__ __aicore__ void KNAME(                                            \
        uint64_t ffts_ctrl,                                                                 \
        GM_ADDR x_gm, GM_ADDR h_add_gm, GM_ADDR w_gm, GM_ADDR bias_f32_gm,                  \
        GM_ADDR ring_ws_gm, GM_ADDR out_gm,                                                 \
        uint32_t T, uint32_t H_in, uint32_t W_in, uint32_t crop_ws, uint32_t crop_wc,       \
        uint32_t has_add, uint32_t has_bias, uint32_t aic_cores)                            \
    {                                                                                       \
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);                                  \
        AscendC::SetSyncBaseAddr(ffts_ctrl);                                                \
        (void)ffts_ctrl;                                                                    \
        V75_R5_DISPATCH(D_CHUNK, FRAME_OUTER, L1A_PREFETCH)                                 \
    }                                                                                       \
    extern "C" void LNAME(V75_R5_LAUNCH_ARGS)                                               \
    {                                                                                       \
        KNAME<<<aic_cores, nullptr, stream>>>(                                              \
            ffts_ctrl,                                                                      \
            const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(x_gm)),                   \
            const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(h_add_gm)),               \
            const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(w_gm)),                   \
            const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(bias_f32_gm)),            \
            reinterpret_cast<uint8_t*>(ring_ws_gm),                                         \
            reinterpret_cast<uint8_t*>(out_gm),                                             \
            T, H_in, W_in, crop_ws, crop_wc, has_add, has_bias, aic_cores);                 \
    }

#ifdef __DAV_C220_CUBE__
#define V75_R5_DISPATCH(D_CHUNK, FRAME_OUTER, L1A_PREFETCH)                                 \
    (void)x_gm; (void)h_add_gm; (void)W_in; (void)has_add;                                  \
    RunCubeUp2R5<D_CHUNK, FRAME_OUTER, L1A_PREFETCH>(                                       \
        w_gm, bias_f32_gm, ring_ws_gm, out_gm, T, H_in, crop_ws, crop_wc, has_bias, aic_cores);
#elif defined(__DAV_C220_VEC__)
#define V75_R5_DISPATCH(D_CHUNK, FRAME_OUTER, L1A_PREFETCH)                                 \
    (void)w_gm; (void)bias_f32_gm; (void)out_gm; (void)has_bias;                            \
    Up2ExpandOnlyVecR5<D_CHUNK, FRAME_OUTER> vec;                                           \
    vec.Run(x_gm, h_add_gm, ring_ws_gm, T, H_in, W_in, crop_ws, crop_wc, has_add, aic_cores);
#else
#define V75_R5_DISPATCH(D_CHUNK, FRAME_OUTER, L1A_PREFETCH)
#endif

V75_R5_DEFINE_KERNEL(v75_r5_direct_d8_k, launch_v75_r5_direct_d8, 8u, false, false)
V75_R5_DEFINE_KERNEL(v75_r5_direct_l1p_d8_k, launch_v75_r5_direct_l1p_d8, 8u, false, true)
V75_R5_DEFINE_KERNEL(v75_r5_direct_l1p_frame_k, launch_v75_r5_direct_l1p_frame, 1u, true, true)

#undef V75_R5_DISPATCH
#undef V75_R5_DEFINE_KERNEL

#endif // !V75_CPU_SIM
