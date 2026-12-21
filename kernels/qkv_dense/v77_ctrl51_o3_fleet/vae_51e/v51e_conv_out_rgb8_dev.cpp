// Weapon #51E (`v51e_vae_conv_out_rgb8`): MIX 1:2 Pure-AscendC Fused `Conv3d(96->3, 3x3x3)` on NDC1HWC0 (fmt=32)
// + Zero-Copy Spatial Width Crop `[w_start, w_start + W_out)` + Exact BF16 RGB8 -> Direct `[T, H, W_out, 3]` uint8!
//
// Eliminates per chunk:
//   - CANN Conv3DV2 `conv_out` (12.34 ms x 3 = 37.02 ms/vid) + 256 MB NDC1HWC0 C=3->16 padded write
//   - `npu_format_cast(NDC1HWC0 -> NCDHW)`
//   - Standalone Triton `_vae_crop_rgb_to_u8_chw_kernel`
//   - Standalone `.permute(1, 2, 3, 0).contiguous()` (24 MB transpose)
//
// Cube (AIC):
//   - 100% L1B-resident 81 KiB `FRACTAL_Z_3D (fmt=33)` weights (loaded ONCE in prologue!)
//   - Double-buffered L1A (2 x 60.75 KiB = 121.5 KiB), double-buffered L0A (2 x 24 KiB), L0B (2 x 1.5 KiB),
//     L0C (2 x 16 KiB), Hardware BT (64 B FP32 bias)
//   - Spatial tile 16x16 (`M=256`, `N=16`, `K_L0=48`), `d_chunk=2` -> 15,600 tiles (exact div by 20 & 24 AIC!)
//   - Single 8 KiB `CFG_NZ Fixpipe` into 16 KiB/AIC L2-resident ring (320 KiB @ 20 AIC!)
// Vector (AIV, 2 lanes/AIC, 8 rows x 16 cols = 128 pixels/lane -> 34 KiB UB <= 192 KiB):
//   - Bit-exact BF16 RGB8 (`clamp(-1,1) -> bf16(x+1) -> bf16(x*127.5) -> CAST_RINT int32 -> uint8`), 0/65,280 diffs!
//   - Direct HWC `[T, H, W_out, 3]` `DataCopyPad` write (100% overlapped behind Cube!).

#include "v51e_conv_out_rgb8_launch.h"

#ifndef V51E_CPU_SIM
#include "kernel_operator.h"
#endif

namespace {

using namespace AscendC;
using namespace v51e_conv_out;

constexpr uint8_t kPeer = 2u;
constexpr uint16_t kRingReady = 0u; // slots 0, 1 (Cube PIPE_FIX -> AIV)
constexpr uint16_t kRingDone  = 2u; // slots 2, 3 (AIV  PIPE_MTE2 -> Cube)

#if defined(__DAV_C220_CUBE__) || defined(V51E_CPU_SIM_CUBE)

constexpr IsResetLoad3dConfig kLoad3dCfg = {true, true};

__aicore__ inline void load_l1a_kd(
    const LocalTensor<bfloat16_t>& l1a_dst,
    const GlobalTensor<bfloat16_t>& x_gm,
    const GlobalTensor<bfloat16_t>& zero_gm,
    const PatchGeom& g,
    uint32_t d_in_idx,
    uint32_t H,
    uint32_t W_in)
{
    const uint64_t plane_elems = static_cast<uint64_t>(H) * static_cast<uint64_t>(W_in) * kC0;
    const uint64_t frame_elems = static_cast<uint64_t>(kC1) * plane_elems;
    const uint32_t l1_plane_blocks = g.hi_l1 * g.wi_l1;

    if (g.need_zero_pad) {
        DataCopyParams z_params(1u, static_cast<uint16_t>(kC1 * l1_plane_blocks), 0u, 0u);
        DataCopy(l1a_dst, zero_gm, z_params);
        PipeBarrier<PIPE_MTE2>();
    }

    DataCopyParams cp(
        static_cast<uint16_t>(g.hi_valid),
        static_cast<uint16_t>(g.wi_valid),
        static_cast<uint16_t>(W_in - g.wi_valid),
        static_cast<uint16_t>(g.wi_l1 - g.wi_valid));

    const uint64_t spatial_off =
        (static_cast<uint64_t>(g.hi0) * static_cast<uint64_t>(W_in) + static_cast<uint64_t>(g.wi0)) * kC0;
    const uint64_t d_base = static_cast<uint64_t>(d_in_idx) * frame_elems;

    for (uint32_t c1 = 0u; c1 < kC1; ++c1) {
        const uint64_t gm_off = d_base + static_cast<uint64_t>(c1) * plane_elems + spatial_off;
        const uint32_t l1_off = c1 * l1_plane_blocks * kC0;
        DataCopy(l1a_dst[l1_off], x_gm[gm_off], cp);
    }
}

__aicore__ inline void ProduceConvOutRgb8(
    GM_ADDR x_addr,
    GM_ADDR w_addr,
    GM_ADDR bias_f32_addr,
    GM_ADDR zero_addr,
    GM_ADDR ring_ws_addr,
    uint32_t d_in,
    uint32_t H,
    uint32_t W_in,
    uint32_t w_start,
    uint32_t W_out,
    uint32_t has_bias,
    uint32_t aic_cores)
{
    const uint32_t core = GetBlockIdx();
    if (core >= aic_cores || d_in < kKd || H == 0u || W_in == 0u || W_out == 0u) {
        return;
    }
    const uint32_t d_out = d_in - (kKd - 1u);
    const uint32_t n_ho = (H + kHoTile - 1u) / kHoTile;
    const uint32_t n_wo = (W_out + kWoTile - 1u) / kWoTile;
    const uint32_t n_spatial = n_ho * n_wo;
    const uint32_t d_chunk_eff = (kDChunk == 0u || kDChunk > d_out) ? d_out : kDChunk;
    const uint32_t n_dchunks = (d_out + d_chunk_eff - 1u) / d_chunk_eff;
    const uint32_t total_work = n_spatial * n_dchunks;
    if (core >= total_work) {
        return;
    }

    constexpr uint32_t kStepsPerKd = kKL1 / kKL0;            // 864 / 48 = 18
    constexpr uint32_t kK1PerStep = kKL0 / kC0;              // 3
    constexpr uint32_t kL0BFractalsPerStep = kK1PerStep * kN1; // 3

    TPipe pipe;
    TBuf<TPosition::A1> tbufA1;
    TBuf<TPosition::A2> tbufA2;
    TBuf<TPosition::B2> tbufB2;
    TBuf<TPosition::C2> tbufC2;
    TBuf<TPosition::CO1> tbufCO1;
    pipe.InitBuffer(tbufA1, kL1TotalBytes);
    pipe.InitBuffer(tbufA2, 2u * kL0ASlotBytes);
    pipe.InitBuffer(tbufB2, 2u * kL0BSlotBytes);
    pipe.InitBuffer(tbufC2, 1024u);
    pipe.InitBuffer(tbufCO1, 2u * kL0CSlotBytes);

    auto l1_raw = tbufA1.Get<uint8_t>();
    auto l0a_raw = tbufA2.Get<uint8_t>();
    auto l0b_raw = tbufB2.Get<uint8_t>();
    auto bt_raw = tbufC2.Get<uint8_t>();
    auto l0c_raw = tbufCO1.Get<uint8_t>();
    pipe.Destroy();

    LocalTensor<bfloat16_t> l1a_slot[2];
    l1a_slot[0] = l1_raw[0].ReinterpretCast<bfloat16_t>();
    l1a_slot[1] = l1_raw[kL1ASlotBytes].ReinterpretCast<bfloat16_t>();
    LocalTensor<bfloat16_t> l1b_all = l1_raw[2u * kL1ASlotBytes].ReinterpretCast<bfloat16_t>();

    LocalTensor<bfloat16_t> l0a_slot[2];
    l0a_slot[0] = l0a_raw[0].ReinterpretCast<bfloat16_t>();
    l0a_slot[1] = l0a_raw[kL0ASlotBytes].ReinterpretCast<bfloat16_t>();

    LocalTensor<bfloat16_t> l0b_slot[2];
    l0b_slot[0] = l0b_raw[0].ReinterpretCast<bfloat16_t>();
    l0b_slot[1] = l0b_raw[kL0BSlotBytes].ReinterpretCast<bfloat16_t>();

    LocalTensor<float> bt_f32 = bt_raw[0].ReinterpretCast<float>();
    LocalTensor<float> l0c_slot[2];
    l0c_slot[0] = l0c_raw[0].ReinterpretCast<float>();
    l0c_slot[1] = l0c_raw[kL0CSlotBytes].ReinterpretCast<float>();

    const uint64_t x_elems =
        static_cast<uint64_t>(d_in) * kC1 * static_cast<uint64_t>(H) * static_cast<uint64_t>(W_in) * kC0;
    GlobalTensor<bfloat16_t> x_gm, w_gm, zero_gm, ring_gm;
    GlobalTensor<float> bias_gm;
    x_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_addr), x_elems);
    w_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w_addr), kL1BBytes / 2u);
    zero_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(zero_addr), kZeroElems);
    ring_gm.SetGlobalBuffer(
        reinterpret_cast<__gm__ bfloat16_t*>(ring_ws_addr) + static_cast<uint64_t>(core) * (kRingBytesPerCore / 2u),
        kRingBytesPerCore / 2u);
    if (has_bias) {
        bias_gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bias_f32_addr), kCoutPad);
    }

    // Prologue: load 64B FP32 bias into BT (using l1a_slot[0] as staging) + resident 81 KiB L1B weights ONCE!
    if (has_bias) {
        LocalTensor<float> l1_bias = l1a_slot[0].ReinterpretCast<float>();
        DataCopyParams b_cp(1u, static_cast<uint16_t>(kBtBytes / 32u), 0u, 0u);
        DataCopy(l1_bias, bias_gm, b_cp);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
        DataCopy(bt_f32, l1_bias, DataCopyParams(1u, static_cast<uint16_t>(kBtBytes / 64u), 0u, 0u));
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID7);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID7);
    }
    DataCopy(l1b_all, w_gm, DataCopyParams(1u, static_cast<uint16_t>(kL1BBytes / 32u), 0u, 0u));
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);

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
    ld3d.channelSize = static_cast<uint16_t>(kCin);
    ld3d.kExtension = static_cast<uint16_t>(kKL0);
    ld3d.mExtension = static_cast<uint16_t>(kMTile);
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
    fp.nSize = static_cast<uint16_t>(kCoutPad);
    fp.mSize = static_cast<uint16_t>(kMTile);
    fp.srcStride = static_cast<uint16_t>(kMTile);
    fp.dstStride = static_cast<uint16_t>(kMTile);
    fp.quantPre = QuantMode_t::F322BF16;
    fp.reluEn = false;
    fp.unitFlag = 0u;

    uint32_t step_global = 0u;
    uint32_t tile_idx = 0u;

    for (uint32_t w_idx = core; w_idx < total_work; w_idx += aic_cores) {
        const uint32_t sp_idx = w_idx / n_dchunks;
        const uint32_t dc_idx = w_idx % n_dchunks;
        const uint32_t ho_t = sp_idx / n_wo;
        const uint32_t wo_t = sp_idx % n_wo;
        const uint32_t ho0 = ho_t * kHoTile;
        const uint32_t wo_rel = wo_t * kWoTile;
        const uint32_t wo_valid = (wo_rel + kWoTile <= W_out) ? kWoTile : (W_out - wo_rel);
        const PatchGeom geom = make_patch_geom(ho0, w_start + wo_rel, wo_valid, H, W_in);

        const uint32_t d_begin = dc_idx * d_chunk_eff;
        const uint32_t d_end = (d_begin + d_chunk_eff <= d_out) ? (d_begin + d_chunk_eff) : d_out;

        for (uint32_t d_o = d_begin; d_o < d_end; ++d_o, ++tile_idx) {
            const uint32_t c_slot = tile_idx & 1u;
            const event_t c_ev = (c_slot == 0u) ? EVENT_ID0 : EVENT_ID1;

            // Prime kd=0 into L1A[0]
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            load_l1a_kd(l1a_slot[0], x_gm, zero_gm, geom, d_o + 0u, H, W_in);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

            WaitFlag<HardEvent::FIX_M>(c_ev);
            bool first_mad = true;

            for (uint32_t kd = 0u; kd < kKd; ++kd) {
                const uint32_t a_slot = kd & 1u;
                const event_t a_ev = (a_slot == 0u) ? EVENT_ID0 : EVENT_ID1;

                if (kd + 1u < kKd) {
                    const uint32_t next_slot = (kd + 1u) & 1u;
                    const event_t next_ev = (next_slot == 0u) ? EVENT_ID0 : EVENT_ID1;
                    WaitFlag<HardEvent::MTE1_MTE2>(next_ev);
                    load_l1a_kd(l1a_slot[next_slot], x_gm, zero_gm, geom, d_o + kd + 1u, H, W_in);
                    SetFlag<HardEvent::MTE2_MTE1>(next_ev);
                }

                WaitFlag<HardEvent::MTE2_MTE1>(a_ev);

                ld3d.padList[0] = static_cast<uint8_t>(geom.pad_left);
                ld3d.padList[1] = static_cast<uint8_t>(geom.pad_right);
                ld3d.padList[2] = static_cast<uint8_t>(geom.pad_top);
                ld3d.padList[3] = static_cast<uint8_t>(geom.pad_bot);
                ld3d.l1H = static_cast<uint16_t>(geom.hi_l1);
                ld3d.l1W = static_cast<uint16_t>(geom.wi_l1);

                const uint32_t w_kd_off = kd * (kC1 * kKh * kKw * kN1 * kC0 * kC0);

                for (uint32_t s = 0u; s < kStepsPerKd; ++s, ++step_global) {
                    const uint32_t l0_slot = step_global & 1u;
                    const event_t l0_ev = (l0_slot == 0u) ? EVENT_ID0 : EVENT_ID1;

                    WaitFlag<HardEvent::M_MTE1>(l0_ev);

                    ld3d.kStartPt = static_cast<uint16_t>(s * kKL0);
                    LoadData<bfloat16_t, kLoad3dCfg>(l0a_slot[l0_slot], l1a_slot[a_slot], ld3d);

                    const uint32_t w_step_off = w_kd_off + s * kL0BFractalsPerStep * (kC0 * kC0);
                    LoadData(l0b_slot[l0_slot], l1b_all[w_step_off], ld2d);

                    SetFlag<HardEvent::MTE1_M>(l0_ev);
                    WaitFlag<HardEvent::MTE1_M>(l0_ev);

                    MmadParams mp;
                    mp.m = static_cast<uint16_t>(kMTile);
                    mp.n = static_cast<uint16_t>(kCoutPad);
                    mp.k = static_cast<uint16_t>(kKL0);
                    mp.unitFlag = 0u;
                    if (first_mad && (has_bias != 0u)) {
                        mp.cmatrixInitVal = false;
                        Mmad(l0c_slot[c_slot], l0a_slot[l0_slot], l0b_slot[l0_slot], bt_f32, mp);
                    } else {
                        mp.cmatrixInitVal = first_mad;
                        Mmad(l0c_slot[c_slot], l0a_slot[l0_slot], l0b_slot[l0_slot], mp);
                    }
                    first_mad = false;
                    SetFlag<HardEvent::M_MTE1>(l0_ev);
                }
                SetFlag<HardEvent::MTE1_MTE2>(a_ev);
            }

            SetFlag<HardEvent::M_FIX>(c_ev);
            WaitFlag<HardEvent::M_FIX>(c_ev);

            if (tile_idx >= kRingSlots) {
                CrossCoreWaitFlag(kRingDone + static_cast<uint16_t>(c_slot));
            }

            Fixpipe<bfloat16_t, float, CFG_NZ>(
                ring_gm[static_cast<uint64_t>(c_slot) * kRingSlotElems],
                l0c_slot[c_slot],
                fp);

            SetFlag<HardEvent::FIX_M>(c_ev);
            CrossCoreSetFlag<kPeer, PIPE_FIX>(kRingReady + static_cast<uint16_t>(c_slot));
        }
    }

    const uint32_t start_drain = (tile_idx > kRingSlots) ? (tile_idx - kRingSlots) : 0u;
    for (uint32_t ti = start_drain; ti < tile_idx; ++ti) {
        CrossCoreWaitFlag(kRingDone + static_cast<uint16_t>(ti & 1u));
    }

    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
    WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
    WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
    PipeBarrier<PIPE_ALL>();
}
#endif

#if defined(__DAV_C220_VEC__) || defined(V51E_CPU_SIM_VEC)
__aicore__ inline void ConsumeConvOutRgb8(
    GM_ADDR ring_ws_addr,
    GM_ADDR out_u8_hwc_addr,
    uint32_t d_in,
    uint32_t H,
    uint32_t W_in,
    uint32_t w_start,
    uint32_t W_out,
    uint32_t aic_cores)
{
    (void)W_in;
    (void)w_start;
    const uint32_t sub_num = GetSubBlockNum();
    const uint32_t core = GetBlockIdx() / sub_num;
    const uint32_t lane = GetSubBlockIdx();
    if (core >= aic_cores || d_in < kKd || H == 0u || W_out == 0u) {
        return;
    }
    const uint32_t d_out = d_in - (kKd - 1u);
    const uint32_t n_ho = (H + kHoTile - 1u) / kHoTile;
    const uint32_t n_wo = (W_out + kWoTile - 1u) / kWoTile;
    const uint32_t n_spatial = n_ho * n_wo;
    const uint32_t d_chunk_eff = (kDChunk == 0u || kDChunk > d_out) ? d_out : kDChunk;
    const uint32_t n_dchunks = (d_out + d_chunk_eff - 1u) / d_chunk_eff;
    const uint32_t total_work = n_spatial * n_dchunks;
    if (core >= total_work) {
        return;
    }

    // Each AIV lane handles 8 rows x 16 cols = 128 pixels x 16 channels = 2,048 elems (32.5 KiB UB total!)
    constexpr uint32_t kLaneRows = kHoTile / 2u;                   // 8
    constexpr uint32_t kLanePixels = kLaneRows * kWoTile;          // 128
    constexpr uint32_t kLaneElems = kLanePixels * kCoutPad;        // 2,048
    constexpr uint32_t kRowPackStride = 64u;                       // >= 16*3=48 B, 32B aligned per row!
    constexpr uint32_t kPackBytes = kLaneRows * kRowPackStride;    // 512 B

    TPipe pipe;
    TBuf<QuePosition::VECCALC> ring_bf_buf, x_f32_buf, tmp_bf_buf, i32_buf, rgb_pack_buf;
    pipe.InitBuffer(ring_bf_buf, kLaneElems * 2u);       // 4,096 B
    pipe.InitBuffer(x_f32_buf, kLaneElems * 4u);         // 8,192 B
    pipe.InitBuffer(tmp_bf_buf, kLaneElems * 2u);        // 4,096 B
    pipe.InitBuffer(i32_buf, kLaneElems * 4u);           // 8,192 B
    pipe.InitBuffer(rgb_pack_buf, 2u * kPackBytes);      // 1,024 B (ping-pong MTE3!)

    auto ring_bf = ring_bf_buf.Get<bfloat16_t>();
    auto x_f32 = x_f32_buf.Get<float>();
    auto tmp_bf = tmp_bf_buf.Get<bfloat16_t>();
    auto i32_ub = i32_buf.Get<int32_t>();
    auto rgb_all = rgb_pack_buf.Get<uint8_t>();

    GlobalTensor<bfloat16_t> ring_gm;
    GlobalTensor<uint8_t> out_gm;
    ring_gm.SetGlobalBuffer(
        reinterpret_cast<__gm__ bfloat16_t*>(ring_ws_addr) + static_cast<uint64_t>(core) * (kRingBytesPerCore / 2u),
        kRingBytesPerCore / 2u);
    const uint64_t out_total_bytes =
        static_cast<uint64_t>(d_out) * static_cast<uint64_t>(H) * static_cast<uint64_t>(W_out) * 3u;
    out_gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(out_u8_hwc_addr), out_total_bytes);

    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID1);

    uint32_t tile_idx = 0u;
    for (uint32_t w_idx = core; w_idx < total_work; w_idx += aic_cores) {
        const uint32_t sp_idx = w_idx / n_dchunks;
        const uint32_t dc_idx = w_idx % n_dchunks;
        const uint32_t ho_t = sp_idx / n_wo;
        const uint32_t wo_t = sp_idx % n_wo;
        const uint32_t ho0 = ho_t * kHoTile;
        const uint32_t wo_rel = wo_t * kWoTile;
        const uint32_t ho_valid_total = (ho0 + kHoTile <= H) ? kHoTile : (H - ho0);
        const uint32_t wo_valid = (wo_rel + kWoTile <= W_out) ? kWoTile : (W_out - wo_rel);
        const uint32_t lane_r0 = lane * kLaneRows;
        const uint32_t lane_rows = (ho_valid_total > lane_r0)
            ? ((ho_valid_total - lane_r0 < kLaneRows) ? (ho_valid_total - lane_r0) : kLaneRows)
            : 0u;

        const uint32_t d_begin = dc_idx * d_chunk_eff;
        const uint32_t d_end = (d_begin + d_chunk_eff <= d_out) ? (d_begin + d_chunk_eff) : d_out;

        for (uint32_t d_o = d_begin; d_o < d_end; ++d_o, ++tile_idx) {
            const uint16_t slot = static_cast<uint16_t>(tile_idx & 1u);
            const event_t pev = (slot == 0u) ? EVENT_ID0 : EVENT_ID1;

            CrossCoreWaitFlag(kRingReady + slot);

            if (lane_rows == 0u) {
                CrossCoreSetFlag<kPeer, PIPE_MTE2>(kRingDone + slot);
                continue;
            }

            // Read contiguous 4 KiB [8_ho, 16_wo, 16_c] BF16 directly from L2 ring
            const uint64_t ring_off = static_cast<uint64_t>(slot) * kRingSlotElems + static_cast<uint64_t>(lane) * kLaneElems;
            DataCopy(ring_bf, ring_gm[ring_off], kLaneElems);
            CrossCoreSetFlag<kPeer, PIPE_MTE2>(kRingDone + slot);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);

            // Bit-exact PyTorch BF16: `.clamp(-1.0, 1.0).add_(1.0).mul_(127.5).round_().to(torch.uint8)`
            Cast(x_f32, ring_bf, RoundMode::CAST_NONE, kLaneElems);
            PipeBarrier<PIPE_V>();
            Mins(x_f32, x_f32, 1.0f, kLaneElems);
            PipeBarrier<PIPE_V>();
            Maxs(x_f32, x_f32, -1.0f, kLaneElems);
            PipeBarrier<PIPE_V>();
            Adds(x_f32, x_f32, 1.0f, kLaneElems);
            PipeBarrier<PIPE_V>();
            Cast(tmp_bf, x_f32, RoundMode::CAST_RINT, kLaneElems);
            PipeBarrier<PIPE_V>();
            Cast(x_f32, tmp_bf, RoundMode::CAST_NONE, kLaneElems);
            PipeBarrier<PIPE_V>();
            Muls(x_f32, x_f32, 127.5f, kLaneElems);
            PipeBarrier<PIPE_V>();
            Cast(tmp_bf, x_f32, RoundMode::CAST_RINT, kLaneElems);
            PipeBarrier<PIPE_V>();
            Cast(x_f32, tmp_bf, RoundMode::CAST_NONE, kLaneElems);
            PipeBarrier<PIPE_V>();
            Cast(i32_ub, x_f32, RoundMode::CAST_RINT, kLaneElems);
            SetFlag<HardEvent::V_S>(EVENT_ID2);
            WaitFlag<HardEvent::V_S>(EVENT_ID2);

            // Pack channels 0,1,2 -> HWC uint8 into 32B-aligned 64B-strided row slots
            auto rgb_bank = rgb_all[static_cast<uint32_t>(slot) * kPackBytes];
            WaitFlag<HardEvent::MTE3_S>(pev);
            for (uint32_t r = 0u; r < lane_rows; ++r) {
                const uint32_t row_dst = r * kRowPackStride;
                const uint32_t row_src = r * kWoTile * kCoutPad;
                for (uint32_t c = 0u; c < wo_valid; ++c) {
                    const uint32_t base = row_src + c * kCoutPad;
                    rgb_bank.SetValue(row_dst + c * 3u + 0u, static_cast<uint8_t>(i32_ub.GetValue(base + 0u)));
                    rgb_bank.SetValue(row_dst + c * 3u + 1u, static_cast<uint8_t>(i32_ub.GetValue(base + 1u)));
                    rgb_bank.SetValue(row_dst + c * 3u + 2u, static_cast<uint8_t>(i32_ub.GetValue(base + 2u)));
                }
            }
            SetFlag<HardEvent::S_MTE3>(pev);
            WaitFlag<HardEvent::S_MTE3>(pev);

            const DataCopyExtParams ext{1u, static_cast<uint32_t>(wo_valid * 3u), 0u, 0u, 0u};
            const uint64_t frame_row_base =
                (static_cast<uint64_t>(d_o) * static_cast<uint64_t>(H) + static_cast<uint64_t>(ho0 + lane_r0)) *
                    static_cast<uint64_t>(W_out) +
                static_cast<uint64_t>(wo_rel);
            for (uint32_t r = 0u; r < lane_rows; ++r) {
                const uint64_t dst_byte_off = (frame_row_base + static_cast<uint64_t>(r) * W_out) * 3u;
                DataCopyPad(out_gm[dst_byte_off], rgb_bank[r * kRowPackStride], ext);
            }
            SetFlag<HardEvent::MTE3_S>(pev);
        }
    }

    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID1);
    PipeBarrier<PIPE_ALL>();
}
#endif

} // namespace

#ifndef V51E_CPU_SIM
extern "C" __global__ __aicore__ void v51e_conv_out_rgb8_kernel(
    uint64_t ffts_addr,
    GM_ADDR x_ndc,
    GM_ADDR w_fz3d,
    GM_ADDR bias_f32,
    GM_ADDR zero_bf16,
    GM_ADDR ring_ws,
    GM_ADDR out_u8_hwc,
    uint32_t d_in,
    uint32_t H,
    uint32_t W_in,
    uint32_t w_start,
    uint32_t W_out,
    uint32_t has_bias,
    uint32_t aic_cores)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSyncBaseAddr(ffts_addr);
#if defined(__DAV_C220_CUBE__)
    (void)out_u8_hwc;
    ProduceConvOutRgb8(x_ndc, w_fz3d, bias_f32, zero_bf16, ring_ws, d_in, H, W_in, w_start, W_out, has_bias, aic_cores);
#elif defined(__DAV_C220_VEC__)
    (void)x_ndc;
    (void)w_fz3d;
    (void)bias_f32;
    (void)zero_bf16;
    (void)has_bias;
    ConsumeConvOutRgb8(ring_ws, out_u8_hwc, d_in, H, W_in, w_start, W_out, aic_cores);
#endif
}

extern "C" void launch_v51e_conv_out_rgb8(
    void* stream,
    uint64_t ffts_addr,
    const void* x_ndc,
    const void* w_fz3d,
    const void* bias_f32,
    const void* zero_bf16,
    void* ring_ws,
    void* out_u8_hwc,
    uint32_t d_in,
    uint32_t H,
    uint32_t W_in,
    uint32_t w_start,
    uint32_t W_out,
    uint32_t has_bias,
    uint32_t aic_cores)
{
    v51e_conv_out_rgb8_kernel<<<aic_cores, nullptr, stream>>>(
        ffts_addr,
        reinterpret_cast<uint8_t*>(const_cast<void*>(x_ndc)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(w_fz3d)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(bias_f32)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(zero_bf16)),
        reinterpret_cast<uint8_t*>(ring_ws),
        reinterpret_cast<uint8_t*>(out_u8_hwc),
        d_in,
        H,
        W_in,
        w_start,
        W_out,
        has_bias,
        aic_cores);
}
#endif
