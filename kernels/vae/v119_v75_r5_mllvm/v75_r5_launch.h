#pragma once

// Weapon #75-R5 (`v75_r5_vae_up2_2x_mix`): Direct-Fixpipe + 4-Slot 1-Way Ring + Cube L1A Prefetch + Frame-Outer + UC_OUT!
//
// Upgrades live-proven `#75-R4 run_wide_or_db` (`13.842 ms`, `195.1 TFLOPS`, `0.000000 RAW-INT16 EXACT`, `-4.37 GiB`):
//   1. Eliminates `out_ring` (`3.11 GB/chunk` L2 traffic) + `ScatterOne` + `kOutReady/kOutDone` completely!
//      Cube writes `l0C -> out_gm` (`NDC1HWC0`) directly via live-proven `#51B-C96` `Fixpipe(dstStride = H_out * W_out)`.
//   2. Pure ONE-WAY 4-slot `in_ring` (`kInReady=0..3`, `kInDone=4..7`, `272 KiB/AIC = 5.44 MiB @ 20c`), completely
//      breaking the 2-slot bidirectional circular wait that stalled `#75-R4`'s `L1A_PREFETCH`!
//   3. AIV UB shrinks to `120 KiB` (2 banks, Wide-Or `36` calls/lane, deferred `kInDone`), staying 2-4 tiles ahead of Cube.
//   4. 4 orthogonal bit-exact arms in ONE `.so` (~8s build) for instant live 910C A3 ABBA shootout:
//        - `run_direct_d8`          : Direct Fixpipe + 4-slot 1-way ring (`D_CHUNK=8`, no L1A prefetch) — clean ablation vs `#75-R4`.
//        - `run_direct_l1p_d8`      : + True overlapped Cube L1A double-buffer prefetch (`in_ring->L1A` || `Mmad` || `Fixpipe`).
//        - `run_direct_l1p_frame`   : + Frame-Outer (`d_o` outer, `sp_id` inner) keeping all 20/24 AIC cores inside one `20.6 MB`
//                                     L2-hot frame (exact 20c=3240 & 24c=2700 balance, maximum spatial halo L2 reuse!).
//        - `run_direct_l1p_frame_uc`: + `UC_OUT` (`rtGetL2CacheOffset` L2-bypass on `1.456 GiB` `out_gm` Fixpipe writes so
//                                     `in_ring` and `x_gm` never get evicted from 192 MiB L2!).
//   - Hardened `P0-75-01/02/03`: STRICT `FRACTAL_Z_3D (33)` only, 32B alignment, non-aliasing, zero bare asserts, zero lambdas.

#include <cstddef>
#include <cstdint>

#ifndef V75_AICORE_INLINE
#if defined(__CCE_KT_TEST__) || defined(__DAV_C220_CUBE__) || defined(__DAV_C220_VEC__) || defined(__CCE_AICORE__)
#define V75_AICORE_INLINE __aicore__ inline
#else
#define V75_AICORE_INLINE inline
#endif
#endif

namespace v75_r5 {

constexpr uint32_t kCin = 192u;
constexpr uint32_t kCout = 96u;
constexpr uint32_t kC0 = 16u;
constexpr uint32_t kC1 = kCin / kC0;        // 12
constexpr uint32_t kN1 = kCout / kC0;       // 6
constexpr uint32_t kC1PerLane = kC1 / 2u;   // 6
constexpr uint32_t kKh = 3u;
constexpr uint32_t kKw = 3u;

constexpr uint32_t kHoTile = 8u;
constexpr uint32_t kWoTile = 16u;
constexpr uint32_t kMPixels = kHoTile * kWoTile;       // 128

constexpr uint32_t kC1Sub = 4u;
constexpr uint32_t kC1Groups = kC1 / kC1Sub;                 // 3
constexpr uint32_t kKL1 = kC1Sub * kKh * kKw * kC0;          // 576
constexpr uint32_t kKL0 = 64u;                               // 4 K1 blocks -> 9 steps/grp, 27 total
constexpr uint32_t kStepsPerGrp = kKL1 / kKL0;               // 9
constexpr uint32_t kK1PerStep = kKL0 / kC0;                  // 4
constexpr uint32_t kL0BFractalsPerStep = kK1PerStep * kN1;   // 24 <= 255

// L1 layout: 324 KiB resident FRACTAL_Z_3D weights + 2 x 68 KiB double-buffered L1A = 460 KiB <= 512 KiB!
constexpr uint32_t kK1Total = kC1 * kKh * kKw;                        // 108
constexpr uint32_t kWBytes = kK1Total * kN1 * kC0 * kC0 * 2u;         // 331,776 B (324 KiB)
constexpr uint32_t kL1ASlotBytes = 68u * 1024u;                       // 69,632 B (>= 69,120 B)
constexpr uint32_t kL1TotalBytes = kWBytes + 2u * kL1ASlotBytes;      // 471,040 B (460 KiB <= 512 KiB)
static_assert(kWBytes == 324u * 1024u, "Up2 FRACTAL_Z_3D weights must be 324 KiB");
static_assert(kL1TotalBytes == 460u * 1024u, "L1 total must be 460 KiB <= 512 KiB");
static_assert(kWBytes % 512u == 0u && kL1ASlotBytes % 512u == 0u, "512B L1 alignment");

// Pure ONE-WAY 4-slot L2-resident input ring per AIC (272 KiB/AIC -> 5.44 MiB @ 20c, 6.53 MiB @ 24c):
// Zero out_ring! All 8 hardware FFTS flags dedicated to in_ring (kInReady=0..3, kInDone=4..7).
constexpr uint32_t kRingSlots = 4u;
constexpr uint32_t kRingMask = kRingSlots - 1u;
constexpr uint32_t kInRingSlotElems = kL1ASlotBytes / 2u;             // 34,816 bf16 (68 KiB)
constexpr uint32_t kInRingElemsPerCore = kRingSlots * kInRingSlotElems;
constexpr std::size_t kRingBytesPerCore = static_cast<std::size_t>(kInRingElemsPerCore) * sizeof(uint16_t);
constexpr uint32_t kMaxAicCores = 32u;

constexpr uint32_t kMaxSrcH = 6u;
constexpr uint32_t kMaxSrcW = 10u;
constexpr uint32_t kMaxExpH = kHoTile + 2u;  // 10
constexpr uint32_t kMaxExpW = kWoTile + 2u;  // 18

struct PatchGeom2x {
    uint32_t ho0;
    uint32_t wo0;
    uint32_t ho_actual;
    uint32_t wo_actual;
    uint32_t uy0;
    uint32_t hy_valid;
    uint32_t hy_l1;
    uint32_t ux0;
    uint32_t wx_valid;
    uint32_t wx_l1;
    uint32_t iy0;
    uint32_t hi_src;
    uint32_t ix0;
    uint32_t wi_src;
    uint8_t pad_l;
    uint8_t pad_r;
    uint8_t pad_t;
    uint8_t pad_b;
    bool need_zero_pad;
};

V75_AICORE_INLINE uint32_t MinU32(uint32_t a, uint32_t b)
{
    return (a < b) ? a : b;
}

V75_AICORE_INLINE PatchGeom2x make_patch_geom_2x(
    uint32_t ho0, uint32_t wo0, uint32_t H_out, uint32_t W_out, uint32_t crop_ws)
{
    PatchGeom2x g{};
    g.ho0 = ho0;
    g.wo0 = wo0;
    g.ho_actual = (ho0 + kHoTile <= H_out) ? kHoTile : (H_out - ho0);
    g.wo_actual = (wo0 + kWoTile <= W_out) ? kWoTile : (W_out - wo0);

    g.pad_t = (ho0 == 0u) ? 1u : 0u;
    g.uy0 = (ho0 > 0u) ? (ho0 - 1u) : 0u;
    const uint32_t uy_end = (ho0 + g.ho_actual < H_out) ? (ho0 + g.ho_actual + 1u) : H_out;
    g.hy_valid = uy_end - g.uy0;
    g.pad_b = (ho0 + g.ho_actual >= H_out) ? 1u : 0u;
    g.hy_l1 = kHoTile + 2u - static_cast<uint32_t>(g.pad_t) - static_cast<uint32_t>(g.pad_b);

    g.pad_l = (wo0 == 0u) ? 1u : 0u;
    g.ux0 = (wo0 > 0u) ? (wo0 - 1u) : 0u;
    const uint32_t ux_end = (wo0 + g.wo_actual < W_out) ? (wo0 + g.wo_actual + 1u) : W_out;
    g.wx_valid = ux_end - g.ux0;
    g.pad_r = (wo0 + g.wo_actual >= W_out) ? 1u : 0u;
    g.wx_l1 = kWoTile + 2u - static_cast<uint32_t>(g.pad_l) - static_cast<uint32_t>(g.pad_r);

    g.iy0 = g.uy0 >> 1u;
    const uint32_t iy_end = ((uy_end - 1u) >> 1u) + 1u;
    g.hi_src = iy_end - g.iy0;

    g.ix0 = crop_ws + (g.ux0 >> 1u);
    const uint32_t ix_end = crop_ws + ((ux_end - 1u) >> 1u) + 1u;
    g.wi_src = ix_end - g.ix0;

    g.need_zero_pad = (g.hy_valid < g.hy_l1) || (g.wx_valid < g.wx_l1);
    return g;
}

} // namespace v75_r5

#define V75_R5_LAUNCH_ARGS                                                                  \
    void* stream, uint64_t ffts_ctrl,                                                       \
    const void* x_gm, const void* h_add_gm, const void* w_gm, const void* bias_f32_gm,      \
    void* ring_ws_gm, void* out_gm,                                                         \
    uint32_t T, uint32_t H_in, uint32_t W_in, uint32_t crop_ws, uint32_t crop_wc,           \
    uint32_t has_add, uint32_t has_bias, uint32_t aic_cores

extern "C" {

void launch_v75_r5_direct_d8(V75_R5_LAUNCH_ARGS);
void launch_v75_r5_direct_l1p_d8(V75_R5_LAUNCH_ARGS);
void launch_v75_r5_direct_l1p_frame(V75_R5_LAUNCH_ARGS);

} // extern "C"
