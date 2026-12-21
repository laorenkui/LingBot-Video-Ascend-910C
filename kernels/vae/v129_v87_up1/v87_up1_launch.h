#pragma once

// Weapon #87-VAE-Up1 (`v87_vae_up1_2x_mix`): Full-N192 2x-Aware Time-Interleaved Upsample + Spatial Conv3d MIX 1:2!
//
// Accelerates BOTH `up_blocks[1].upsamplers[0]` (`[1, 768, 20, 120, 112] -> [1, 192, 40, 240, 224]`) AND
// `up_blocks[0].upsamplers[0]` (`[1, 768, 10, 60, 56] -> [1, 192, 20, 120, 112]`), PLUS non-time-interleaved
// `[1, 384, T_in, H_in, W_in] -> [1, 192, T_in, 2*H_in, 2*W_in]`:
//   1. Fuses `ndc_ti_upsample2x + F.conv3d(FRACTAL_Z_3D)` into ONE MIX 1:2 kernel, eliminating the `1.538 GiB`
//      intermediate `x_up` tensor (`11.15 GB/vid` HBM write+read across Up1 + Up0!).
//   2. Full `N=192, M=8x16=128` in ONE pass (ZERO N-splitting -> 3x less ring traffic & 6x larger Mmad tiles
//      than N64!): `2x216 KiB` L1B + `2x24 KiB` L1A = `480 KiB <= 512 KiB` exact!
//   3. Cross-tile seamless L1A+L1B prefetch (6 EVEN C1 groups -> tile k+1 grp 0 prefetches into slot 0 during
//      tile k grp 5 + Fixpipe!) + EARLY `kInDone` release right after `grp=5` MTE2!
//   4. Pure ONE-WAY 4-slot `in_ring` (`kInReady=0..3, kInDone=4..7`, 576 KiB/AIC = 11.25 MiB @ 20c) + Direct
//      Fixpipe (`dstStride = H_out * W_out`, optional `UC_OUT`): ZERO `out_ring`, ZERO `ScatterOne`!
//   5. 100% unmodified strict `FRACTAL_Z_3D (33)` weights (`0.000000 RAW-INT16 EXACT`).

#include <cstddef>
#include <cstdint>

#ifndef V87_AICORE_INLINE
#if defined(__CCE_KT_TEST__) || defined(__DAV_C220_CUBE__) || defined(__DAV_C220_VEC__) || defined(__CCE_AICORE__)
#define V87_AICORE_INLINE __aicore__ inline
#else
#define V87_AICORE_INLINE inline
#endif
#endif

namespace v87_up1 {

constexpr uint32_t kCin = 384u;
constexpr uint32_t kCout = 192u;
constexpr uint32_t kC0 = 16u;
constexpr uint32_t kC1 = kCin / kC0;          // 24
constexpr uint32_t kN1 = kCout / kC0;         // 12
constexpr uint32_t kKh = 3u;
constexpr uint32_t kKw = 3u;

constexpr uint32_t kHoTile = 8u;
constexpr uint32_t kWoTile = 16u;
constexpr uint32_t kMPixels = kHoTile * kWoTile;  // 128

constexpr uint32_t kC1Sub = 4u;
constexpr uint32_t kC1Groups = kC1 / kC1Sub;                 // 6 (EVEN -> zero cross-tile L1 slot bubble!)
constexpr uint32_t kGroupsPerLane = kC1Groups / 2u;          // 3 exact groups per AIV lane (0..2, 3..5)
constexpr uint32_t kKL1 = kC1Sub * kKh * kKw * kC0;          // 576
constexpr uint32_t kKL0 = 64u;                               // 4 K1 blocks -> 9 steps/grp, 54 total
constexpr uint32_t kStepsPerGrp = kKL1 / kKL0;               // 9
constexpr uint32_t kK1PerStep = kKL0 / kC0;                  // 4
constexpr uint32_t kL0BFractalsPerStep = kK1PerStep * kN1;   // 48 <= 255

// L1 layout: 2 x 216 KiB L1B + 2 x 24 KiB L1A = 480 KiB <= 512 KiB exact!
constexpr uint32_t kK1Total = kC1 * kKh * kKw;                         // 216
constexpr uint32_t kWBytes = kK1Total * kN1 * kC0 * kC0 * 2u;          // 1,327,104 B (1,296 KiB)
constexpr uint32_t kL1BSlotBytes = (kKL1 / kC0) * kN1 * 256u * 2u;     // 221,184 B (216 KiB)
constexpr uint32_t kL1ASlotBytes = 24u * 1024u;                        // 24,576 B (24 KiB >= 23,040 B)
constexpr uint32_t kL1TotalBytes = 2u * kL1BSlotBytes + 2u * kL1ASlotBytes; // 491,520 B (480 KiB)
static_assert(kWBytes == 1327104u, "Up1 FRACTAL_Z_3D weights must be 1,327,104 B");
static_assert(kL1BSlotBytes == 216u * 1024u, "L1B slot must be 216 KiB");
static_assert(kL1TotalBytes == 480u * 1024u, "L1 total must be 480 KiB <= 512 KiB");
static_assert(kL1BSlotBytes % 512u == 0u && kL1ASlotBytes % 512u == 0u, "512B L1 alignment");

// Pure ONE-WAY 4-slot L2-resident input ring per AIC (576 KiB/AIC -> 11.25 MiB @ 20c, 13.50 MiB @ 24c):
// All 8 hardware FFTS flags dedicated to in_ring (kInReady=0..3, kInDone=4..7).
constexpr uint32_t kRingSlots = 4u;
constexpr uint32_t kRingMask = kRingSlots - 1u;
constexpr uint32_t kGrpSlotElems = kL1ASlotBytes / 2u;                 // 12,288 bf16 (24 KiB per group)
constexpr uint32_t kInRingSlotElems = kC1Groups * kGrpSlotElems;       // 73,728 bf16 (144 KiB per tile slot)
constexpr uint32_t kInRingElemsPerCore = kRingSlots * kInRingSlotElems;// 294,912 bf16 (576 KiB per AIC)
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

V87_AICORE_INLINE uint32_t MinU32(uint32_t a, uint32_t b)
{
    return (a < b) ? a : b;
}

V87_AICORE_INLINE PatchGeom2x make_patch_geom_2x(uint32_t ho0, uint32_t wo0, uint32_t H_out, uint32_t W_out)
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

    g.ix0 = g.ux0 >> 1u;
    const uint32_t ix_end = ((ux_end - 1u) >> 1u) + 1u;
    g.wi_src = ix_end - g.ix0;

    g.need_zero_pad = (g.hy_valid < g.hy_l1) || (g.wx_valid < g.wx_l1);
    return g;
}

} // namespace v87_up1

#define V87_UP1_LAUNCH_ARGS                                                                 \
    void* stream, uint64_t ffts_ctrl,                                                       \
    const void* x_gm, const void* w_gm, const void* bias_f32_gm,                            \
    void* ring_ws_gm, void* out_gm,                                                         \
    uint32_t T_in, uint32_t H_in, uint32_t W_in,                                            \
    uint32_t is_ti, uint32_t has_bias, uint32_t aic_cores

extern "C" {

void launch_v87_up1_d8(V87_UP1_LAUNCH_ARGS);
void launch_v87_up1_d8_c51(V87_UP1_LAUNCH_ARGS);
void launch_v87_up1_frame(V87_UP1_LAUNCH_ARGS);
void launch_v87_up1_frame_c51(V87_UP1_LAUNCH_ARGS);

} // extern "C"
