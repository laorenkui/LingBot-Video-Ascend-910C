#pragma once

// Weapon #51D-C384 (`v51d_vae_conv3d_c384_mix`): MIX 1:2 Pure-BF16 / Exact-FP32-Norm Fused
// NDC1HWC0 + FRACTAL_Z_3D 384->384 3x3x3 Conv3d + Epilogue (`WanRMSNorm + SiLU + Causal T-Pad` / `ResidualAdd`).
//
// Targets ALL 48 calls/vid of 384->384 3x3x3 Conv3d across `up_blocks[1]` (18 calls on 1x384x22x120x106),
// `up_blocks[0]` (18 calls on 1x384x12x60x53), and `mid_block` (12 calls on 1x384x12x60x104):
//   - Cube (AIC):
//     * `M=128 (8x16)`, `N_tile=192 x 2 halves (N=384)`, `K_L1=576 (C1_SUB=4 x 3x3 x 16)`, `K_L0=64`.
//     * Double-buffered L1B (`2 x 216 KiB = 432 KiB`) streaming zero-copy `FRACTAL_Z_3D (fmt=33)` (`7.59 MiB` L2-hot!)
//       via `DataCopyParams(blockCount=36, blockLen=192, srcStride=192, dstStride=0)` per `n_half`!
//     * Double-buffered L1A (`2 x 24 KiB = 48 KiB`) + `2 KiB` L1 bias resident cache (`384 x FP32 = 1.5 KiB`)
//       = `482 KiB <= 512 KiB` L1!
//     * Hardware `BT (768 B <= 1024 B)` reloaded per `n_half` directly from L1 (`0` GM/L2 traffic) with `EVENT_ID2`.
//     * Single `96 KiB` L0C (`128 x 192` FP32 -> ONE `Mmad(128, 192, 64)` + ONE `LoadData2D(48)` per K step!)
//     * Two `48 KiB CFG_NZ Fixpipe` halves (`c1=0..11`, `c1=12..23`) into a 2-slot L2 ring (`192 KiB/AIC` = `3.84 MiB` @ 20 AIC!).
//     * `d_o`-outer / `sp_id`-inner scheduling (`kDChunk=1`): keeps `3` input frames (`29 MiB`) + `7.6 MiB` weights 100% L2-hot
//       AND gives exact `20`-AIC divisibility on `up1` (`2,100 = 20 x 105`), `up0` (`320 = 20 x 16`), and `mid` (`560 = 20 x 28`)!
//   - Vector (AIV, 2 lanes/AIC, 4 sub-chunks x 16 pixels/lane -> `101.19 KiB <= 192 KiB` UB!):
//     * `~2.2 us` AIV vs `~86.7 us` Cube = `39x` Cube-bound -> 100% zero-overhead hidden epilogue!
//   - Zero external CATLASS dependency; zero C++ lambdas in `__aicore__`; zero `at::Tensor` capture in Host `SetCustomHandler`.

#include <cstddef>
#include <cstdint>

#ifndef V51D384_AICORE_INLINE
#if defined(__CCE_KT_TEST__) || defined(__DAV_C220_CUBE__) || defined(__DAV_C220_VEC__) || defined(__CCE_AICORE__)
#define V51D384_AICORE_INLINE __aicore__ inline
#else
#define V51D384_AICORE_INLINE inline
#endif
#endif

namespace v51d_c384 {

constexpr uint32_t kCin = 384u;
constexpr uint32_t kCout = 384u;
constexpr uint32_t kC0 = 16u;
constexpr uint32_t kC1 = kCin / kC0;          // 24
constexpr uint32_t kN1 = kCout / kC0;         // 24
constexpr uint32_t kNHalves = 2u;
constexpr uint32_t kN1Half = kN1 / kNHalves;  // 12 (192 channels per half -> 768 B BT <= 1024 B)
constexpr uint32_t kCoutHalf = kN1Half * kC0; // 192
constexpr uint32_t kKd = 3u;
constexpr uint32_t kKh = 3u;
constexpr uint32_t kKw = 3u;

constexpr uint32_t kHoTile = 8u;
constexpr uint32_t kWoTile = 16u;
constexpr uint32_t kMPixels = kHoTile * kWoTile;      // 128
constexpr uint32_t kLaneRows = kHoTile / 2u;          // 4
constexpr uint32_t kSubRows = 1u;                     // 1 row/sub-chunk -> 16 pixels (4 sub-chunks/lane)
constexpr uint32_t kSubPixels = kSubRows * kWoTile;   // 16
constexpr uint32_t kLanePixels = kLaneRows * kWoTile; // 64

constexpr uint32_t kC1Sub = 4u;                       // 6 c1-groups per kd -> 18 L1A/L1B loads per half
constexpr uint32_t kK1PerL1 = kC1Sub * kKh * kKw;     // 36
constexpr uint32_t kKL1 = kK1PerL1 * kC0;             // 576
constexpr uint32_t kKL0 = 64u;                        // 4 K1 blocks -> 9 steps per L1 load

constexpr uint32_t kK1Total = kKd * kC1 * kKh * kKw;                // 648
constexpr uint32_t kWBytes = kK1Total * kN1 * kC0 * kC0 * 2u;       // 7,962,624 B (7,776 KiB)
constexpr uint32_t kL1BSlotBytes = kK1PerL1 * kN1Half * 256u * 2u;  // 36 * 12 * 512 = 221,184 B (216 KiB)
constexpr uint32_t kL1ASlotBytes = 24u * 1024u;                     // 24 KiB (covers 4x10x18x32 = 23,040 B)
constexpr uint32_t kL1BiasBytes = 2u * 1024u;                       // 2 KiB (>= 384 * 4 = 1,536 B, 512B aligned)
constexpr uint32_t kL1TotalBytes = 2u * kL1BSlotBytes + 2u * kL1ASlotBytes + kL1BiasBytes; // 482 KiB <= 512 KiB
static_assert(kL1TotalBytes == 482u * 1024u, "L1 map must be 482 KiB <= 512 KiB");
static_assert(kL1BSlotBytes % 512u == 0u && kL1ASlotBytes % 512u == 0u && kL1BiasBytes % 512u == 0u, "512B L1 alignment");

constexpr uint32_t kRingSlots = 2u;
constexpr uint32_t kHalfSlotElems = kN1Half * kMPixels * kC0;       // 12 * 128 * 16 = 24,576 bf16 (48 KiB)
constexpr uint32_t kRingSlotElems = kN1 * kMPixels * kC0;           // 24 * 128 * 16 = 49,152 bf16 (96 KiB)
constexpr uint32_t kRingElemsPerCore = kRingSlots * kRingSlotElems; // 98,304 bf16 (192 KiB)
constexpr std::size_t kRingBytesPerCore = static_cast<std::size_t>(kRingElemsPerCore) * sizeof(uint16_t);
constexpr uint32_t kZeroGmBytes = 32u * 1024u;                      // >= 24 KiB L1A slot
constexpr uint32_t kMaxAicCores = 32u;

enum : uint32_t {
    kModeRmsSilu = 0u,
    kModeAddRmsSilu = 1u,
    kModeAddOnly = 2u,
};

struct PatchGeom {
    uint32_t ho0;
    uint32_t wo0;
    uint32_t ho_actual;
    uint32_t wo_actual;
    uint32_t hi0;
    uint32_t wi0;
    uint32_t hi_valid;
    uint32_t wi_valid;
    uint32_t hi_l1;
    uint32_t wi_l1;
    uint8_t pad_l;
    uint8_t pad_r;
    uint8_t pad_t;
    uint8_t pad_b;
    bool need_zero_pad;
};

V51D384_AICORE_INLINE uint32_t MinU32(uint32_t a, uint32_t b)
{
    return (a < b) ? a : b;
}

V51D384_AICORE_INLINE PatchGeom make_patch_geom(uint32_t ho0, uint32_t wo0, uint32_t H, uint32_t W)
{
    PatchGeom g{};
    g.ho0 = ho0;
    g.wo0 = wo0;
    g.ho_actual = (ho0 + kHoTile <= H) ? kHoTile : (H - ho0);
    g.wo_actual = (wo0 + kWoTile <= W) ? kWoTile : (W - wo0);

    g.pad_t = (ho0 == 0u) ? 1u : 0u;
    g.hi0 = (ho0 > 0u) ? (ho0 - 1u) : 0u;
    const uint32_t hi_end = (ho0 + g.ho_actual < H) ? (ho0 + g.ho_actual + 1u) : H;
    g.hi_valid = hi_end - g.hi0;
    g.pad_b = (ho0 + g.ho_actual >= H) ? 1u : 0u;
    g.hi_l1 = kHoTile + 2u - static_cast<uint32_t>(g.pad_t) - static_cast<uint32_t>(g.pad_b);

    g.pad_l = (wo0 == 0u) ? 1u : 0u;
    g.wi0 = (wo0 > 0u) ? (wo0 - 1u) : 0u;
    const uint32_t wi_end = (wo0 + g.wo_actual < W) ? (wo0 + g.wo_actual + 1u) : W;
    g.wi_valid = wi_end - g.wi0;
    g.pad_r = (wo0 + g.wo_actual >= W) ? 1u : 0u;
    g.wi_l1 = kWoTile + 2u - static_cast<uint32_t>(g.pad_l) - static_cast<uint32_t>(g.pad_r);

    g.need_zero_pad = (g.hi_valid < g.hi_l1) || (g.wi_valid < g.wi_l1);
    return g;
}

} // namespace v51d_c384

#define V51D384_MIX_LAUNCH_ARGS                                                             \
    void* stream, uint64_t ffts_ctrl,                                                       \
    const void* x_gm, const void* w_gm, const void* bias_f32_gm, const void* zero_gm,       \
    const void* residual_gm, const void* gamma_f32_gm,                                      \
    void* ring_ws_gm, void* out_pad_gm, void* sum_out_gm,                                   \
    uint32_t d_in, uint32_t H, uint32_t W, uint32_t pad_t_left,                             \
    float norm_scale, uint32_t has_bias, uint32_t write_sum, uint32_t aic_cores

extern "C" {

void launch_v51d_c384_rmsnorm_silu(V51D384_MIX_LAUNCH_ARGS);
void launch_v51d_c384_add_rmsnorm_silu(V51D384_MIX_LAUNCH_ARGS);
void launch_v51d_c384_add_only(V51D384_MIX_LAUNCH_ARGS);

} // extern "C"
