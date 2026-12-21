#pragma once

// Weapon #51D-C192 (`v51d_vae_conv3d_c192_mix`): MIX 1:2 Pure-BF16 / Exact-FP32-Norm Fused
// NDC1HWC0 + FRACTAL_Z_3D 192->192 3x3x3 Conv3d + Epilogue (`WanRMSNorm + SiLU + Causal T-Pad` / `ResidualAdd`).
//
// Targets `up_blocks[2]` (18 calls of 192->192 on `(1, 192, 42, 240, 212)`):
//   - Cube (AIC): Double-buffered L1B (`2 x 216 KiB = 432 KiB`, K_L1 = 576 = C1_SUB=4 x 3x3 x 16)
//     + double-buffered L1A (`2 x 24 KiB = 48 KiB`) = 480 KiB <= 512 KiB L1!
//     Single `LoadData2D(repeat=48)` per K_L0=64 step directly on zero-copy CANN `FRACTAL_Z_3D (fmt=33)`,
//     single `Mmad(m=128, n=192, k=64)` into `96 KiB` L0C (`<= 128 KiB`), hardware `BT (768B <= 1024B)` FP32 bias,
//     and ONE contiguous `48 KiB CFG_NZ Fixpipe` into a 2-slot L2 ring (`96 KiB/AIC` = `1.92 MiB` @ 20 AIC!).
//   - Vector (AIV, 2 lanes/AIC, 2 sub-chunks x 32 pixels/lane -> 104.25 KiB UB <= 192 KiB):
//     ~1.1 us AIV vs ~17.3 us Cube = 15.7x Cube-bound -> 100% zero-overhead hidden epilogue!
//   - Exact `total_work = 30 * 14 * 4 = 1,680` on `(40, 240, 212)` -> divisible by BOTH 20 & 24 AIC!
//   - Zero external CATLASS dependency; zero C++ lambdas in `__aicore__` device code.

#include <cstddef>
#include <cstdint>

#ifndef V51D192_AICORE_INLINE
#if defined(__CCE_KT_TEST__) || defined(__DAV_C220_CUBE__) || defined(__DAV_C220_VEC__) || defined(__CCE_AICORE__)
#define V51D192_AICORE_INLINE __aicore__ inline
#else
#define V51D192_AICORE_INLINE inline
#endif
#endif

namespace v51d_c192 {

constexpr uint32_t kCin = 192u;
constexpr uint32_t kCout = 192u;
constexpr uint32_t kC0 = 16u;
constexpr uint32_t kC1 = kCin / kC0;   // 12
constexpr uint32_t kN1 = kCout / kC0;  // 12
constexpr uint32_t kKd = 3u;
constexpr uint32_t kKh = 3u;
constexpr uint32_t kKw = 3u;

constexpr uint32_t kHoTile = 8u;
constexpr uint32_t kWoTile = 16u;
constexpr uint32_t kMPixels = kHoTile * kWoTile;   // 128
constexpr uint32_t kLaneRows = kHoTile / 2u;       // 4
constexpr uint32_t kSubRows = 2u;                  // 2 rows/sub-chunk -> 32 pixels
constexpr uint32_t kSubPixels = kSubRows * kWoTile; // 32
constexpr uint32_t kLanePixels = kLaneRows * kWoTile; // 64

constexpr uint32_t kC1Sub = 4u;                    // 3 c1-groups per kd -> 9 L1A/L1B loads per tile
constexpr uint32_t kKL1 = kC1Sub * kKh * kKw * kC0; // 576
constexpr uint32_t kKL0 = 64u;                     // 4 K1 blocks -> 9 steps per L1 load
constexpr uint32_t kDChunk = 10u;

constexpr uint32_t kK1Total = kKd * kC1 * kKh * kKw;             // 324
constexpr uint32_t kWBytes = kK1Total * kN1 * kC0 * kC0 * 2u;    // 1,990,656 B (1,944 KiB)
constexpr uint32_t kL1BSlotBytes = (kKL1 / kC0) * kN1 * 256u * 2u; // 36 * 12 * 512 = 221,184 B (216 KiB)
constexpr uint32_t kL1ASlotBytes = 24u * 1024u;                    // 24 KiB (covers 4x10x18x32 = 23,040 B)
constexpr uint32_t kL1TotalBytes = 2u * kL1BSlotBytes + 2u * kL1ASlotBytes; // 491,520 B (480 KiB <= 512 KiB)
static_assert(kL1TotalBytes == 480u * 1024u, "L1 map must be 480 KiB <= 512 KiB");
static_assert(kL1BSlotBytes % 512u == 0u && kL1ASlotBytes % 512u == 0u, "512B L1 alignment");

constexpr uint32_t kRingSlots = 2u;
constexpr uint32_t kRingSlotElems = kN1 * kMPixels * kC0; // 12 * 128 * 16 = 24,576 bf16 (48 KiB)
constexpr uint32_t kRingElemsPerCore = kRingSlots * kRingSlotElems; // 49,152 bf16 (96 KiB)
constexpr std::size_t kRingBytesPerCore = static_cast<std::size_t>(kRingElemsPerCore) * sizeof(uint16_t);
constexpr uint32_t kZeroGmBytes = 32u * 1024u; // >= 24 KiB L1A slot
constexpr uint32_t kMaxAicCores = 32u;

enum : uint32_t {
    kModeRmsSilu = 0u,
    kModeAddRmsSilu = 1u,
    kModeAddOnly = 2u,
    kModeConvOnly = 3u,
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

V51D192_AICORE_INLINE uint32_t MinU32(uint32_t a, uint32_t b)
{
    return (a < b) ? a : b;
}

V51D192_AICORE_INLINE PatchGeom make_patch_geom(uint32_t ho0, uint32_t wo0, uint32_t H, uint32_t W)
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

} // namespace v51d_c192

#define V51D192_MIX_LAUNCH_ARGS                                                             \
    void* stream, uint64_t ffts_ctrl,                                                       \
    const void* x_gm, const void* w_gm, const void* bias_f32_gm, const void* zero_gm,       \
    const void* residual_gm, const void* gamma_f32_gm,                                      \
    void* ring_ws_gm, void* out_pad_gm, void* sum_out_gm,                                   \
    uint32_t d_in, uint32_t H, uint32_t W, uint32_t pad_t_left,                             \
    float norm_scale, uint32_t has_bias, uint32_t write_sum, uint32_t aic_cores

extern "C" {

void launch_v51d_c192_rmsnorm_silu(V51D192_MIX_LAUNCH_ARGS);
void launch_v51d_c192_add_rmsnorm_silu(V51D192_MIX_LAUNCH_ARGS);
void launch_v51d_c192_add_only(V51D192_MIX_LAUNCH_ARGS);

} // extern "C"
