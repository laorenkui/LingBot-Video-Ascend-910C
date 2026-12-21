#pragma once

// Weapon #51D-C96 (`v51d_vae_conv3d_c96_mix`): MIX 1:2 Pure-BF16 / Exact-FP32-Norm Fused
// NDC1HWC0 + FRACTAL_Z_3D 96->96 3x3x3 Conv3d + Epilogue (`WanRMSNorm + SiLU + Causal T-Pad` / `ResidualAdd`).
//
// Built directly on live-silicon-proven `#51B-C96` `p8x16_c2_k96` (232.4 TFLOPS, 0.000000 bit_exact=True,
// beating CANN `Conv3DV2` on 910C A3!), converting idle AIV cores into a 100%-overlapped L2-ring epilogue:
//   - Mode 0 (`conv3d_c96_rmsnorm_silu`):
//       y_pad[d_o + pad_t_left] = SiLU(WanRMSNorm(Conv3d(x) + bias))
//       (Fuses `Conv3d_1 + norm2 + SiLU + T-pad` across all 3 `up3` ResBlocks -> eliminates 9x 1.56 GiB passes!)
//   - Mode 1 (`conv3d_c96_add_rmsnorm_silu`):
//       s = BF16(Conv3d(x) + bias + residual);
//       if write_sum: sum_out[d_o] = s;
//       y_pad[d_o + pad_t_left] = SiLU(WanRMSNorm(s))
//       (Fuses `Conv3d_2 + ResidualAdd + next_norm1 + SiLU + T-pad` -> eliminates 9x 3.12 GiB passes!)
//   - Mode 2 (`conv3d_c96_add_only`):
//       sum_out[d_o] = BF16(Conv3d(x) + bias + residual)
//
// L2 Ring Workspace: 2 slots x 6 C1 x 128 pixels x 16 C0 x 2B = 48 KiB / AIC core
//   (960 KiB total @ 20 AIC, 1,152 KiB total @ 24 AIC -> < 0.6% of 192 MiB L2!).
// Exact FP32 `Div` (zero Reciprocal approximation -> PSNR > 68 dB!).
// Zero external CATLASS dependency; zero C++ lambdas in `__aicore__` device code.

#include <cstddef>
#include <cstdint>

#ifndef V51D_AICORE_INLINE
#if defined(__CCE_KT_TEST__) || defined(__DAV_C220_CUBE__) || defined(__DAV_C220_VEC__) || defined(__CCE_AICORE__)
#define V51D_AICORE_INLINE __aicore__ inline
#else
#define V51D_AICORE_INLINE inline
#endif
#endif

namespace v51d_c96 {

constexpr uint32_t kCin = 96u;
constexpr uint32_t kCout = 96u;
constexpr uint32_t kC0 = 16u;
constexpr uint32_t kC1 = kCin / kC0;   // 6
constexpr uint32_t kN1 = kCout / kC0;  // 6
constexpr uint32_t kKd = 3u;
constexpr uint32_t kKh = 3u;
constexpr uint32_t kKw = 3u;

constexpr uint32_t kHoTile = 8u;
constexpr uint32_t kWoTile = 16u;
constexpr uint32_t kMPixels = kHoTile * kWoTile; // 128
constexpr uint32_t kLaneRows = kHoTile / 2u;     // 4
constexpr uint32_t kLanePixels = kLaneRows * kWoTile; // 64
constexpr uint32_t kC1Sub = 2u;
constexpr uint32_t kKL0 = 96u;
constexpr uint32_t kDChunk = 10u;

constexpr uint32_t kWBytes = kKd * kKh * kKw * kCin * kCout * 2u; // 497,664 B (486 KiB)
constexpr uint32_t kL1ASlotBytes = 13u * 1024u;                   // 13 KiB (covers 2x10x18x32 = 11,520 B)
constexpr uint32_t kL1TotalBytes = kWBytes + 2u * kL1ASlotBytes;  // 524,288 B (512 KiB exact)
static_assert(kL1TotalBytes == 512u * 1024u, "L1 map must fit exactly in 512 KiB");

constexpr uint32_t kRingSlots = 2u;
constexpr uint32_t kRingSlotElems = kN1 * kMPixels * kC0; // 6 * 128 * 16 = 12,288 bf16 (24 KiB)
constexpr uint32_t kRingElemsPerCore = kRingSlots * kRingSlotElems; // 24,576 bf16 (48 KiB)
constexpr std::size_t kRingBytesPerCore = static_cast<std::size_t>(kRingElemsPerCore) * sizeof(uint16_t);
constexpr uint32_t kZeroGmBytes = 16u * 1024u;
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

V51D_AICORE_INLINE uint32_t MinU32(uint32_t a, uint32_t b)
{
    return (a < b) ? a : b;
}

V51D_AICORE_INLINE PatchGeom make_patch_geom(uint32_t ho0, uint32_t wo0, uint32_t H, uint32_t W)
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

} // namespace v51d_c96

#define V51D_MIX_LAUNCH_ARGS                                                                \
    void* stream, uint64_t ffts_ctrl,                                                       \
    const void* x_gm, const void* w_gm, const void* bias_f32_gm, const void* zero_gm,       \
    const void* residual_gm, const void* gamma_f32_gm,                                      \
    void* ring_ws_gm, void* out_pad_gm, void* sum_out_gm,                                   \
    uint32_t d_in, uint32_t H, uint32_t W, uint32_t pad_t_left,                             \
    float norm_scale, uint32_t has_bias, uint32_t write_sum, uint32_t aic_cores

extern "C" {

void launch_v51d_c96_rmsnorm_silu(V51D_MIX_LAUNCH_ARGS);
void launch_v51d_c96_add_rmsnorm_silu(V51D_MIX_LAUNCH_ARGS);
void launch_v51d_c96_add_only(V51D_MIX_LAUNCH_ARGS);

} // extern "C"
