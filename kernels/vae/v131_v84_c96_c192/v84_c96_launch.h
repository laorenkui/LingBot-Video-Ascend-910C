#pragma once

// Weapon #84-C96 R2 (`v84_vae_conv3d_c96_mix`): Full-6144 Vectorized AIV Epilogue + Fused `cache_out` + Overlapped `sum_out` MTE3 + Deferred `MTE3_V` + -O3 + CTRL51!
//
// Upgrades live-proven `#51D-C96` (18 calls/vid on `(1, 96, 42, 480, 424)`):
//   - Expands AIV `tmp_f32` to full `float[6144]` (`24 KiB`; total UB = `130,176 B = 127.125 KiB <= 192 KiB`):
//       * Residual Add: `12 -> 2` PIPE_V barriers / tile + overlapped `sum_out` MTE3 BEFORE RAR `Cast(x_f32, sum_bf)`!
//       * RMS square + ordered sum: `11 -> 6` PIPE_V barriers / tile (exact same `c1=0..5` FP32 sum order!)
//       * SiLU: `42 -> 7` PIPE_V barriers / tile (100% bit-exact FP32 IEEE Div + RNE BF16!)
//   - Optional fused `cache_out` (`save_t in {0, 1, 2}`): writes last `save_t` frames directly from UB `out_bf` on MTE3,
//     eliminating standalone `ndc_copy_tail` HBM readback + launch (~78 launches & ~6.3 GB/vid HBM saved on C96!).
//   - Moves `WaitFlag<MTE3_V>(EVENT_ID0)` right before `Cast(out_bf, ...)` so ALL 6 full-6144 SiLU ops overlap `out_bf` MTE3!
//   - Exposes BOTH `ctrl51=0` AND `ctrl51=1` (`_ctrl51`) arms in ONE `.so` for live 910C A3 ABBA shootout!
//   - Hardened `OpCommand::RunOpApi` (ZERO `at::Tensor` capture), per-device cached `ffts_ctrl`, strict `FRACTAL_Z_3D (33)` check, full non-aliasing!

#include <cstddef>
#include <cstdint>

#ifndef V84_AICORE_INLINE
#if defined(__CCE_KT_TEST__) || defined(__DAV_C220_CUBE__) || defined(__DAV_C220_VEC__) || defined(__CCE_AICORE__)
#define V84_AICORE_INLINE __aicore__ inline
#else
#define V84_AICORE_INLINE inline
#endif
#endif

namespace v84_c96 {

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
constexpr uint32_t kMPixels = kHoTile * kWoTile;      // 128
constexpr uint32_t kLaneRows = kHoTile / 2u;          // 4
constexpr uint32_t kLanePixels = kLaneRows * kWoTile; // 64
constexpr uint32_t kC1Sub = 2u;
constexpr uint32_t kKL0 = 96u;
constexpr uint32_t kDChunk = 10u;

constexpr uint32_t kWBytes = kKd * kKh * kKw * kCin * kCout * 2u; // 497,664 B (486 KiB)
constexpr uint32_t kL1ASlotBytes = 13u * 1024u;                   // 13 KiB
constexpr uint32_t kL1TotalBytes = kWBytes + 2u * kL1ASlotBytes;  // 524,288 B (512 KiB exact)
static_assert(kL1TotalBytes == 512u * 1024u, "L1 map must fit exactly in 512 KiB");

constexpr uint32_t kRingSlots = 2u;
constexpr uint32_t kRingSlotElems = kN1 * kMPixels * kC0;         // 12,288 bf16 (24 KiB)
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

V84_AICORE_INLINE uint32_t MinU32(uint32_t a, uint32_t b)
{
    return (a < b) ? a : b;
}

V84_AICORE_INLINE PatchGeom make_patch_geom(uint32_t ho0, uint32_t wo0, uint32_t H, uint32_t W)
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

} // namespace v84_c96

#define V84_C96_LAUNCH_ARGS                                                                 \
    void* stream, uint64_t ffts_ctrl,                                                       \
    const void* x_gm, const void* w_gm, const void* bias_f32_gm, const void* zero_gm,       \
    const void* residual_gm, const void* gamma_f32_gm,                                      \
    void* ring_ws_gm, void* out_pad_gm, void* sum_out_gm, void* cache_out_gm,               \
    uint32_t d_in, uint32_t H, uint32_t W, uint32_t pad_t_left, uint32_t save_t,            \
    float norm_scale, uint32_t has_bias, uint32_t write_sum, uint32_t aic_cores,            \
    const void* cache_in_gm, uint32_t in_pad_t, uint32_t cache_in_t

extern "C" {

void launch_v84_c96_rmsnorm_silu(V84_C96_LAUNCH_ARGS);
void launch_v84_c96_add_rmsnorm_silu(V84_C96_LAUNCH_ARGS);
void launch_v84_c96_add_only(V84_C96_LAUNCH_ARGS);

void launch_v84_c96_rmsnorm_silu_ctrl51(V84_C96_LAUNCH_ARGS);
void launch_v84_c96_add_rmsnorm_silu_ctrl51(V84_C96_LAUNCH_ARGS);
void launch_v84_c96_add_only_ctrl51(V84_C96_LAUNCH_ARGS);

} // extern "C"
