#pragma once

#include <cstdint>

namespace v51e_conv_out {

constexpr uint32_t kCin = 96u;
constexpr uint32_t kCout = 3u;
constexpr uint32_t kCoutPad = 16u;
constexpr uint32_t kC0 = 16u;
constexpr uint32_t kC1 = kCin / kC0;        // 6
constexpr uint32_t kN1 = kCoutPad / kC0;    // 1
constexpr uint32_t kKd = 3u;
constexpr uint32_t kKh = 3u;
constexpr uint32_t kKw = 3u;
constexpr uint32_t kKTotal = kCin * kKd * kKh * kKw; // 2592

constexpr uint32_t kHoTile = 16u;
constexpr uint32_t kWoTile = 16u;
constexpr uint32_t kMTile = kHoTile * kWoTile;       // 256
constexpr uint32_t kKL1 = kCin * kKh * kKw;          // 864
constexpr uint32_t kKL0 = 48u;                       // 3 C1-fractals -> 18 steps/kd
constexpr uint32_t kDChunk = 5u;                     // 40/5=8 chunks * 30*26=780 = 6,240 work items (exact div by 20 & 24!)

// 4-Slot Temporal L1A Sliding Window: 4 x 60.75 KiB (243 KiB) + 81 KiB L1B = 324 KiB <= 512 KiB!
// Cuts HBM input reads by -53.3% (7 frame loads instead of 15 per 5 output frames) with ZERO cold stalls!
constexpr uint32_t kL1ASlots = 4u;
constexpr uint32_t kMaxHiL1 = kHoTile + 2u;          // 18
constexpr uint32_t kMaxWiL1 = kWoTile + 2u;          // 18
constexpr uint32_t kL1ASlotBytes = kC1 * kMaxHiL1 * kMaxWiL1 * kC0 * 2u;     // 62,208 B (60.75 KiB)
constexpr uint32_t kL1BBytes = kKd * kC1 * kKh * kKw * kN1 * kC0 * kC0 * 2u; // 82,944 B (81 KiB)
constexpr uint32_t kL1TotalBytes = kL1ASlots * kL1ASlotBytes + kL1BBytes;    // 331,776 B (324 KiB)

// L0 & L0C (100% double-buffered!):
constexpr uint32_t kL0ASlotBytes = kMTile * kKL0 * 2u;       // 24,576 B (24 KiB)
constexpr uint32_t kL0BSlotBytes = kKL0 * kCoutPad * 2u;     //  1,536 B (1.5 KiB)
constexpr uint32_t kL0CSlotBytes = kMTile * kCoutPad * 4u;   // 16,384 B (16 KiB)
constexpr uint32_t kBtBytes = kCoutPad * 4u;                 //     64 B

// Cube -> AIV 2-slot L2-resident ring: [aic_cores, 2, 256, 16] BF16 = 16 KiB/AIC (320 KiB @ 20 AIC, 384 KiB @ 24 AIC!)
constexpr uint32_t kRingSlots = 2u;
constexpr uint32_t kRingSlotElems = kMTile * kCoutPad;       // 4,096 BF16
constexpr uint32_t kRingSlotBytes = kRingSlotElems * 2u;     // 8,192 B (8 KiB)
constexpr uint32_t kRingBytesPerCore = kRingSlots * kRingSlotBytes; // 16,384 B (16 KiB)
constexpr uint32_t kZeroElems = kC1 * kMaxHiL1 * kMaxWiL1 * kC0;    // 31,104 BF16 (62,208 B)
constexpr uint32_t kMaxAicCores = 24u;

static_assert(kL1TotalBytes <= 512u * 1024u, "L1 exceeds 512 KiB");
static_assert(2u * kL0ASlotBytes <= 64u * 1024u, "L0A exceeds 64 KiB");
static_assert(2u * kL0BSlotBytes <= 64u * 1024u, "L0B exceeds 64 KiB");
static_assert(2u * kL0CSlotBytes <= 128u * 1024u, "L0C exceeds 128 KiB");
static_assert(kKL1 % kKL0 == 0u, "kKL1 must be divisible by kKL0");

struct PatchGeom {
    uint32_t ho0, wo0;
    uint32_t ho_valid, wo_valid;
    uint32_t hi0, wi0;
    uint32_t hi_valid, wi_valid;
    uint32_t pad_top, pad_bot, pad_left, pad_right;
    uint32_t hi_l1, wi_l1;
    bool need_zero_pad;
};

#ifndef __aicore__
#define V51E_FN inline
#else
#define V51E_FN __aicore__ inline
#endif

V51E_FN PatchGeom make_patch_geom(
    uint32_t ho0, uint32_t wo_in_0, uint32_t wo_valid_req, uint32_t H, uint32_t W_in)
{
    PatchGeom g{};
    g.ho0 = ho0;
    g.wo0 = wo_in_0;
    g.ho_valid = (ho0 + kHoTile <= H) ? kHoTile : (H - ho0);
    g.wo_valid = wo_valid_req;

    g.pad_top = (ho0 == 0u) ? 1u : 0u;
    g.hi0 = (ho0 == 0u) ? 0u : (ho0 - 1u);
    const uint32_t hi_need = ho0 + kHoTile + 1u;
    g.pad_bot = (hi_need > H) ? 1u : 0u;
    g.hi_l1 = (kHoTile + 2u) - g.pad_top - g.pad_bot;
    const uint32_t hi_avail = (H > g.hi0) ? (H - g.hi0) : 0u;
    g.hi_valid = (hi_avail < g.hi_l1) ? hi_avail : g.hi_l1;

    g.pad_left = (wo_in_0 == 0u) ? 1u : 0u;
    g.wi0 = (wo_in_0 == 0u) ? 0u : (wo_in_0 - 1u);
    const uint32_t wi_need = wo_in_0 + kWoTile + 1u;
    g.pad_right = (wi_need > W_in) ? 1u : 0u;
    g.wi_l1 = (kWoTile + 2u) - g.pad_left - g.pad_right;
    const uint32_t wi_avail = (W_in > g.wi0) ? (W_in - g.wi0) : 0u;
    g.wi_valid = (wi_avail < g.wi_l1) ? wi_avail : g.wi_l1;

    g.need_zero_pad = (g.hi_valid < g.hi_l1) || (g.wi_valid < g.wi_l1);
    return g;
}

#undef V51E_FN

} // namespace v51e_conv_out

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
    uint32_t aic_cores);
