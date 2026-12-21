#pragma once

#include <cstdint>

namespace v20_qkv_v2 {

constexpr uint32_t kM = 128u;
constexpr uint32_t kN = 256u;            // 2 complete heads (2 x 128) per Cube N-block
constexpr uint32_t kK = 2048u;
constexpr uint32_t kHeads = 8u;          // TP=2 local heads per Die
constexpr uint32_t kD = 128u;            // head_dim
constexpr uint32_t kHalfD = 64u;         // Half-Split RoPE half head_dim
constexpr uint32_t kHeadDimTotal = kHeads * kD;   // 1024
constexpr uint32_t kQkvN = 3u * kHeadDimTotal;    // 3072
constexpr uint32_t kNBlocks = kQkvN / kN;         // 12 (0..3: Q, 4..7: K, 8..11: V)
constexpr uint32_t kSlots = 2u;
constexpr uint32_t kMaxAicCores = 24u;

// Per-AIC-core L2-resident output ring:
//   FP32 ring: 2 slots x [128, 256] FP32 = 256 KiB / core (5.0 MiB @ 20 AIC, 6.0 MiB @ 24 AIC)
//   BF16 ring: 2 slots x [128, 256] BF16 = 128 KiB / core (2.5 MiB @ 20 AIC, 3.0 MiB @ 24 AIC)
constexpr uint32_t kOutSlotElems = kM * kN;                                       // 32,768 elems
constexpr uint32_t kOutRingElemsPerCore = kSlots * kOutSlotElems;                 // 65,536 elems
constexpr uint32_t kTotalWsBytesPerCoreFp32 = kOutRingElemsPerCore * sizeof(float);    // 262,144 B (256 KiB)
constexpr uint32_t kTotalWsBytesPerCoreBf16 = kOutRingElemsPerCore * sizeof(uint16_t); // 131,072 B (128 KiB)
constexpr uint32_t kTotalWsBytesPerCore = kTotalWsBytesPerCoreFp32;

static_assert(kQkvN == 3072u && kNBlocks == 12u);
static_assert(kTotalWsBytesPerCoreFp32 % 512u == 0u);
static_assert(kTotalWsBytesPerCoreBf16 % 512u == 0u);

} // namespace v20_qkv_v2

#define V20_QKV_V2_LAUNCH_DECL(name) \
    extern "C" void name( \
        void* stream, \
        uint64_t ffts_addr, \
        const void* x_bf16, \
        const void* w_qkv, \
        const void* wq_f32, \
        const void* wk_f32, \
        const void* cos_h_bf16, \
        const void* sin_h_bf16, \
        void* workspace, \
        void* q_out, \
        void* k_out, \
        void* v_out, \
        uint32_t s_part, \
        uint32_t s_total, \
        uint32_t s_offset, \
        uint32_t zero_tail_end, \
        float eps, \
        float inv_scale, \
        float qk_factor, \
        uint32_t v_is_fp16, \
        uint32_t qk_is_fp16, \
        uint32_t aic_cores)

V20_QKV_V2_LAUNCH_DECL(launch_v20_qkv_v2_nz_fp32);
V20_QKV_V2_LAUNCH_DECL(launch_v20_qkv_v2_cm_fp32);
V20_QKV_V2_LAUNCH_DECL(launch_v20_qkv_v2_nz_bf16);
V20_QKV_V2_LAUNCH_DECL(launch_v20_qkv_v2_cm_bf16);
