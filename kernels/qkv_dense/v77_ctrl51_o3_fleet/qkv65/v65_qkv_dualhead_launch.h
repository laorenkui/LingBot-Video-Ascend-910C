#pragma once

#include <cstdint>

namespace v65_qkv_dual {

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

// Per-AIC-core L2-resident BF16 output ring:
//   2 slots x [128, 256] BF16 = 128 KiB / core (2.5 MiB @ 20 AIC, 3.0 MiB @ 24 AIC)
constexpr uint32_t kOutSlotElems = kM * kN;                                       // 32,768 elems
constexpr uint32_t kOutRingElemsPerCore = kSlots * kOutSlotElems;                 // 65,536 elems
constexpr uint32_t kTotalWsBytesPerCoreBf16 = kOutRingElemsPerCore * sizeof(uint16_t); // 131,072 B (128 KiB)

static_assert(kQkvN == 3072u && kNBlocks == 12u);
static_assert(kTotalWsBytesPerCoreBf16 % 512u == 0u);

} // namespace v65_qkv_dual

#define V65_QKV_DUAL_LAUNCH_DECL(name) \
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
        void* k_out_cached, \
        void* k_out_uc, \
        void* v_out_cached, \
        void* v_out_uc, \
        uint32_t s_part, \
        uint32_t s_total, \
        uint32_t s_offset, \
        uint32_t zero_tail_end, \
        float eps, \
        float inv_scale, \
        float qk_factor, \
        uint32_t v_is_fp16, \
        uint32_t qk_is_fp16, \
        uint32_t kv_cached_heads, \
        uint32_t aic_cores)

V65_QKV_DUAL_LAUNCH_DECL(launch_v65_qkv_nz_bf16_tailn_base);
V65_QKV_DUAL_LAUNCH_DECL(launch_v65_qkv_nz_bf16_tailn_dual);
V65_QKV_DUAL_LAUNCH_DECL(launch_v65_qkv_cm_bf16_tailn_dual);
V65_QKV_DUAL_LAUNCH_DECL(launch_v65_qkv_nz_bf16_tailn_dual_shufk);
