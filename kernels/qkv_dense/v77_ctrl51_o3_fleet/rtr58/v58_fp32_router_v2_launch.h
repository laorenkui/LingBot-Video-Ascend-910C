#pragma once

#include <cstdint>

namespace v58_rtr {

constexpr uint32_t kM = 128u;
constexpr uint32_t kN = 128u;
constexpr uint32_t kK = 2048u;
constexpr uint32_t kTopK = 8u;
constexpr uint32_t kSlots = 2u;
constexpr uint32_t kMaxAicCores = 24u;

// Per-AIC-core L2-resident dual-ring layout:
//   [0 .. out_ring_total_bytes) : out_ring (2 slots x [128, 128] FP32 = 128 KiB / core)
//   [out_ring_total_bytes .. )  : in_ring  (2 slots x [128, 2048] FP32 = 2.0 MiB / core)
// Total workspace: 2.125 MiB / core (42.5 MiB @ 20 AIC, 51.0 MiB @ 24 AIC).
constexpr uint32_t kOutSlotElems = kM * kN;
constexpr uint32_t kOutRingElemsPerCore = kSlots * kOutSlotElems;
constexpr uint32_t kOutRingBytesPerCore = kOutRingElemsPerCore * sizeof(float);

constexpr uint32_t kInSlotElems = kM * kK;
constexpr uint32_t kInRingElemsPerCore = kSlots * kInSlotElems;
constexpr uint32_t kInRingBytesPerCore = kInRingElemsPerCore * sizeof(float);

constexpr uint32_t kTotalWsBytesPerCore = kOutRingBytesPerCore + kInRingBytesPerCore;

static_assert(kOutRingBytesPerCore % 512u == 0u, "out_ring alignment");
static_assert(kInRingBytesPerCore % 512u == 0u, "in_ring alignment");

} // namespace v58_rtr

extern "C" void launch_v58_router_k256_ctrl(
    void* stream, uint64_t ffts_addr,
    const void* x_bf16, const void* w_f32, const void* bias_f32,
    void* workspace, void* idx_out_i32, void* sc_out_bf16,
    uint32_t n_rows, float route_scale, uint32_t ep2_interleave, uint32_t aic_cores);

extern "C" void launch_v58_router_k256_m16_reg64(
    void* stream, uint64_t ffts_addr,
    const void* x_bf16, const void* w_f32, const void* bias_f32,
    void* workspace, void* idx_out_i32, void* sc_out_bf16,
    uint32_t n_rows, float route_scale, uint32_t ep2_interleave, uint32_t aic_cores);

extern "C" void launch_v58_router_k256_m16_rank8x8(
    void* stream, uint64_t ffts_addr,
    const void* x_bf16, const void* w_f32, const void* bias_f32,
    void* workspace, void* idx_out_i32, void* sc_out_bf16,
    uint32_t n_rows, float route_scale, uint32_t ep2_interleave, uint32_t aic_cores);

extern "C" void launch_v58_router_k128_m16_reg64(
    void* stream, uint64_t ffts_addr,
    const void* x_bf16, const void* w_f32, const void* bias_f32,
    void* workspace, void* idx_out_i32, void* sc_out_bf16,
    uint32_t n_rows, float route_scale, uint32_t ep2_interleave, uint32_t aic_cores);
