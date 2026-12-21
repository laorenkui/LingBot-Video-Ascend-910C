#pragma once

// Weapon #88-Router (`v88_fp32_router_v3`): Strict IEEE FP32 Router GEMM + EP=2 Gating TopK v3!
//
// Drop-in ABI-compatible upgrade over live-proven `#58` (`v58_fp32_router_v2.run_k128_m16_reg64`):
//   1. `BlockMmadFp32ResBPreload<true, R_B>` (`512 KiB` L1 exact!):
//        - `run_k64_resb12` (`K_L1=64, R_B=12`): pins `384 KiB` (`K=0..767`, `-37.5%` w_gm MTE2!) permanently in L1B!
//        - `run_k128_resb4` (`K_L1=128, R_B=4`): pins `256 KiB` (`K=0..511`, `-25.0%` w_gm MTE2!) permanently in L1B!
//   2. EARLY `CrossCoreSetFlag<2, PIPE_MTE2>(kInDone + slot)` right after final `CopyGmToL1A` (unlocks AIV CastTile(t+2)
//      during final Mmad + Fixpipe instead of stalling behind PIPE_FIX!).
//   3. Seamless cross-tile `L1A(k=0)` prefetch overlapped behind tile `t`'s final Mmad + Fixpipe (ZERO cold L1A/L1B fill!).
//   4. 5 orthogonal arms in ONE `.so` (including same-`.so` `run_k128_ctrl` + `CTRL51` + `-O3` + LLVM flags) for instant ABBA!
//   5. 100% strict IEEE FP32 (`allow_hf32=False`), ZERO weight edits, `0.0 RAW-BIT EQUAL` to `#58`!

#include <cstdint>

namespace v88_rtr {

constexpr uint32_t kM = 128u;
constexpr uint32_t kN = 128u;
constexpr uint32_t kK = 2048u;
constexpr uint32_t kTopK = 8u;
constexpr uint32_t kSlots = 2u;
constexpr uint32_t kMaxAicCores = 24u;

// Identical per-AIC L2-resident dual-ring layout to #58 (2.125 MiB/core -> 42.5 MiB @ 20c, 51.0 MiB @ 24c):
constexpr uint32_t kOutSlotElems = kM * kN;
constexpr uint32_t kOutRingElemsPerCore = kSlots * kOutSlotElems;
constexpr uint32_t kOutRingBytesPerCore = kOutRingElemsPerCore * sizeof(float);

constexpr uint32_t kInSlotElems = kM * kK;
constexpr uint32_t kInRingElemsPerCore = kSlots * kInSlotElems;
constexpr uint32_t kInRingBytesPerCore = kInRingElemsPerCore * sizeof(float);

constexpr uint32_t kTotalWsBytesPerCore = kOutRingBytesPerCore + kInRingBytesPerCore;

static_assert(kOutRingBytesPerCore % 512u == 0u, "out_ring alignment");
static_assert(kInRingBytesPerCore % 512u == 0u, "in_ring alignment");

} // namespace v88_rtr

#define V88_ROUTER_LAUNCH_ARGS                                                              \
    void* stream, uint64_t ffts_addr,                                                       \
    const void* x_bf16, const void* w_f32, const void* bias_f32,                            \
    void* workspace, void* idx_out_i32, void* sc_out_bf16,                                  \
    uint32_t n_rows, float route_scale, uint32_t ep2_interleave, uint32_t aic_cores

extern "C" {

void launch_v88_router_k128_ctrl(V88_ROUTER_LAUNCH_ARGS);
void launch_v88_router_k128_resb4(V88_ROUTER_LAUNCH_ARGS);
void launch_v88_router_k128_resb4_c51(V88_ROUTER_LAUNCH_ARGS);
void launch_v88_router_k64_resb12(V88_ROUTER_LAUNCH_ARGS);
void launch_v88_router_k64_resb12_c51(V88_ROUTER_LAUNCH_ARGS);
void launch_v88_router_k128_resb4_lazy(V88_ROUTER_LAUNCH_ARGS);
void launch_v88_router_k128_resb4_c51_lazy(V88_ROUTER_LAUNCH_ARGS);
void launch_v88_router_k64_resb12_lazy(V88_ROUTER_LAUNCH_ARGS);
void launch_v88_router_k64_resb12_c51_lazy(V88_ROUTER_LAUNCH_ARGS);

} // extern "C"
