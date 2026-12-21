#pragma once

#include <cstdint>

namespace v20_sh_gu {

constexpr uint32_t kK = 2048u;
constexpr uint32_t kInter = 768u;
constexpr uint32_t kGuN = 1536u; // 2 * kInter = 6 * 256 (each 256-col block = [128 gate, 128 up])
constexpr uint32_t kM = 128u;
constexpr uint32_t kN = 256u;
constexpr uint32_t kHalfN = 128u;
constexpr uint32_t kNBlocks = kGuN / kN; // 6 N-blocks
constexpr uint32_t kSwizzleM = 8u;       // 8-M-tile strip swizzle (48 tiles/strip, <= 10 MiB L2 working set)

constexpr uint32_t kSlots = 2u;
constexpr uint32_t kMaxAicCores = 24u;

// L2-resident BF16 out_ring: 2 slots * 128 * 256 * 2 B = 128 KiB / AIC (2.5 MiB @ 20 AIC, 3.0 MiB @ 24 AIC).
constexpr uint32_t kOutSlotElems = kM * kN;                      // 32,768 bf16
constexpr uint32_t kOutRingElemsPerCore = kSlots * kOutSlotElems; // 65,536 bf16
constexpr uint32_t kTotalWsBytesPerCore = kOutRingElemsPerCore * sizeof(uint16_t); // 131,072 B (128 KiB)

static_assert(kGuN == 2u * kInter);
static_assert(kGuN % kN == 0u && kNBlocks == 6u);
static_assert(kTotalWsBytesPerCore == 131072u);

} // namespace v20_sh_gu

extern "C" void launch_v20_fused_sh_gu_swiglu_nz(
    void* stream,
    uint64_t ffts_ctrl,
    const void* x_bf16,
    const void* w_gu_paired_nz,
    void* workspace,
    void* act_out_bf16,
    uint32_t m_rows,
    uint32_t aic_cores);

extern "C" void launch_v20_fused_sh_gu_swiglu_cm(
    void* stream,
    uint64_t ffts_ctrl,
    const void* x_bf16,
    const void* w_gu_paired_cm,
    void* workspace,
    void* act_out_bf16,
    uint32_t m_rows,
    uint32_t aic_cores);
