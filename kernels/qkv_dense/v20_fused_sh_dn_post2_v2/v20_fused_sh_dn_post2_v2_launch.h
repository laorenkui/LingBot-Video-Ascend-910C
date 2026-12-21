#pragma once

#include <cstddef>
#include <cstdint>

namespace v20_shdn_v2 {

constexpr uint32_t kM = 128u;
constexpr uint32_t kN = 256u;
constexpr uint32_t kK = 768u;
constexpr uint32_t kH = 2048u;
constexpr uint32_t kNBlocks = kH / kN; // 8
constexpr uint32_t kSlots = 2u;
constexpr uint32_t kMaxAicCores = 48u;

// Out-ring (Cube -> AIV): 2 slots x [128, 2048] BF16 = 1 MiB / AIC core (20 MiB @ 20 AIC, 24 MiB @ 24 AIC)
constexpr uint32_t kOutSlotElems = kM * kH;                      // 262,144 bf16 (512 KiB)
constexpr uint32_t kOutRingElemsPerCore = kSlots * kOutSlotElems; // 524,288 bf16 (1024 KiB)
constexpr std::size_t kOutRingBytesPerCore =
    static_cast<std::size_t>(kOutRingElemsPerCore) * sizeof(uint16_t); // 1,048,576 B (1 MiB)
constexpr std::size_t kTotalWsBytesPerCore = kOutRingBytesPerCore;

static_assert((kH % kN) == 0u, "kH must be multiple of kN");
static_assert((kOutRingBytesPerCore % 512u) == 0u, "out_ring must be 512B aligned");

} // namespace v20_shdn_v2

extern "C" void launch_v20_shdn_post2_v2_nz_po(
    void* stream, uint64_t ffts_ctrl,
    const void* sh_act_bf16, const void* w_dn_nz,
    const void* sub1_bf16, const void* sub2_bf16, const void* x_local_bf16,
    const void* w_post_f32, const void* gt_m_f32,
    const void* w_next_f32, const void* sc_a_f32, const void* sh_a_f32,
    void* workspace, void* x_dst2_bf16, void* in_buf_bf16,
    uint32_t m_rows, float eps, uint32_t has_next_adaln, uint32_t aic_cores);

extern "C" void launch_v20_shdn_post2_v2_nz_fla(
    void* stream, uint64_t ffts_ctrl,
    const void* sh_act_bf16, const void* w_dn_nz,
    const void* sub1_bf16, const void* sub2_bf16, const void* x_local_bf16,
    const void* w_post_f32, const void* gt_m_f32,
    const void* w_next_f32, const void* sc_a_f32, const void* sh_a_f32,
    void* workspace, void* x_dst2_bf16, void* in_buf_bf16,
    uint32_t m_rows, float eps, uint32_t has_next_adaln, uint32_t aic_cores);

extern "C" void launch_v20_shdn_post2_v2_cm_po(
    void* stream, uint64_t ffts_ctrl,
    const void* sh_act_bf16, const void* w_dn_cm,
    const void* sub1_bf16, const void* sub2_bf16, const void* x_local_bf16,
    const void* w_post_f32, const void* gt_m_f32,
    const void* w_next_f32, const void* sc_a_f32, const void* sh_a_f32,
    void* workspace, void* x_dst2_bf16, void* in_buf_bf16,
    uint32_t m_rows, float eps, uint32_t has_next_adaln, uint32_t aic_cores);
