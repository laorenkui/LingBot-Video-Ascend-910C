#ifndef V124_QKV_BT_APEX_LAUNCH_H
#define V124_QKV_BT_APEX_LAUNCH_H

#include <cstdint>

namespace v124_qkv_bt_apex {

constexpr uint32_t kK = 2048u;
constexpr uint32_t kHeads = 8u;
constexpr uint32_t kD = 128u;
constexpr uint32_t kHalfD = 64u;
constexpr uint32_t kQkvN = 3072u;
constexpr uint32_t kM = 128u;
constexpr uint32_t kN = 256u;
constexpr uint32_t kNBlocks = kQkvN / kN; // 12
constexpr uint32_t kSlots = 2u;
constexpr uint32_t kOutSlotElems = kM * kN;
constexpr uint32_t kOutRingElemsPerCore = kSlots * kOutSlotElems;
constexpr uint32_t kTotalWsBytesPerCoreBf16 = kOutRingElemsPerCore * 2u; // 131,072 B / core
constexpr uint32_t kMaxAicCores = 64u;

} // namespace v124_qkv_bt_apex

#define V124_QKV_LAUNCH_PARAMS \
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
    void* beta_out, \
    uint32_t s_part, \
    uint32_t s_total, \
    uint32_t s_offset, \
    uint32_t zero_tail_end, \
    uint32_t beta_stride, \
    uint32_t beta_s_offset, \
    float eps, \
    float inv_scale, \
    float qk_factor, \
    uint32_t v_is_fp16, \
    uint32_t qk_is_fp16, \
    uint32_t kv_cached_heads, \
    uint32_t aic_cores, \
    float v_shift, \
    float k_shift, \
    float q_shift, \
    uint32_t k_sign_split, \
    float k_factor_override, \
    float beta_const

extern "C" void launch_v124_qkv_ctrl_k256_c1_bs(V124_QKV_LAUNCH_PARAMS);
extern "C" void launch_v124_qkv_ctrl_k256_c1_bs_addr(V124_QKV_LAUNCH_PARAMS);
extern "C" void launch_v124_qkv_ctrl_k256_c1_ref(V124_QKV_LAUNCH_PARAMS);

#endif // V124_QKV_BT_APEX_LAUNCH_H
