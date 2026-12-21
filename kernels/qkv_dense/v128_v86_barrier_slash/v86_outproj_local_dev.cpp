// Weapon #86 (`v86_dense_full_res_a`): Pure KERNEL_TYPE_AIC_ONLY OutProj_local Streaming FullLoadA + BT FP32 Bias
//   - V86_OL_B_STAGES == 2 (`fla_b2`): exact #45 control (392 KiB L1)
//   - V86_OL_B_STAGES == 3 (`fla_b3`): 3-stage B prefetch (456 KiB L1, deeper W_out_my latency hiding)

#include "v86_block_mmad_streaming_fla_bias.hpp"
#include "kernel_operator.h"

#ifndef V86_OL_B_STAGES
#define V86_OL_B_STAGES 2
#endif

#if defined(V86_OL_CUSTOM_KERNEL_NAME) && defined(V86_OL_CUSTOM_LAUNCH_NAME)
#define V86_OL_KERNEL_NAME V86_OL_CUSTOM_KERNEL_NAME
#define V86_OL_LAUNCH_NAME V86_OL_CUSTOM_LAUNCH_NAME
#elif V86_OL_B_STAGES == 3
#define V86_OL_KERNEL_NAME v86_outproj_local_fla_b3_kernel
#define V86_OL_LAUNCH_NAME launch_v86_outproj_local_fla_b3
#else
#define V86_OL_KERNEL_NAME v86_outproj_local_fla_b2_kernel
#define V86_OL_LAUNCH_NAME launch_v86_outproj_local_fla_b2
#endif

namespace {

using namespace AscendC;
using namespace v86_dense;
using Arch = Catlass::Arch::AtlasA2;

__aicore__ inline void RunOutProjLocalV86(
    GM_ADDR a_addr, GM_ADDR w_addr, GM_ADDR bias_addr, GM_ADDR c_addr,
    uint32_t m_rows, uint32_t n_cols, uint32_t k_dim,
    uint32_t has_bias, uint32_t rev_m, uint32_t aic_cores, uint32_t tail_quantum)
{
    const uint32_t core = GetBlockIdx();
    BalancedMTailPlan plan;
    plan.Init(m_rows, aic_cores, core, tail_quantum, rev_m != 0u);
    if (plan.local_tiles == 0u) {
        return;
    }

    using LA = Catlass::layout::RowMajor;
    using LB = Catlass::layout::zN;
    using LC = Catlass::layout::RowMajor;
    using LBias = Catlass::layout::VectorLayout;
    using AType = Catlass::Gemm::GemmType<bfloat16_t, LA>;
    using BType = Catlass::Gemm::GemmType<bfloat16_t, LB>;
    using CType = Catlass::Gemm::GemmType<bfloat16_t, LC>;
    using BiasType = Catlass::Gemm::GemmType<float, LBias>;

    GlobalTensor<bfloat16_t> a_gm, w_gm, c_gm;
    GlobalTensor<float> bias_gm;
    a_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a_addr), static_cast<uint64_t>(m_rows) * k_dim);
    w_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w_addr), static_cast<uint64_t>(k_dim) * n_cols);
    c_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(c_addr), static_cast<uint64_t>(m_rows) * n_cols);
    if (has_bias != 0u) {
        bias_gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bias_addr), n_cols);
    }

    const LB w_layout = LB::MakeLayout<bfloat16_t>(k_dim, n_cols);
#if defined(__DAV_C220_CUBE__) && defined(V86_USE_CTRL51) && V86_USE_CTRL51
    AscendC::SetMMLayoutTransform(true);
#endif
    Catlass::Arch::Resource<Arch> resource;
    {
        BlockMmadStreamingFullLoadABiasV86<true, static_cast<uint32_t>(V86_OL_B_STAGES), AType, BType, CType, BiasType> mm(resource);
        mm.RunCore(a_gm, w_gm, w_layout, bias_gm, c_gm, plan, n_cols, k_dim, has_bias != 0u);
    }
    PipeBarrier<PIPE_ALL>();
#if defined(__DAV_C220_CUBE__) && defined(V86_USE_CTRL51) && V86_USE_CTRL51
    AscendC::SetMMLayoutTransform(false);
#endif
}

} // namespace

extern "C" __global__ __aicore__ void V86_OL_KERNEL_NAME(
    GM_ADDR a_bf16, GM_ADDR w_t_nz, GM_ADDR bias_f32, GM_ADDR c_bf16,
    uint32_t m_rows, uint32_t n_cols, uint32_t k_dim,
    uint32_t has_bias, uint32_t rev_m, uint32_t aic_cores, uint32_t tail_quantum)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    RunOutProjLocalV86(a_bf16, w_t_nz, bias_f32, c_bf16, m_rows, n_cols, k_dim, has_bias, rev_m, aic_cores, tail_quantum);
}

extern "C" void V86_OL_LAUNCH_NAME(
    void* stream,
    const void* a_bf16, const void* w_t_nz, const void* bias_f32, void* c_bf16,
    uint32_t m_rows, uint32_t n_cols, uint32_t k_dim,
    uint32_t has_bias, uint32_t rev_m, uint32_t aic_cores, uint32_t tail_quantum)
{
    V86_OL_KERNEL_NAME<<<aic_cores, nullptr, stream>>>(
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(a_bf16)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(w_t_nz)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(bias_f32)),
        reinterpret_cast<uint8_t*>(c_bf16),
        m_rows, n_cols, k_dim, has_bias, rev_m, aic_cores, tail_quantum);
}
