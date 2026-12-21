// Pure KERNEL_TYPE_AIC_ONLY CATLASS OutProj_local Kernel (Weapon #20: `v24_outproj_local_fla`).
//
// Targets `attn_post` (`0.93 ms/L = 357 ms/vid` in Wave 30):
//   Replaces eager `F.linear(out2d_pad[my_s], attn.to_out.weight, attn._ascend_b_out_full)`
//   (which suffers 8x redundant A-reads + dynamic 100.8 MB allocation every layer) with a
//   zero-allocation, pure-AIC CATLASS kernel featuring Streaming FullLoadA (128x1024 = 256 KiB L1A)
//   + Resident Hardware-BT FP32 Bias (8 KiB L1, 1 KiB BT, zero Cube cycles!) + Continuous L1B Ring.
//
// Compile-time variants (compiled as separate TUs into one `.so`):
//   - V24_OUTPROJ_LOCAL_VARIANT == 0: `fla_b2`  (StreamingFullLoadABias, L1B_STAGES=2, 392 KiB L1)
//   - V24_OUTPROJ_LOCAL_VARIANT == 1: `fla_b3`  (StreamingFullLoadABias, L1B_STAGES=3, 456 KiB L1)
//   - V24_OUTPROJ_LOCAL_VARIANT == 2: `po_bias` (Control: CATLASS MmadAtlasA2PingpongBias/Preload, K_L1=256)

#include "v24_outproj_local_fla_launch.h"
#include "kernel_operator.h"
#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"

#ifndef V24_OUTPROJ_LOCAL_VARIANT
#define V24_OUTPROJ_LOCAL_VARIANT 0
#endif

#if V24_OUTPROJ_LOCAL_VARIANT == 0
#include "v24_block_mmad_streaming_fla_bias.hpp"
#define V24_OL_KERNEL_NAME v24_outproj_local_fla_b2_kernel
#define V24_OL_LAUNCH_NAME launch_v24_outproj_local_fla_b2
#define V24_OL_IS_STREAM_FLA 1
#define V24_OL_L1B_STAGES 2
#elif V24_OUTPROJ_LOCAL_VARIANT == 1
#include "v24_block_mmad_streaming_fla_bias.hpp"
#define V24_OL_KERNEL_NAME v24_outproj_local_fla_b3_kernel
#define V24_OL_LAUNCH_NAME launch_v24_outproj_local_fla_b3
#define V24_OL_IS_STREAM_FLA 1
#define V24_OL_L1B_STAGES 3
#elif V24_OUTPROJ_LOCAL_VARIANT == 2
#include "catlass/gemm/block/block_mmad_pingpong_bias.hpp"
#include "catlass/gemm/block/block_mmad_preload.hpp"
#define V24_OL_KERNEL_NAME v24_outproj_local_po_bias_kernel
#define V24_OL_LAUNCH_NAME launch_v24_outproj_local_po_bias
#define V24_OL_IS_STREAM_FLA 0
#else
#error "Unsupported V24_OUTPROJ_LOCAL_VARIANT (must be 0, 1, or 2)"
#endif

namespace {

using namespace AscendC;
using namespace v24_outproj_local;
using Arch = Catlass::Arch::AtlasA2;

__aicore__ inline uint32_t MinU32(uint32_t a, uint32_t b)
{
    return (a < b) ? a : b;
}

__aicore__ inline void RunOutProjLocal(
    GM_ADDR a_addr,
    GM_ADDR w_addr,
    GM_ADDR bias_addr,
    GM_ADDR c_addr,
    uint32_t m_rows,
    uint32_t n_cols,
    uint32_t k_dim,
    uint32_t has_bias,
    uint32_t rev_m,
    uint32_t aic_cores)
{
    const uint32_t core = GetBlockIdx();
    const uint32_t total_m_tiles = (m_rows + kM - 1u) / kM;
    if (m_rows == 0u || core >= aic_cores || core >= total_m_tiles) {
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

    Catlass::Arch::Resource<Arch> resource;

#if V24_OL_IS_STREAM_FLA == 1
    {
        BlockMmadStreamingFullLoadABias<true, V24_OL_L1B_STAGES, AType, BType, CType, BiasType> mm(resource);
        mm.RunCore(
            a_gm, w_gm, w_layout, bias_gm, c_gm,
            m_rows, n_cols, k_dim, has_bias != 0u, rev_m != 0u, core, aic_cores);
    }
#else
    const uint32_t local_m_tiles = (total_m_tiles - 1u - core) / aic_cores + 1u;
    const uint32_t n_blocks = n_cols / kN;
    const LC c_layout(m_rows, n_cols);
    using L1 = Catlass::GemmShape<kM, kN, 256>;
    using L0 = Catlass::GemmShape<kM, kN, 64>;

    if (has_bias != 0u) {
        using Policy = Catlass::Gemm::MmadAtlasA2PingpongBias<true>;
        using Block = Catlass::Gemm::Block::BlockMmad<Policy, L1, L0, AType, BType, CType, BiasType>;
        Block mm(resource);
        for (uint32_t t = 0u; t < local_m_tiles; ++t) {
            const uint32_t ord = (rev_m != 0u) ? (local_m_tiles - 1u - t) : t;
            const uint32_t g = core + ord * aic_cores;
            const uint32_t row_base = g * kM;
            const uint32_t actual_m = MinU32(kM, m_rows - row_base);
            const LA a_layout{actual_m, k_dim};
            const Catlass::GemmCoord actual{actual_m, kN, k_dim};
            auto a_tile = a_gm[static_cast<uint64_t>(row_base) * k_dim];
            for (uint32_t nb = 0u; nb < n_blocks; ++nb) {
                const uint32_t col = nb * kN;
                auto w_tile = w_gm[static_cast<uint64_t>(w_layout.GetOffset(Catlass::MatrixCoord{0u, col}))];
                auto c_tile = c_gm[static_cast<uint64_t>(row_base) * n_cols + col];
                auto b_tile = bias_gm[col];
                mm(a_tile, a_layout, w_tile, w_layout, c_tile, c_layout, b_tile, actual);
            }
        }
    } else {
        using Policy = Catlass::Gemm::MmadAtlasA2Preload<true, false>;
        using Block = Catlass::Gemm::Block::BlockMmad<Policy, L1, L0, AType, BType, CType>;
        Block mm(resource);
        bool is_first = true;
        for (uint32_t t = 0u; t < local_m_tiles; ++t) {
            const uint32_t ord = (rev_m != 0u) ? (local_m_tiles - 1u - t) : t;
            const uint32_t g = core + ord * aic_cores;
            const uint32_t row_base = g * kM;
            const uint32_t actual_m = MinU32(kM, m_rows - row_base);
            const LA a_layout{actual_m, k_dim};
            const Catlass::GemmCoord actual{actual_m, kN, k_dim};
            auto a_tile = a_gm[static_cast<uint64_t>(row_base) * k_dim];

            const bool has_next_t = (t + 1u < local_m_tiles);
            uint32_t next_row_base = row_base;
            uint32_t next_m = actual_m;
            if (has_next_t) {
                const uint32_t nord = (rev_m != 0u) ? (local_m_tiles - 1u - (t + 1u)) : (t + 1u);
                const uint32_t ng = core + nord * aic_cores;
                next_row_base = ng * kM;
                next_m = MinU32(kM, m_rows - next_row_base);
            }

            for (uint32_t nb = 0u; nb < n_blocks; ++nb) {
                const uint32_t col = nb * kN;
                auto w_tile = w_gm[static_cast<uint64_t>(w_layout.GetOffset(Catlass::MatrixCoord{0u, col}))];
                auto c_tile = c_gm[static_cast<uint64_t>(row_base) * n_cols + col];
                if (nb + 1u < n_blocks) {
                    const uint32_t ncol = (nb + 1u) * kN;
                    auto next_w = w_gm[static_cast<uint64_t>(w_layout.GetOffset(Catlass::MatrixCoord{0u, ncol}))];
                    mm(a_tile, a_layout, w_tile, w_layout, c_tile, c_layout,
                       a_tile, next_w, actual, actual, is_first, true);
                } else if (has_next_t) {
                    auto next_a = a_gm[static_cast<uint64_t>(next_row_base) * k_dim];
                    auto next_w = w_gm[static_cast<uint64_t>(w_layout.GetOffset(Catlass::MatrixCoord{0u, 0u}))];
                    const Catlass::GemmCoord next_actual{next_m, kN, k_dim};
                    mm(a_tile, a_layout, w_tile, w_layout, c_tile, c_layout,
                       next_a, next_w, actual, next_actual, is_first, true);
                } else {
                    mm(a_tile, a_layout, w_tile, w_layout, c_tile, c_layout,
                       a_tile, w_tile, actual, actual, is_first, false);
                }
                is_first = false;
            }
        }
    }
#endif
    PipeBarrier<PIPE_ALL>();
}

} // namespace

extern "C" __global__ __aicore__ void V24_OL_KERNEL_NAME(
    GM_ADDR a_bf16,
    GM_ADDR w_t_nz,
    GM_ADDR bias_f32,
    GM_ADDR c_bf16,
    uint32_t m_rows,
    uint32_t n_cols,
    uint32_t k_dim,
    uint32_t has_bias,
    uint32_t rev_m,
    uint32_t aic_cores)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    RunOutProjLocal(a_bf16, w_t_nz, bias_f32, c_bf16, m_rows, n_cols, k_dim, has_bias, rev_m, aic_cores);
}

extern "C" void V24_OL_LAUNCH_NAME(
    void* stream,
    const void* a_bf16,
    const void* w_t_nz,
    const void* bias_f32,
    void* c_bf16,
    uint32_t m_rows,
    uint32_t n_cols,
    uint32_t k_dim,
    uint32_t has_bias,
    uint32_t rev_m,
    uint32_t aic_cores)
{
    V24_OL_KERNEL_NAME<<<aic_cores, nullptr, stream>>>(
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(a_bf16)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(w_t_nz)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(bias_f32)),
        reinterpret_cast<uint8_t*>(c_bf16),
        m_rows,
        n_cols,
        k_dim,
        has_bias,
        rev_m,
        aic_cores);
}
