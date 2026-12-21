// Weapon #48: Directional (Forward / Palindrome Reverse) CATLASS GMM2 (`KERNEL_TYPE_AIC_ONLY`).
// Two 100% 0.0 RAW-INT16 BIT-EXACT policies compiled into v48_moe_gmm2_fullA_palindrome.so:
//   V48_GMM2_MODE == 0 : launch_v48_gmm2_preload_ord_dir   (MmadAtlasA2Preload<true, false> + rev_experts)
//   V48_GMM2_MODE == 1 : launch_v48_gmm2_fullA_preload_dir (BlockMmadFullResidentAPreload<true, 3> + rev_experts)
//
// ZERO C++ lambdas in device code; supports full [0, 8) and arbitrary [nb_begin, nb_end) colsplit.

#include "v48_moe_gmm2_launch.h"

#ifndef V48_CPU_VERIFY_STUB
#include "kernel_operator.h"
#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/matrix_coord.hpp"
#endif

#ifndef V48_GMM2_MODE
#define V48_GMM2_MODE 1
#endif

#if V48_GMM2_MODE == 0
#ifndef V48_CPU_VERIFY_STUB
#include "catlass/gemm/block/block_mmad_preload.hpp"
#endif
#define V48_GMM2_KERNEL_NAME v48_gmm2_preload_ord_dir_kernel
#define V48_GMM2_LAUNCH_NAME launch_v48_gmm2_preload_ord_dir
#elif V48_GMM2_MODE == 1
#include "v48_block_mmad_full_resident_a_preload.hpp"
#define V48_GMM2_KERNEL_NAME v48_gmm2_fullA_preload_dir_kernel
#define V48_GMM2_LAUNCH_NAME launch_v48_gmm2_fullA_preload_dir
#else
#error "Unsupported V48_GMM2_MODE (expected 0 or 1)"
#endif

namespace {

using namespace AscendC;
using namespace v48_g2;
using Arch = Catlass::Arch::AtlasA2;

#if defined(__DAV_C220_CUBE__)
__aicore__ inline void RunGmm2Dir(
    GM_ADDR act_addr,
    GM_ADDR w2_addr,
    GM_ADDR gl_addr,
    GM_ADDR dn_addr,
    uint32_t m_cap,
    uint32_t m_act_cap,
    uint32_t num_experts,
    uint32_t e_start,
    uint32_t e_end,
    uint32_t aic_cores,
    uint32_t reset_act_off,
    uint32_t sort_lpt,
    uint32_t rev_experts,
    uint32_t nb_begin,
    uint32_t nb_end)
{
    const uint32_t core = GetBlockIdx();
    if (core >= aic_cores || e_start >= e_end || e_end > num_experts || num_experts > kMaxExperts) {
        return;
    }
    if (nb_begin >= nb_end || nb_end > kGmm2Blocks) {
        return;
    }

    GlobalTensor<int64_t> gl_gm;
    gl_gm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(gl_addr), num_experts);
    for (uint32_t e = 0u; e < e_end; e += 4u) {
        DataCacheCleanAndInvalid<int64_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(gl_gm[e]);
    }
    int64_t counts[kMaxExperts];
    for (uint32_t e = 0u; e < e_end; ++e) {
        counts[e] = gl_gm.GetValue(e);
    }

    MoeDirSchedule sched;
    sched.BuildFromCounts(counts, e_start, e_end, m_cap, reset_act_off, sort_lpt, rev_experts);
    if (core >= sched.total_tiles) {
        return;
    }

#if defined(V77_USE_CTRL51) && V77_USE_CTRL51
    AscendC::SetMMLayoutTransform(true);
#endif

    using LA = Catlass::layout::RowMajor;
    using LB = Catlass::layout::zN;
    using LC = Catlass::layout::RowMajor;
    using A = Catlass::Gemm::GemmType<bfloat16_t, LA>;
    using B = Catlass::Gemm::GemmType<bfloat16_t, LB>;
    using C = Catlass::Gemm::GemmType<bfloat16_t, LC>;
    using L1 = Catlass::GemmShape<kM, kN, V48_GMM2_K_L1>;
    using L0 = Catlass::GemmShape<kM, kN, 64>;
#if V48_GMM2_MODE == 0
    using Policy = Catlass::Gemm::MmadAtlasA2Preload<true, false>;
    using Block = Catlass::Gemm::Block::BlockMmad<Policy, L1, L0, A, B, C>;
#else
    using Block = V48Catlass::BlockMmadFullResidentAPreload<true, kK2 / V48_GMM2_K_L1, Arch, L1, L0, A, B, C>;
#endif

    Catlass::Arch::Resource<Arch> resource;
    Block mm(resource);

    GlobalTensor<bfloat16_t> act_gm, w2_gm, dn_gm;
    act_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(act_addr));
    w2_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w2_addr));
    dn_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dn_addr));

    const LB w2_layout = LB::MakeLayout<bfloat16_t>(kK2, kN2Total);
    const uint32_t first_col = nb_begin * kN;

    uint32_t cur_idx = 0u;
    bool is_first_block = true;

    for (uint32_t g = core; g < sched.total_tiles; g += aic_cores) {
        cur_idx = sched.AdvanceExpertIdx(cur_idx, g);
        const uint32_t expert = sched.exp_id[cur_idx];
        const uint32_t local_t = g - sched.exp_tile_off[cur_idx];
        const uint32_t m_off = local_t * kM;
        uint32_t actual_m = MinU32(kM, sched.exp_cnt[cur_idx] - m_off);
        const uint64_t dn_row = static_cast<uint64_t>(sched.exp_row_off[cur_idx]) + m_off;
        const uint64_t act_row = dn_row - sched.act_base_row;

        if (act_row >= m_act_cap) {
            continue;
        }
        if (act_row + actual_m > m_act_cap) {
            actual_m = static_cast<uint32_t>(m_act_cap - act_row);
        }
        if (actual_m == 0u) {
            continue;
        }

        const LA act_layout{actual_m, kK2};
        const LC dn_layout{actual_m, kN2Total};
        const Catlass::GemmCoord actual{actual_m, kN, kK2};

        auto act_tile = act_gm[act_row * kK2];
        const uint64_t w2_exp_off = static_cast<uint64_t>(expert) * kW2ExpertElems;
        const uint64_t dn_row_off = dn_row * kN2Total;

        bool has_next_g = false;
        uint32_t next_m = actual_m;
        uint64_t next_act_off = act_row * kK2;
        uint64_t next_w2_exp_off = w2_exp_off;
        uint32_t probe_idx = cur_idx;
        for (uint32_t ng = g + aic_cores; ng < sched.total_tiles; ng += aic_cores) {
            probe_idx = sched.AdvanceExpertIdx(probe_idx, ng);
            const uint32_t nlocal_t = ng - sched.exp_tile_off[probe_idx];
            const uint32_t nm_off = nlocal_t * kM;
            uint32_t nm = MinU32(kM, sched.exp_cnt[probe_idx] - nm_off);
            const uint64_t ndn_row = static_cast<uint64_t>(sched.exp_row_off[probe_idx]) + nm_off;
            const uint64_t nact_row = ndn_row - sched.act_base_row;
            if (nact_row < m_act_cap) {
                if (nact_row + nm > m_act_cap) {
                    nm = static_cast<uint32_t>(m_act_cap - nact_row);
                }
                if (nm > 0u) {
                    has_next_g = true;
                    next_m = nm;
                    next_act_off = nact_row * kK2;
                    next_w2_exp_off = static_cast<uint64_t>(sched.exp_id[probe_idx]) * kW2ExpertElems;
                    break;
                }
            }
        }

        for (uint32_t nb = nb_begin; nb < nb_end; ++nb) {
            const uint32_t col = nb * kN;
            auto wb = w2_gm[w2_exp_off + static_cast<uint64_t>(w2_layout.GetOffset(Catlass::MatrixCoord{0u, col}))];
            auto dn_tile = dn_gm[dn_row_off + col];
            const bool is_first_n = (nb == nb_begin);
            const bool is_last_n = (nb + 1u == nb_end);

            if (!is_last_n) {
                const uint32_t ncol = (nb + 1u) * kN;
                auto next_wb = w2_gm[w2_exp_off + static_cast<uint64_t>(w2_layout.GetOffset(Catlass::MatrixCoord{0u, ncol}))];
#if V48_GMM2_MODE == 0
                (void)is_first_n;
                mm(act_tile, act_layout, wb, w2_layout, dn_tile, dn_layout,
                   act_tile, next_wb, actual, actual, is_first_block, true);
#else
                mm(act_tile, act_layout, wb, w2_layout, dn_tile, dn_layout,
                   act_tile, next_wb, actual, actual, is_first_block, is_first_n, false, true);
#endif
            } else if (has_next_g) {
                auto next_act = act_gm[next_act_off];
                auto next_wb = w2_gm[next_w2_exp_off + static_cast<uint64_t>(w2_layout.GetOffset(Catlass::MatrixCoord{0u, first_col}))];
                const Catlass::GemmCoord next_actual{next_m, kN, kK2};
#if V48_GMM2_MODE == 0
                (void)is_first_n;
                mm(act_tile, act_layout, wb, w2_layout, dn_tile, dn_layout,
                   next_act, next_wb, actual, next_actual, is_first_block, true);
#else
                mm(act_tile, act_layout, wb, w2_layout, dn_tile, dn_layout,
                   next_act, next_wb, actual, next_actual, is_first_block, is_first_n, true, true);
#endif
            } else {
#if V48_GMM2_MODE == 0
                (void)is_first_n;
                mm(act_tile, act_layout, wb, w2_layout, dn_tile, dn_layout,
                   act_tile, wb, actual, actual, is_first_block, false);
#else
                mm(act_tile, act_layout, wb, w2_layout, dn_tile, dn_layout,
                   act_tile, wb, actual, actual, is_first_block, is_first_n, true, false);
#endif
            }
            is_first_block = false;
        }
    }
    PipeBarrier<PIPE_ALL>();
#if defined(V77_USE_CTRL51) && V77_USE_CTRL51
    AscendC::SetMMLayoutTransform(false);
#endif
}
#endif

} // namespace

extern "C" __global__ __aicore__ void V48_GMM2_KERNEL_NAME(
    GM_ADDR act_bf16,
    GM_ADDR w2_nz,
    GM_ADDR gl_i64,
    GM_ADDR dn_bf16,
    uint32_t m_cap,
    uint32_t m_act_cap,
    uint32_t num_experts,
    uint32_t e_start,
    uint32_t e_end,
    uint32_t aic_cores,
    uint32_t reset_act_off,
    uint32_t sort_lpt,
    uint32_t rev_experts,
    uint32_t nb_begin,
    uint32_t nb_end)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
#if defined(__DAV_C220_CUBE__)
    RunGmm2Dir(
        act_bf16, w2_nz, gl_i64, dn_bf16, m_cap, m_act_cap, num_experts,
        e_start, e_end, aic_cores, reset_act_off, sort_lpt, rev_experts, nb_begin, nb_end);
#endif
}

#ifndef V48_CPU_VERIFY_STUB
extern "C" void V48_GMM2_LAUNCH_NAME(V48_GMM2_DIR_ARGS)
{
    V48_GMM2_KERNEL_NAME<<<aic_cores, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(const_cast<void*>(act_bf16)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(w2_nz)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(gl_i64)),
        reinterpret_cast<uint8_t*>(dn_bf16),
        m_cap, m_act_cap, num_experts, e_start, e_end, aic_cores,
        reset_act_off, sort_lpt, rev_experts, nb_begin, nb_end);
}
#endif
