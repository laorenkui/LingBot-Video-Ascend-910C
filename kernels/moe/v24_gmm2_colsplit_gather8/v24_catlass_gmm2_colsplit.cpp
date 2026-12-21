// Weapon #17 (Part A): Column-Range Persistent CATLASS GMM2 (`KERNEL_TYPE_AIC_ONLY`).
// Enables overlapping GMM2(A)[nb_split:8] (Cube / AIC-only) with Gather8(A)[0:nb_split*256] (Vector / AIV-only)
// on 0.0 bit-exact in-place `[M, 2048]` outputs (zero contiguous copies, zero cross-column cacheline sharing).
//
// Two 100% bit-exact ordered-K policies compiled into v24_gmm2_colsplit_gather8.so:
//   V24_GMM2_POLICY == 1: MmadAtlasA2Preload<true, false>  (cross-tile preload FIXED to `nb_begin * kN`!)
//   V24_GMM2_POLICY == 3: MmadAtlasA2FullLoadA<true>       (L1-resident A across [nb_begin..nb_end), `nb == nb_begin`!)

#include "v24_gmm2_colsplit_gather8_launch.h"
#include "kernel_operator.h"
#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/matrix_coord.hpp"

#ifndef V24_GMM2_POLICY
#define V24_GMM2_POLICY 1
#endif

#if V24_GMM2_POLICY == 1
#include "catlass/gemm/block/block_mmad_preload.hpp"
#define V24_GMM2_KERNEL_NAME v24_gmm2_preload_ord_range_kernel
#define V24_GMM2_LAUNCH_NAME launch_v24_gmm2_preload_ord_range
#elif V24_GMM2_POLICY == 3
#include "catlass/gemm/block/block_mmad_pingpong_full_loadA.hpp"
#define V24_GMM2_KERNEL_NAME v24_gmm2_fullloadA_range_kernel
#define V24_GMM2_LAUNCH_NAME launch_v24_gmm2_fullloadA_range
#else
#error "Unsupported V24_GMM2_POLICY (expected 1 or 3)"
#endif

namespace {

using namespace AscendC;
using namespace v24_g2g8;
using Arch = Catlass::Arch::AtlasA2;

#if defined(__DAV_C220_CUBE__)
__aicore__ inline void RunGmm2Range(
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

    MoeGroupSchedule sched;
    sched.BuildFromCounts(counts, e_start, e_end, m_cap, reset_act_off, sort_lpt);
    if (core >= sched.total_tiles) {
        return;
    }

    using LA = Catlass::layout::RowMajor;
    using LB = Catlass::layout::zN;
    using LC = Catlass::layout::RowMajor;
    using A = Catlass::Gemm::GemmType<bfloat16_t, LA>;
    using B = Catlass::Gemm::GemmType<bfloat16_t, LB>;
    using C = Catlass::Gemm::GemmType<bfloat16_t, LC>;
    using L1 = Catlass::GemmShape<kM, kN, V24_GMM2_K_L1>;
    using L0 = Catlass::GemmShape<kM, kN, 64>;
#if V24_GMM2_POLICY == 1
    using Policy = Catlass::Gemm::MmadAtlasA2Preload<true, false>;
#elif V24_GMM2_POLICY == 3
    using Policy = Catlass::Gemm::MmadAtlasA2FullLoadA<true>;
#endif
    using Block = Catlass::Gemm::Block::BlockMmad<Policy, L1, L0, A, B, C>;

    Catlass::Arch::Resource<Arch> resource;
    Block mm(resource);

    GlobalTensor<bfloat16_t> act_gm, w2_gm, dn_gm;
    act_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(act_addr));
    w2_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w2_addr));
    dn_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dn_addr));

    const LB w2_layout = LB::MakeLayout<bfloat16_t>(kK2, kN2Total);

    uint32_t cur_idx = 0u;
#if V24_GMM2_POLICY == 1
    const uint32_t first_col = nb_begin * kN;
    bool is_first_block = true;
#endif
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

#if V24_GMM2_POLICY == 1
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
#endif

        for (uint32_t nb = nb_begin; nb < nb_end; ++nb) {
            const uint32_t col = nb * kN;
            auto wb = w2_gm[w2_exp_off + static_cast<uint64_t>(w2_layout.GetOffset(Catlass::MatrixCoord{0u, col}))];
            auto dn_tile = dn_gm[dn_row_off + col];
#if V24_GMM2_POLICY == 1
            if (nb + 1u < nb_end) {
                const uint32_t ncol = (nb + 1u) * kN;
                auto next_wb = w2_gm[w2_exp_off + static_cast<uint64_t>(w2_layout.GetOffset(Catlass::MatrixCoord{0u, ncol}))];
                mm(act_tile, act_layout, wb, w2_layout, dn_tile, dn_layout,
                   act_tile, next_wb, actual, actual, is_first_block, true);
            } else if (has_next_g) {
                // CRITICAL: Cross-tile preload MUST target `first_col = nb_begin * kN`, NOT column 0!
                auto next_act = act_gm[next_act_off];
                auto next_wb = w2_gm[next_w2_exp_off + static_cast<uint64_t>(w2_layout.GetOffset(Catlass::MatrixCoord{0u, first_col}))];
                const Catlass::GemmCoord next_actual{next_m, kN, kK2};
                mm(act_tile, act_layout, wb, w2_layout, dn_tile, dn_layout,
                   next_act, next_wb, actual, next_actual, is_first_block, true);
            } else {
                mm(act_tile, act_layout, wb, w2_layout, dn_tile, dn_layout,
                   act_tile, wb, actual, actual, is_first_block, false);
            }
            is_first_block = false;
#elif V24_GMM2_POLICY == 3
            mm(act_tile, act_layout, wb, w2_layout, dn_tile, dn_layout, actual, nb == nb_begin);
#endif
        }
    }
    PipeBarrier<PIPE_ALL>();
}
#endif

} // namespace

extern "C" __global__ __aicore__ void V24_GMM2_KERNEL_NAME(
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
    uint32_t nb_begin,
    uint32_t nb_end)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
#if defined(__DAV_C220_CUBE__)
    RunGmm2Range(
        act_bf16, w2_nz, gl_i64, dn_bf16, m_cap, m_act_cap, num_experts,
        e_start, e_end, aic_cores, reset_act_off, sort_lpt, nb_begin, nb_end);
#endif
}

extern "C" void V24_GMM2_LAUNCH_NAME(
    void* stream,
    const void* act_bf16,
    const void* w2_nz,
    const void* gl_i64,
    void* dn_bf16,
    uint32_t m_cap,
    uint32_t m_act_cap,
    uint32_t num_experts,
    uint32_t e_start,
    uint32_t e_end,
    uint32_t aic_cores,
    uint32_t reset_act_off,
    uint32_t sort_lpt,
    uint32_t nb_begin,
    uint32_t nb_end)
{
    V24_GMM2_KERNEL_NAME<<<aic_cores, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(const_cast<void*>(act_bf16)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(w2_nz)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(gl_i64)),
        reinterpret_cast<uint8_t*>(dn_bf16),
        m_cap, m_act_cap, num_experts, e_start, e_end, aic_cores, reset_act_off, sort_lpt, nb_begin, nb_end);
}
