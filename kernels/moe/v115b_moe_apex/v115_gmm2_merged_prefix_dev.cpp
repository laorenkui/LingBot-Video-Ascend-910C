// Weapon #115B (`v115_gmm2_merged_prefix` Apex):
// Dual-Source Merged-M Wave-Aligned Token-Prefix Full-N Palindrome GMM2 (`AIC_ONLY`).
//
// Runs `BlockMmadFullResidentAPreload<true, 3>` (`192 KiB A + 256 KiB B = 448 KiB <= 512 KiB L1`, ZERO cold B/A stalls!)
// across BOTH Source B and Source A tiles grouped per expert so every expert's `W2[e]` (`3.14 MiB`) is hit hot in L2
// across all `B1[e]` + `A0[e]` tiles in ONE pass, with cross-source `wave_align` eliminating Launch 2's partial tail wave!
//
// ZERO C++ lambdas in device code; `-O3` + `CTRL51` + BiSheng `dcci` + `addr` + `no_ovf`.

#include "v115_gmm2_merged_prefix_launch.h"

#ifndef V115_CPU_SIM
#include "kernel_operator.h"
#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/matrix_coord.hpp"
#endif

#if defined(__DAV_C220_CUBE__)
#include "v86_block_mmad_full_resident_a_preload.hpp"
#endif

namespace {

using namespace AscendC;
using namespace v115_g2;

#if defined(__DAV_C220_CUBE__)

__aicore__ inline void LoadSourceMeta(
    GM_ADDR gl_addr,
    GM_ADDR scr_addr,
    uint32_t part,
    uint32_t num_experts,
    uint32_t route_cores,
    uint32_t counts_elem_off,
    uint32_t split_core_j,
    uint32_t use_offset_diff,
    int64_t counts_gl[kMaxExperts],
    uint32_t need_prefix[kMaxExperts])
{
    for (uint32_t e = 0u; e < num_experts; ++e) {
        counts_gl[e] = 0;
        need_prefix[e] = 0u;
    }
    if (part == kPartNone || gl_addr == nullptr) {
        return;
    }

    GlobalTensor<int64_t> gl_gm;
    gl_gm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(gl_addr), num_experts);
    for (uint32_t e = 0u; e < num_experts; e += 4u) {
        DataCacheCleanAndInvalid<int64_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(gl_gm[e]);
    }
    for (uint32_t e = 0u; e < num_experts; ++e) {
        counts_gl[e] = gl_gm.GetValue(e);
    }

    const bool needs_scr = (part == kPartPrefix || part == kPartSuffix || part == kPartSuffixMeta);
    if (needs_scr && scr_addr != nullptr && route_cores > 0u) {
        const uint32_t j_eff = MinU32(split_core_j, route_cores);
        if (j_eff > 0u) {
            if (use_offset_diff != 0u) {
                if (j_eff >= route_cores) {
                    for (uint32_t e = 0u; e < num_experts; ++e) {
                        need_prefix[e] = (counts_gl[e] > 0) ? static_cast<uint32_t>(counts_gl[e]) : 0u;
                    }
                } else {
                    GlobalTensor<int32_t> off_gm;
                    off_gm.SetGlobalBuffer(
                        reinterpret_cast<__gm__ int32_t*>(scr_addr),
                        static_cast<uint64_t>(route_cores) * kMaxExperts);
                    const uint32_t row_j = j_eff * kMaxExperts;
                    for (uint32_t off = 0u; off < kMaxExperts; off += 16u) {
                        DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(off_gm[off]);
                        DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(off_gm[row_j + off]);
                    }
                    for (uint32_t e = 0u; e < num_experts; ++e) {
                        const int32_t d = off_gm.GetValue(row_j + e) - off_gm.GetValue(e);
                        if (d > 0) {
                            need_prefix[e] = static_cast<uint32_t>(d);
                        }
                    }
                }
            } else {
                GlobalTensor<int32_t> scr_gm;
                scr_gm.SetGlobalBuffer(
                    reinterpret_cast<__gm__ int32_t*>(scr_addr) + static_cast<uint64_t>(counts_elem_off),
                    static_cast<uint64_t>(j_eff) * kMaxExperts);
                const uint32_t total_i32 = j_eff * kMaxExperts;
                for (uint32_t off = 0u; off < total_i32; off += 16u) {
                    DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(scr_gm[off]);
                }
                for (uint32_t c = 0u; c < j_eff; ++c) {
                    const uint32_t row_base = c * kMaxExperts;
                    for (uint32_t e = 0u; e < num_experts; ++e) {
                        const int32_t v = scr_gm.GetValue(row_base + e);
                        if (v > 0) {
                            need_prefix[e] += static_cast<uint32_t>(v);
                        }
                    }
                }
            }
        }
    }
}

__aicore__ inline void RunGmm2MergedPrefix(
    GM_ADDR act_b_addr, GM_ADDR gl_b_addr, GM_ADDR scr_b_addr, GM_ADDR dn_b_addr,
    GM_ADDR act_a_addr, GM_ADDR gl_a_addr, GM_ADDR scr_a_addr, GM_ADDR dn_a_addr,
    GM_ADDR w2_addr,
    uint32_t m_cap_b, uint32_t m_act_cap_b, uint32_t part_b, uint32_t split_j_b,
    uint32_t m_cap_a, uint32_t m_act_cap_a, uint32_t part_a, uint32_t split_j_a,
    uint32_t num_experts, uint32_t aic_cores, uint32_t route_cores,
    uint32_t counts_elem_off, uint32_t use_offset_diff, uint32_t rev_experts,
    uint32_t wave_align)
{
    const uint32_t core = GetBlockIdx();
    if (core >= aic_cores || num_experts == 0u || num_experts > kMaxExperts) {
        return;
    }

    int64_t cnt_b[kMaxExperts], cnt_a[kMaxExperts];
    uint32_t need_b[kMaxExperts], need_a[kMaxExperts];
    LoadSourceMeta(gl_b_addr, scr_b_addr, part_b, num_experts, route_cores, counts_elem_off, split_j_b, use_offset_diff, cnt_b, need_b);
    LoadSourceMeta(gl_a_addr, scr_a_addr, part_a, num_experts, route_cores, counts_elem_off, split_j_a, use_offset_diff, cnt_a, need_a);

    const bool b_needs_need = (part_b == kPartPrefix || part_b == kPartSuffix || part_b == kPartSuffixMeta);
    const bool a_needs_need = (part_a == kPartPrefix || part_a == kPartSuffix);

    DualMergedPrefixSchedule sched;
    sched.Build(
        (part_b == kPartNone) ? nullptr : cnt_b, b_needs_need ? need_b : nullptr, part_b, m_cap_b,
        (part_a == kPartNone) ? nullptr : cnt_a, a_needs_need ? need_a : nullptr, part_a, m_cap_a,
        num_experts, aic_cores, rev_experts, wave_align);

    if (core >= sched.total_tiles) {
        return;
    }

#if defined(V115_USE_CTRL51) && V115_USE_CTRL51
    AscendC::SetMMLayoutTransform(true);
#endif

    using Arch = Catlass::Arch::AtlasA2;
    using LA = Catlass::layout::RowMajor;
    using LB = Catlass::layout::zN;
    using LC = Catlass::layout::RowMajor;
    using A = Catlass::Gemm::GemmType<bfloat16_t, LA>;
    using B = Catlass::Gemm::GemmType<bfloat16_t, LB>;
    using C = Catlass::Gemm::GemmType<bfloat16_t, LC>;
    using L1 = Catlass::GemmShape<kM, kN, V115_GMM2_K_L1>;
    using L0 = Catlass::GemmShape<kM, kN, 64>;
    using Block = V86Catlass::BlockMmadFullResidentAPreload<true, kK2 / V115_GMM2_K_L1, Arch, L1, L0, A, B, C>;

    Catlass::Arch::Resource<Arch> resource;
    Block mm(resource);

    GlobalTensor<bfloat16_t> act_b_gm, act_a_gm, w2_gm, dn_b_gm, dn_a_gm;
    if (act_b_addr != nullptr) act_b_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(act_b_addr));
    if (act_a_addr != nullptr) act_a_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(act_a_addr));
    if (dn_b_addr != nullptr) dn_b_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dn_b_addr));
    if (dn_a_addr != nullptr) dn_a_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dn_a_addr));
    w2_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w2_addr));

    const LB w2_layout = LB::MakeLayout<bfloat16_t>(kK2, kN2Total);
    uint32_t cur_idx = 0u;
    bool is_first_block = true;

    for (uint32_t g = core; g < sched.total_tiles; g += aic_cores) {
        cur_idx = sched.AdvanceExpertIdx(cur_idx, g);
        uint32_t expert = 0u, row_off = 0u, actual_m = 0u;
        bool is_src_a = false;
        sched.ResolveTile(cur_idx, g, expert, is_src_a, row_off, actual_m);

        const uint32_t cur_act_cap = is_src_a ? m_act_cap_a : m_act_cap_b;
        if (row_off >= cur_act_cap) {
            continue;
        }
        if (row_off + actual_m > cur_act_cap) {
            actual_m = cur_act_cap - row_off;
        }
        if (actual_m == 0u) {
            continue;
        }

        const LA act_layout{actual_m, kK2};
        const LC dn_layout{actual_m, kN2Total};
        const Catlass::GemmCoord actual{actual_m, kN, kK2};

        auto act_tile = is_src_a ? act_a_gm[static_cast<uint64_t>(row_off) * kK2]
                                 : act_b_gm[static_cast<uint64_t>(row_off) * kK2];
        const uint64_t w2_exp_off = static_cast<uint64_t>(expert) * kW2ExpertElems;
        const uint64_t dn_row_off = static_cast<uint64_t>(row_off) * kN2Total;

        // Look ahead to next valid tile for seamless cross-tile A+B L1 preload!
        bool has_next_g = false;
        bool next_is_a = is_src_a;
        uint32_t next_m = actual_m;
        uint64_t next_act_off = static_cast<uint64_t>(row_off) * kK2;
        uint64_t next_w2_exp_off = w2_exp_off;
        uint32_t probe_idx = cur_idx;
        for (uint32_t ng = g + aic_cores; ng < sched.total_tiles; ng += aic_cores) {
            probe_idx = sched.AdvanceExpertIdx(probe_idx, ng);
            uint32_t nexp = 0u, nrow = 0u, nm = 0u;
            bool n_is_a = false;
            sched.ResolveTile(probe_idx, ng, nexp, n_is_a, nrow, nm);
            const uint32_t ncap = n_is_a ? m_act_cap_a : m_act_cap_b;
            if (nrow < ncap) {
                if (nrow + nm > ncap) nm = ncap - nrow;
                if (nm > 0u) {
                    has_next_g = true;
                    next_is_a = n_is_a;
                    next_m = nm;
                    next_act_off = static_cast<uint64_t>(nrow) * kK2;
                    next_w2_exp_off = static_cast<uint64_t>(nexp) * kW2ExpertElems;
                    break;
                }
            }
        }

        for (uint32_t nb = 0u; nb < kGmm2Blocks; ++nb) {
            const uint32_t col = nb * kN;
            auto wb = w2_gm[w2_exp_off + static_cast<uint64_t>(w2_layout.GetOffset(Catlass::MatrixCoord{0u, col}))];
            auto dn_tile = is_src_a ? dn_a_gm[dn_row_off + col] : dn_b_gm[dn_row_off + col];
            const bool is_first_n = (nb == 0u);
            const bool is_last_n = (nb + 1u == kGmm2Blocks);

            if (!is_last_n) {
                const uint32_t ncol = (nb + 1u) * kN;
                auto next_wb = w2_gm[w2_exp_off + static_cast<uint64_t>(w2_layout.GetOffset(Catlass::MatrixCoord{0u, ncol}))];
                mm(act_tile, act_layout, wb, w2_layout, dn_tile, dn_layout,
                   act_tile, next_wb, actual, actual, is_first_block, is_first_n, false, true);
            } else if (has_next_g) {
                auto next_act = next_is_a ? act_a_gm[next_act_off] : act_b_gm[next_act_off];
                auto next_wb = w2_gm[next_w2_exp_off];
                const Catlass::GemmCoord next_actual{next_m, kN, kK2};
                mm(act_tile, act_layout, wb, w2_layout, dn_tile, dn_layout,
                   next_act, next_wb, actual, next_actual, is_first_block, is_first_n, true, true);
            } else {
                mm(act_tile, act_layout, wb, w2_layout, dn_tile, dn_layout,
                   act_tile, wb, actual, actual, is_first_block, is_first_n, true, false);
            }
            is_first_block = false;
        }
    }
    PipeBarrier<PIPE_ALL>();
#if defined(V115_USE_CTRL51) && V115_USE_CTRL51
    AscendC::SetMMLayoutTransform(false);
#endif
}

#endif

} // namespace

extern "C" __global__ __aicore__ void v115_gmm2_merged_fullA_kernel(
    GM_ADDR act_b, GM_ADDR gl_b, GM_ADDR scr_b, GM_ADDR dn_b,
    GM_ADDR act_a, GM_ADDR gl_a, GM_ADDR scr_a, GM_ADDR dn_a,
    GM_ADDR w2_nz,
    uint32_t m_cap_b, uint32_t m_act_cap_b, uint32_t part_b, uint32_t split_j_b,
    uint32_t m_cap_a, uint32_t m_act_cap_a, uint32_t part_a, uint32_t split_j_a,
    uint32_t num_experts, uint32_t aic_cores, uint32_t route_cores,
    uint32_t counts_elem_off, uint32_t use_offset_diff, uint32_t rev_experts,
    uint32_t wave_align)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
#if defined(__DAV_C220_CUBE__)
    RunGmm2MergedPrefix(
        act_b, gl_b, scr_b, dn_b,
        act_a, gl_a, scr_a, dn_a,
        w2_nz,
        m_cap_b, m_act_cap_b, part_b, split_j_b,
        m_cap_a, m_act_cap_a, part_a, split_j_a,
        num_experts, aic_cores, route_cores, counts_elem_off, use_offset_diff, rev_experts, wave_align);
#endif
}

#ifndef V115_CPU_SIM
extern "C" void launch_v115_gmm2_merged_fullA(V115_GMM2_MERGED_ARGS)
{
    v115_gmm2_merged_fullA_kernel<<<aic_cores, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(const_cast<void*>(act_b)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(gl_b)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(scr_b)),
        reinterpret_cast<uint8_t*>(dn_b),
        reinterpret_cast<uint8_t*>(const_cast<void*>(act_a)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(gl_a)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(scr_a)),
        reinterpret_cast<uint8_t*>(dn_a),
        reinterpret_cast<uint8_t*>(const_cast<void*>(w2_nz)),
        m_cap_b, m_act_cap_b, part_b, split_j_b,
        m_cap_a, m_act_cap_a, part_a, split_j_a,
        num_experts, aic_cores, route_cores, counts_elem_off, use_offset_diff, rev_experts, wave_align);
}
#endif
