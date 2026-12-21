#pragma once

// Weapon #82-MoE (`v82_moe_gmm2_token_prefix`): G2 Token-Prefix Full-N Wave Pipeline!
//
// Exploits v3.3/v3.4 routing's ALREADY-COMPUTED per-core expert histogram `counts[route_cores, 64]` in `route_scr`
// (ZERO new Router, ZERO second token scan, ZERO CPU `.item()`, ZERO recompile of routing/G1/Gather8!):
//   - Given token boundary core `j` (`split_tok = 2 * (((rows + 1) / 2) * j / route_cores)`):
//       `need[e] = sum_{c=0}^{j-1} counts[c * 64 + e]`
//   - Rounds `need[e]` up to existing M128 tile boundaries (`req_t[e] = ceil(need[e] / 128)`) -> ZERO extra M-tail tiles!
//   - Fills prefix to an exact multiple of `aic_cores` (`target = min(T, ceil(P/C)*C)`) in canonical expert order
//     (independent of `rev_experts` & `sort_lpt`!) so:
//       1. `ceil(P'/C) + ceil((T - P')/C) == ceil(T/C)` EXACTLY (ZERO extra AIC waves!)
//       2. Prefix (`rev=0`) and Suffix (`rev=1`) partition every single M128 tile 100% disjointly while unlocking
//          4-stage Palindrome W2 L2-reuse (`G2B-0 fwd -> G2B-1 rev -> G2A-0 fwd -> G2A-1 rev`)!
//       3. Preserves 100% FullLoadA (`BlockMmadFullResidentAPreload`), full N=2048 (`[0, 8)`), identical K0 order,
//          identical BF16 DN output (`0.000000 RAW-INT16 EXACT`), and exact ordered Gather8 top-k reduction!

#include <cstddef>
#include <cstdint>

#ifndef V82_GMM2_K_L1
#define V82_GMM2_K_L1 256
#endif

namespace v82_g2 {

constexpr uint32_t kM = 128u;
constexpr uint32_t kN = 256u;
constexpr uint32_t kK2 = 768u;
constexpr uint32_t kN2Total = 2048u;
constexpr uint32_t kGmm2Blocks = kN2Total / kN; // 8
constexpr uint32_t kMaxExperts = 64u;
constexpr uint32_t kMaxAicCores = 48u;
constexpr uint32_t kMaxRouteCores = 96u;

constexpr uint64_t kW2ExpertElems = static_cast<uint64_t>(kK2) * kN2Total; // 1,572,864

enum : uint32_t {
    kPartPrefix = 0u,
    kPartSuffix = 1u,
    kPartFull   = 2u,
};

static_assert(kN2Total % kN == 0u, "kN2Total must be a multiple of kN");
static_assert(kK2 % V82_GMM2_K_L1 == 0u, "kK2 must be a multiple of V82_GMM2_K_L1");
static_assert(V82_GMM2_K_L1 == 256, "V82 FullA-Preload requires V82_GMM2_K_L1 == 256");

#if defined(__CCE__) || defined(__CCE_AICORE__) || defined(__DAV_C220_CUBE__)
#define V82_G2_HD __aicore__ inline
#else
#define V82_G2_HD inline
#endif

V82_G2_HD uint32_t MinU32(uint32_t a, uint32_t b)
{
    return a < b ? a : b;
}

V82_G2_HD uint32_t SplitTokForCore(uint32_t rows, uint32_t split_core_j, uint32_t route_cores)
{
    if (route_cores == 0u || split_core_j == 0u) {
        return 0u;
    }
    if (split_core_j >= route_cores) {
        return rows;
    }
    const uint64_t pairs = (static_cast<uint64_t>(rows) + 1u) / 2u;
    const uint64_t start = 2u * ((pairs * static_cast<uint64_t>(split_core_j)) / static_cast<uint64_t>(route_cores));
    return (start < rows) ? static_cast<uint32_t>(start) : rows;
}

struct MoePrefixSchedule {
    uint32_t exp_id[kMaxExperts];
    uint32_t exp_row_off[kMaxExperts];
    uint32_t exp_cnt[kMaxExperts];
    uint32_t exp_tile_off[kMaxExperts + 1];
    uint32_t n_grp;
    uint32_t total_tiles;
    uint32_t full_total_tiles;
    uint32_t prefix_tiles;
    uint32_t act_base_row;

    V82_G2_HD void BuildFromCountsAndPrefix(
        const int64_t* counts_gl,
        const uint32_t* need_prefix,
        uint32_t part,
        uint32_t e_start,
        uint32_t e_end,
        uint32_t m_cap,
        uint32_t aic_cores,
        uint32_t reset_act_off,
        uint32_t sort_lpt,
        uint32_t rev_experts)
    {
        n_grp = (e_end > e_start) ? (e_end - e_start) : 0u;
        uint32_t running_row = 0u;
        uint32_t start_row_off = 0u;
        uint32_t orig_off[kMaxExperts];
        uint32_t orig_cnt[kMaxExperts];
        uint32_t orig_tiles[kMaxExperts];

        for (uint32_t e = 0u; e < e_end; ++e) {
            const int64_t raw = counts_gl[e];
            uint32_t cnt = raw > 0 ? static_cast<uint32_t>(raw) : 0u;
            if (running_row >= m_cap) {
                cnt = 0u;
            } else if (cnt > m_cap - running_row) {
                cnt = m_cap - running_row;
            }
            if (e == e_start) {
                start_row_off = running_row;
            }
            orig_off[e] = running_row;
            orig_cnt[e] = cnt;
            orig_tiles[e] = (cnt + kM - 1u) / kM;
            running_row += cnt;
        }
        act_base_row = (reset_act_off != 0u && n_grp > 0u) ? start_row_off : 0u;

        // Compute canonical wave-conserving M128 prefix partition (STRICTLY independent of sort_lpt & rev_experts
        // so part==0 (fwd) and part==1 (rev) ALWAYS form an exact disjoint partition of all M128 tiles!).
        uint32_t pref_tiles[kMaxExperts];
        uint32_t sum_total_t = 0u;
        uint32_t sum_req_t = 0u;
        for (uint32_t e = e_start; e < e_end; ++e) {
            const uint32_t tot_t = orig_tiles[e];
            sum_total_t += tot_t;
            if (part == kPartFull || need_prefix == nullptr) {
                pref_tiles[e] = tot_t;
                sum_req_t += tot_t;
            } else {
                const uint32_t nd = MinU32(need_prefix[e], orig_cnt[e]);
                const uint32_t rt = MinU32((nd + kM - 1u) / kM, tot_t);
                pref_tiles[e] = rt;
                sum_req_t += rt;
            }
        }
        full_total_tiles = sum_total_t;

        uint32_t target_pref_t = sum_req_t;
        if (part != kPartFull && aic_cores > 0u && sum_req_t > 0u) {
            const uint32_t aligned = ((sum_req_t + aic_cores - 1u) / aic_cores) * aic_cores;
            target_pref_t = MinU32(sum_total_t, aligned);
        }
        prefix_tiles = target_pref_t;

        if (part != kPartFull && target_pref_t > sum_req_t) {
            uint32_t slack = target_pref_t - sum_req_t;
            for (uint32_t e = e_start; e < e_end && slack > 0u; ++e) {
                const uint32_t spare = orig_tiles[e] - pref_tiles[e];
                if (spare > 0u) {
                    const uint32_t take = MinU32(spare, slack);
                    pref_tiles[e] += take;
                    slack -= take;
                }
            }
        }

        uint32_t raw_tiles[kMaxExperts];
        for (uint32_t e = e_start; e < e_end; ++e) {
            const uint32_t rows0 = MinU32(orig_cnt[e], pref_tiles[e] * kM);
            uint32_t p_off = orig_off[e];
            uint32_t p_cnt = orig_cnt[e];
            if (part == kPartPrefix) {
                p_off = orig_off[e];
                p_cnt = rows0;
            } else if (part == kPartSuffix) {
                p_off = orig_off[e] + rows0;
                p_cnt = orig_cnt[e] - rows0;
            }
            const uint32_t idx = (rev_experts != 0u && sort_lpt == 0u)
                                     ? (e_end - 1u - e)
                                     : (e - e_start);
            exp_id[idx] = e;
            exp_row_off[idx] = p_off;
            exp_cnt[idx] = p_cnt;
            raw_tiles[idx] = (p_cnt + kM - 1u) / kM;
        }

        if (sort_lpt != 0u && n_grp > 1u) {
            for (uint32_t i = 1u; i < n_grp; ++i) {
                const uint32_t key_t = raw_tiles[i];
                const uint32_t key_id = exp_id[i];
                const uint32_t key_off = exp_row_off[i];
                const uint32_t key_cnt = exp_cnt[i];
                uint32_t j = i;
                while (j > 0u && (raw_tiles[j - 1u] < key_t ||
                                  (raw_tiles[j - 1u] == key_t && exp_id[j - 1u] > key_id))) {
                    raw_tiles[j] = raw_tiles[j - 1u];
                    exp_id[j] = exp_id[j - 1u];
                    exp_row_off[j] = exp_row_off[j - 1u];
                    exp_cnt[j] = exp_cnt[j - 1u];
                    --j;
                }
                raw_tiles[j] = key_t;
                exp_id[j] = key_id;
                exp_row_off[j] = key_off;
                exp_cnt[j] = key_cnt;
            }
            if (rev_experts != 0u) {
                for (uint32_t i = 0u; i < n_grp / 2u; ++i) {
                    const uint32_t o = n_grp - 1u - i;
                    const uint32_t tt = raw_tiles[i]; raw_tiles[i] = raw_tiles[o]; raw_tiles[o] = tt;
                    const uint32_t ti = exp_id[i]; exp_id[i] = exp_id[o]; exp_id[o] = ti;
                    const uint32_t to = exp_row_off[i]; exp_row_off[i] = exp_row_off[o]; exp_row_off[o] = to;
                    const uint32_t tc = exp_cnt[i]; exp_cnt[i] = exp_cnt[o]; exp_cnt[o] = tc;
                }
            }
        }

        total_tiles = 0u;
        for (uint32_t i = 0u; i < n_grp; ++i) {
            exp_tile_off[i] = total_tiles;
            total_tiles += raw_tiles[i];
        }
        exp_tile_off[n_grp] = total_tiles;
    }

    V82_G2_HD uint32_t AdvanceExpertIdx(uint32_t cur_idx, uint32_t g) const
    {
        while (cur_idx + 1u < n_grp && g >= exp_tile_off[cur_idx + 1u]) {
            ++cur_idx;
        }
        return cur_idx;
    }
};

} // namespace v82_g2

#define V82_GMM2_PREFIX_ARGS \
    void* stream, const void* act_bf16, const void* w2_nz, const void* gl_i64, \
    const void* route_scr_i32, void* dn_bf16, \
    uint32_t m_cap, uint32_t m_act_cap, uint32_t num_experts, \
    uint32_t e_start, uint32_t e_end, uint32_t aic_cores, \
    uint32_t route_cores, uint32_t counts_elem_off, uint32_t split_core_j, uint32_t part, \
    uint32_t reset_act_off, uint32_t sort_lpt, uint32_t rev_experts, uint32_t nb_begin, uint32_t nb_end, \
    uint32_t use_offset_diff

extern "C" void launch_v82_gmm2_fullA_prefix(V82_GMM2_PREFIX_ARGS);
extern "C" void launch_v82_gmm2_preload_prefix(V82_GMM2_PREFIX_ARGS);
