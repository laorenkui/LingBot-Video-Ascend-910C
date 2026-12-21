#pragma once

#include <cstddef>
#include <cstdint>

#ifndef V48_GMM2_K_L1
#define V48_GMM2_K_L1 256
#endif

namespace v48_g2 {

constexpr uint32_t kM = 128u;
constexpr uint32_t kN = 256u;
constexpr uint32_t kK2 = 768u;
constexpr uint32_t kN2Total = 2048u;
constexpr uint32_t kGmm2Blocks = kN2Total / kN; // 8
constexpr uint32_t kMaxExperts = 64u;
constexpr uint32_t kMaxAicCores = 48u;

constexpr uint64_t kW2ExpertElems = static_cast<uint64_t>(kK2) * kN2Total; // 1,572,864

static_assert(kN2Total % kN == 0u, "kN2Total must be a multiple of kN");
static_assert(kK2 % V48_GMM2_K_L1 == 0u, "kK2 must be a multiple of V48_GMM2_K_L1");
static_assert(V48_GMM2_K_L1 == 256, "V48 FullA-Preload requires V48_GMM2_K_L1 == 256 (3 resident K-panels = 192 KiB)");

#ifdef __CCE__
#define V48_G2_HD __aicore__ inline
#else
#define V48_G2_HD inline
#endif

V48_G2_HD uint32_t MinU32(uint32_t a, uint32_t b)
{
    return a < b ? a : b;
}

struct MoeDirSchedule {
    uint32_t exp_id[kMaxExperts];
    uint32_t exp_row_off[kMaxExperts];
    uint32_t exp_cnt[kMaxExperts];
    uint32_t exp_tile_off[kMaxExperts + 1];
    uint32_t n_grp;
    uint32_t total_tiles;
    uint32_t act_base_row;

    V48_G2_HD void BuildFromCounts(
        const int64_t* counts,
        uint32_t e_start,
        uint32_t e_end,
        uint32_t m_cap,
        uint32_t reset_act_off,
        uint32_t sort_lpt,
        uint32_t rev_experts)
    {
        n_grp = (e_end > e_start) ? (e_end - e_start) : 0u;
        uint32_t running_row = 0u;
        uint32_t start_row_off = 0u;
        uint32_t raw_tiles[kMaxExperts];
        for (uint32_t e = 0u; e < e_end; ++e) {
            const int64_t raw = counts[e];
            uint32_t cnt = raw > 0 ? static_cast<uint32_t>(raw) : 0u;
            if (running_row >= m_cap) {
                cnt = 0u;
            } else if (cnt > m_cap - running_row) {
                cnt = m_cap - running_row;
            }
            if (e == e_start) {
                start_row_off = running_row;
            }
            if (e >= e_start) {
                const uint32_t idx = (rev_experts != 0u && sort_lpt == 0u)
                                         ? (e_end - 1u - e)
                                         : (e - e_start);
                exp_id[idx] = e;
                exp_row_off[idx] = running_row;
                exp_cnt[idx] = cnt;
                raw_tiles[idx] = (cnt + kM - 1u) / kM;
            }
            running_row += cnt;
        }
        act_base_row = (reset_act_off != 0u && n_grp > 0u) ? start_row_off : 0u;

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

    V48_G2_HD uint32_t AdvanceExpertIdx(uint32_t cur_idx, uint32_t g) const
    {
        while (cur_idx + 1u < n_grp && g >= exp_tile_off[cur_idx + 1u]) {
            ++cur_idx;
        }
        return cur_idx;
    }
};

} // namespace v48_g2

#define V48_GMM2_DIR_ARGS \
    void* stream, const void* act_bf16, const void* w2_nz, const void* gl_i64, \
    void* dn_bf16, uint32_t m_cap, uint32_t m_act_cap, uint32_t num_experts, \
    uint32_t e_start, uint32_t e_end, uint32_t aic_cores, uint32_t reset_act_off, \
    uint32_t sort_lpt, uint32_t rev_experts, uint32_t nb_begin, uint32_t nb_end

extern "C" void launch_v48_gmm2_preload_ord_dir(V48_GMM2_DIR_ARGS);
extern "C" void launch_v48_gmm2_fullA_preload_dir(V48_GMM2_DIR_ARGS);
