#pragma once

#include <cstddef>
#include <cstdint>

#ifndef V24_GMM2_K_L1
#define V24_GMM2_K_L1 256
#endif

namespace v24_g2g8 {

constexpr uint32_t kM = 128u;
constexpr uint32_t kN = 256u;
constexpr uint32_t kK2 = 768u;
constexpr uint32_t kN2Total = 2048u;
constexpr uint32_t kGmm2Blocks = kN2Total / kN; // 8
constexpr uint32_t kMaxExperts = 64u;
constexpr uint32_t kMaxAicCores = 48u;

constexpr int32_t kHidden = 2048;
constexpr int32_t kTopK = 8;
constexpr int32_t kMaxVecCores = 48;

constexpr uint64_t kW2ExpertElems = static_cast<uint64_t>(kK2) * kN2Total; // 1,572,864

static_assert(kN2Total % kN == 0u, "kN2Total must be a multiple of kN");
static_assert(kK2 % V24_GMM2_K_L1 == 0u, "kK2 must be a multiple of V24_GMM2_K_L1");
static_assert(V24_GMM2_K_L1 == 128 || V24_GMM2_K_L1 == 256, "V24_GMM2_K_L1 must be 128 or 256");

#ifdef __CCE__
#define V24_G2G8_HD __aicore__ inline
#else
#define V24_G2G8_HD inline
#endif

V24_G2G8_HD uint32_t MinU32(uint32_t a, uint32_t b)
{
    return a < b ? a : b;
}

struct MoeGroupSchedule {
    uint32_t exp_id[kMaxExperts];
    uint32_t exp_row_off[kMaxExperts];
    uint32_t exp_cnt[kMaxExperts];
    uint32_t exp_tile_off[kMaxExperts + 1];
    uint32_t n_grp;
    uint32_t total_tiles;
    uint32_t act_base_row;

    V24_G2G8_HD void BuildFromCounts(
        const int64_t* counts,
        uint32_t e_start,
        uint32_t e_end,
        uint32_t m_cap,
        uint32_t reset_act_off,
        uint32_t sort_lpt)
    {
        n_grp = (e_end > e_start) ? (e_end - e_start) : 0u;
        uint32_t running_row = 0u;
        uint32_t raw_tiles[kMaxExperts];
        for (uint32_t e = 0u; e < e_end; ++e) {
            const int64_t raw = counts[e];
            uint32_t cnt = raw > 0 ? static_cast<uint32_t>(raw) : 0u;
            if (running_row >= m_cap) {
                cnt = 0u;
            } else if (cnt > m_cap - running_row) {
                cnt = m_cap - running_row;
            }
            if (e >= e_start) {
                const uint32_t idx = e - e_start;
                exp_id[idx] = e;
                exp_row_off[idx] = running_row;
                exp_cnt[idx] = cnt;
                raw_tiles[idx] = (cnt + kM - 1u) / kM;
            }
            running_row += cnt;
        }
        act_base_row = (reset_act_off != 0u && n_grp > 0u) ? exp_row_off[0] : 0u;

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
        }

        total_tiles = 0u;
        for (uint32_t i = 0u; i < n_grp; ++i) {
            exp_tile_off[i] = total_tiles;
            total_tiles += raw_tiles[i];
        }
        exp_tile_off[n_grp] = total_tiles;
    }

    V24_G2G8_HD uint32_t AdvanceExpertIdx(uint32_t cur_idx, uint32_t g) const
    {
        while (cur_idx + 1u < n_grp && g >= exp_tile_off[cur_idx + 1u]) {
            ++cur_idx;
        }
        return cur_idx;
    }
};

} // namespace v24_g2g8

#define V24_GMM2_RANGE_ARGS \
    void* stream, const void* act_bf16, const void* w2_nz, const void* gl_i64, \
    void* dn_bf16, uint32_t m_cap, uint32_t m_act_cap, uint32_t num_experts, \
    uint32_t e_start, uint32_t e_end, uint32_t aic_cores, uint32_t reset_act_off, \
    uint32_t sort_lpt, uint32_t nb_begin, uint32_t nb_end

extern "C" void launch_v24_gmm2_preload_ord_range(V24_GMM2_RANGE_ARGS);
extern "C" void launch_v24_gmm2_fullloadA_range(V24_GMM2_RANGE_ARGS);

extern "C" void launch_v24_ep_gather8_cols(
    void* stream,
    const void* dn_bf16,
    const void* rev_i32,
    const void* probs_bf16,
    void* out_bf16,
    int32_t rows,
    int32_t capacity,
    int32_t vec_cores,
    int32_t col_begin,
    int32_t col_end);
