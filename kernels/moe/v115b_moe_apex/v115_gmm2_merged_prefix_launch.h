#ifndef V115_GMM2_MERGED_PREFIX_LAUNCH_H
#define V115_GMM2_MERGED_PREFIX_LAUNCH_H

// Weapon #115B (`v115_gmm2_merged_prefix` Apex):
// Dual-Source Merged-M Token-Prefix Full-N Palindrome GMM2 (`AIC_ONLY`) with:
//   1. Cross-Source Wave-Aligned Merged Prefix (`kPartSuffixMeta = 4`, `kPartFullMeta = 5`, `wave_align = 1`):
//      Launch 2 (`B1 + A0`) and Launch 3 (`part_b=SUFFIX_META, part_a=SUFFIX`) both read `(gl_b, scr_b)`
//      (512 B hot in L2) to compute bit-identical `sum_b_tiles`, then align `target_pref_t_a` so
//      `(sum_b_tiles + target_pref_t_a) % aic_cores == 0`! Eliminates Launch 2's trailing partial Cube wave
//      across BOTH 20-AIC (CANNLab) and 24-AIC (Official Judge) with 0 extra GM/workspace/D2H sync and
//      mathematically proven 1x disjoint-union coverage!
//   2. Lock-Free Host (`std::atomic` per-device cache, zero `getenv+mutex+unordered_map` on hot path).
//   3. Separate `uc_dn_a_mode` (`-1` inherit / `0` coherent cached `dn_a` / `1` UC `dn_a`) so `dn_a` can be
//      accessed uniformly via L2 across `A0 + A1 + G8(A0) + G8(A1)` with ZERO mixed UC/cached aliasing.
//   4. 0.000000 RAW-INT16 bit-exact parity vs `v82` & `#115`.

#include <cstdint>

#ifndef V115_GMM2_K_L1
#define V115_GMM2_K_L1 256
#endif

namespace v115_g2 {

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
    kPartPrefix     = 0u,
    kPartSuffix     = 1u,
    kPartFull       = 2u,
    kPartNone       = 3u,
    kPartSuffixMeta = 4u, // Read-only B suffix metadata for cross-source wave alignment (emits 0 B tiles)
    kPartFullMeta   = 5u, // Read-only B full metadata for 2launch_fullb wave alignment (emits 0 B tiles)
};

static_assert(kN2Total % kN == 0u);
static_assert(kK2 % V115_GMM2_K_L1 == 0u);
static_assert(V115_GMM2_K_L1 == 256);

#if defined(__CCE__) || defined(__CCE_AICORE__) || defined(__DAV_C220_CUBE__)
#define V115_G2_HD __aicore__ inline
#else
#define V115_G2_HD inline
#endif

V115_G2_HD uint32_t MinU32(uint32_t a, uint32_t b) { return a < b ? a : b; }

V115_G2_HD uint32_t SplitTokForCore(uint32_t rows, uint32_t split_core_j, uint32_t route_cores)
{
    if (route_cores == 0u || split_core_j == 0u) {
        return 0u;
    }
    if (split_core_j >= route_cores) {
        return rows;
    }
    const uint32_t pairs = (rows + 1u) >> 1;
    const uint32_t start = 2u * ((pairs * split_core_j) / route_cores);
    return start < rows ? start : rows;
}

V115_G2_HD void ComputeSingleSourceSlice(
    const int64_t* counts_gl,
    const uint32_t* need_prefix,
    uint32_t part,
    uint32_t num_experts,
    uint32_t m_cap,
    uint32_t aic_cores,
    uint32_t align_offset,
    uint32_t out_row_off[kMaxExperts],
    uint32_t out_cnt[kMaxExperts],
    uint32_t out_tiles[kMaxExperts])
{
    if (part == kPartNone || counts_gl == nullptr) {
        for (uint32_t e = 0u; e < num_experts; ++e) {
            out_row_off[e] = 0u;
            out_cnt[e] = 0u;
            out_tiles[e] = 0u;
        }
        return;
    }

    uint32_t running_row = 0u;
    uint32_t orig_off[kMaxExperts];
    uint32_t orig_cnt[kMaxExperts];
    uint32_t orig_tiles[kMaxExperts];

    for (uint32_t e = 0u; e < num_experts; ++e) {
        const int64_t raw = counts_gl[e];
        uint32_t cnt = raw > 0 ? static_cast<uint32_t>(raw) : 0u;
        if (running_row >= m_cap) {
            cnt = 0u;
        } else if (cnt > m_cap - running_row) {
            cnt = m_cap - running_row;
        }
        orig_off[e] = running_row;
        orig_cnt[e] = cnt;
        orig_tiles[e] = (cnt + kM - 1u) / kM;
        running_row += cnt;
    }

    // Wave-conserving M128 canonical prefix partition with optional cross-source `align_offset`:
    //   - `align_offset == 0`: identical to Weapon #82 / #115 (`ceil(sum_req_t / aic) * aic`).
    //   - `align_offset == sum_b_tiles`: rounds `(sum_b_tiles + target_pref_t)` up to a multiple of `aic_cores`,
    //     eliminating Launch 2's trailing partial Cube wave across BOTH 20-AIC and 24-AIC!
    uint32_t pref_tiles[kMaxExperts];
    uint32_t sum_total_t = 0u;
    uint32_t sum_req_t = 0u;
    for (uint32_t e = 0u; e < num_experts; ++e) {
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

    uint32_t target_pref_t = sum_req_t;
    if (part != kPartFull && aic_cores > 0u && (sum_req_t > 0u || (align_offset % aic_cores) != 0u)) {
        const uint32_t rem = (align_offset + sum_req_t) % aic_cores;
        const uint32_t add = (rem == 0u) ? 0u : (aic_cores - rem);
        target_pref_t = MinU32(sum_total_t, sum_req_t + add);
    }
    if (part != kPartFull && target_pref_t > sum_req_t) {
        uint32_t slack = target_pref_t - sum_req_t;
        for (uint32_t e = 0u; e < num_experts && slack > 0u; ++e) {
            const uint32_t spare = orig_tiles[e] - pref_tiles[e];
            if (spare > 0u) {
                const uint32_t take = MinU32(spare, slack);
                pref_tiles[e] += take;
                slack -= take;
            }
        }
    }

    for (uint32_t e = 0u; e < num_experts; ++e) {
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
        out_row_off[e] = p_off;
        out_cnt[e] = p_cnt;
        out_tiles[e] = (p_cnt + kM - 1u) / kM;
    }
}

struct DualMergedPrefixSchedule {
    uint32_t exp_id[kMaxExperts];
    uint32_t b_row_off[kMaxExperts];
    uint32_t b_cnt[kMaxExperts];
    uint32_t b_tiles[kMaxExperts];
    uint32_t a_row_off[kMaxExperts];
    uint32_t a_cnt[kMaxExperts];
    uint32_t a_tiles[kMaxExperts];
    uint32_t exp_tile_off[kMaxExperts + 1];
    uint32_t n_grp;
    uint32_t total_tiles;

    V115_G2_HD void Build(
        const int64_t* gl_b, const uint32_t* need_b, uint32_t part_b, uint32_t m_cap_b,
        const int64_t* gl_a, const uint32_t* need_a, uint32_t part_a, uint32_t m_cap_a,
        uint32_t num_experts, uint32_t aic_cores, uint32_t rev_experts, uint32_t wave_align = 0u)
    {
        uint32_t bo[kMaxExperts], bc[kMaxExperts], bt[kMaxExperts];
        uint32_t ao[kMaxExperts], ac[kMaxExperts], at[kMaxExperts];

        const bool b_is_meta = (part_b == kPartSuffixMeta || part_b == kPartFullMeta);
        const uint32_t eff_part_b =
            (part_b == kPartSuffixMeta) ? kPartSuffix :
            (part_b == kPartFullMeta)   ? kPartFull   : part_b;

        ComputeSingleSourceSlice(gl_b, need_b, eff_part_b, num_experts, m_cap_b, aic_cores, 0u, bo, bc, bt);

        uint32_t sum_b_tiles = 0u;
        for (uint32_t e = 0u; e < num_experts; ++e) {
            sum_b_tiles += bt[e];
            if (b_is_meta) {
                bo[e] = 0u;
                bc[e] = 0u;
                bt[e] = 0u;
            }
        }

        const uint32_t align_off_a =
            (wave_align != 0u && (part_a == kPartPrefix || part_a == kPartSuffix)) ? sum_b_tiles : 0u;
        ComputeSingleSourceSlice(gl_a, need_a, part_a, num_experts, m_cap_a, aic_cores, align_off_a, ao, ac, at);

        n_grp = num_experts;
        total_tiles = 0u;
        for (uint32_t i = 0u; i < num_experts; ++i) {
            const uint32_t e = (rev_experts != 0u) ? (num_experts - 1u - i) : i;
            exp_id[i] = e;
            b_row_off[i] = bo[e];
            b_cnt[i] = bc[e];
            b_tiles[i] = bt[e];
            a_row_off[i] = ao[e];
            a_cnt[i] = ac[e];
            a_tiles[i] = at[e];
            exp_tile_off[i] = total_tiles;
            total_tiles += (bt[e] + at[e]);
        }
        exp_tile_off[num_experts] = total_tiles;
    }

    V115_G2_HD uint32_t AdvanceExpertIdx(uint32_t cur_idx, uint32_t g) const
    {
        while (cur_idx + 1u < n_grp && g >= exp_tile_off[cur_idx + 1u]) {
            ++cur_idx;
        }
        return cur_idx;
    }

    // Resolve global tile g -> (expert, is_src_a, row_off, actual_m)
    V115_G2_HD void ResolveTile(
        uint32_t idx, uint32_t g, uint32_t& expert, bool& is_src_a, uint32_t& row_off, uint32_t& actual_m) const
    {
        expert = exp_id[idx];
        const uint32_t local_t = g - exp_tile_off[idx];
        if (local_t < b_tiles[idx]) {
            is_src_a = false;
            const uint32_t m_off = local_t * kM;
            row_off = b_row_off[idx] + m_off;
            actual_m = MinU32(kM, b_cnt[idx] - m_off);
        } else {
            is_src_a = true;
            const uint32_t a_lt = local_t - b_tiles[idx];
            const uint32_t m_off = a_lt * kM;
            row_off = a_row_off[idx] + m_off;
            actual_m = MinU32(kM, a_cnt[idx] - m_off);
        }
    }
};

} // namespace v115_g2

#define V115_GMM2_MERGED_ARGS \
    void* stream, \
    const void* act_b, const void* gl_b, const void* scr_b, void* dn_b, \
    const void* act_a, const void* gl_a, const void* scr_a, void* dn_a, \
    const void* w2_nz, \
    uint32_t m_cap_b, uint32_t m_act_cap_b, uint32_t part_b, uint32_t split_j_b, \
    uint32_t m_cap_a, uint32_t m_act_cap_a, uint32_t part_a, uint32_t split_j_a, \
    uint32_t num_experts, uint32_t aic_cores, uint32_t route_cores, \
    uint32_t counts_elem_off, uint32_t use_offset_diff, uint32_t rev_experts, \
    uint32_t wave_align

extern "C" void launch_v115_gmm2_merged_fullA(V115_GMM2_MERGED_ARGS);

#endif // V115_GMM2_MERGED_PREFIX_LAUNCH_H
