#pragma once

#include <cstddef>
#include <cstdint>

#ifndef V49A_MOE_K_L1
#define V49A_MOE_K_L1 256
#endif

namespace v49a_g1 {

constexpr uint32_t kM = 128u;
constexpr uint32_t kN = 256u;
constexpr uint32_t kK1 = 2048u;
constexpr uint32_t kHidden = 768u;
constexpr uint32_t kN1Total = 2u * kHidden; // 1536: [Gate(0..767), Up(768..1535)]
constexpr uint32_t kPairs = kHidden / kN;   // 3 (ODD -> requires monotonic ticket!)
constexpr uint32_t kSlots = 2u;
constexpr uint32_t kMaxExperts = 64u;
constexpr uint32_t kMaxAicCores = 48u;
constexpr uint32_t kSrcTokPad = 72u;

constexpr uint32_t kTileElems = kM * kN;
constexpr uint32_t kOutRingElemsPerCore = kSlots * 2u * kTileElems;
constexpr std::size_t kOutRingBytesPerCore =
    static_cast<std::size_t>(kOutRingElemsPerCore) * sizeof(float);

constexpr uint32_t kInSlotElems = kM * kK1;
constexpr uint32_t kInRingElemsPerCore = kSlots * kInSlotElems;
constexpr std::size_t kInRingBytesPerCore =
    static_cast<std::size_t>(kInRingElemsPerCore) * sizeof(uint16_t);

constexpr std::size_t kTotalWsBytesPerCore = kOutRingBytesPerCore + kInRingBytesPerCore;
constexpr uint64_t kW13ExpertElems = static_cast<uint64_t>(kK1) * kN1Total;

static_assert(kHidden % kN == 0u, "kHidden must be a multiple of kN");
static_assert(kK1 % V49A_MOE_K_L1 == 0u, "kK1 must be a multiple of V49A_MOE_K_L1");
static_assert(V49A_MOE_K_L1 == 256, "V49A_MOE_K_L1 must be 256");
static_assert((kOutRingBytesPerCore % 512u) == 0u && (kInRingBytesPerCore % 512u) == 0u);

#ifdef __CCE__
#define V49A_G1_HD __aicore__ inline
#else
#define V49A_G1_HD inline
#endif

V49A_G1_HD uint32_t MinU32(uint32_t a, uint32_t b)
{
    return a < b ? a : b;
}

struct MoeG1DirSchedule {
    uint32_t exp_id[kMaxExperts];
    uint32_t exp_row_off[kMaxExperts];
    uint32_t exp_cnt[kMaxExperts];
    uint32_t exp_tile_off[kMaxExperts + 1];
    uint32_t n_grp;
    uint32_t total_tiles;
    uint32_t act_base_row;

    V49A_G1_HD void BuildFromCounts(
        const int64_t* counts,
        uint32_t e_start,
        uint32_t e_end,
        uint32_t m_cap,
        uint32_t reset_act_off,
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
                // Reverse traversal order when rev_experts != 0 while preserving exact exp_id/row_off/cnt!
                const uint32_t idx = (rev_experts != 0u) ? (e_end - 1u - e) : (e - e_start);
                exp_id[idx] = e;
                exp_row_off[idx] = running_row;
                exp_cnt[idx] = cnt;
                raw_tiles[idx] = (cnt + kM - 1u) / kM;
            }
            running_row += cnt;
        }
        act_base_row = (reset_act_off != 0u && n_grp > 0u) ? start_row_off : 0u;

        total_tiles = 0u;
        for (uint32_t i = 0u; i < n_grp; ++i) {
            exp_tile_off[i] = total_tiles;
            total_tiles += raw_tiles[i];
        }
        exp_tile_off[n_grp] = total_tiles;
    }

    V49A_G1_HD uint32_t AdvanceExpertIdx(uint32_t cur_idx, uint32_t g) const
    {
        while (cur_idx + 1u < n_grp && g >= exp_tile_off[cur_idx + 1u]) {
            ++cur_idx;
        }
        return cur_idx;
    }
};

} // namespace v49a_g1

#define V49A_GMM1_DIR_ARGS \
    void* stream, uint64_t ffts_addr, const void* x_tok_bf16, const void* src_tok_i32, \
    const void* w13_nz, const void* gl_i64, void* workspace, void* act_bf16, \
    uint32_t n_tok, uint32_t m_cap, uint32_t m_act_cap, uint32_t num_experts, \
    uint32_t e_start, uint32_t e_end, uint32_t aic_cores, uint32_t reset_act_off, \
    uint32_t rev_experts

extern "C" void launch_v49a_gmm1_idx_preload_ord_dir(V49A_GMM1_DIR_ARGS);
