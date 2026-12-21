#pragma once

#include <cstddef>
#include <cstdint>

#ifndef V19_MOE_K_L1
#define V19_MOE_K_L1 256
#endif

namespace v19_moe_idx {

constexpr uint32_t kM = 128u;
constexpr uint32_t kN = 256u;
constexpr uint32_t kK1 = 2048u;
constexpr uint32_t kHidden = 768u;
constexpr uint32_t kN1Total = 2u * kHidden; // 1536: [Gate(0..767), Up(768..1535)]
constexpr uint32_t kPairs = kHidden / kN;   // 3 (ODD -> requires monotonic ticket!)
constexpr uint32_t kSlots = 2u;
constexpr uint32_t kMaxExperts = 64u;
constexpr uint32_t kMaxAicCores = 48u;
constexpr uint32_t kMaxVecCores = 96u;
constexpr uint32_t kSrcTokPad = 72u;
constexpr uint32_t kRouteLineElems = 16u;
constexpr uint32_t kRouteBndSlotElems = 32u;
constexpr uint32_t kRouteScratchElemsPerCore =
    kMaxExperts + kMaxExperts + kMaxExperts * kRouteBndSlotElems;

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
static_assert(kK1 % V19_MOE_K_L1 == 0u, "kK1 must be a multiple of V19_MOE_K_L1");
static_assert(V19_MOE_K_L1 == 128 || V19_MOE_K_L1 == 256, "V19_MOE_K_L1 must be 128 or 256");
static_assert((kOutRingBytesPerCore % 512u) == 0u && (kInRingBytesPerCore % 512u) == 0u);

#ifdef __CCE__
#define V19_IDX_HD __aicore__ inline
#else
#define V19_IDX_HD inline
#endif

V19_IDX_HD uint32_t MinU32(uint32_t a, uint32_t b)
{
    return a < b ? a : b;
}

V19_IDX_HD void RouteEvenSlice(int32_t rows, int32_t core, int32_t cores, int32_t& start, int32_t& stop)
{
    const int64_t pairs = (static_cast<int64_t>(rows) + 1) / 2;
    const int32_t p0 = static_cast<int32_t>((pairs * core) / cores);
    const int32_t p1 = static_cast<int32_t>((pairs * (core + 1)) / cores);
    const int32_t s0 = p0 * 2;
    const int32_t s1 = p1 * 2;
    start = s0 < rows ? s0 : rows;
    stop = s1 < rows ? s1 : rows;
}

struct MoeGroupSchedule {
    uint32_t exp_id[kMaxExperts];
    uint32_t exp_row_off[kMaxExperts];
    uint32_t exp_cnt[kMaxExperts];
    uint32_t exp_tile_off[kMaxExperts + 1];
    uint32_t n_grp;
    uint32_t total_tiles;
    uint32_t act_base_row;

    V19_IDX_HD void BuildFromCounts(
        const int64_t* counts,
        uint32_t e_start,
        uint32_t e_end,
        uint32_t m_cap,
        uint32_t reset_act_off)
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

        total_tiles = 0u;
        for (uint32_t i = 0u; i < n_grp; ++i) {
            exp_tile_off[i] = total_tiles;
            total_tiles += raw_tiles[i];
        }
        exp_tile_off[n_grp] = total_tiles;
    }

    V19_IDX_HD uint32_t AdvanceExpertIdx(uint32_t cur_idx, uint32_t g) const
    {
        while (cur_idx + 1u < n_grp && g >= exp_tile_off[cur_idx + 1u]) {
            ++cur_idx;
        }
        return cur_idx;
    }
};

} // namespace v19_moe_idx

extern "C" void launch_v19_ep2_index_routing(
    void* stream, const void* idx_i32, void* src_tok_i32, void* reverse_i32,
    void* gl_i64, void* scratch_i32, int32_t rows, int32_t lo, int32_t vec_cores);

extern "C" void launch_v19_ep2_index_routing_v34(
    void* stream, uint64_t ffts_addr, const void* idx_i32, void* src_tok_i32, void* reverse_i32,
    void* gl_i64, void* scratch_i32, int32_t rows, int32_t lo, int32_t vec_cores);

#define V24_GMM1_LAUNCH_ARGS \
    void* stream, uint64_t ffts_addr, const void* x_tok_bf16, const void* src_tok_i32, \
    const void* w13_nz, const void* gl_i64, void* workspace, void* act_bf16, \
    uint32_t n_tok, uint32_t m_cap, uint32_t m_act_cap, uint32_t num_experts, \
    uint32_t e_start, uint32_t e_end, uint32_t aic_cores, uint32_t reset_act_off

extern "C" void launch_v24_gmm1_idx_preload_ord(V24_GMM1_LAUNCH_ARGS);
extern "C" void launch_v24_gmm1_idx_part_a_6(V24_GMM1_LAUNCH_ARGS);
extern "C" void launch_v24_gmm1_idx_part_a_8(V24_GMM1_LAUNCH_ARGS);
extern "C" void launch_v24_gmm1_idx_part_a_10(V24_GMM1_LAUNCH_ARGS);
