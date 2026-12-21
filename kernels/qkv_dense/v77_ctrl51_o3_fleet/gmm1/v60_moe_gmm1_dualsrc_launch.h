#pragma once

// Weapon #60 (`v60_gmm1_dualsrc_merged_m`): True Per-Expert Merged-M Dual-Source CATLASS GMM1 + Fused FP32 SwiGLU.
//
// Physics (LingBot-Video 30B-A3B MoE, 64 experts/Die, W13 = 384 MiB = 2x per-Die 192 MiB L2):
//   - Separate G1(A) + G1(B) reads 192 MiB of W13 twice from HBM (even with #49A palindrome!) AND incurs
//     128 separate per-expert M-tile tails + inter-launch tail wave!
//   - Weapon #60 merges logical M_e = M_a[e] + M_b[e] per expert in ONE single pass over W13[e]:
//       * Zero HBM re-read of W13[e] (every expert weight loaded ONCE per layer: saves 192 MiB/L = 73.7 GB/vid!)
//       * Zero GM [A|B] concatenation (AIV gathers directly from x_tok_a / x_tok_b and scatters directly to act_a / act_b!)
//       * Cuts per-expert M-tile tails in half (~32 fewer M=128 Cube tiles/layer) + eliminates inter-launch barrier!
//       * Preserves G2(B) -> [G8(B) || G2(A)] overlap and supports E=0/4/8/12 prefix split via [e_start, e_end)!
//       * Independent uc_x_tok_a, uc_x_tok_b, uc_act_a, uc_act_b controls (e.g., uc_act_a=1, uc_act_b=0 keeps act_b L2-hot for G2(B)!).
//       * 0.000000 RAW-INT16 BIT-EXACT equality vs separate G1(A) + G1(B).
//       * Zero C++ lambdas in `__aicore__`; zero `at::Tensor` capture in Host `RunOpApi` lambda!

#include <cstddef>
#include <cstdint>

#ifndef V60_MOE_K_L1
#define V60_MOE_K_L1 256
#endif

namespace v60_g1 {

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
static_assert(kK1 % V60_MOE_K_L1 == 0u, "kK1 must be a multiple of V60_MOE_K_L1");
static_assert(V60_MOE_K_L1 == 256, "V60_MOE_K_L1 must be 256");
static_assert((kOutRingBytesPerCore % 512u) == 0u && (kInRingBytesPerCore % 512u) == 0u);

#ifdef __CCE__
#define V60_G1_HD __aicore__ inline
#else
#define V60_G1_HD inline
#endif

V60_G1_HD uint32_t MinU32(uint32_t a, uint32_t b)
{
    return a < b ? a : b;
}

struct MoeG1DualSrcSchedule {
    uint32_t exp_id[kMaxExperts];
    uint32_t exp_row_off_a[kMaxExperts];
    uint32_t exp_cnt_a[kMaxExperts];
    uint32_t exp_row_off_b[kMaxExperts];
    uint32_t exp_cnt_b[kMaxExperts];
    uint32_t exp_cnt_tot[kMaxExperts];
    uint32_t exp_tile_off[kMaxExperts + 1];
    uint32_t n_grp;
    uint32_t total_tiles;
    uint32_t act_base_a;
    uint32_t act_base_b;

    V60_G1_HD void BuildFromCounts(
        const int64_t* counts_a,
        const int64_t* counts_b,
        uint32_t e_start,
        uint32_t e_end,
        uint32_t m_cap_a,
        uint32_t m_cap_b,
        uint32_t reset_act_off_a,
        uint32_t reset_act_off_b,
        uint32_t rev_experts)
    {
        n_grp = (e_end > e_start) ? (e_end - e_start) : 0u;
        uint32_t run_a = 0u;
        uint32_t run_b = 0u;
        uint32_t start_row_a = 0u;
        uint32_t start_row_b = 0u;
        uint32_t raw_tiles[kMaxExperts];

        for (uint32_t e = 0u; e < e_end; ++e) {
            const int64_t ra = counts_a[e];
            uint32_t ca = (ra > 0) ? static_cast<uint32_t>(ra) : 0u;
            if (run_a >= m_cap_a) {
                ca = 0u;
            } else if (ca > m_cap_a - run_a) {
                ca = m_cap_a - run_a;
            }

            const int64_t rb = counts_b[e];
            uint32_t cb = (rb > 0) ? static_cast<uint32_t>(rb) : 0u;
            if (run_b >= m_cap_b) {
                cb = 0u;
            } else if (cb > m_cap_b - run_b) {
                cb = m_cap_b - run_b;
            }

            if (e == e_start) {
                start_row_a = run_a;
                start_row_b = run_b;
            }
            if (e >= e_start) {
                const uint32_t idx = (rev_experts != 0u) ? (e_end - 1u - e) : (e - e_start);
                const uint32_t ctot = ca + cb;
                exp_id[idx] = e;
                exp_row_off_a[idx] = run_a;
                exp_cnt_a[idx] = ca;
                exp_row_off_b[idx] = run_b;
                exp_cnt_b[idx] = cb;
                exp_cnt_tot[idx] = ctot;
                raw_tiles[idx] = (ctot + kM - 1u) / kM;
            }
            run_a += ca;
            run_b += cb;
        }

        act_base_a = (reset_act_off_a != 0u && n_grp > 0u) ? start_row_a : 0u;
        act_base_b = (reset_act_off_b != 0u && n_grp > 0u) ? start_row_b : 0u;

        total_tiles = 0u;
        for (uint32_t i = 0u; i < n_grp; ++i) {
            exp_tile_off[i] = total_tiles;
            total_tiles += raw_tiles[i];
        }
        exp_tile_off[n_grp] = total_tiles;
    }

    V60_G1_HD uint32_t AdvanceExpertIdx(uint32_t cur_idx, uint32_t g) const
    {
        while (cur_idx + 1u < n_grp && g >= exp_tile_off[cur_idx + 1u]) {
            ++cur_idx;
        }
        return cur_idx;
    }
};

} // namespace v60_g1

#define V60_GMM1_DUALSRC_ARGS \
    void* stream, uint64_t ffts_addr, \
    const void* x_tok_a_bf16, const void* src_tok_a_i32, const void* gl_a_i64, \
    const void* x_tok_b_bf16, const void* src_tok_b_i32, const void* gl_b_i64, \
    const void* w13_nz, void* workspace, void* act_a_bf16, void* act_b_bf16, \
    uint32_t n_tok_a, uint32_t m_cap_a, uint32_t m_act_cap_a, \
    uint32_t n_tok_b, uint32_t m_cap_b, uint32_t m_act_cap_b, \
    uint32_t num_experts, uint32_t e_start, uint32_t e_end, uint32_t aic_cores, \
    uint32_t reset_act_off_a, uint32_t reset_act_off_b, uint32_t rev_experts

extern "C" void launch_v60_gmm1_dualsrc_merged(V60_GMM1_DUALSRC_ARGS);
