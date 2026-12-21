#pragma once

// Weapon #109A (`v109a_gmm1_bf16ring`):
// Upgrades Weapon #60 (`v60_gmm1_dualsrc_merged_m`) with:
//   1. BF16 L2 `out_ring` (256 KiB/core = 5 MiB @ 20c vs 10 MiB FP32):
//      - Halves Cube FixPipe out_ring L2 write AND AIV MTE2 out_ring read (`2.42 -> 1.21 GB/L`, -465 GB/vid)!
//      - Saves 5 MiB L2 per Die (`ws` active footprint drops from 30 MiB -> 25 MiB @ 20c)!
//      - Matches stock `npu_grouped_matmul(BF16) + npu_swiglu(BF16)` precision 100% (pure BF16, zero quantization)!
//      - Early `V_MTE2` bank release immediately after BF16->FP32 Cast (5 PIPE_V stages earlier than #60)!
//   2. Early `kInDone` release on `PIPE_MTE2` (instead of `PIPE_FIX`) right after pair==2 Cube reads finish x_tile!
//   3. Wide `kGatherBatch = 8` (32 KiB bursts) + contiguous `tok_ids` coalescing + fused A+B `DataCopyPad` index load!
//   4. 3 compile-time arms in ONE .so (same-ABI drop-in for `v60_gmm1_dualsrc_merged_m.gmm1_dualsrc_merged`):
//      - `gmm1_bf16ring_g8`   : OUT_RING_BF16=1, GATHER_BATCH=8, EARLY_INDONE=1
//      - `gmm1_bf16ring_g4`   : OUT_RING_BF16=1, GATHER_BATCH=4, EARLY_INDONE=1
//      - `gmm1_fp32ring_ctrl` : OUT_RING_BF16=0, GATHER_BATCH=4, EARLY_INDONE=1 (0.000000 RAW-INT16 EXACT vs #60!)

#include <cstddef>
#include <cstdint>

#ifndef V109A_MOE_K_L1
#define V109A_MOE_K_L1 256
#endif

namespace v109a_g1 {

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

constexpr uint32_t kTileElems = kM * kN;                                 // 32,768
constexpr uint32_t kOutRingElemsPerCore = kSlots * 2u * kTileElems;      // 131,072
constexpr std::size_t kOutRingBytesPerCoreBf16 =
    static_cast<std::size_t>(kOutRingElemsPerCore) * sizeof(uint16_t);   // 262,144 B (256 KiB)
constexpr std::size_t kOutRingBytesPerCoreFp32 =
    static_cast<std::size_t>(kOutRingElemsPerCore) * sizeof(float);      // 524,288 B (512 KiB)

constexpr uint32_t kInSlotElems = kM * kK1;                              // 262,144
constexpr uint32_t kInRingElemsPerCore = kSlots * kInSlotElems;          // 524,288
constexpr std::size_t kInRingBytesPerCore =
    static_cast<std::size_t>(kInRingElemsPerCore) * sizeof(uint16_t);    // 1,048,576 B (1 MiB)

constexpr std::size_t kTotalWsBytesPerCoreBf16 = kOutRingBytesPerCoreBf16 + kInRingBytesPerCore; // 1.25 MiB
constexpr std::size_t kTotalWsBytesPerCoreFp32 = kOutRingBytesPerCoreFp32 + kInRingBytesPerCore; // 1.50 MiB
constexpr uint64_t kW13ExpertElems = static_cast<uint64_t>(kK1) * kN1Total;

static_assert(kHidden % kN == 0u, "kHidden must be a multiple of kN");
static_assert(kK1 % V109A_MOE_K_L1 == 0u, "kK1 must be a multiple of V109A_MOE_K_L1");
static_assert(V109A_MOE_K_L1 == 256, "V109A_MOE_K_L1 must be 256");
static_assert((kOutRingBytesPerCoreBf16 % 512u) == 0u && (kOutRingBytesPerCoreFp32 % 512u) == 0u);
static_assert((kInRingBytesPerCore % 512u) == 0u);

#ifndef V109A_G1_HD
#if defined(__CCE_KT_TEST__) || defined(__DAV_C220_CUBE__) || defined(__DAV_C220_VEC__) || defined(__CCE_AICORE__) || defined(__CCE__)
#define V109A_G1_HD __aicore__ inline
#else
#define V109A_G1_HD inline
#endif
#endif

V109A_G1_HD uint32_t MinU32(uint32_t a, uint32_t b)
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

    V109A_G1_HD void BuildFromCounts(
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

    V109A_G1_HD uint32_t AdvanceExpertIdx(uint32_t cur_idx, uint32_t g) const
    {
        while (cur_idx + 1u < n_grp && g >= exp_tile_off[cur_idx + 1u]) {
            ++cur_idx;
        }
        return cur_idx;
    }
};

} // namespace v109a_g1

#define V109A_GMM1_LAUNCH_ARGS \
    void* stream, uint64_t ffts_addr, \
    const void* x_tok_a_bf16, const void* src_tok_a_i32, const void* gl_a_i64, \
    const void* x_tok_b_bf16, const void* src_tok_b_i32, const void* gl_b_i64, \
    const void* w13_nz, void* workspace, void* act_a_bf16, void* act_b_bf16, \
    uint32_t n_tok_a, uint32_t m_cap_a, uint32_t m_act_cap_a, \
    uint32_t n_tok_b, uint32_t m_cap_b, uint32_t m_act_cap_b, \
    uint32_t num_experts, uint32_t e_start, uint32_t e_end, uint32_t aic_cores, \
    uint32_t reset_act_off_a, uint32_t reset_act_off_b, uint32_t rev_experts

extern "C" {

void launch_v109a_gmm1_bf16ring_g8(V109A_GMM1_LAUNCH_ARGS);
void launch_v109a_gmm1_bf16ring_g4(V109A_GMM1_LAUNCH_ARGS);
void launch_v109a_gmm1_fp32ring_ctrl(V109A_GMM1_LAUNCH_ARGS);
void launch_v109a_gmm1_bf16ring_g8_addr0(V109A_GMM1_LAUNCH_ARGS);
void launch_v109a_gmm1_bf16ring_g8_c0(V109A_GMM1_LAUNCH_ARGS);
void launch_v109a_gmm1_bf16ring_g4_idxp(V109A_GMM1_LAUNCH_ARGS);
void launch_v109a_gmm1_bf16ring_g8_idxp(V109A_GMM1_LAUNCH_ARGS);

} // extern "C"
