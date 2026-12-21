// Weapon #60 (`v60_gmm1_dualsrc_merged_m`): True Per-Expert Merged-M Dual-Source CATLASS GMM1 + Fused FP32 SwiGLU.
//
// Cube (AIC): identical proven CATLASS `MmadAtlasA2Preload<true, false>` (M128 N256 K_L1=256 K_L0=64), reading
//   merged M_e = gl_a[e] + gl_b[e] so each expert's 6 MiB W13[e] is loaded ONCE from HBM across A and B!
// Vector (AIV, 2 lanes/AIC, 129.25 KiB UB <= 192 KiB):
//   - GatherTile: gathers logical rows [0..ma-1] from (src_tok_a, x_tok_a) and [ma..ma+mb-1] from (src_tok_b, x_tok_b).
//   - ProcessPair: exact IEEE FP32 SiLU*Up + RINT BF16, writing contiguous chunks to act_a and/or act_b (at most 1
//     straddling 16-row chunk per expert!).
// Zero C++ lambdas in `__aicore__` device code.

#include "v60_moe_gmm1_dualsrc_launch.h"

#ifndef V60_CPU_VERIFY_STUB
#include "kernel_operator.h"
#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_mmad_preload.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#endif

namespace {

using namespace AscendC;
using namespace v60_g1;
using Arch = Catlass::Arch::AtlasA2;

constexpr uint32_t kVecRows = kM / 2u;
constexpr uint32_t kChunk = 16u;
constexpr uint32_t kChunkSize = kChunk * kN;
constexpr uint32_t kGatherBatch = 4u;
constexpr uint32_t kGatherElems = kGatherBatch * kK1;

constexpr uint8_t kPeer = 2u;
constexpr uint16_t kOutReady = 0u;
constexpr uint16_t kOutDone  = 2u;
constexpr uint16_t kInReady  = 4u;
constexpr uint16_t kInDone   = 6u;

static_assert(kSlots == 2u, "2-slot L2 rings required");
static_assert(kVecRows % kChunk == 0u && kVecRows % kGatherBatch == 0u);
static_assert((kN * sizeof(bfloat16_t)) % 32u == 0u);
static_assert(((kHidden - kN) * sizeof(bfloat16_t)) % 32u == 0u);
static_assert((kN * sizeof(float)) % 32u == 0u);
static_assert((kK1 * sizeof(bfloat16_t)) % 32u == 0u);

#if defined(__DAV_C220_CUBE__)
__aicore__ inline void ProduceIdxGmm1DualSrc(
    GM_ADDR w13_addr,
    GM_ADDR gl_a_addr,
    GM_ADDR gl_b_addr,
    GM_ADDR work_addr,
    uint32_t m_cap_a,
    uint32_t m_cap_b,
    uint32_t num_experts,
    uint32_t e_start,
    uint32_t e_end,
    uint32_t aic_cores,
    uint32_t reset_act_off_a,
    uint32_t reset_act_off_b,
    uint32_t rev_experts)
{
    const uint32_t core = GetBlockIdx();
    if (core >= aic_cores || e_start >= e_end || e_end > num_experts || num_experts > kMaxExperts) {
        return;
    }

    GlobalTensor<int64_t> gl_a_gm, gl_b_gm;
    gl_a_gm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(gl_a_addr), num_experts);
    gl_b_gm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(gl_b_addr), num_experts);
    for (uint32_t e = 0u; e < e_end; e += 4u) {
        DataCacheCleanAndInvalid<int64_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(gl_a_gm[e]);
        DataCacheCleanAndInvalid<int64_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(gl_b_gm[e]);
    }
    int64_t counts_a[kMaxExperts];
    int64_t counts_b[kMaxExperts];
    for (uint32_t e = 0u; e < e_end; ++e) {
        counts_a[e] = gl_a_gm.GetValue(e);
        counts_b[e] = gl_b_gm.GetValue(e);
    }

    MoeG1DualSrcSchedule sched;
    sched.BuildFromCounts(
        counts_a, counts_b, e_start, e_end, m_cap_a, m_cap_b, reset_act_off_a, reset_act_off_b, rev_experts);
    if (core >= sched.total_tiles) {
        return;
    }

    const uint32_t local_tiles = (sched.total_tiles - 1u - core) / aic_cores + 1u;

#if defined(V77_USE_CTRL51) && V77_USE_CTRL51
    AscendC::SetMMLayoutTransform(true);
#endif

    using LA = Catlass::layout::RowMajor;
    using LB = Catlass::layout::zN;
    using LC = Catlass::layout::RowMajor;
    using A = Catlass::Gemm::GemmType<bfloat16_t, LA>;
    using B = Catlass::Gemm::GemmType<bfloat16_t, LB>;
    using C = Catlass::Gemm::GemmType<float, LC>;
    using L1 = Catlass::GemmShape<kM, kN, V60_MOE_K_L1>;
    using L0 = Catlass::GemmShape<kM, kN, 64>;
    using Policy = Catlass::Gemm::MmadAtlasA2Preload<true, false>;
    using Block = Catlass::Gemm::Block::BlockMmad<Policy, L1, L0, A, B, C>;

    Catlass::Arch::Resource<Arch> resource;
    Block mm(resource);

    const uint64_t out_ring_total_bytes = static_cast<uint64_t>(aic_cores) * kOutRingBytesPerCore;
    GlobalTensor<bfloat16_t> w_gm, in_ring_gm;
    GlobalTensor<float> out_ring_gm;
    w_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w13_addr));
    out_ring_gm.SetGlobalBuffer(
        reinterpret_cast<__gm__ float*>(work_addr) + static_cast<uint64_t>(core) * kOutRingElemsPerCore);
    in_ring_gm.SetGlobalBuffer(
        reinterpret_cast<__gm__ bfloat16_t*>(work_addr + out_ring_total_bytes) +
        static_cast<uint64_t>(core) * kInRingElemsPerCore);

    const LB w_layout = LB::MakeLayout<bfloat16_t>(kK1, kN1Total);
    const LC ring_layout{kM, kN};

    uint32_t cur_idx = 0u;
    uint32_t ticket = 0u;
    bool is_first_block = true;
    CrossCoreWaitFlag(kInReady + 0u);

    for (uint32_t t = 0u; t < local_tiles; ++t) {
        const uint32_t g = core + t * aic_cores;
        const uint16_t in_slot = static_cast<uint16_t>(t & 1u);
        cur_idx = sched.AdvanceExpertIdx(cur_idx, g);
        const uint32_t expert = sched.exp_id[cur_idx];
        const uint32_t local_t = g - sched.exp_tile_off[cur_idx];
        const uint32_t m_off = local_t * kM;
        const uint32_t actual_m = MinU32(kM, sched.exp_cnt_tot[cur_idx] - m_off);

        const LA x_layout{actual_m, kK1};
        const Catlass::GemmCoord actual{actual_m, kN, kK1};
        auto x_tile = in_ring_gm[static_cast<uint64_t>(in_slot) * kInSlotElems];
        const uint64_t w_exp_off = static_cast<uint64_t>(expert) * kW13ExpertElems;

        const bool has_next_t = (t + 1u) < local_tiles;
        uint32_t next_m = actual_m;
        uint64_t next_w_exp_off = w_exp_off;
        if (has_next_t) {
            const uint32_t ng = g + aic_cores;
            const uint32_t nidx = sched.AdvanceExpertIdx(cur_idx, ng);
            const uint32_t nlocal_t = ng - sched.exp_tile_off[nidx];
            const uint32_t nm_off = nlocal_t * kM;
            next_m = MinU32(kM, sched.exp_cnt_tot[nidx] - nm_off);
            next_w_exp_off = static_cast<uint64_t>(sched.exp_id[nidx]) * kW13ExpertElems;
        }

        for (uint32_t pair = 0u; pair < kPairs; ++pair, ++ticket) {
            const uint16_t out_slot = static_cast<uint16_t>(ticket & 1u);
            if (ticket >= kSlots) {
                CrossCoreWaitFlag(kOutDone + out_slot);
            }
            const uint32_t c = pair * kN;
            const uint32_t slot_off = static_cast<uint32_t>(out_slot) * 2u * kTileElems;
            auto wa = w_gm[w_exp_off + static_cast<uint64_t>(w_layout.GetOffset(Catlass::MatrixCoord{0u, c}))];
            auto wb = w_gm[w_exp_off + static_cast<uint64_t>(w_layout.GetOffset(Catlass::MatrixCoord{0u, kHidden + c}))];

            mm(x_tile, x_layout, wa, w_layout, out_ring_gm[slot_off], ring_layout,
               x_tile, wb, actual, actual, is_first_block, true);
            is_first_block = false;

            if (pair + 1u < kPairs) {
                const uint32_t nc = (pair + 1u) * kN;
                auto next_wa = w_gm[w_exp_off + static_cast<uint64_t>(w_layout.GetOffset(Catlass::MatrixCoord{0u, nc}))];
                mm(x_tile, x_layout, wb, w_layout, out_ring_gm[slot_off + kTileElems], ring_layout,
                   x_tile, next_wa, actual, actual, false, true);
            } else if (has_next_t) {
                const uint16_t next_in_slot = static_cast<uint16_t>((t + 1u) & 1u);
                CrossCoreWaitFlag(kInReady + next_in_slot);
                auto next_x_tile = in_ring_gm[static_cast<uint64_t>(next_in_slot) * kInSlotElems];
                auto next_wa = w_gm[next_w_exp_off + static_cast<uint64_t>(w_layout.GetOffset(Catlass::MatrixCoord{0u, 0u}))];
                const Catlass::GemmCoord next_actual{next_m, kN, kK1};
                mm(x_tile, x_layout, wb, w_layout, out_ring_gm[slot_off + kTileElems], ring_layout,
                   next_x_tile, next_wa, actual, next_actual, false, true);
            } else {
                mm(x_tile, x_layout, wb, w_layout, out_ring_gm[slot_off + kTileElems], ring_layout,
                   x_tile, wb, actual, actual, false, false);
            }
            CrossCoreSetFlag<kPeer, PIPE_FIX>(kOutReady + out_slot);
        }

        if (t + 2u < local_tiles) {
            CrossCoreSetFlag<kPeer, PIPE_FIX>(kInDone + in_slot);
        }
    }

    const uint32_t start_drain = (ticket > kSlots) ? (ticket - kSlots) : 0u;
    for (uint32_t tk = start_drain; tk < ticket; ++tk) {
        CrossCoreWaitFlag(kOutDone + static_cast<uint16_t>(tk & 1u));
    }
    PipeBarrier<PIPE_ALL>();
#if defined(V77_USE_CTRL51) && V77_USE_CTRL51
    AscendC::SetMMLayoutTransform(false);
#endif
}
#endif

#if defined(__DAV_C220_VEC__)
class SwiGluGatherDualSrcEpilogue {
    static constexpr uint32_t kGlBytes = 2u * kMaxExperts * sizeof(int64_t); // 1,024 B (A + B)
    static constexpr uint32_t kInBytes = 4u * kChunkSize * sizeof(float);
    static constexpr uint32_t kTmpBytes = kChunkSize * sizeof(float);
    static constexpr uint32_t kOutBytes = 2u * kChunkSize * sizeof(bfloat16_t);
    static constexpr uint32_t kIdxBytes = kVecRows * sizeof(int32_t);
    static constexpr uint32_t kGatherBytes = 2u * kGatherElems * sizeof(bfloat16_t);
    static constexpr uint32_t kUbBytes = kGlBytes + kInBytes + kTmpBytes + kOutBytes + kIdxBytes + kGatherBytes;
    static_assert(kUbBytes <= Arch::UB_SIZE, "SwiGluGatherDualSrcEpilogue UB exceeds 192 KiB");

public:
    __aicore__ inline void Run(
        GM_ADDR x_tok_a_addr,
        GM_ADDR src_tok_a_addr,
        GM_ADDR gl_a_addr,
        GM_ADDR x_tok_b_addr,
        GM_ADDR src_tok_b_addr,
        GM_ADDR gl_b_addr,
        GM_ADDR work_addr,
        GM_ADDR act_a_addr,
        GM_ADDR act_b_addr,
        uint32_t n_tok_a,
        uint32_t m_cap_a,
        uint32_t m_act_cap_a,
        uint32_t n_tok_b,
        uint32_t m_cap_b,
        uint32_t m_act_cap_b,
        uint32_t num_experts,
        uint32_t e_start,
        uint32_t e_end,
        uint32_t aic_cores,
        uint32_t reset_act_off_a,
        uint32_t reset_act_off_b,
        uint32_t rev_experts)
    {
        const uint32_t sub_num = GetSubBlockNum();
        const uint32_t core = GetBlockIdx() / sub_num;
        const uint32_t lane = GetSubBlockIdx();
        if (core >= aic_cores || e_start >= e_end || e_end > num_experts || num_experts > kMaxExperts ||
            n_tok_a == 0u || n_tok_b == 0u) {
            return;
        }

        Init(
            x_tok_a_addr, src_tok_a_addr, gl_a_addr,
            x_tok_b_addr, src_tok_b_addr, gl_b_addr,
            work_addr, act_a_addr, act_b_addr, core, aic_cores, num_experts);

        int64_t counts_a[kMaxExperts];
        int64_t counts_b[kMaxExperts];
        const uint32_t aligned_e = (e_end + 3u) & ~3u;
        if (aligned_e <= num_experts) {
            auto gl_ub = gl_buf_.Get<int64_t>();
            DataCopy(gl_ub, gl_a_gm_, aligned_e);
            DataCopy(gl_ub[kMaxExperts], gl_b_gm_, aligned_e);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID6);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID6);
            for (uint32_t e = 0u; e < e_end; ++e) {
                counts_a[e] = gl_ub.GetValue(e);
                counts_b[e] = gl_ub.GetValue(kMaxExperts + e);
            }
        } else {
            for (uint32_t e = 0u; e < e_end; e += 4u) {
                DataCacheCleanAndInvalid<int64_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(gl_a_gm_[e]);
                DataCacheCleanAndInvalid<int64_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(gl_b_gm_[e]);
            }
            for (uint32_t e = 0u; e < e_end; ++e) {
                counts_a[e] = gl_a_gm_.GetValue(e);
                counts_b[e] = gl_b_gm_.GetValue(e);
            }
        }

        MoeG1DualSrcSchedule sched;
        sched.BuildFromCounts(
            counts_a, counts_b, e_start, e_end, m_cap_a, m_cap_b, reset_act_off_a, reset_act_off_b, rev_experts);
        if (core >= sched.total_tiles) {
            DrainInitEvents();
            return;
        }

        const uint32_t local_tiles = (sched.total_tiles - 1u - core) / aic_cores + 1u;
        uint32_t gather_idx = 0u;

        if (local_tiles > 0u) {
            GatherTile(sched, gather_idx, core, 0u, lane, n_tok_a, n_tok_b);
        }
        if (local_tiles > 1u) {
            GatherTile(sched, gather_idx, core + aic_cores, 1u, lane, n_tok_a, n_tok_b);
        }

        uint32_t cur_idx = 0u;
        uint32_t ticket = 0u;
        for (uint32_t t = 0u; t < local_tiles; ++t) {
            const uint32_t g = core + t * aic_cores;
            cur_idx = sched.AdvanceExpertIdx(cur_idx, g);
            const uint32_t local_t = g - sched.exp_tile_off[cur_idx];
            const uint32_t m_off = local_t * kM;
            const uint32_t actual_m = MinU32(kM, sched.exp_cnt_tot[cur_idx] - m_off);

            const uint32_t lane_offset = lane * kVecRows;
            const uint32_t local_rows =
                (actual_m > lane_offset) ? MinU32(actual_m - lane_offset, kVecRows) : 0u;

            const uint32_t ma = sched.exp_cnt_a[cur_idx];
            const uint32_t row_lane_rel = m_off + lane_offset;
            const uint32_t n_a = (row_lane_rel < ma) ? MinU32(local_rows, ma - row_lane_rel) : 0u;
            const uint64_t out_row_a =
                (n_a > 0u) ? (static_cast<uint64_t>(sched.exp_row_off_a[cur_idx] - sched.act_base_a) + row_lane_rel) : 0u;
            const uint64_t out_row_b =
                (local_rows > n_a)
                    ? (static_cast<uint64_t>(sched.exp_row_off_b[cur_idx] - sched.act_base_b) + (row_lane_rel + n_a - ma))
                    : 0u;

            for (uint32_t pair = 0u; pair < kPairs; ++pair, ++ticket) {
                const uint16_t out_slot = static_cast<uint16_t>(ticket & 1u);
                CrossCoreWaitFlag(kOutReady + out_slot);
                if (local_rows == 0u) {
                    CrossCoreSetFlag<kPeer, PIPE_MTE2>(kOutDone + out_slot);
                    continue;
                }
                ProcessPair(out_row_a, out_row_b, n_a, m_act_cap_a, m_act_cap_b, pair, lane_offset, local_rows, out_slot);
            }

            if (t + 2u < local_tiles) {
                const uint16_t in_slot = static_cast<uint16_t>(t & 1u);
                CrossCoreWaitFlag(kInDone + in_slot);
                GatherTile(sched, gather_idx, core + (t + 2u) * aic_cores, in_slot, lane, n_tok_a, n_tok_b);
            }
        }

        DrainInitEvents();
    }

private:
    __aicore__ inline void Init(
        GM_ADDR x_tok_a_addr, GM_ADDR src_tok_a_addr, GM_ADDR gl_a_addr,
        GM_ADDR x_tok_b_addr, GM_ADDR src_tok_b_addr, GM_ADDR gl_b_addr,
        GM_ADDR work_addr, GM_ADDR act_a_addr, GM_ADDR act_b_addr,
        uint32_t core, uint32_t aic_cores, uint32_t num_experts)
    {
        const uint64_t out_ring_total_bytes = static_cast<uint64_t>(aic_cores) * kOutRingBytesPerCore;
        x_tok_a_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_tok_a_addr));
        src_tok_a_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(src_tok_a_addr));
        gl_a_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(gl_a_addr), num_experts);
        x_tok_b_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_tok_b_addr));
        src_tok_b_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(src_tok_b_addr));
        gl_b_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(gl_b_addr), num_experts);
        out_ring_gm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ float*>(work_addr) + static_cast<uint64_t>(core) * kOutRingElemsPerCore);
        in_ring_gm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(work_addr + out_ring_total_bytes) +
            static_cast<uint64_t>(core) * kInRingElemsPerCore);
        act_a_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(act_a_addr));
        act_b_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(act_b_addr));

        pipe_.InitBuffer(gl_buf_, kGlBytes);
        pipe_.InitBuffer(in_buf_, kInBytes);
        pipe_.InitBuffer(tmp_buf_, kTmpBytes);
        pipe_.InitBuffer(out_buf_, kOutBytes);
        pipe_.InitBuffer(idx_buf_, kIdxBytes);
        pipe_.InitBuffer(gather_buf_, kGatherBytes);

        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
    }

    __aicore__ inline void DrainInitEvents()
    {
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void LoadGatherBatch(
        const uint32_t* tok_ids, uint32_t r_start, uint32_t cnt, uint32_t n_a, uint32_t bank)
    {
        const event_t ev = (bank == 0u) ? EVENT_ID4 : EVENT_ID5;
        auto gbuf = gather_buf_.Get<bfloat16_t>()[bank * kGatherElems];
        WaitFlag<HardEvent::MTE3_MTE2>(ev);
        for (uint32_t j = 0u; j < cnt; ++j) {
            const uint32_t idx = r_start + j;
            const uint64_t off = static_cast<uint64_t>(tok_ids[idx]) * kK1;
            if (idx < n_a) {
                DataCopy(gbuf[j * kK1], x_tok_a_gm_[off], kK1);
            } else {
                DataCopy(gbuf[j * kK1], x_tok_b_gm_[off], kK1);
            }
        }
        SetFlag<HardEvent::MTE2_MTE3>(ev);
    }

    __aicore__ inline void GatherTile(
        const MoeG1DualSrcSchedule& sched, uint32_t& gather_idx, uint32_t g, uint16_t in_slot,
        uint32_t lane, uint32_t n_tok_a, uint32_t n_tok_b)
    {
        gather_idx = sched.AdvanceExpertIdx(gather_idx, g);
        const uint32_t local_t = g - sched.exp_tile_off[gather_idx];
        const uint32_t m_off = local_t * kM;
        const uint32_t actual_m = MinU32(kM, sched.exp_cnt_tot[gather_idx] - m_off);

        const uint32_t lane_offset = lane * kVecRows;
        const uint32_t local_rows =
            (actual_m > lane_offset) ? MinU32(actual_m - lane_offset, kVecRows) : 0u;
        if (local_rows == 0u) {
            CrossCoreSetFlag<kPeer, PIPE_MTE3>(kInReady + in_slot);
            return;
        }

        const uint32_t ma = sched.exp_cnt_a[gather_idx];
        const uint32_t row_lane_rel = m_off + lane_offset;
        const uint32_t n_a = (row_lane_rel < ma) ? MinU32(local_rows, ma - row_lane_rel) : 0u;
        const uint32_t n_b = local_rows - n_a;

        auto idx_ub = idx_buf_.Get<int32_t>();
        DataCopyPadExtParams<int32_t> idx_pad{};
        uint32_t tok_ids[kVecRows];

        if (n_a > 0u) {
            const uint64_t xa_row = static_cast<uint64_t>(sched.exp_row_off_a[gather_idx]) + row_lane_rel;
            DataCopyExtParams idx_pa{1u, static_cast<uint32_t>(n_a * sizeof(int32_t)), 0u, 0u, 0u};
            DataCopyPad(idx_ub, src_tok_a_gm_[xa_row], idx_pa, idx_pad);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID6);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID6);
            for (uint32_t i = 0u; i < n_a; ++i) {
                const int32_t tid = idx_ub.GetValue(i);
                tok_ids[i] = (tid >= 0 && static_cast<uint32_t>(tid) < n_tok_a) ? static_cast<uint32_t>(tid) : 0u;
            }
            SetFlag<HardEvent::S_MTE2>(EVENT_ID6);
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID6);
        }

        if (n_b > 0u) {
            const uint64_t xb_row =
                static_cast<uint64_t>(sched.exp_row_off_b[gather_idx]) + (row_lane_rel + n_a - ma);
            DataCopyExtParams idx_pb{1u, static_cast<uint32_t>(n_b * sizeof(int32_t)), 0u, 0u, 0u};
            DataCopyPad(idx_ub, src_tok_b_gm_[xb_row], idx_pb, idx_pad);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID6);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID6);
            for (uint32_t i = 0u; i < n_b; ++i) {
                const int32_t tid = idx_ub.GetValue(i);
                tok_ids[n_a + i] = (tid >= 0 && static_cast<uint32_t>(tid) < n_tok_b) ? static_cast<uint32_t>(tid) : 0u;
            }
            SetFlag<HardEvent::S_MTE2>(EVENT_ID6);
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID6);
        }

        const uint64_t in_base =
            static_cast<uint64_t>(in_slot) * kInSlotElems + static_cast<uint64_t>(lane_offset) * kK1;

        const uint32_t first_cnt = MinU32(kGatherBatch, local_rows);
        LoadGatherBatch(tok_ids, 0u, first_cnt, n_a, 0u);

        uint32_t bi = 0u;
        for (uint32_t r = 0u; r < local_rows; r += kGatherBatch, ++bi) {
            const uint32_t bank = bi & 1u;
            const event_t ev = (bank == 0u) ? EVENT_ID4 : EVENT_ID5;
            const uint32_t cnt = MinU32(kGatherBatch, local_rows - r);

            if (r + kGatherBatch < local_rows) {
                const uint32_t next_cnt = MinU32(kGatherBatch, local_rows - (r + kGatherBatch));
                LoadGatherBatch(tok_ids, r + kGatherBatch, next_cnt, n_a, bank ^ 1u);
            }

            auto gbuf = gather_buf_.Get<bfloat16_t>()[bank * kGatherElems];
            WaitFlag<HardEvent::MTE2_MTE3>(ev);
            DataCopy(in_ring_gm_[in_base + static_cast<uint64_t>(r) * kK1], gbuf, cnt * kK1);
            SetFlag<HardEvent::MTE3_MTE2>(ev);
        }

        CrossCoreSetFlag<kPeer, PIPE_MTE3>(kInReady + in_slot);
    }

    __aicore__ inline void LoadChunk(uint32_t off, uint32_t elems, uint32_t buf)
    {
        const event_t ev = (buf == 0u) ? EVENT_ID0 : EVENT_ID1;
        auto in = in_buf_.Get<float>()[buf * 2u * kChunkSize];
        WaitFlag<HardEvent::V_MTE2>(ev);
        DataCopy(in, out_ring_gm_[off], elems);
        DataCopy(in[kChunkSize], out_ring_gm_[off + kTileElems], elems);
        SetFlag<HardEvent::MTE2_V>(ev);
    }

    __aicore__ inline void ProcessPair(
        uint64_t out_row_a, uint64_t out_row_b, uint32_t n_a,
        uint32_t m_act_cap_a, uint32_t m_act_cap_b,
        uint32_t pair, uint32_t lane_offset, uint32_t local_rows, uint16_t out_slot)
    {
        auto t = tmp_buf_.Get<float>();
        const uint32_t base = static_cast<uint32_t>(out_slot) * 2u * kTileElems + lane_offset * kN;
        const uint16_t blk_len = static_cast<uint16_t>((kN * sizeof(bfloat16_t)) / 32u);
        const uint16_t dst_gap = static_cast<uint16_t>(((kHidden - kN) * sizeof(bfloat16_t)) / 32u);

        const uint32_t first_rows = MinU32(kChunk, local_rows);
        LoadChunk(base, first_rows * kN, 0u);

        uint32_t ci = 0u;
        for (uint32_t r = 0u; r < local_rows; r += kChunk, ++ci) {
            const uint32_t buf = ci & 1u;
            const event_t in_ev = (buf == 0u) ? EVENT_ID0 : EVENT_ID1;
            const event_t out_ev = (buf == 0u) ? EVENT_ID2 : EVENT_ID3;
            const uint32_t r_cnt = MinU32(kChunk, local_rows - r);
            const uint32_t elems = r_cnt * kN;

            if (r + kChunk < local_rows) {
                const uint32_t next_rows = MinU32(kChunk, local_rows - (r + kChunk));
                LoadChunk(base + (r + kChunk) * kN, next_rows * kN, buf ^ 1u);
            } else {
                CrossCoreSetFlag<kPeer, PIPE_MTE2>(kOutDone + out_slot);
            }

            auto a = in_buf_.Get<float>()[buf * 2u * kChunkSize];
            auto b = a[kChunkSize];
            WaitFlag<HardEvent::MTE2_V>(in_ev);

            Muls(t, a, -1.0f, elems);
            PipeBarrier<PIPE_V>();
            Exp(t, t, elems);
            PipeBarrier<PIPE_V>();
            Adds(t, t, 1.0f, elems);
            PipeBarrier<PIPE_V>();
            Div(a, a, t, elems);
            PipeBarrier<PIPE_V>();
            Mul(t, a, b, elems);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(in_ev);

            auto out_bf = out_buf_.Get<bfloat16_t>()[buf * kChunkSize];
            WaitFlag<HardEvent::MTE3_V>(out_ev);
            Cast(out_bf, t, RoundMode::CAST_RINT, elems);
            SetFlag<HardEvent::V_MTE3>(out_ev);
            WaitFlag<HardEvent::V_MTE3>(out_ev);

            const uint32_t a_cnt = (r < n_a) ? MinU32(r_cnt, n_a - r) : 0u;
            const uint32_t b_cnt = r_cnt - a_cnt;

            if (a_cnt > 0u) {
                const uint64_t dst_ra = out_row_a + r;
                if (dst_ra < m_act_cap_a) {
                    const uint32_t eff_a = MinU32(a_cnt, static_cast<uint32_t>(m_act_cap_a - dst_ra));
                    DataCopy(
                        act_a_gm_[dst_ra * kHidden + pair * kN],
                        out_bf,
                        DataCopyParams(static_cast<uint16_t>(eff_a), blk_len, 0u, dst_gap));
                }
            }
            if (b_cnt > 0u) {
                const uint64_t dst_rb = out_row_b + (r + a_cnt - n_a);
                if (dst_rb < m_act_cap_b) {
                    const uint32_t eff_b = MinU32(b_cnt, static_cast<uint32_t>(m_act_cap_b - dst_rb));
                    DataCopy(
                        act_b_gm_[dst_rb * kHidden + pair * kN],
                        out_bf[a_cnt * kN],
                        DataCopyParams(static_cast<uint16_t>(eff_b), blk_len, 0u, dst_gap));
                }
            }
            SetFlag<HardEvent::MTE3_V>(out_ev);
        }
    }

    TPipe pipe_;
    TBuf<QuePosition::VECCALC> gl_buf_, in_buf_, tmp_buf_, out_buf_, idx_buf_, gather_buf_;
    GlobalTensor<bfloat16_t> x_tok_a_gm_, x_tok_b_gm_, in_ring_gm_, act_a_gm_, act_b_gm_;
    GlobalTensor<int32_t> src_tok_a_gm_, src_tok_b_gm_;
    GlobalTensor<int64_t> gl_a_gm_, gl_b_gm_;
    GlobalTensor<float> out_ring_gm_;
};
#endif

} // namespace

#ifndef V60_CPU_VERIFY_STUB

extern "C" __global__ __aicore__ void v60_gmm1_dualsrc_merged_kernel(
    uint64_t ffts_addr,
    GM_ADDR x_tok_a_bf16, GM_ADDR src_tok_a_i32, GM_ADDR gl_a_i64,
    GM_ADDR x_tok_b_bf16, GM_ADDR src_tok_b_i32, GM_ADDR gl_b_i64,
    GM_ADDR w13_nz, GM_ADDR workspace, GM_ADDR act_a_bf16, GM_ADDR act_b_bf16,
    uint32_t n_tok_a, uint32_t m_cap_a, uint32_t m_act_cap_a,
    uint32_t n_tok_b, uint32_t m_cap_b, uint32_t m_act_cap_b,
    uint32_t num_experts, uint32_t e_start, uint32_t e_end, uint32_t aic_cores,
    uint32_t reset_act_off_a, uint32_t reset_act_off_b, uint32_t rev_experts)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSyncBaseAddr(ffts_addr);
#if defined(__DAV_C220_CUBE__)
    (void)x_tok_a_bf16; (void)src_tok_a_i32; (void)x_tok_b_bf16; (void)src_tok_b_i32;
    (void)act_a_bf16; (void)act_b_bf16; (void)n_tok_a; (void)m_act_cap_a; (void)n_tok_b; (void)m_act_cap_b;
    ProduceIdxGmm1DualSrc(
        w13_nz, gl_a_i64, gl_b_i64, workspace, m_cap_a, m_cap_b,
        num_experts, e_start, e_end, aic_cores, reset_act_off_a, reset_act_off_b, rev_experts);
#elif defined(__DAV_C220_VEC__)
    (void)w13_nz;
    SwiGluGatherDualSrcEpilogue epilogue;
    epilogue.Run(
        x_tok_a_bf16, src_tok_a_i32, gl_a_i64,
        x_tok_b_bf16, src_tok_b_i32, gl_b_i64,
        workspace, act_a_bf16, act_b_bf16,
        n_tok_a, m_cap_a, m_act_cap_a, n_tok_b, m_cap_b, m_act_cap_b,
        num_experts, e_start, e_end, aic_cores, reset_act_off_a, reset_act_off_b, rev_experts);
#endif
}

extern "C" void launch_v60_gmm1_dualsrc_merged(V60_GMM1_DUALSRC_ARGS)
{
    v60_gmm1_dualsrc_merged_kernel<<<aic_cores, nullptr, stream>>>(
        ffts_addr,
        reinterpret_cast<uint8_t*>(const_cast<void*>(x_tok_a_bf16)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(src_tok_a_i32)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(gl_a_i64)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(x_tok_b_bf16)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(src_tok_b_i32)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(gl_b_i64)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(w13_nz)),
        reinterpret_cast<uint8_t*>(workspace),
        reinterpret_cast<uint8_t*>(act_a_bf16),
        reinterpret_cast<uint8_t*>(act_b_bf16),
        n_tok_a, m_cap_a, m_act_cap_a,
        n_tok_b, m_cap_b, m_act_cap_b,
        num_experts, e_start, e_end, aic_cores,
        reset_act_off_a, reset_act_off_b, rev_experts);
}

#endif // !V60_CPU_VERIFY_STUB
