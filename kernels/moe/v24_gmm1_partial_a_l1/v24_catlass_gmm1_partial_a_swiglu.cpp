// Weapon #16: Ordered Partial-A L1-Resident Index-Driven Streaming CATLASS GMM1 + Fused FP32 SwiGLU.
// Eliminates up to 2.52 GB/L (968 GB/vid/Die) of logical L2->L1 A panel re-reads across GMM1's 6 N-blocks
// while preserving STRICT ordered K=0..15 / L0_K=64 accumulation (0.000000 BIT-EXACT vs preload_ord!).
//
// Selectable Compile Modes (all in v24_gmm1_partial_a_l1.so):
//   V24_GMM1_MODE == 0 (K_L1=256) : launch_v24_gmm1_idx_preload_ord (MmadAtlasA2Preload<true, false> reference)
//   V24_GMM1_MODE == 1, R == 6    : launch_v24_gmm1_idx_part_a_6    (K_L1=128, 6 resident A panels, 384 KiB L1)
//   V24_GMM1_MODE == 1, R == 8    : launch_v24_gmm1_idx_part_a_8    (K_L1=128, 8 resident A panels, 448 KiB L1)
//   V24_GMM1_MODE == 1, R == 10   : launch_v24_gmm1_idx_part_a_10   (K_L1=128, 10 resident A panels, 512 KiB L1)

#include "v19_moe_index_gmm1_launch.h"
#include "kernel_operator.h"
#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"

#ifndef V24_GMM1_MODE
#define V24_GMM1_MODE 1
#endif
#ifndef V24_RESIDENT_K_PANELS
#define V24_RESIDENT_K_PANELS 8
#endif

#if V24_GMM1_MODE == 0
#include "catlass/gemm/block/block_mmad_preload.hpp"
#define V24_KERNEL_NAME v24_gmm1_idx_preload_ord_kernel
#define V24_LAUNCH_NAME launch_v24_gmm1_idx_preload_ord
#elif V24_GMM1_MODE == 1
#include "v24_block_mmad_partial_resident_a.hpp"
#if V24_RESIDENT_K_PANELS == 6
#define V24_KERNEL_NAME v24_gmm1_idx_part_a_6_kernel
#define V24_LAUNCH_NAME launch_v24_gmm1_idx_part_a_6
#elif V24_RESIDENT_K_PANELS == 8
#define V24_KERNEL_NAME v24_gmm1_idx_part_a_8_kernel
#define V24_LAUNCH_NAME launch_v24_gmm1_idx_part_a_8
#elif V24_RESIDENT_K_PANELS == 10
#define V24_KERNEL_NAME v24_gmm1_idx_part_a_10_kernel
#define V24_LAUNCH_NAME launch_v24_gmm1_idx_part_a_10
#else
#error "Unsupported V24_RESIDENT_K_PANELS (expected 6, 8, or 10)"
#endif
#else
#error "Unsupported V24_GMM1_MODE (expected 0 or 1)"
#endif

namespace {

using namespace AscendC;
using namespace v19_moe_idx;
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
__aicore__ inline void ProduceIdxGmm1(
    GM_ADDR w13_addr,
    GM_ADDR gl_addr,
    GM_ADDR work_addr,
    uint32_t m_cap,
    uint32_t num_experts,
    uint32_t e_start,
    uint32_t e_end,
    uint32_t aic_cores,
    uint32_t reset_act_off)
{
    const uint32_t core = GetBlockIdx();
    if (core >= aic_cores || e_start >= e_end || e_end > num_experts || num_experts > kMaxExperts) {
        return;
    }

    GlobalTensor<int64_t> gl_gm;
    gl_gm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(gl_addr), num_experts);
    for (uint32_t e = 0u; e < e_end; e += 4u) {
        DataCacheCleanAndInvalid<int64_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(gl_gm[e]);
    }
    int64_t counts[kMaxExperts];
    for (uint32_t e = 0u; e < e_end; ++e) {
        counts[e] = gl_gm.GetValue(e);
    }

    MoeGroupSchedule sched;
    sched.BuildFromCounts(counts, e_start, e_end, m_cap, reset_act_off);
    if (core >= sched.total_tiles) {
        return;
    }

    const uint32_t local_tiles = (sched.total_tiles - 1u - core) / aic_cores + 1u;

    using LA = Catlass::layout::RowMajor;
    using LB = Catlass::layout::zN;
    using LC = Catlass::layout::RowMajor;
    using A = Catlass::Gemm::GemmType<bfloat16_t, LA>;
    using B = Catlass::Gemm::GemmType<bfloat16_t, LB>;
    using C = Catlass::Gemm::GemmType<float, LC>;
    using L1 = Catlass::GemmShape<kM, kN, V19_MOE_K_L1>;
    using L0 = Catlass::GemmShape<kM, kN, 64>;
#if V24_GMM1_MODE == 0
    using Policy = Catlass::Gemm::MmadAtlasA2Preload<true, false>;
    using Block = Catlass::Gemm::Block::BlockMmad<Policy, L1, L0, A, B, C>;
#else
    using Block = V24Catlass::BlockMmadPartialResidentA<true, V24_RESIDENT_K_PANELS, Arch, L1, L0, A, B, C>;
#endif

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
        const uint32_t actual_m = MinU32(kM, sched.exp_cnt[cur_idx] - m_off);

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
            next_m = MinU32(kM, sched.exp_cnt[nidx] - nm_off);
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

#if V24_GMM1_MODE == 0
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
#else
            // Gate block (nb = 2*pair): isFirstNBlock=(pair==0), isLastNBlock=false, hasNextBlock=true
            mm(x_tile, x_layout, wa, w_layout, out_ring_gm[slot_off], ring_layout,
               x_tile, wb, actual, actual, is_first_block, (pair == 0u), false, true);
            is_first_block = false;

            // Up block (nb = 2*pair + 1): isFirstNBlock=false, isLastNBlock=(pair+1==kPairs)
            if (pair + 1u < kPairs) {
                const uint32_t nc = (pair + 1u) * kN;
                auto next_wa = w_gm[w_exp_off + static_cast<uint64_t>(w_layout.GetOffset(Catlass::MatrixCoord{0u, nc}))];
                mm(x_tile, x_layout, wb, w_layout, out_ring_gm[slot_off + kTileElems], ring_layout,
                   x_tile, next_wa, actual, actual, false, false, false, true);
            } else if (has_next_t) {
                const uint16_t next_in_slot = static_cast<uint16_t>((t + 1u) & 1u);
                CrossCoreWaitFlag(kInReady + next_in_slot);
                auto next_x_tile = in_ring_gm[static_cast<uint64_t>(next_in_slot) * kInSlotElems];
                auto next_wa = w_gm[next_w_exp_off + static_cast<uint64_t>(w_layout.GetOffset(Catlass::MatrixCoord{0u, 0u}))];
                const Catlass::GemmCoord next_actual{next_m, kN, kK1};
                mm(x_tile, x_layout, wb, w_layout, out_ring_gm[slot_off + kTileElems], ring_layout,
                   next_x_tile, next_wa, actual, next_actual, false, false, true, true);
            } else {
                mm(x_tile, x_layout, wb, w_layout, out_ring_gm[slot_off + kTileElems], ring_layout,
                   x_tile, wb, actual, actual, false, false, true, false);
            }
#endif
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
}
#endif

#if defined(__DAV_C220_VEC__)
class SwiGluGatherEpilogue {
    static constexpr uint32_t kGlBytes = kMaxExperts * sizeof(int64_t);
    static constexpr uint32_t kInBytes = 4u * kChunkSize * sizeof(float);
    static constexpr uint32_t kTmpBytes = kChunkSize * sizeof(float);
    static constexpr uint32_t kOutBytes = 2u * kChunkSize * sizeof(bfloat16_t);
    static constexpr uint32_t kIdxBytes = kVecRows * sizeof(int32_t);
    static constexpr uint32_t kGatherBytes = 2u * kGatherElems * sizeof(bfloat16_t);
    static constexpr uint32_t kUbBytes = kGlBytes + kInBytes + kTmpBytes + kOutBytes + kIdxBytes + kGatherBytes;
    static_assert(kUbBytes <= Arch::UB_SIZE, "SwiGluGatherEpilogue UB exceeds 192 KiB");

public:
    __aicore__ inline void Run(
        GM_ADDR x_tok_addr,
        GM_ADDR src_tok_addr,
        GM_ADDR gl_addr,
        GM_ADDR work_addr,
        GM_ADDR act_addr,
        uint32_t n_tok,
        uint32_t m_cap,
        uint32_t m_act_cap,
        uint32_t num_experts,
        uint32_t e_start,
        uint32_t e_end,
        uint32_t aic_cores,
        uint32_t reset_act_off)
    {
        const uint32_t sub_num = GetSubBlockNum();
        const uint32_t core = GetBlockIdx() / sub_num;
        const uint32_t lane = GetSubBlockIdx();
        if (core >= aic_cores || e_start >= e_end || e_end > num_experts || num_experts > kMaxExperts || n_tok == 0u) {
            return;
        }

        Init(x_tok_addr, src_tok_addr, gl_addr, work_addr, act_addr, core, aic_cores, num_experts);

        int64_t counts[kMaxExperts];
        const uint32_t aligned_e = (e_end + 3u) & ~3u;
        if (aligned_e <= num_experts) {
            auto gl_ub = gl_buf_.Get<int64_t>();
            DataCopy(gl_ub, gl_gm_, aligned_e);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID6);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID6);
            for (uint32_t e = 0u; e < e_end; ++e) {
                counts[e] = gl_ub.GetValue(e);
            }
        } else {
            for (uint32_t e = 0u; e < e_end; e += 4u) {
                DataCacheCleanAndInvalid<int64_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(gl_gm_[e]);
            }
            for (uint32_t e = 0u; e < e_end; ++e) {
                counts[e] = gl_gm_.GetValue(e);
            }
        }

        MoeGroupSchedule sched;
        sched.BuildFromCounts(counts, e_start, e_end, m_cap, reset_act_off);
        if (core >= sched.total_tiles) {
            DrainInitEvents();
            return;
        }

        const uint32_t local_tiles = (sched.total_tiles - 1u - core) / aic_cores + 1u;
        uint32_t gather_idx = 0u;

        if (local_tiles > 0u) {
            GatherTile(sched, gather_idx, core, 0u, lane, n_tok);
        }
        if (local_tiles > 1u) {
            GatherTile(sched, gather_idx, core + aic_cores, 1u, lane, n_tok);
        }

        uint32_t cur_idx = 0u;
        uint32_t ticket = 0u;
        for (uint32_t t = 0u; t < local_tiles; ++t) {
            const uint32_t g = core + t * aic_cores;
            cur_idx = sched.AdvanceExpertIdx(cur_idx, g);
            const uint32_t local_t = g - sched.exp_tile_off[cur_idx];
            const uint32_t m_off = local_t * kM;
            const uint32_t actual_m = MinU32(kM, sched.exp_cnt[cur_idx] - m_off);
            const uint64_t x_row = static_cast<uint64_t>(sched.exp_row_off[cur_idx]) + m_off;
            const uint64_t out_row = x_row - sched.act_base_row;

            const uint32_t lane_offset = lane * kVecRows;
            uint32_t local_rows =
                (actual_m > lane_offset) ? MinU32(actual_m - lane_offset, kVecRows) : 0u;
            const uint64_t row_lane = out_row + lane_offset;
            if (row_lane >= m_act_cap) {
                local_rows = 0u;
            } else if (row_lane + local_rows > m_act_cap) {
                local_rows = static_cast<uint32_t>(m_act_cap - row_lane);
            }

            for (uint32_t pair = 0u; pair < kPairs; ++pair, ++ticket) {
                const uint16_t out_slot = static_cast<uint16_t>(ticket & 1u);
                CrossCoreWaitFlag(kOutReady + out_slot);
                if (local_rows == 0u) {
                    CrossCoreSetFlag<kPeer, PIPE_MTE2>(kOutDone + out_slot);
                    continue;
                }
                ProcessPair(row_lane, pair, lane_offset, local_rows, out_slot);
            }

            if (t + 2u < local_tiles) {
                const uint16_t in_slot = static_cast<uint16_t>(t & 1u);
                CrossCoreWaitFlag(kInDone + in_slot);
                GatherTile(sched, gather_idx, core + (t + 2u) * aic_cores, in_slot, lane, n_tok);
            }
        }

        DrainInitEvents();
    }

private:
    __aicore__ inline void Init(
        GM_ADDR x_tok_addr, GM_ADDR src_tok_addr, GM_ADDR gl_addr, GM_ADDR work_addr, GM_ADDR act_addr,
        uint32_t core, uint32_t aic_cores, uint32_t num_experts)
    {
        const uint64_t out_ring_total_bytes = static_cast<uint64_t>(aic_cores) * kOutRingBytesPerCore;
        x_tok_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_tok_addr));
        src_tok_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(src_tok_addr));
        gl_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(gl_addr), num_experts);
        out_ring_gm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ float*>(work_addr) + static_cast<uint64_t>(core) * kOutRingElemsPerCore);
        in_ring_gm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(work_addr + out_ring_total_bytes) +
            static_cast<uint64_t>(core) * kInRingElemsPerCore);
        act_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(act_addr));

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

    __aicore__ inline void LoadGatherBatch(const uint32_t* tok_ids, uint32_t r_start, uint32_t cnt, uint32_t bank)
    {
        const event_t ev = (bank == 0u) ? EVENT_ID4 : EVENT_ID5;
        auto gbuf = gather_buf_.Get<bfloat16_t>()[bank * kGatherElems];
        WaitFlag<HardEvent::MTE3_MTE2>(ev);
        for (uint32_t j = 0u; j < cnt; ++j) {
            DataCopy(gbuf[j * kK1], x_tok_gm_[static_cast<uint64_t>(tok_ids[r_start + j]) * kK1], kK1);
        }
        SetFlag<HardEvent::MTE2_MTE3>(ev);
    }

    __aicore__ inline void GatherTile(
        const MoeGroupSchedule& sched, uint32_t& gather_idx, uint32_t g, uint16_t in_slot, uint32_t lane, uint32_t n_tok)
    {
        gather_idx = sched.AdvanceExpertIdx(gather_idx, g);
        const uint32_t local_t = g - sched.exp_tile_off[gather_idx];
        const uint32_t m_off = local_t * kM;
        const uint32_t actual_m = MinU32(kM, sched.exp_cnt[gather_idx] - m_off);
        const uint64_t x_row = static_cast<uint64_t>(sched.exp_row_off[gather_idx]) + m_off;

        const uint32_t lane_offset = lane * kVecRows;
        const uint32_t local_rows =
            (actual_m > lane_offset) ? MinU32(actual_m - lane_offset, kVecRows) : 0u;
        if (local_rows == 0u) {
            CrossCoreSetFlag<kPeer, PIPE_MTE3>(kInReady + in_slot);
            return;
        }

        auto idx_ub = idx_buf_.Get<int32_t>();
        DataCopyExtParams idx_p{1u, static_cast<uint32_t>(local_rows * sizeof(int32_t)), 0u, 0u, 0u};
        DataCopyPadExtParams<int32_t> idx_pad{};
        DataCopyPad(idx_ub, src_tok_gm_[x_row + lane_offset], idx_p, idx_pad);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID6);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID6);

        uint32_t tok_ids[kVecRows];
        for (uint32_t i = 0u; i < local_rows; ++i) {
            const int32_t tid = idx_ub.GetValue(i);
            tok_ids[i] = (tid >= 0 && static_cast<uint32_t>(tid) < n_tok) ? static_cast<uint32_t>(tid) : 0u;
        }
        SetFlag<HardEvent::S_MTE2>(EVENT_ID6);
        WaitFlag<HardEvent::S_MTE2>(EVENT_ID6);

        const uint64_t in_base =
            static_cast<uint64_t>(in_slot) * kInSlotElems + static_cast<uint64_t>(lane_offset) * kK1;

        const uint32_t first_cnt = MinU32(kGatherBatch, local_rows);
        LoadGatherBatch(tok_ids, 0u, first_cnt, 0u);

        uint32_t bi = 0u;
        for (uint32_t r = 0u; r < local_rows; r += kGatherBatch, ++bi) {
            const uint32_t bank = bi & 1u;
            const event_t ev = (bank == 0u) ? EVENT_ID4 : EVENT_ID5;
            const uint32_t cnt = MinU32(kGatherBatch, local_rows - r);

            if (r + kGatherBatch < local_rows) {
                const uint32_t next_cnt = MinU32(kGatherBatch, local_rows - (r + kGatherBatch));
                LoadGatherBatch(tok_ids, r + kGatherBatch, next_cnt, bank ^ 1u);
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
        uint64_t row_lane, uint32_t pair, uint32_t lane_offset, uint32_t local_rows, uint16_t out_slot)
    {
        auto t = tmp_buf_.Get<float>();
        const uint32_t base = static_cast<uint32_t>(out_slot) * 2u * kTileElems + lane_offset * kN;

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

            DataCopy(
                act_gm_[(row_lane + r) * kHidden + pair * kN],
                out_bf,
                DataCopyParams(
                    static_cast<uint16_t>(r_cnt),
                    static_cast<uint16_t>((kN * sizeof(bfloat16_t)) / 32u),
                    0u,
                    static_cast<uint16_t>(((kHidden - kN) * sizeof(bfloat16_t)) / 32u)));
            SetFlag<HardEvent::MTE3_V>(out_ev);
        }
    }

    TPipe pipe_;
    TBuf<QuePosition::VECCALC> gl_buf_, in_buf_, tmp_buf_, out_buf_, idx_buf_, gather_buf_;
    GlobalTensor<bfloat16_t> x_tok_gm_, in_ring_gm_, act_gm_;
    GlobalTensor<int32_t> src_tok_gm_;
    GlobalTensor<int64_t> gl_gm_;
    GlobalTensor<float> out_ring_gm_;
};
#endif

} // namespace

extern "C" __global__ __aicore__ void V24_KERNEL_NAME(
    uint64_t ffts_addr,
    GM_ADDR x_tok_bf16,
    GM_ADDR src_tok_i32,
    GM_ADDR w13_nz,
    GM_ADDR gl_i64,
    GM_ADDR workspace,
    GM_ADDR act_bf16,
    uint32_t n_tok,
    uint32_t m_cap,
    uint32_t m_act_cap,
    uint32_t num_experts,
    uint32_t e_start,
    uint32_t e_end,
    uint32_t aic_cores,
    uint32_t reset_act_off)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSyncBaseAddr(ffts_addr);
#if defined(__DAV_C220_CUBE__)
    (void)x_tok_bf16;
    (void)src_tok_i32;
    (void)act_bf16;
    (void)n_tok;
    (void)m_act_cap;
    ProduceIdxGmm1(w13_nz, gl_i64, workspace, m_cap, num_experts, e_start, e_end, aic_cores, reset_act_off);
#elif defined(__DAV_C220_VEC__)
    (void)w13_nz;
    SwiGluGatherEpilogue epilogue;
    epilogue.Run(
        x_tok_bf16, src_tok_i32, gl_i64, workspace, act_bf16,
        n_tok, m_cap, m_act_cap, num_experts, e_start, e_end, aic_cores, reset_act_off);
#endif
}

extern "C" void V24_LAUNCH_NAME(
    void* stream,
    uint64_t ffts_addr,
    const void* x_tok_bf16,
    const void* src_tok_i32,
    const void* w13_nz,
    const void* gl_i64,
    void* workspace,
    void* act_bf16,
    uint32_t n_tok,
    uint32_t m_cap,
    uint32_t m_act_cap,
    uint32_t num_experts,
    uint32_t e_start,
    uint32_t e_end,
    uint32_t aic_cores,
    uint32_t reset_act_off)
{
    V24_KERNEL_NAME<<<aic_cores, nullptr, stream>>>(
        ffts_addr,
        reinterpret_cast<uint8_t*>(const_cast<void*>(x_tok_bf16)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(src_tok_i32)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(w13_nz)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(gl_i64)),
        reinterpret_cast<uint8_t*>(workspace),
        reinterpret_cast<uint8_t*>(act_bf16),
        n_tok, m_cap, m_act_cap, num_experts, e_start, e_end, aic_cores, reset_act_off);
}
