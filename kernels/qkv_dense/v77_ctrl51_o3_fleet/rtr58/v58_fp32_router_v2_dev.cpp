// Weapon #58: Pure IEEE FP32 Router GEMM + EP=2 Gating TopK v2 (100% Bit-Exact to v20_fp32_router_gating!)
//
// Upgrades over v20_fp32_router_gating (`v20_k256`):
//   1. Contiguous M16-balanced core partitioning (`V58_M16_BAL=1`): cuts max per-core rows by up to 9.72% on
//      24 AIC Judge (1152 -> 1040 at N=24735; 1152 -> 1056 at N=24998) and 3.75% on 20 AIC (1280 -> 1232 at N=24607),
//      plus 4-row-quantized dual-lane split on narrow final tiles & contiguous L2-friendly memory access.
//   2. Fast vectorized log2-doubling initialization (`V58_FAST_INIT=1`): replaces 2,048 scalar UB writes for `ids`
//      and 16 sequential `bias` copies with 32 scalar writes + 6 vector `Adds` (~60 ns vs ~3 us!).
//   3. Larger CastTile batch (`V58_CAST_BATCH=3` vs 2): 33% fewer MTE2/Cast/MTE3 descriptors in 174.5 KiB <= 192 KiB UB.
//   4. Zero-pointer-chasing 64-bit pair-loaded Top-8 selection (`V58_SELECT_MODE=1` reg64 / `2` branchless rank8x8):
//      - Reuses the 4 already-loaded group top-2 pairs (only 20 total 64-bit UB loads vs 32 serial 32-bit loads).
//      - Exact tie-breaking (`va == vb` -> lower group `g_lo` wins) and exact left-to-right FP32 sum `p0+...+p7`.
//      - Non-finite inputs automatically fall back to exact sequential register merge.
//   5. Strict IEEE FP32 Cube GEMM (`MmadAtlasA2Pingpong<true>`, NO HF32), exact sigmoid, exact EP=2 interleave.

#include "v58_fp32_router_v2_launch.h"
#include "kernel_operator.h"
#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"

#include <cstring>

#ifndef V58_ROUTER_K_L1
#define V58_ROUTER_K_L1 256
#endif
#ifndef V58_M16_BAL
#define V58_M16_BAL 1
#endif
#ifndef V58_FAST_INIT
#define V58_FAST_INIT 1
#endif
#ifndef V58_CAST_BATCH
#define V58_CAST_BATCH 3
#endif
#ifndef V58_SELECT_MODE
#define V58_SELECT_MODE 1
#endif
#ifndef V58_KERNEL_TAG
#define V58_KERNEL_TAG k256_m16_reg64
#endif

#define V58_CAT2(a, b) a##b
#define V58_CAT(a, b) V58_CAT2(a, b)
#define V58_KERNEL_NAME V58_CAT(v58_router_kernel_, V58_KERNEL_TAG)
#define V58_LAUNCH_NAME V58_CAT(launch_v58_router_, V58_KERNEL_TAG)

namespace {

using namespace AscendC;
using namespace v58_rtr;
using Arch = Catlass::Arch::AtlasA2;

constexpr uint32_t kVecRows = kM / 2u;                 // max 64 rows per AIV lane
constexpr uint32_t kCastBatch = V58_CAST_BATCH;        // 2 or 3 rows/bank
constexpr uint32_t kCastElems = kCastBatch * kK;
constexpr uint32_t kGateChunk = 16u;                   // 16 rows per overlapped gating chunk
constexpr uint32_t kGateElems = kGateChunk * kN;       // 2048 floats (8 KiB)
constexpr uint32_t kGateOutWidth = kGateChunk * kTopK; // 128 elems per bank

constexpr uint8_t kPeer = 2u;
constexpr uint16_t kOutReady = 0u; // slots 0, 1
constexpr uint16_t kOutDone  = 2u; // slots 2, 3
constexpr uint16_t kInReady  = 4u; // slots 4, 5
constexpr uint16_t kInDone   = 6u; // slots 6, 7

static_assert(kSlots == 2u, "2-slot L2 rings required");
static_assert(kCastBatch == 2u || kCastBatch == 3u, "V58_CAST_BATCH must be 2 or 3");
static_assert(V58_SELECT_MODE >= 0 && V58_SELECT_MODE <= 2, "V58_SELECT_MODE must be 0, 1, or 2");
static_assert((kK * sizeof(bfloat16_t)) % 32u == 0u);
static_assert((kK * sizeof(float)) % 32u == 0u);
static_assert((kN * sizeof(float)) % 32u == 0u);
static_assert((kTopK * sizeof(int32_t)) % 32u == 0u);

__aicore__ inline uint32_t MinU32(uint32_t a, uint32_t b)
{
    return (a < b) ? a : b;
}

__aicore__ inline float BitsToF32(uint32_t bits)
{
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

__aicore__ inline bool IsFiniteF32Bits(uint32_t bits)
{
    return (bits & 0x7f800000u) != 0x7f800000u;
}

struct CorePlan {
    uint32_t core_begin;
    uint32_t core_end;
    uint32_t local_tiles;
};

__aicore__ inline CorePlan MakeCorePlan(uint32_t core, uint32_t n_rows, uint32_t aic_cores)
{
    CorePlan p{0u, 0u, 0u};
    if (core >= aic_cores || n_rows == 0u) {
        return p;
    }
#if V58_M16_BAL
    const uint32_t units16 = (n_rows + 15u) / 16u;
    const uint32_t u0 = (core * units16) / aic_cores;
    const uint32_t u1 = ((core + 1u) * units16) / aic_cores;
    p.core_begin = u0 * 16u;
    p.core_end = MinU32(n_rows, u1 * 16u);
    if (p.core_end > p.core_begin) {
        const uint32_t core_rows = p.core_end - p.core_begin;
        p.local_tiles = (core_rows + kM - 1u) / kM;
    }
#else
    const uint32_t total_tiles = (n_rows + kM - 1u) / kM;
    if (core < total_tiles) {
        p.core_begin = 0u;
        p.core_end = n_rows;
        p.local_tiles = (total_tiles - 1u - core) / aic_cores + 1u;
    }
#endif
    return p;
}

struct TileSpan {
    uint32_t row_base;
    uint32_t actual_m;
    uint32_t lane_off;
    uint32_t local_rows;
};

__aicore__ inline TileSpan MakeTileSpan(
    const CorePlan& plan, uint32_t core, uint32_t t, uint32_t lane, uint32_t n_rows, uint32_t aic_cores)
{
    TileSpan ts{0u, 0u, 0u, 0u};
#if V58_M16_BAL
    (void)core;
    (void)n_rows;
    (void)aic_cores;
    ts.row_base = plan.core_begin + t * kM;
    ts.actual_m = MinU32(kM, plan.core_end - ts.row_base);
    // 4-row-quantized balanced dual-lane split (exact 64/64 on full tiles, balanced on M16 tails!)
    uint32_t lane0_rows = ((ts.actual_m + 1u) / 2u + 3u) & ~3u;
    if (lane0_rows > kVecRows) {
        lane0_rows = kVecRows;
    }
    if (lane0_rows > ts.actual_m) {
        lane0_rows = ts.actual_m;
    }
    if (lane == 0u) {
        ts.lane_off = 0u;
        ts.local_rows = lane0_rows;
    } else {
        ts.lane_off = lane0_rows;
        ts.local_rows = (ts.actual_m > lane0_rows) ? (ts.actual_m - lane0_rows) : 0u;
    }
#else
    (void)plan;
    const uint32_t g = core + t * aic_cores;
    ts.row_base = g * kM;
    ts.actual_m = MinU32(kM, n_rows - ts.row_base);
    ts.lane_off = lane * kVecRows;
    ts.local_rows = (ts.actual_m > ts.lane_off) ? MinU32(ts.actual_m - ts.lane_off, kVecRows) : 0u;
#endif
    return ts;
}

#if defined(__DAV_C220_CUBE__)
__aicore__ inline void ProduceRouterFp32(
    GM_ADDR w_f32_addr,
    GM_ADDR work_addr,
    uint32_t n_rows,
    uint32_t aic_cores)
{
    const uint32_t core = GetBlockIdx();
    const CorePlan plan = MakeCorePlan(core, n_rows, aic_cores);
    if (plan.local_tiles == 0u) {
        return;
    }

#if defined(V77_USE_CTRL51) && V77_USE_CTRL51
    AscendC::SetMMLayoutTransform(true);
#endif

    using LA = Catlass::layout::RowMajor;
    using LB = Catlass::layout::ColumnMajor;
    using LC = Catlass::layout::RowMajor;
    using A = Catlass::Gemm::GemmType<float, LA>;
    using B = Catlass::Gemm::GemmType<float, LB>;
    using C = Catlass::Gemm::GemmType<float, LC>;
    using L1 = Catlass::GemmShape<kM, kN, V58_ROUTER_K_L1>;
    using L0 = Catlass::GemmShape<kM, kN, 64>;
    using Policy = Catlass::Gemm::MmadAtlasA2Pingpong<true>;
    using Block = Catlass::Gemm::Block::BlockMmad<Policy, L1, L0, A, B, C>;

    Catlass::Arch::Resource<Arch> resource;
    Block mm(resource);

    const uint64_t out_ring_total_bytes = static_cast<uint64_t>(aic_cores) * kOutRingBytesPerCore;
    GlobalTensor<float> w_gm, out_ring_gm, in_ring_gm;
    w_gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(w_f32_addr), static_cast<uint64_t>(kN) * kK);
    out_ring_gm.SetGlobalBuffer(
        reinterpret_cast<__gm__ float*>(work_addr) + static_cast<uint64_t>(core) * kOutRingElemsPerCore,
        kOutRingElemsPerCore);
    in_ring_gm.SetGlobalBuffer(
        reinterpret_cast<__gm__ float*>(work_addr + out_ring_total_bytes) +
            static_cast<uint64_t>(core) * kInRingElemsPerCore,
        kInRingElemsPerCore);

    const LB w_layout{kK, kN};
    const LC ring_layout{kM, kN};

    for (uint32_t t = 0u; t < plan.local_tiles; ++t) {
        const TileSpan ts = MakeTileSpan(plan, core, t, 0u, n_rows, aic_cores);
        const uint16_t slot = static_cast<uint16_t>(t & 1u);

        CrossCoreWaitFlag(kInReady + slot);
        if (t >= kSlots) {
            CrossCoreWaitFlag(kOutDone + slot);
        }

        const LA x_layout{ts.actual_m, kK};
        const Catlass::GemmCoord actual{ts.actual_m, kN, kK};
        auto x_tile = in_ring_gm[static_cast<uint64_t>(slot) * kInSlotElems];
        auto c_tile = out_ring_gm[static_cast<uint64_t>(slot) * kOutSlotElems];

        mm(x_tile, x_layout, w_gm, w_layout, c_tile, ring_layout, actual);

        if (t + kSlots < plan.local_tiles) {
            CrossCoreSetFlag<kPeer, PIPE_FIX>(kInDone + slot);
        }
        CrossCoreSetFlag<kPeer, PIPE_FIX>(kOutReady + slot);
    }

    const uint32_t start_drain = (plan.local_tiles > kSlots) ? (plan.local_tiles - kSlots) : 0u;
    for (uint32_t tk = start_drain; tk < plan.local_tiles; ++tk) {
        CrossCoreWaitFlag(kOutDone + static_cast<uint16_t>(tk & 1u));
    }
    PipeBarrier<PIPE_ALL>();
#if defined(V77_USE_CTRL51) && V77_USE_CTRL51
    AscendC::SetMMLayoutTransform(false);
#endif
}
#endif

#if defined(__DAV_C220_VEC__)
class RouterCastAndGatingVecV58 {
    // Disjoint TBuf layout: 150,528 B (batch=2) or 175,104 B (batch=3) <= 196,608 B AtlasA2 UB!
    static constexpr uint32_t kBiasBytes      = kN * sizeof(float);                         //     512 B
    static constexpr uint32_t kBiasRepBytes   = kGateElems * sizeof(float);                 //   8,192 B
    static constexpr uint32_t kOnesBytes      = kGateElems * sizeof(float);                 //   8,192 B
    static constexpr uint32_t kIdsBytes       = kGateElems * sizeof(uint32_t);              //   8,192 B
    static constexpr uint32_t kKeysBytes      = kGateElems * sizeof(float);                 //   8,192 B
    static constexpr uint32_t kGateInBytes    = 2u * kGateElems * sizeof(float);            //  16,384 B
    static constexpr uint32_t kProbBytes      = 2u * kGateElems * sizeof(float);            //  16,384 B
    static constexpr uint32_t kListsBytes     = 2u * (2u * kGateElems) * sizeof(float);     //  32,768 B
    static constexpr uint32_t kOutIBytes      = 2u * kGateOutWidth * sizeof(int32_t);       //   1,024 B
    static constexpr uint32_t kOutWBytes      = 2u * kGateOutWidth * sizeof(float);         //   1,024 B
    static constexpr uint32_t kOutBBytes      = 2u * kGateOutWidth * sizeof(bfloat16_t);    //     512 B
    static constexpr uint32_t kCastBfBytes    = 2u * kCastElems * sizeof(bfloat16_t);       // 16K or 24K
    static constexpr uint32_t kCastFpBytes    = 2u * kCastElems * sizeof(float);            // 32K or 48K
    static constexpr uint32_t kTotalUbBytes =
        kBiasBytes + kBiasRepBytes + kOnesBytes + kIdsBytes + kKeysBytes +
        kGateInBytes + kProbBytes + kListsBytes + kOutIBytes + kOutWBytes + kOutBBytes +
        kCastBfBytes + kCastFpBytes;
    static_assert(kTotalUbBytes <= Arch::UB_SIZE, "RouterCastAndGatingVecV58 UB exceeds 192 KiB");

public:
    __aicore__ inline void Run(
        GM_ADDR x_bf16_addr,
        GM_ADDR bias_f32_addr,
        GM_ADDR work_addr,
        GM_ADDR idx_out_addr,
        GM_ADDR sc_out_addr,
        uint32_t n_rows,
        float route_scale,
        uint32_t ep2_interleave,
        uint32_t aic_cores)
    {
        const uint32_t sub_num = GetSubBlockNum();
        const uint32_t core = GetBlockIdx() / sub_num;
        const uint32_t lane = GetSubBlockIdx();
        const CorePlan plan = MakeCorePlan(core, n_rows, aic_cores);
        if (plan.local_tiles == 0u) {
            return;
        }

        Init(x_bf16_addr, bias_f32_addr, work_addr, idx_out_addr, sc_out_addr, core, aic_cores, n_rows);

        const bool interleave = (ep2_interleave != 0u);

        if (plan.local_tiles > 0u) {
            CastTile(MakeTileSpan(plan, core, 0u, lane, n_rows, aic_cores), 0u);
        }
        if (plan.local_tiles > 1u) {
            CastTile(MakeTileSpan(plan, core, 1u, lane, n_rows, aic_cores), 1u);
        }

        for (uint32_t t = 0u; t < plan.local_tiles; ++t) {
            const uint16_t slot = static_cast<uint16_t>(t & 1u);

            if (t + kSlots < plan.local_tiles) {
                CrossCoreWaitFlag(kInDone + slot);
                CastTile(MakeTileSpan(plan, core, t + kSlots, lane, n_rows, aic_cores), slot);
            }

            GateTile(MakeTileSpan(plan, core, t, lane, n_rows, aic_cores), slot, route_scale, interleave);
        }

        DrainInitEvents();
    }

private:
    __aicore__ inline void Init(
        GM_ADDR x_bf16_addr,
        GM_ADDR bias_f32_addr,
        GM_ADDR work_addr,
        GM_ADDR idx_out_addr,
        GM_ADDR sc_out_addr,
        uint32_t core,
        uint32_t aic_cores,
        uint32_t n_rows)
    {
        const uint64_t out_ring_total_bytes = static_cast<uint64_t>(aic_cores) * kOutRingBytesPerCore;
        x_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_bf16_addr), static_cast<uint64_t>(n_rows) * kK);
        bias_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bias_f32_addr), kN);
        out_ring_gm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ float*>(work_addr) + static_cast<uint64_t>(core) * kOutRingElemsPerCore,
            kOutRingElemsPerCore);
        in_ring_gm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ float*>(work_addr + out_ring_total_bytes) +
                static_cast<uint64_t>(core) * kInRingElemsPerCore,
            kInRingElemsPerCore);
        idx_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(idx_out_addr), static_cast<uint64_t>(n_rows) * kTopK);
        sc_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(sc_out_addr), static_cast<uint64_t>(n_rows) * kTopK);

        pipe_.InitBuffer(bias_buf_, kBiasBytes);
        pipe_.InitBuffer(bias_rep_buf_, kBiasRepBytes);
        pipe_.InitBuffer(ones_buf_, kOnesBytes);
        pipe_.InitBuffer(ids_buf_, kIdsBytes);
        pipe_.InitBuffer(keys_buf_, kKeysBytes);
        pipe_.InitBuffer(gate_in_buf_, kGateInBytes);
        pipe_.InitBuffer(prob_buf_, kProbBytes);
        pipe_.InitBuffer(lists_buf_, kListsBytes);
        pipe_.InitBuffer(out_i_buf_, kOutIBytes);
        pipe_.InitBuffer(out_w_buf_, kOutWBytes);
        pipe_.InitBuffer(out_b_buf_, kOutBBytes);
        pipe_.InitBuffer(cast_bf_buf_, kCastBfBytes);
        pipe_.InitBuffer(cast_fp_buf_, kCastFpBytes);

        auto bias_ub = bias_buf_.Get<float>();
        auto bias_rep_ub = bias_rep_buf_.Get<float>();
        auto ones_ub = ones_buf_.Get<float>();
        auto ids_ub = ids_buf_.Get<uint32_t>();

        DataCopy(bias_ub, bias_gm_, kN);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID7);

        Duplicate(ones_ub, 1.0f, kGateElems);
#if V58_FAST_INIT
        // 32 scalar writes + vectorized log2-doubling (64x fewer PIPE_S writes than 2,048!)
        for (uint32_t i = 0u; i < 32u; ++i) {
            ids_ub.SetValue(i, i);
        }
        SetFlag<HardEvent::S_V>(EVENT_ID7);
        WaitFlag<HardEvent::S_V>(EVENT_ID7);
        auto ids_i32 = ids_ub.ReinterpretCast<int32_t>();
        Adds(ids_i32[32], ids_i32[0], static_cast<int32_t>(32), 32u);
        PipeBarrier<PIPE_V>();
        Adds(ids_i32[64], ids_i32[0], static_cast<int32_t>(64), 64u);
        PipeBarrier<PIPE_V>();
        Adds(ids_i32[128], ids_i32[0], static_cast<int32_t>(0), 128u);
        PipeBarrier<PIPE_V>();
        Adds(ids_i32[256], ids_i32[0], static_cast<int32_t>(0), 256u);
        PipeBarrier<PIPE_V>();
        Adds(ids_i32[512], ids_i32[0], static_cast<int32_t>(0), 512u);
        PipeBarrier<PIPE_V>();
        Adds(ids_i32[1024], ids_i32[0], static_cast<int32_t>(0), 1024u);
        PipeBarrier<PIPE_V>();

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID7);
        Adds(bias_rep_ub[0], bias_ub, 0.0f, 128u);
        PipeBarrier<PIPE_V>();
        Adds(bias_rep_ub[128], bias_rep_ub[0], 0.0f, 128u);
        PipeBarrier<PIPE_V>();
        Adds(bias_rep_ub[256], bias_rep_ub[0], 0.0f, 256u);
        PipeBarrier<PIPE_V>();
        Adds(bias_rep_ub[512], bias_rep_ub[0], 0.0f, 512u);
        PipeBarrier<PIPE_V>();
        Adds(bias_rep_ub[1024], bias_rep_ub[0], 0.0f, 1024u);
        PipeBarrier<PIPE_V>();
#else
        for (uint32_t i = 0u; i < kGateElems; ++i) {
            ids_ub.SetValue(i, i & 127u);
        }
        SetFlag<HardEvent::S_V>(EVENT_ID7);
        WaitFlag<HardEvent::S_V>(EVENT_ID7);

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID7);
        for (uint32_t j = 0u; j < kGateChunk; ++j) {
            Adds(bias_rep_ub[j * kN], bias_ub, 0.0f, kN);
        }
        PipeBarrier<PIPE_V>();
#endif

        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        SetFlag<HardEvent::S_V>(EVENT_ID1);
        SetFlag<HardEvent::V_S>(EVENT_ID2);
        SetFlag<HardEvent::V_S>(EVENT_ID3);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);

        SetFlag<HardEvent::V_MTE2>(EVENT_ID4);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID5);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID4);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID5);
    }

    __aicore__ inline void DrainInitEvents()
    {
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID1);
        WaitFlag<HardEvent::V_S>(EVENT_ID2);
        WaitFlag<HardEvent::V_S>(EVENT_ID3);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID4);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID5);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void LoadCastBatch(uint64_t x_row_start, uint32_t cnt, uint32_t bank)
    {
        const event_t ev = (bank == 0u) ? EVENT_ID4 : EVENT_ID5;
        auto bf_ub = cast_bf_buf_.Get<bfloat16_t>()[bank * kCastElems];
        WaitFlag<HardEvent::V_MTE2>(ev);
        DataCopy(bf_ub, x_gm_[x_row_start * kK], cnt * kK);
        SetFlag<HardEvent::MTE2_V>(ev);
    }

    __aicore__ inline void CastTile(const TileSpan& ts, uint16_t in_slot)
    {
        if (ts.local_rows == 0u) {
            CrossCoreSetFlag<kPeer, PIPE_MTE3>(kInReady + in_slot);
            return;
        }

        const uint64_t x_lane_row = static_cast<uint64_t>(ts.row_base) + ts.lane_off;
        const uint64_t in_base =
            static_cast<uint64_t>(in_slot) * kInSlotElems + static_cast<uint64_t>(ts.lane_off) * kK;

        const uint32_t first_cnt = MinU32(kCastBatch, ts.local_rows);
        LoadCastBatch(x_lane_row, first_cnt, 0u);

        uint32_t bi = 0u;
        for (uint32_t r = 0u; r < ts.local_rows; r += kCastBatch, ++bi) {
            const uint32_t bank = bi & 1u;
            const event_t ev = (bank == 0u) ? EVENT_ID4 : EVENT_ID5;
            const uint32_t cnt = MinU32(kCastBatch, ts.local_rows - r);
            const uint32_t elems = cnt * kK;

            if (r + kCastBatch < ts.local_rows) {
                const uint32_t next_cnt = MinU32(kCastBatch, ts.local_rows - (r + kCastBatch));
                LoadCastBatch(x_lane_row + r + kCastBatch, next_cnt, bank ^ 1u);
            }

            auto bf_ub = cast_bf_buf_.Get<bfloat16_t>()[bank * kCastElems];
            auto fp_ub = cast_fp_buf_.Get<float>()[bank * kCastElems];
            WaitFlag<HardEvent::MTE2_V>(ev);
            WaitFlag<HardEvent::MTE3_V>(ev);
            Cast(fp_ub, bf_ub, RoundMode::CAST_NONE, elems);
            SetFlag<HardEvent::V_MTE2>(ev);
            SetFlag<HardEvent::V_MTE3>(ev);

            WaitFlag<HardEvent::V_MTE3>(ev);
            DataCopy(in_ring_gm_[in_base + static_cast<uint64_t>(r) * kK], fp_ub, elems);
            SetFlag<HardEvent::MTE3_V>(ev);
        }

        CrossCoreSetFlag<kPeer, PIPE_MTE3>(kInReady + in_slot);
    }

    __aicore__ inline void SelectRow(
        LocalTensor<float> sorted,
        LocalTensor<float> prob,
        LocalTensor<int32_t> idx_dst,
        LocalTensor<float> w_dst,
        float scale,
        bool interleave)
    {
#if V58_SELECT_MODE == 0
        // Original v20 scalar reference path (for A/B control)
        int32_t best = 0;
        int32_t second = 1;
        float first_score = sorted.GetValue(0) + sorted.GetValue(2);
        float second_score = sorted.GetValue(64) + sorted.GetValue(66);
        if (second_score > first_score) {
            best = 1; second = 0;
            const float tmp = first_score; first_score = second_score; second_score = tmp;
        }
        const float s2 = sorted.GetValue(128) + sorted.GetValue(130);
        if (s2 > first_score) {
            second = best; second_score = first_score; best = 2; first_score = s2;
        } else if (s2 > second_score) {
            second_score = s2; second = 2;
        }
        const float s3 = sorted.GetValue(192) + sorted.GetValue(194);
        if (s3 > first_score) {
            second = best; best = 3;
        } else if (s3 > second_score) {
            second = 3;
        }
        const int32_t g_lo = (best < second) ? best : second;
        const int32_t g_hi = (best + second) - g_lo;
        int32_t a = 64 * g_lo;
        int32_t b = 64 * g_hi;
        auto ids = sorted.ReinterpretCast<uint32_t>();
        float va = sorted.GetValue(a);
        float vb = sorted.GetValue(b);
        float total = 0.0f;
        float chosen[8];
        for (int32_t j = 0; j < 8; ++j) {
            const bool take_b = (vb > va);
            const int32_t pos = take_b ? b : a;
            const int32_t e = static_cast<int32_t>(ids.GetValue(pos + 1) & 127u);
            if (take_b) {
                b += 2;
                if (j < 7) vb = sorted.GetValue(b);
            } else {
                a += 2;
                if (j < 7) va = sorted.GetValue(a);
            }
            const int32_t mapped = interleave ? (((e & 1) << 6) | (e >> 1)) : e;
            idx_dst.SetValue(j, mapped);
            const float p = prob.GetValue(e);
            chosen[j] = p;
            total += p;
        }
        const float inv = scale / (total + 1e-20f);
        for (int32_t j = 0; j < 8; ++j) {
            w_dst.SetValue(j, chosen[j] * inv);
        }
#else
        // 64-bit packed Proposal loads: Sort32 writes [float score (lo32), uint32_t id (hi32)] per 8-byte pair.
        auto pairs = sorted.ReinterpretCast<uint64_t>();
        uint64_t g0p[4], g1p[4];
        g0p[0] = pairs.GetValue(0);  g1p[0] = pairs.GetValue(1);
        g0p[1] = pairs.GetValue(32); g1p[1] = pairs.GetValue(33);
        g0p[2] = pairs.GetValue(64); g1p[2] = pairs.GetValue(65);
        g0p[3] = pairs.GetValue(96); g1p[3] = pairs.GetValue(97);

        const float sc0 = BitsToF32(static_cast<uint32_t>(g0p[0])) + BitsToF32(static_cast<uint32_t>(g1p[0]));
        const float sc1 = BitsToF32(static_cast<uint32_t>(g0p[1])) + BitsToF32(static_cast<uint32_t>(g1p[1]));
        const float sc2 = BitsToF32(static_cast<uint32_t>(g0p[2])) + BitsToF32(static_cast<uint32_t>(g1p[2]));
        const float sc3 = BitsToF32(static_cast<uint32_t>(g0p[3])) + BitsToF32(static_cast<uint32_t>(g1p[3]));

        int32_t best = 0;
        int32_t second = 1;
        float first_score = sc0;
        float second_score = sc1;
        if (sc1 > sc0) {
            best = 1; second = 0; first_score = sc1; second_score = sc0;
        }
        if (sc2 > first_score) {
            second = best; second_score = first_score; best = 2; first_score = sc2;
        } else if (sc2 > second_score) {
            second_score = sc2; second = 2;
        }
        if (sc3 > first_score) {
            second = best; best = 3;
        } else if (sc3 > second_score) {
            second = 3;
        }

        const int32_t g_lo = (best < second) ? best : second;
        const int32_t g_hi = (best + second) - g_lo;
        const int32_t pa_base = 32 * g_lo;
        const int32_t pb_base = 32 * g_hi;

        // Reuse the 2 already-loaded pairs per group + issue the remaining 6 contiguous 64b loads back-to-back!
        uint64_t pa[8], pb[8];
        pa[0] = g0p[g_lo]; pa[1] = g1p[g_lo];
        pb[0] = g0p[g_hi]; pb[1] = g1p[g_hi];
        pa[2] = pairs.GetValue(pa_base + 2); pb[2] = pairs.GetValue(pb_base + 2);
        pa[3] = pairs.GetValue(pa_base + 3); pb[3] = pairs.GetValue(pb_base + 3);
        pa[4] = pairs.GetValue(pa_base + 4); pb[4] = pairs.GetValue(pb_base + 4);
        pa[5] = pairs.GetValue(pa_base + 5); pb[5] = pairs.GetValue(pb_base + 5);
        pa[6] = pairs.GetValue(pa_base + 6); pb[6] = pairs.GetValue(pb_base + 6);
        pa[7] = pairs.GetValue(pa_base + 7); pb[7] = pairs.GetValue(pb_base + 7);

        float va[8], vb[8];
        int32_t ea[8], eb[8];
#if V58_SELECT_MODE == 2
        bool all_finite = true;
#endif
        for (int32_t k = 0; k < 8; ++k) {
            const uint32_t ba = static_cast<uint32_t>(pa[k]);
            const uint32_t bb = static_cast<uint32_t>(pb[k]);
            va[k] = BitsToF32(ba);
            vb[k] = BitsToF32(bb);
            ea[k] = static_cast<int32_t>((pa[k] >> 32) & 127ULL);
            eb[k] = static_cast<int32_t>((pb[k] >> 32) & 127ULL);
#if V58_SELECT_MODE == 2
            if (!IsFiniteF32Bits(ba) || !IsFiniteF32Bits(bb)) {
                all_finite = false;
            }
#endif
        }

        int32_t top_e[8];
#if V58_SELECT_MODE == 2
        if (all_finite) {
            // Exact branchless rank-based Top-8 merge of two sorted 8-element descending lists
            // (strict tie-break: lower group A wins whenever va[i] == vb[j]).
            for (int32_t i = 0; i < 8; ++i) {
                const float vi = va[i];
                int32_t rk = i;
                rk += static_cast<int32_t>(vb[0] > vi);
                rk += static_cast<int32_t>(vb[1] > vi);
                rk += static_cast<int32_t>(vb[2] > vi);
                rk += static_cast<int32_t>(vb[3] > vi);
                rk += static_cast<int32_t>(vb[4] > vi);
                rk += static_cast<int32_t>(vb[5] > vi);
                rk += static_cast<int32_t>(vb[6] > vi);
                rk += static_cast<int32_t>(vb[7] > vi);
                if (rk < 8) {
                    top_e[rk] = ea[i];
                }
            }
            for (int32_t j = 0; j < 8; ++j) {
                const float vj = vb[j];
                int32_t rk = j;
                rk += static_cast<int32_t>(va[0] >= vj);
                rk += static_cast<int32_t>(va[1] >= vj);
                rk += static_cast<int32_t>(va[2] >= vj);
                rk += static_cast<int32_t>(va[3] >= vj);
                rk += static_cast<int32_t>(va[4] >= vj);
                rk += static_cast<int32_t>(va[5] >= vj);
                rk += static_cast<int32_t>(va[6] >= vj);
                rk += static_cast<int32_t>(va[7] >= vj);
                if (rk < 8) {
                    top_e[rk] = eb[j];
                }
            }
        } else
#endif
        {
            // Zero-UB-load register merge (exact tie-break & NaN-safe fallback)
            int32_t ia = 0;
            int32_t ib = 0;
            for (int32_t k = 0; k < 8; ++k) {
                const bool take_b = (vb[ib] > va[ia]);
                top_e[k] = take_b ? eb[ib] : ea[ia];
                ib += static_cast<int32_t>(take_b);
                ia += static_cast<int32_t>(!take_b);
            }
        }

        // Back-to-back independent prob loads + exact left-to-right FP32 sum order!
        const float p0 = prob.GetValue(top_e[0]);
        const float p1 = prob.GetValue(top_e[1]);
        const float p2 = prob.GetValue(top_e[2]);
        const float p3 = prob.GetValue(top_e[3]);
        const float p4 = prob.GetValue(top_e[4]);
        const float p5 = prob.GetValue(top_e[5]);
        const float p6 = prob.GetValue(top_e[6]);
        const float p7 = prob.GetValue(top_e[7]);

        float total = 0.0f;
        total += p0; total += p1; total += p2; total += p3;
        total += p4; total += p5; total += p6; total += p7;
        const float inv = scale / (total + 1e-20f);

        for (int32_t k = 0; k < 8; ++k) {
            const int32_t e = top_e[k];
            idx_dst.SetValue(k, interleave ? (((e & 1) << 6) | (e >> 1)) : e);
        }
        w_dst.SetValue(0, p0 * inv);
        w_dst.SetValue(1, p1 * inv);
        w_dst.SetValue(2, p2 * inv);
        w_dst.SetValue(3, p3 * inv);
        w_dst.SetValue(4, p4 * inv);
        w_dst.SetValue(5, p5 * inv);
        w_dst.SetValue(6, p6 * inv);
        w_dst.SetValue(7, p7 * inv);
#endif
    }

    __aicore__ inline void StoreProbs(GlobalTensor<bfloat16_t> dst, LocalTensor<bfloat16_t> src, uint32_t rows)
    {
        if ((rows & 1u) != 0u) {
            DataCopyExtParams p{1u, static_cast<uint32_t>(16u * rows), 0u, 0u, 0u};
            DataCopyPad(dst, src, p);
        } else {
            DataCopy(dst, src, rows * kTopK);
        }
    }

    __aicore__ inline void LaunchGateVecSort(
        uint32_t ring_base,
        uint32_t r_off,
        uint32_t r_cnt,
        uint32_t bank,
        bool is_last_chunk,
        uint16_t out_slot)
    {
        const event_t ev = (bank == 0u) ? EVENT_ID0 : EVENT_ID1;
        const uint32_t elems = r_cnt * kN;

        auto inp_b = gate_in_buf_.Get<float>()[bank * kGateElems];
        auto prob_b = prob_buf_.Get<float>()[bank * kGateElems];
        auto lists_b = lists_buf_.Get<float>()[bank * (2u * kGateElems)];
        auto ones_ub = ones_buf_.Get<float>();
        auto bias_rep_ub = bias_rep_buf_.Get<float>();
        auto ids_ub = ids_buf_.Get<uint32_t>();
        auto keys_ub = keys_buf_.Get<float>();

        WaitFlag<HardEvent::V_MTE2>(ev);
        DataCopy(inp_b, out_ring_gm_[ring_base + r_off * kN], elems);
        if (is_last_chunk) {
            CrossCoreSetFlag<kPeer, PIPE_MTE2>(kOutDone + out_slot);
        }
        SetFlag<HardEvent::MTE2_V>(ev);

        WaitFlag<HardEvent::MTE2_V>(ev);
        WaitFlag<HardEvent::S_V>(ev);
        Muls(prob_b, inp_b, -1.0f, elems);
        PipeBarrier<PIPE_V>();
        Exp(prob_b, prob_b, elems);
        PipeBarrier<PIPE_V>();
        Adds(prob_b, prob_b, 1.0f, elems);
        PipeBarrier<PIPE_V>();
        Div(prob_b, ones_ub, prob_b, elems);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(ev);

        Add(keys_ub, prob_b, bias_rep_ub, elems);
        PipeBarrier<PIPE_V>();
        Sort32(lists_b, keys_ub, ids_ub, r_cnt * 4u);
        SetFlag<HardEvent::V_S>(ev);
    }

    __aicore__ inline void GateTile(const TileSpan& ts, uint16_t out_slot, float route_scale, bool interleave)
    {
        CrossCoreWaitFlag(kOutReady + out_slot);

        if (ts.local_rows == 0u) {
            CrossCoreSetFlag<kPeer, PIPE_MTE2>(kOutDone + out_slot);
            return;
        }

        const uint32_t ring_base = static_cast<uint32_t>(out_slot) * kOutSlotElems + ts.lane_off * kN;
        const uint64_t row_lane = static_cast<uint64_t>(ts.row_base) + ts.lane_off;
        const uint32_t n_chunks = (ts.local_rows + kGateChunk - 1u) / kGateChunk;

        const uint32_t c0_rows = MinU32(kGateChunk, ts.local_rows);
        LaunchGateVecSort(ring_base, 0u, c0_rows, 0u, (n_chunks == 1u), out_slot);

        for (uint32_t ci = 0u; ci < n_chunks; ++ci) {
            const uint32_t bank = ci & 1u;
            const event_t ev = (bank == 0u) ? EVENT_ID0 : EVENT_ID1;
            const event_t ev_w = (bank == 0u) ? EVENT_ID2 : EVENT_ID3;
            const uint32_t r = ci * kGateChunk;
            const uint32_t r_cnt = MinU32(kGateChunk, ts.local_rows - r);

            if (ci + 1u < n_chunks) {
                const uint32_t nr = (ci + 1u) * kGateChunk;
                const uint32_t nr_cnt = MinU32(kGateChunk, ts.local_rows - nr);
                LaunchGateVecSort(ring_base, nr, nr_cnt, bank ^ 1u, (ci + 2u == n_chunks), out_slot);
            }

            auto prob_b = prob_buf_.Get<float>()[bank * kGateElems];
            auto lists_b = lists_buf_.Get<float>()[bank * (2u * kGateElems)];
            auto out_i_b = out_i_buf_.Get<int32_t>()[bank * kGateOutWidth];
            auto out_w_b = out_w_buf_.Get<float>()[bank * kGateOutWidth];
            auto out_b_b = out_b_buf_.Get<bfloat16_t>()[bank * kGateOutWidth];

            WaitFlag<HardEvent::V_S>(ev);
            WaitFlag<HardEvent::MTE3_S>(ev);
            WaitFlag<HardEvent::V_S>(ev_w);
            for (uint32_t j = 0u; j < r_cnt; ++j) {
                SelectRow(
                    lists_b[j * 256u], prob_b[j * kN], out_i_b[j * kTopK], out_w_b[j * kTopK],
                    route_scale, interleave);
            }
            SetFlag<HardEvent::S_V>(ev);
            SetFlag<HardEvent::S_MTE3>(ev);
            SetFlag<HardEvent::S_V>(ev_w);

            WaitFlag<HardEvent::S_MTE3>(ev);
            DataCopy(idx_gm_[(row_lane + r) * kTopK], out_i_b, r_cnt * kTopK);
            SetFlag<HardEvent::MTE3_S>(ev);

            WaitFlag<HardEvent::S_V>(ev_w);
            WaitFlag<HardEvent::MTE3_V>(ev);
            Cast(out_b_b, out_w_b, RoundMode::CAST_RINT, r_cnt * kTopK);
            SetFlag<HardEvent::V_S>(ev_w);
            SetFlag<HardEvent::V_MTE3>(ev);

            WaitFlag<HardEvent::V_MTE3>(ev);
            StoreProbs(sc_gm_[(row_lane + r) * kTopK], out_b_b, r_cnt);
            SetFlag<HardEvent::MTE3_V>(ev);
        }
    }

    TPipe pipe_;
    TBuf<QuePosition::VECCALC> bias_buf_, bias_rep_buf_, ones_buf_, ids_buf_, keys_buf_;
    TBuf<QuePosition::VECCALC> gate_in_buf_, prob_buf_, lists_buf_, out_i_buf_, out_w_buf_, out_b_buf_;
    TBuf<QuePosition::VECCALC> cast_bf_buf_, cast_fp_buf_;
    GlobalTensor<bfloat16_t> x_gm_, sc_gm_;
    GlobalTensor<float> bias_gm_, out_ring_gm_, in_ring_gm_;
    GlobalTensor<int32_t> idx_gm_;
};
#endif

} // namespace

extern "C" __global__ __aicore__ void V58_KERNEL_NAME(
    uint64_t ffts_addr,
    GM_ADDR x_bf16,
    GM_ADDR w_f32,
    GM_ADDR bias_f32,
    GM_ADDR workspace,
    GM_ADDR idx_out_i32,
    GM_ADDR sc_out_bf16,
    uint32_t n_rows,
    float route_scale,
    uint32_t ep2_interleave,
    uint32_t aic_cores)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSyncBaseAddr(ffts_addr);
#if defined(__DAV_C220_CUBE__)
    (void)x_bf16;
    (void)bias_f32;
    (void)idx_out_i32;
    (void)sc_out_bf16;
    (void)route_scale;
    (void)ep2_interleave;
    ProduceRouterFp32(w_f32, workspace, n_rows, aic_cores);
#elif defined(__DAV_C220_VEC__)
    (void)w_f32;
    RouterCastAndGatingVecV58 vec;
    vec.Run(x_bf16, bias_f32, workspace, idx_out_i32, sc_out_bf16, n_rows, route_scale, ep2_interleave, aic_cores);
#endif
}

extern "C" void V58_LAUNCH_NAME(
    void* stream,
    uint64_t ffts_addr,
    const void* x_bf16,
    const void* w_f32,
    const void* bias_f32,
    void* workspace,
    void* idx_out_i32,
    void* sc_out_bf16,
    uint32_t n_rows,
    float route_scale,
    uint32_t ep2_interleave,
    uint32_t aic_cores)
{
    V58_KERNEL_NAME<<<aic_cores, nullptr, stream>>>(
        ffts_addr,
        reinterpret_cast<uint8_t*>(const_cast<void*>(x_bf16)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(w_f32)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(bias_f32)),
        reinterpret_cast<uint8_t*>(workspace),
        reinterpret_cast<uint8_t*>(idx_out_i32),
        reinterpret_cast<uint8_t*>(sc_out_bf16),
        n_rows,
        route_scale,
        ep2_interleave,
        aic_cores);
}
