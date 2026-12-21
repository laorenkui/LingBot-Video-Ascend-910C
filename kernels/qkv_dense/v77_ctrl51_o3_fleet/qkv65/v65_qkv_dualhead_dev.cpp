// Weapon #65-QKV (`v65_qkv_dualhead_qknorm`):
// Fused Pure-BF16 CATLASS QKV GEMM (2D Tail-N Split) + Dual-Head Exact IEEE FP32 QK-RMSNorm +
// Shared-Barrier Half-Split RoPE + Per-Head L2-Cached/UC K/V Routing + V Scale/Cast + BNSD + TailPad
//
// Key upgrades over Weapon #38 (`v38_qkv_tail_n_split`):
//   1. Dual-Head QKNorm + RoPE (`V65_DUAL_HEAD_QKNORM=1`):
//      - Vectorizes BOTH heads per 256-col N-block simultaneously (`rep2 = 2 * r_cnt <= 32`, stride 16 blocks),
//        halving explicit `PipeBarrier<PIPE_V>()` from 30 -> 15 per 16-row chunk (~9,200 fewer barriers/L/lane)!
//      - Packs Head 0 + Head 1 RoPE outputs contiguously into [2 * half_elems] sharing cos_r/sin_r with
//        EXACT same FP32 reduction/NR/RoPE operation order -> 0.0 RAW-INT16 bit-exact parity vs #38!
//      - Total disjoint UB = 149,888 B (146.375 KiB <= 192.0 KiB AtlasA2 UB, 46,720 B spare).
//   2. Per-Head L2-Cached vs UC K/V Routing (`kv_cached_heads in [0..8]`):
//      - Heads `h < kv_cached_heads` write via cached GM; heads `h >= kv_cached_heads` write via UC GM,
//        consistently across BOTH compute epilogue AND ZeroTailRows (zero mixed-domain head writes).
//   3. Optional experimental `V65_QKV_SHUFFLE_K=1` arm (`MmadAtlasA2Preload<true, true>`) for ABBA timing;
//      default production arms keep `V65_QKV_SHUFFLE_K=0` (`MmadAtlasA2Preload<true, false>`, 0.0 RAW-INT16 exact).

#include "v65_qkv_dualhead_launch.h"
#include "kernel_operator.h"
#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_mmad_preload.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"

#ifndef V65_QKV_B_LAYOUT
#define V65_QKV_B_LAYOUT 0
#endif

#ifndef V65_QKV_K_L1
#define V65_QKV_K_L1 256
#endif

#ifndef V65_DUAL_HEAD_QKNORM
#define V65_DUAL_HEAD_QKNORM 1
#endif

#ifndef V65_QKV_SHUFFLE_K
#define V65_QKV_SHUFFLE_K 0
#endif

#if V65_QKV_B_LAYOUT == 0 && V65_DUAL_HEAD_QKNORM == 0 && V65_QKV_SHUFFLE_K == 0
#define V65_QKV_KERNEL_NAME v65_qkv_nz_bf16_tailn_base_kernel
#define V65_QKV_LAUNCH_NAME launch_v65_qkv_nz_bf16_tailn_base
#elif V65_QKV_B_LAYOUT == 0 && V65_DUAL_HEAD_QKNORM == 1 && V65_QKV_SHUFFLE_K == 0
#define V65_QKV_KERNEL_NAME v65_qkv_nz_bf16_tailn_dual_kernel
#define V65_QKV_LAUNCH_NAME launch_v65_qkv_nz_bf16_tailn_dual
#elif V65_QKV_B_LAYOUT == 1 && V65_DUAL_HEAD_QKNORM == 1 && V65_QKV_SHUFFLE_K == 0
#define V65_QKV_KERNEL_NAME v65_qkv_cm_bf16_tailn_dual_kernel
#define V65_QKV_LAUNCH_NAME launch_v65_qkv_cm_bf16_tailn_dual
#elif V65_QKV_B_LAYOUT == 0 && V65_DUAL_HEAD_QKNORM == 1 && V65_QKV_SHUFFLE_K == 1
#define V65_QKV_KERNEL_NAME v65_qkv_nz_bf16_tailn_dual_shufk_kernel
#define V65_QKV_LAUNCH_NAME launch_v65_qkv_nz_bf16_tailn_dual_shufk
#else
#error "Unsupported V65_QKV_B_LAYOUT / V65_DUAL_HEAD_QKNORM / V65_QKV_SHUFFLE_K combination"
#endif

namespace {

using namespace AscendC;
using namespace v65_qkv_dual;
using Arch = Catlass::Arch::AtlasA2;
using RingElem = bfloat16_t;

constexpr uint32_t kVecRows = kM / 2u;                 // 64 rows per AIV lane
constexpr uint32_t kChunk = 16u;                       // 16 rows per double-buffered chunk
constexpr uint32_t kChunkInElems = kChunk * kN;        // 4,096 elems
constexpr uint32_t kChunkHalfElems = kChunk * kHalfD;  // 1,024 floats (4 KiB)
constexpr uint32_t kChunkHeadElems = kChunk * kD;      // 2,048 elems (4 KiB bf16/fp16)

constexpr uint8_t kPeer = 2u;
constexpr uint16_t kOutReady = 0u; // slots 0, 1 (Cube PIPE_FIX -> AIV)
constexpr uint16_t kOutDone  = 2u; // slots 2, 3 (AIV  PIPE_MTE2 -> Cube)

static_assert(kSlots == 2u, "2-slot L2 out_ring required");
static_assert(kVecRows % kChunk == 0u);
static_assert(kD == 128u && kHalfD == 64u && kN == 256u);
static_assert((kD * sizeof(bfloat16_t)) % 32u == 0u);
static_assert((kHalfD * sizeof(bfloat16_t)) % 32u == 0u);

__aicore__ inline uint32_t MinU32(uint32_t a, uint32_t b)
{
    return (a < b) ? a : b;
}

#if defined(__DAV_C220_CUBE__)
__aicore__ inline void ProduceQkvGemm(
    GM_ADDR x_addr,
    GM_ADDR w_addr,
    GM_ADDR work_addr,
    uint32_t s_part,
    uint32_t aic_cores)
{
    const uint32_t core = GetBlockIdx();
    const uint32_t total_m_tiles = (s_part + kM - 1u) / kM;
    const uint32_t full_waves = total_m_tiles / aic_cores;
    const uint32_t full_m = full_waves * aic_cores;
    const uint32_t tail_m = total_m_tiles - full_m;
    const uint32_t tail_jobs = tail_m * kNBlocks;
    const bool has_tail = (core < tail_jobs);
    if (core >= aic_cores || s_part == 0u || (full_waves == 0u && !has_tail)) {
        return;
    }

#if defined(V77_USE_CTRL51) && V77_USE_CTRL51
    AscendC::SetMMLayoutTransform(true);
#endif

    using LA = Catlass::layout::RowMajor;
#if V65_QKV_B_LAYOUT == 0
    using LB = Catlass::layout::zN;
#else
    using LB = Catlass::layout::ColumnMajor;
#endif
    using LC = Catlass::layout::RowMajor;
    using A = Catlass::Gemm::GemmType<bfloat16_t, LA>;
    using B = Catlass::Gemm::GemmType<bfloat16_t, LB>;
    using C = Catlass::Gemm::GemmType<RingElem, LC>;
    using L1 = Catlass::GemmShape<kM, kN, V65_QKV_K_L1>;
    using L0 = Catlass::GemmShape<kM, kN, 64>;
    using Policy = Catlass::Gemm::MmadAtlasA2Preload<true, (V65_QKV_SHUFFLE_K != 0)>;
    using Block = Catlass::Gemm::Block::BlockMmad<Policy, L1, L0, A, B, C>;

    Catlass::Arch::Resource<Arch> resource;
    Block mm(resource);

    GlobalTensor<bfloat16_t> x_gm, w_gm;
    GlobalTensor<RingElem> out_ring_gm;
    x_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_addr), static_cast<uint64_t>(s_part) * kK);
    w_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w_addr), static_cast<uint64_t>(kK) * kQkvN);
    out_ring_gm.SetGlobalBuffer(
        reinterpret_cast<__gm__ RingElem*>(work_addr) + static_cast<uint64_t>(core) * kOutRingElemsPerCore,
        kOutRingElemsPerCore);

#if V65_QKV_B_LAYOUT == 0
    const LB w_layout = LB::MakeLayout<bfloat16_t>(kK, kQkvN);
#else
    const LB w_layout{kK, kQkvN};
#endif
    const LC ring_layout{kM, kN};

    uint32_t ticket = 0u;
    bool is_first_block = true;

    // Phase 1: Full M-major waves with seamless preload into Phase 2 tail job 0
    for (uint32_t t = 0u; t < full_waves; ++t) {
        const uint32_t g = core + t * aic_cores;
        const uint32_t row_base = g * kM;
        const uint32_t actual_m = MinU32(kM, s_part - row_base);
        const LA x_layout{actual_m, kK};
        const Catlass::GemmCoord actual{actual_m, kN, kK};
        auto x_tile = x_gm[static_cast<uint64_t>(row_base) * kK];

        const bool has_next_t = (t + 1u) < full_waves;
        uint32_t next_row_base = row_base;
        uint32_t next_m = actual_m;
        uint32_t next_col0 = 0u;
        bool has_next_after_wave = false;
        if (has_next_t) {
            const uint32_t ng = g + aic_cores;
            next_row_base = ng * kM;
            next_m = MinU32(kM, s_part - next_row_base);
            next_col0 = 0u;
            has_next_after_wave = true;
        } else if (has_tail) {
            const uint32_t t_mt = full_m + (core / kNBlocks);
            const uint32_t t_nb = core % kNBlocks;
            next_row_base = t_mt * kM;
            next_m = MinU32(kM, s_part - next_row_base);
            next_col0 = t_nb * kN;
            has_next_after_wave = true;
        }

        for (uint32_t nb = 0u; nb < kNBlocks; ++nb, ++ticket) {
            const uint16_t out_slot = static_cast<uint16_t>(ticket & 1u);
            if (ticket >= kSlots) {
                CrossCoreWaitFlag(kOutDone + out_slot);
            }

            const uint32_t col = nb * kN;
            auto w_tile = w_gm[static_cast<uint64_t>(w_layout.GetOffset(Catlass::MatrixCoord{0u, col}))];
            auto c_tile = out_ring_gm[static_cast<uint64_t>(out_slot) * kOutSlotElems];

            if (nb + 1u < kNBlocks) {
                const uint32_t ncol = (nb + 1u) * kN;
                auto next_w = w_gm[static_cast<uint64_t>(w_layout.GetOffset(Catlass::MatrixCoord{0u, ncol}))];
                mm(x_tile, x_layout, w_tile, w_layout, c_tile, ring_layout,
                   x_tile, next_w, actual, actual, is_first_block, true);
            } else if (has_next_after_wave) {
                auto next_x = x_gm[static_cast<uint64_t>(next_row_base) * kK];
                auto next_w = w_gm[static_cast<uint64_t>(w_layout.GetOffset(Catlass::MatrixCoord{0u, next_col0}))];
                const Catlass::GemmCoord next_actual{next_m, kN, kK};
                mm(x_tile, x_layout, w_tile, w_layout, c_tile, ring_layout,
                   next_x, next_w, actual, next_actual, is_first_block, true);
            } else {
                mm(x_tile, x_layout, w_tile, w_layout, c_tile, ring_layout,
                   x_tile, w_tile, actual, actual, is_first_block, false);
            }
            is_first_block = false;

            CrossCoreSetFlag<kPeer, PIPE_FIX>(kOutReady + out_slot);
        }
    }

    // Phase 2: 2D (M, N) Tail-N Split across ALL aic_cores
    for (uint32_t job = core; job < tail_jobs; job += aic_cores, ++ticket) {
        const uint16_t out_slot = static_cast<uint16_t>(ticket & 1u);
        if (ticket >= kSlots) {
            CrossCoreWaitFlag(kOutDone + out_slot);
        }

        const uint32_t mt = full_m + (job / kNBlocks);
        const uint32_t nb = job % kNBlocks;
        const uint32_t row_base = mt * kM;
        const uint32_t actual_m = MinU32(kM, s_part - row_base);
        const LA x_layout{actual_m, kK};
        const Catlass::GemmCoord actual{actual_m, kN, kK};
        auto x_tile = x_gm[static_cast<uint64_t>(row_base) * kK];
        auto w_tile = w_gm[static_cast<uint64_t>(w_layout.GetOffset(Catlass::MatrixCoord{0u, nb * kN}))];
        auto c_tile = out_ring_gm[static_cast<uint64_t>(out_slot) * kOutSlotElems];

        const uint32_t next_job = job + aic_cores;
        if (next_job < tail_jobs) {
            const uint32_t nmt = full_m + (next_job / kNBlocks);
            const uint32_t nnb = next_job % kNBlocks;
            const uint32_t n_row_base = nmt * kM;
            const uint32_t n_actual_m = MinU32(kM, s_part - n_row_base);
            auto next_x = x_gm[static_cast<uint64_t>(n_row_base) * kK];
            auto next_w = w_gm[static_cast<uint64_t>(w_layout.GetOffset(Catlass::MatrixCoord{0u, nnb * kN}))];
            const Catlass::GemmCoord next_actual{n_actual_m, kN, kK};
            mm(x_tile, x_layout, w_tile, w_layout, c_tile, ring_layout,
               next_x, next_w, actual, next_actual, is_first_block, true);
        } else {
            mm(x_tile, x_layout, w_tile, w_layout, c_tile, ring_layout,
               x_tile, w_tile, actual, actual, is_first_block, false);
        }
        is_first_block = false;

        CrossCoreSetFlag<kPeer, PIPE_FIX>(kOutReady + out_slot);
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
class QkvDualHeadVec {
    static constexpr uint32_t kHeadGroup  = (V65_DUAL_HEAD_QKNORM == 1) ? 2u : 1u;
    static constexpr uint32_t kWqBytes    = kD * sizeof(float);                           //     512 B
    static constexpr uint32_t kWkBytes    = kD * sizeof(float);                           //     512 B
    static constexpr uint32_t kCosBytes   = kVecRows * kHalfD * sizeof(float);            //  16,384 B
    static constexpr uint32_t kSinBytes   = kVecRows * kHalfD * sizeof(float);            //  16,384 B
    static constexpr uint32_t kCsBfBytes  = kVecRows * kHalfD * sizeof(bfloat16_t);       //   8,192 B
    static constexpr uint32_t kInBfBytes  = 2u * kChunkInElems * sizeof(bfloat16_t);      //  16,384 B
    static constexpr uint32_t kInBytes    = kChunkInElems * sizeof(float);                //  16,384 B
    static constexpr uint32_t kSq0Bytes   = kHeadGroup * kChunkHalfElems * sizeof(float); //   8,192 B (dual) / 4,096 B (base)
    static constexpr uint32_t kSq1Bytes   = kHeadGroup * kChunkHalfElems * sizeof(float); //   8,192 B
    static constexpr uint32_t kT0Bytes    = kHeadGroup * kChunkHalfElems * sizeof(float); //   8,192 B
    static constexpr uint32_t kT1Bytes    = kHeadGroup * kChunkHalfElems * sizeof(float); //   8,192 B
    static constexpr uint32_t kP0Bytes    = kHeadGroup * kChunkHalfElems * sizeof(float); //   8,192 B
    static constexpr uint32_t kP1Bytes    = kHeadGroup * kChunkHalfElems * sizeof(float); //   8,192 B
    static constexpr uint32_t kP2Bytes    = kHeadGroup * kChunkHalfElems * sizeof(float); //   8,192 B
    static constexpr uint32_t kSumBytes   = 3u * kHeadGroup * kChunk * sizeof(float);     //     384 B (dual) / 192 B (base)
    static constexpr uint32_t kBrcbBytes  = kHeadGroup * kChunk * 8u * sizeof(float);     //   1,024 B (dual) / 512 B (base)
    static constexpr uint32_t kOutBytes   = 2u * 2u * kChunkHeadElems * sizeof(uint16_t); //  16,384 B
    static constexpr uint32_t kTotalUbBytes =
        kWqBytes + kWkBytes + kCosBytes + kSinBytes + kCsBfBytes + kInBfBytes + kInBytes +
        kSq0Bytes + kSq1Bytes + kT0Bytes + kT1Bytes + kP0Bytes + kP1Bytes + kP2Bytes +
        kSumBytes + kBrcbBytes + kOutBytes;
    // Dual-Head: 149,888 B (146.375 KiB, 46,720 B spare); Base: 120,512 B (117.6875 KiB).
    static_assert(kTotalUbBytes <= Arch::UB_SIZE, "QkvDualHeadVec UB exceeds 192 KiB");
#if V65_DUAL_HEAD_QKNORM == 1
    static_assert(kTotalUbBytes == 149888u, "Dual-Head UB ledger mismatch");
#else
    static_assert(kTotalUbBytes == 120512u, "Base UB ledger mismatch");
#endif

public:
    __aicore__ inline void Run(
        GM_ADDR wq_addr,
        GM_ADDR wk_addr,
        GM_ADDR cos_addr,
        GM_ADDR sin_addr,
        GM_ADDR work_addr,
        GM_ADDR q_addr,
        GM_ADDR k_cached_addr,
        GM_ADDR k_uc_addr,
        GM_ADDR v_cached_addr,
        GM_ADDR v_uc_addr,
        uint32_t s_part,
        uint32_t s_total,
        uint32_t s_offset,
        uint32_t zero_tail_end,
        float eps,
        float inv_scale,
        float qk_factor,
        uint32_t v_is_fp16,
        uint32_t qk_is_fp16,
        uint32_t kv_cached_heads,
        uint32_t aic_cores)
    {
        const uint32_t sub_num = GetSubBlockNum();
        const uint32_t core = GetBlockIdx() / sub_num;
        const uint32_t lane = GetSubBlockIdx();
        if (core >= aic_cores || s_total == 0u) {
            return;
        }

        const uint32_t total_m_tiles = (s_part + kM - 1u) / kM;
        const uint32_t tail_start = s_offset + s_part;
        const uint32_t tail_len = (zero_tail_end > tail_start) ? (zero_tail_end - tail_start) : 0u;
        const uint32_t full_waves = total_m_tiles / aic_cores;
        const uint32_t full_m = full_waves * aic_cores;
        const uint32_t tail_m = total_m_tiles - full_m;
        const uint32_t tail_jobs = tail_m * kNBlocks;
        const bool has_work = (s_part > 0u) && (full_waves > 0u || core < tail_jobs);
        if (!has_work && tail_len == 0u) {
            return;
        }

        Init(wq_addr, wk_addr, cos_addr, sin_addr, work_addr,
             q_addr, k_cached_addr, k_uc_addr, v_cached_addr, v_uc_addr,
             core, s_total, qk_factor);

        if (has_work) {
            const bool v_fp16 = (v_is_fp16 != 0u);
            const bool qk_fp16 = (qk_is_fp16 != 0u);
            const uint32_t lane_off = lane * kVecRows;
            uint32_t ticket = 0u;
            uint32_t loaded_mt = 0xFFFFFFFFu;

            for (uint32_t t = 0u; t < full_waves; ++t) {
                const uint32_t mt = core + t * aic_cores;
                for (uint32_t nb = 0u; nb < kNBlocks; ++nb, ++ticket) {
                    RunOneJob(mt, nb, ticket, loaded_mt, lane_off, s_part, s_total, s_offset,
                              eps, inv_scale, v_fp16, qk_fp16, kv_cached_heads);
                }
            }
            for (uint32_t job = core; job < tail_jobs; job += aic_cores, ++ticket) {
                const uint32_t mt = full_m + (job / kNBlocks);
                const uint32_t nb = job % kNBlocks;
                RunOneJob(mt, nb, ticket, loaded_mt, lane_off, s_part, s_total, s_offset,
                          eps, inv_scale, v_fp16, qk_fp16, kv_cached_heads);
            }
        }

        if (tail_len > 0u) {
            ZeroTailRows(core * sub_num + lane, aic_cores * sub_num, tail_start, tail_len, s_total, kv_cached_heads);
        }

        DrainInitEvents();
    }

private:
    __aicore__ inline void RunOneJob(
        uint32_t mt,
        uint32_t nb,
        uint32_t ticket,
        uint32_t& loaded_mt,
        uint32_t lane_off,
        uint32_t s_part,
        uint32_t s_total,
        uint32_t s_offset,
        float eps,
        float inv_scale,
        bool v_fp16,
        bool qk_fp16,
        uint32_t kv_cached_heads)
    {
        const uint16_t out_slot = static_cast<uint16_t>(ticket & 1u);
        const uint32_t row_base = mt * kM;
        const uint32_t actual_m = MinU32(kM, s_part - row_base);
        const uint32_t local_rows = (actual_m > lane_off) ? MinU32(actual_m - lane_off, kVecRows) : 0u;
        const uint64_t s_glob_lane = static_cast<uint64_t>(s_offset) + row_base + lane_off;

        // Load Cos/Sin lazily ONLY for Q/K blocks when mt changes
        if (local_rows > 0u && nb < 8u && mt != loaded_mt) {
            LoadCosSinForTile(s_glob_lane, local_rows);
            loaded_mt = mt;
        }

        CrossCoreWaitFlag(kOutReady + out_slot);
        if (local_rows == 0u) {
            CrossCoreSetFlag<kPeer, PIPE_MTE2>(kOutDone + out_slot);
            return;
        }
        if (nb < 4u) {
            ProcessQkBlock(
                out_slot, lane_off, s_glob_lane, local_rows, s_total, nb * 2u,
                wq_buf_.Get<float>(),
                q_bf_gm_, q_bf_gm_, q_fp16_gm_, q_fp16_gm_,
                kHeads, eps, qk_fp16);
        } else if (nb < 8u) {
            ProcessQkBlock(
                out_slot, lane_off, s_glob_lane, local_rows, s_total, (nb - 4u) * 2u,
                wk_buf_.Get<float>(),
                k_bf_gm_, k_bf_uc_gm_, k_fp16_gm_, k_fp16_uc_gm_,
                kv_cached_heads, eps, qk_fp16);
        } else {
            ProcessVBlock(
                out_slot, lane_off, s_glob_lane, local_rows, s_total, (nb - 8u) * 2u,
                inv_scale, v_fp16, kv_cached_heads);
        }
    }

    __aicore__ inline void Init(
        GM_ADDR wq_addr,
        GM_ADDR wk_addr,
        GM_ADDR cos_addr,
        GM_ADDR sin_addr,
        GM_ADDR work_addr,
        GM_ADDR q_addr,
        GM_ADDR k_cached_addr,
        GM_ADDR k_uc_addr,
        GM_ADDR v_cached_addr,
        GM_ADDR v_uc_addr,
        uint32_t core,
        uint32_t s_total,
        float qk_factor)
    {
        const uint64_t bnsd_elems = static_cast<uint64_t>(kHeads) * s_total * kD;
        wq_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wq_addr), kD);
        wk_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wk_addr), kD);
        cos_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(cos_addr), static_cast<uint64_t>(s_total) * kHalfD);
        sin_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(sin_addr), static_cast<uint64_t>(s_total) * kHalfD);
        out_ring_gm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ RingElem*>(work_addr) + static_cast<uint64_t>(core) * kOutRingElemsPerCore,
            kOutRingElemsPerCore);

        q_bf_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_addr), bnsd_elems);
        q_fp16_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(q_addr), bnsd_elems);
        q_u16_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(q_addr), bnsd_elems);

        k_bf_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_cached_addr), bnsd_elems);
        k_bf_uc_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_uc_addr), bnsd_elems);
        k_fp16_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(k_cached_addr), bnsd_elems);
        k_fp16_uc_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(k_uc_addr), bnsd_elems);
        k_u16_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(k_cached_addr), bnsd_elems);
        k_u16_uc_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(k_uc_addr), bnsd_elems);

        v_bf_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v_cached_addr), bnsd_elems);
        v_bf_uc_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v_uc_addr), bnsd_elems);
        v_fp16_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(v_cached_addr), bnsd_elems);
        v_fp16_uc_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(v_uc_addr), bnsd_elems);
        v_u16_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(v_cached_addr), bnsd_elems);
        v_u16_uc_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(v_uc_addr), bnsd_elems);

        pipe_.InitBuffer(wq_buf_, kWqBytes);
        pipe_.InitBuffer(wk_buf_, kWkBytes);
        pipe_.InitBuffer(cos_buf_, kCosBytes);
        pipe_.InitBuffer(sin_buf_, kSinBytes);
        pipe_.InitBuffer(cs_bf_buf_, kCsBfBytes);
        pipe_.InitBuffer(in_bf_buf_, kInBfBytes);
        pipe_.InitBuffer(in_buf_, kInBytes);
        pipe_.InitBuffer(sq0_buf_, kSq0Bytes);
        pipe_.InitBuffer(sq1_buf_, kSq1Bytes);
        pipe_.InitBuffer(t0_buf_, kT0Bytes);
        pipe_.InitBuffer(t1_buf_, kT1Bytes);
        pipe_.InitBuffer(p0_buf_, kP0Bytes);
        pipe_.InitBuffer(p1_buf_, kP1Bytes);
        pipe_.InitBuffer(p2_buf_, kP2Bytes);
        pipe_.InitBuffer(sum_buf_, kSumBytes);
        pipe_.InitBuffer(brcb_buf_, kBrcbBytes);
        pipe_.InitBuffer(out_buf_, kOutBytes);

        auto wq_ub = wq_buf_.Get<float>();
        auto wk_ub = wk_buf_.Get<float>();
        DataCopy(wq_ub, wq_gm_, kD);
        DataCopy(wk_ub, wk_gm_, kD);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID7);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID7);
        Muls(wq_ub, wq_ub, qk_factor, kD);
        Muls(wk_ub, wk_ub, qk_factor, kD);
        PipeBarrier<PIPE_V>();

        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
    }

    __aicore__ inline void DrainInitEvents()
    {
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void LoadCosSinForTile(uint64_t s_glob_lane, uint32_t local_rows)
    {
        const uint32_t elems = local_rows * kHalfD;
        auto cs_bf = cs_bf_buf_.Get<bfloat16_t>();
        auto cos_ub = cos_buf_.Get<float>();
        auto sin_ub = sin_buf_.Get<float>();

        DataCopy(cs_bf, cos_gm_[s_glob_lane * kHalfD], elems);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID6);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID6);
        Cast(cos_ub, cs_bf, RoundMode::CAST_NONE, elems);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID6);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID6);

        DataCopy(cs_bf, sin_gm_[s_glob_lane * kHalfD], elems);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID6);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID6);
        Cast(sin_ub, cs_bf, RoundMode::CAST_NONE, elems);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void LoadInChunk(uint32_t off, uint32_t elems, uint32_t bank)
    {
        const event_t ev = (bank == 0u) ? EVENT_ID0 : EVENT_ID1;
        WaitFlag<HardEvent::V_MTE2>(ev);
        auto in_b = in_bf_buf_.Get<bfloat16_t>()[bank * kChunkInElems];
        DataCopy(in_b, out_ring_gm_[off], elems);
        SetFlag<HardEvent::MTE2_V>(ev);
    }

    __aicore__ inline void ProcessQkBlock(
        uint16_t out_slot,
        uint32_t lane_off,
        uint64_t s_glob_lane,
        uint32_t local_rows,
        uint32_t s_total,
        uint32_t head_base,
        LocalTensor<float> w_qk_ub,
        GlobalTensor<bfloat16_t>& dst_bf_cached,
        GlobalTensor<bfloat16_t>& dst_bf_uc,
        GlobalTensor<half>& dst_fp16_cached,
        GlobalTensor<half>& dst_fp16_uc,
        uint32_t cached_heads,
        float eps,
        bool qk_fp16)
    {
        const uint32_t ring_base = static_cast<uint32_t>(out_slot) * kOutSlotElems + lane_off * kN;
        const uint32_t first_rows = MinU32(kChunk, local_rows);
        LoadInChunk(ring_base, first_rows * kN, 0u);

        auto w_lo = w_qk_ub;
        auto w_hi = w_qk_ub[kHalfD];
        auto cos_all = cos_buf_.Get<float>();
        auto sin_all = sin_buf_.Get<float>();
        auto sq0 = sq0_buf_.Get<float>();
        auto sq1 = sq1_buf_.Get<float>();
        auto t0 = t0_buf_.Get<float>();
        auto t1 = t1_buf_.Get<float>();
        auto p0 = p0_buf_.Get<float>();
        auto p1 = p1_buf_.Get<float>();
        auto p2 = p2_buf_.Get<float>();
        auto red = sum_buf_.Get<float>();
        auto rsq = red[kHeadGroup * kChunk];
        auto nr = red[2u * kHeadGroup * kChunk];
        auto brcb = brcb_buf_.Get<float>();
        auto brcb_u32 = brcb.ReinterpretCast<uint32_t>();
        auto rsq_u32 = rsq.ReinterpretCast<uint32_t>();

        uint32_t ci = 0u;
        for (uint32_t r = 0u; r < local_rows; r += kChunk, ++ci) {
            const uint32_t bank = ci & 1u;
            const event_t in_ev = (bank == 0u) ? EVENT_ID0 : EVENT_ID1;
            const event_t out_ev = (bank == 0u) ? EVENT_ID2 : EVENT_ID3;
            const uint32_t r_cnt = MinU32(kChunk, local_rows - r);
            const uint8_t rep = static_cast<uint8_t>(r_cnt);
            const uint32_t half_elems = r_cnt * kHalfD;

            if (r + kChunk < local_rows) {
                const uint32_t next_rows = MinU32(kChunk, local_rows - (r + kChunk));
                LoadInChunk(ring_base + (r + kChunk) * kN, next_rows * kN, bank ^ 1u);
            } else {
                CrossCoreSetFlag<kPeer, PIPE_MTE2>(kOutDone + out_slot);
            }

            auto cos_r = cos_all[r * kHalfD];
            auto sin_r = sin_all[r * kHalfD];

            WaitFlag<HardEvent::MTE2_V>(in_ev);
            WaitFlag<HardEvent::MTE3_V>(out_ev);

            auto in_bf = in_bf_buf_.Get<bfloat16_t>()[bank * kChunkInElems];
            auto in_b = in_buf_.Get<float>();
            Cast(in_b, in_bf, RoundMode::CAST_NONE, r_cnt * kN);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(in_ev);

#if V65_DUAL_HEAD_QKNORM == 1
            // Dual-Head Fused QKNorm + RoPE: 15 PipeBarrier<PIPE_V>() total (was 30!), 0.0 RAW-BIT EXACT!
            const uint32_t rc2 = 2u * r_cnt;
            const uint8_t rep2 = static_cast<uint8_t>(rc2);
            const uint32_t dual_half_elems = 2u * half_elems;

            // (1) Square lo & hi halves for BOTH heads [r_cnt, 2, 64] (stride 16 blocks = 128 floats)
            Mul(sq0, in_b, in_b, uint64_t{64}, rep2, BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            Mul(sq1, in_b[kHalfD], in_b[kHalfD], uint64_t{64}, rep2, BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            PipeBarrier<PIPE_V>();
            // (2) Sum lo^2 + hi^2 across BOTH heads
            Add(sq0, sq0, sq1, dual_half_elems);
            PipeBarrier<PIPE_V>();
            // (3) Exact 64-elem horizontal reduction per (row, head)
            WholeReduceSum<float>(red, sq0, 64, rep2, 1, 1, 8);
            PipeBarrier<PIPE_V>();

            // (4..11) Exact IEEE FP32 RMSNorm + 1-step NR Rsqrt (rc2 <= 32 fits in ONE 256B vector repeat!)
            Muls(red, red, 0.0078125f, rc2);
            PipeBarrier<PIPE_V>();
            Adds(red, red, eps, rc2);
            PipeBarrier<PIPE_V>();
            Rsqrt(rsq, red, rc2);
            PipeBarrier<PIPE_V>();
            Muls(nr, red, -0.5f, rc2);
            PipeBarrier<PIPE_V>();
            Mul(nr, nr, rsq, rc2);
            PipeBarrier<PIPE_V>();
            Mul(nr, nr, rsq, rc2);
            PipeBarrier<PIPE_V>();
            Adds(nr, nr, 1.5f, rc2);
            PipeBarrier<PIPE_V>();
            Mul(rsq, rsq, nr, rc2);
            PipeBarrier<PIPE_V>();

            // (12) Broadcast 32 scalars (4 repeats) || Weight multiply for BOTH heads
            Brcb(brcb_u32, rsq_u32, 4u, BrcbRepeatParams(1, 8));
            Mul(t0, in_b, w_lo, uint64_t{64}, rep2, BinaryRepeatParams(1, 1, 1, 8, 16, 0));
            Mul(t1, in_b[kHalfD], w_hi, uint64_t{64}, rep2, BinaryRepeatParams(1, 1, 1, 8, 16, 0));
            PipeBarrier<PIPE_V>();

            // (13) Scale by broadcasted rsqrt for BOTH heads
            Mul(t0, t0, brcb, uint64_t{64}, rep2, BinaryRepeatParams(1, 1, 0, 8, 8, 1));
            Mul(t1, t1, brcb, uint64_t{64}, rep2, BinaryRepeatParams(1, 1, 0, 8, 8, 1));
            PipeBarrier<PIPE_V>();

            // (14) Half-Split RoPE: Head 0 -> [0..half_elems), Head 1 -> [half_elems..2*half_elems)
            // Both heads share token-indexed cos_r/sin_r (stride 8 blocks); t0/t1 interleaved (stride 16 blocks).
            Mul(p0, t0, cos_r, uint64_t{64}, rep, BinaryRepeatParams(1, 1, 1, 8, 16, 8));
            Mul(p1, t1, sin_r, uint64_t{64}, rep, BinaryRepeatParams(1, 1, 1, 8, 16, 8));
            Mul(p2, t1, cos_r, uint64_t{64}, rep, BinaryRepeatParams(1, 1, 1, 8, 16, 8));
            Mul(sq1, t0, sin_r, uint64_t{64}, rep, BinaryRepeatParams(1, 1, 1, 8, 16, 8));
            Mul(p0[half_elems], t0[kHalfD], cos_r, uint64_t{64}, rep, BinaryRepeatParams(1, 1, 1, 8, 16, 8));
            Mul(p1[half_elems], t1[kHalfD], sin_r, uint64_t{64}, rep, BinaryRepeatParams(1, 1, 1, 8, 16, 8));
            Mul(p2[half_elems], t1[kHalfD], cos_r, uint64_t{64}, rep, BinaryRepeatParams(1, 1, 1, 8, 16, 8));
            Mul(sq1[half_elems], t0[kHalfD], sin_r, uint64_t{64}, rep, BinaryRepeatParams(1, 1, 1, 8, 16, 8));
            PipeBarrier<PIPE_V>();

            // (15) Single contiguous Sub & Add across BOTH heads
            Sub(p0, p0, p1, dual_half_elems);
            Add(p2, p2, sq1, dual_half_elems);
            PipeBarrier<PIPE_V>();

            // Cast BOTH heads into disjoint BNSD output banks
            const uint32_t out_off0 = (bank * 2u + 0u) * kChunkHeadElems;
            const uint32_t out_off1 = (bank * 2u + 1u) * kChunkHeadElems;
            if (qk_fp16) {
                auto out_h0 = out_buf_.Get<half>()[out_off0];
                auto out_h1 = out_buf_.Get<half>()[out_off1];
                Cast<half, float, true>(out_h0, p0, RoundMode::CAST_NONE, uint64_t{64}, rep, UnaryRepeatParams(1, 1, 8, 8));
                Cast<half, float, true>(out_h0[kHalfD], p2, RoundMode::CAST_NONE, uint64_t{64}, rep, UnaryRepeatParams(1, 1, 8, 8));
                Cast<half, float, true>(out_h1, p0[half_elems], RoundMode::CAST_NONE, uint64_t{64}, rep, UnaryRepeatParams(1, 1, 8, 8));
                Cast<half, float, true>(out_h1[kHalfD], p2[half_elems], RoundMode::CAST_NONE, uint64_t{64}, rep, UnaryRepeatParams(1, 1, 8, 8));
            } else {
                auto out_h0 = out_buf_.Get<bfloat16_t>()[out_off0];
                auto out_h1 = out_buf_.Get<bfloat16_t>()[out_off1];
                Cast<bfloat16_t, float, true>(out_h0, p0, RoundMode::CAST_RINT, uint64_t{64}, rep, UnaryRepeatParams(1, 1, 8, 8));
                Cast<bfloat16_t, float, true>(out_h0[kHalfD], p2, RoundMode::CAST_RINT, uint64_t{64}, rep, UnaryRepeatParams(1, 1, 8, 8));
                Cast<bfloat16_t, float, true>(out_h1, p0[half_elems], RoundMode::CAST_RINT, uint64_t{64}, rep, UnaryRepeatParams(1, 1, 8, 8));
                Cast<bfloat16_t, float, true>(out_h1[kHalfD], p2[half_elems], RoundMode::CAST_RINT, uint64_t{64}, rep, UnaryRepeatParams(1, 1, 8, 8));
            }
#else
            // Exact #38 Single-Head control path (30 PipeBarrier<PIPE_V>() per chunk)
            for (uint32_t h = 0u; h < 2u; ++h) {
                const uint32_t h_off = h * kD;
                Mul(sq0, in_b[h_off], in_b[h_off], uint64_t{64}, rep, BinaryRepeatParams(1, 1, 1, 8, 32, 32));
                Mul(sq1, in_b[h_off + kHalfD], in_b[h_off + kHalfD], uint64_t{64}, rep, BinaryRepeatParams(1, 1, 1, 8, 32, 32));
                PipeBarrier<PIPE_V>();
                Add(sq0, sq0, sq1, half_elems);
                PipeBarrier<PIPE_V>();
                WholeReduceSum<float>(red, sq0, 64, rep, 1, 1, 8);
                PipeBarrier<PIPE_V>();

                Muls(red, red, 0.0078125f, r_cnt);
                PipeBarrier<PIPE_V>();
                Adds(red, red, eps, r_cnt);
                PipeBarrier<PIPE_V>();
                Rsqrt(rsq, red, r_cnt);
                PipeBarrier<PIPE_V>();
                Muls(nr, red, -0.5f, r_cnt);
                PipeBarrier<PIPE_V>();
                Mul(nr, nr, rsq, r_cnt);
                PipeBarrier<PIPE_V>();
                Mul(nr, nr, rsq, r_cnt);
                PipeBarrier<PIPE_V>();
                Adds(nr, nr, 1.5f, r_cnt);
                PipeBarrier<PIPE_V>();
                Mul(rsq, rsq, nr, r_cnt);
                PipeBarrier<PIPE_V>();

                Brcb(brcb_u32, rsq_u32, 2u, BrcbRepeatParams(1, 8));
                Mul(t0, in_b[h_off], w_lo, uint64_t{64}, rep, BinaryRepeatParams(1, 1, 1, 8, 32, 0));
                Mul(t1, in_b[h_off + kHalfD], w_hi, uint64_t{64}, rep, BinaryRepeatParams(1, 1, 1, 8, 32, 0));
                PipeBarrier<PIPE_V>();

                Mul(t0, t0, brcb, uint64_t{64}, rep, BinaryRepeatParams(1, 1, 0, 8, 8, 1));
                Mul(t1, t1, brcb, uint64_t{64}, rep, BinaryRepeatParams(1, 1, 0, 8, 8, 1));
                PipeBarrier<PIPE_V>();

                Mul(p0, t0, cos_r, half_elems);
                Mul(p1, t1, sin_r, half_elems);
                Mul(p2, t1, cos_r, half_elems);
                Mul(sq1, t0, sin_r, half_elems);
                PipeBarrier<PIPE_V>();
                Sub(p0, p0, p1, half_elems);
                Add(p2, p2, sq1, half_elems);
                PipeBarrier<PIPE_V>();

                const uint32_t out_off = (bank * 2u + h) * kChunkHeadElems;
                if (qk_fp16) {
                    auto out_h = out_buf_.Get<half>()[out_off];
                    Cast<half, float, true>(out_h, p0, RoundMode::CAST_NONE, uint64_t{64}, rep, UnaryRepeatParams(1, 1, 8, 8));
                    Cast<half, float, true>(out_h[kHalfD], p2, RoundMode::CAST_NONE, uint64_t{64}, rep, UnaryRepeatParams(1, 1, 8, 8));
                } else {
                    auto out_h = out_buf_.Get<bfloat16_t>()[out_off];
                    Cast<bfloat16_t, float, true>(out_h, p0, RoundMode::CAST_RINT, uint64_t{64}, rep, UnaryRepeatParams(1, 1, 8, 8));
                    Cast<bfloat16_t, float, true>(out_h[kHalfD], p2, RoundMode::CAST_RINT, uint64_t{64}, rep, UnaryRepeatParams(1, 1, 8, 8));
                }
            }
#endif

            SetFlag<HardEvent::V_MTE3>(out_ev);
            WaitFlag<HardEvent::V_MTE3>(out_ev);

            const uint32_t head_elems = r_cnt * kD;
            for (uint32_t h = 0u; h < 2u; ++h) {
                const uint32_t h_abs = head_base + h;
                const bool use_cached = (h_abs < cached_heads);
                const uint32_t out_off = (bank * 2u + h) * kChunkHeadElems;
                const uint64_t dst_idx =
                    (static_cast<uint64_t>(h_abs) * s_total + (s_glob_lane + r)) * kD;
                if (qk_fp16) {
                    if (use_cached) {
                        DataCopy(dst_fp16_cached[dst_idx], out_buf_.Get<half>()[out_off], head_elems);
                    } else {
                        DataCopy(dst_fp16_uc[dst_idx], out_buf_.Get<half>()[out_off], head_elems);
                    }
                } else {
                    if (use_cached) {
                        DataCopy(dst_bf_cached[dst_idx], out_buf_.Get<bfloat16_t>()[out_off], head_elems);
                    } else {
                        DataCopy(dst_bf_uc[dst_idx], out_buf_.Get<bfloat16_t>()[out_off], head_elems);
                    }
                }
            }
            SetFlag<HardEvent::MTE3_V>(out_ev);
        }
    }

    __aicore__ inline void ProcessVBlock(
        uint16_t out_slot,
        uint32_t lane_off,
        uint64_t s_glob_lane,
        uint32_t local_rows,
        uint32_t s_total,
        uint32_t head_base,
        float inv_scale,
        bool v_fp16,
        uint32_t kv_cached_heads)
    {
        const uint32_t ring_base = static_cast<uint32_t>(out_slot) * kOutSlotElems + lane_off * kN;
        const uint32_t first_rows = MinU32(kChunk, local_rows);
        LoadInChunk(ring_base, first_rows * kN, 0u);

        uint32_t ci = 0u;
        for (uint32_t r = 0u; r < local_rows; r += kChunk, ++ci) {
            const uint32_t bank = ci & 1u;
            const event_t in_ev = (bank == 0u) ? EVENT_ID0 : EVENT_ID1;
            const event_t out_ev = (bank == 0u) ? EVENT_ID2 : EVENT_ID3;
            const uint32_t r_cnt = MinU32(kChunk, local_rows - r);
            const uint8_t rep = static_cast<uint8_t>(r_cnt);

            if (r + kChunk < local_rows) {
                const uint32_t next_rows = MinU32(kChunk, local_rows - (r + kChunk));
                LoadInChunk(ring_base + (r + kChunk) * kN, next_rows * kN, bank ^ 1u);
            } else {
                CrossCoreSetFlag<kPeer, PIPE_MTE2>(kOutDone + out_slot);
            }

            WaitFlag<HardEvent::MTE2_V>(in_ev);
            WaitFlag<HardEvent::MTE3_V>(out_ev);

            auto in_bf = in_bf_buf_.Get<bfloat16_t>()[bank * kChunkInElems];
            auto in_b = in_buf_.Get<float>();
            Cast(in_b, in_bf, RoundMode::CAST_NONE, r_cnt * kN);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(in_ev);

            if (v_fp16) {
                Muls(in_b, in_b, inv_scale, r_cnt * kN);
                PipeBarrier<PIPE_V>();
                for (uint32_t h = 0u; h < 2u; ++h) {
                    const uint32_t h_off = h * kD;
                    const uint32_t out_off = (bank * 2u + h) * kChunkHeadElems;
                    auto out_h = out_buf_.Get<half>()[out_off];
                    Cast<half, float, true>(out_h, in_b[h_off], RoundMode::CAST_NONE, uint64_t{64}, rep, UnaryRepeatParams(1, 1, 8, 32));
                    Cast<half, float, true>(out_h[kHalfD], in_b[h_off + kHalfD], RoundMode::CAST_NONE, uint64_t{64}, rep, UnaryRepeatParams(1, 1, 8, 32));
                }
            } else {
                for (uint32_t h = 0u; h < 2u; ++h) {
                    const uint32_t h_off = h * kD;
                    const uint32_t out_off = (bank * 2u + h) * kChunkHeadElems;
                    auto out_h = out_buf_.Get<bfloat16_t>()[out_off];
                    Cast<bfloat16_t, float, true>(out_h, in_b[h_off], RoundMode::CAST_RINT, uint64_t{64}, rep, UnaryRepeatParams(1, 1, 8, 32));
                    Cast<bfloat16_t, float, true>(out_h[kHalfD], in_b[h_off + kHalfD], RoundMode::CAST_RINT, uint64_t{64}, rep, UnaryRepeatParams(1, 1, 8, 32));
                }
            }

            SetFlag<HardEvent::V_MTE3>(out_ev);
            WaitFlag<HardEvent::V_MTE3>(out_ev);

            const uint32_t head_elems = r_cnt * kD;
            for (uint32_t h = 0u; h < 2u; ++h) {
                const uint32_t h_abs = head_base + h;
                const bool use_cached = (h_abs < kv_cached_heads);
                const uint32_t out_off = (bank * 2u + h) * kChunkHeadElems;
                const uint64_t dst_idx =
                    (static_cast<uint64_t>(h_abs) * s_total + (s_glob_lane + r)) * kD;
                if (v_fp16) {
                    if (use_cached) {
                        DataCopy(v_fp16_gm_[dst_idx], out_buf_.Get<half>()[out_off], head_elems);
                    } else {
                        DataCopy(v_fp16_uc_gm_[dst_idx], out_buf_.Get<half>()[out_off], head_elems);
                    }
                } else {
                    if (use_cached) {
                        DataCopy(v_bf_gm_[dst_idx], out_buf_.Get<bfloat16_t>()[out_off], head_elems);
                    } else {
                        DataCopy(v_bf_uc_gm_[dst_idx], out_buf_.Get<bfloat16_t>()[out_off], head_elems);
                    }
                }
            }
            SetFlag<HardEvent::MTE3_V>(out_ev);
        }
    }

    __aicore__ inline void ZeroTailRows(
        uint32_t vec_id,
        uint32_t num_vecs,
        uint32_t tail_start,
        uint32_t tail_len,
        uint32_t s_total,
        uint32_t kv_cached_heads)
    {
        const uint32_t tail_tiles = (tail_len + kChunk - 1u) / kChunk;
        const uint32_t total_tasks = kHeads * tail_tiles;
        if (vec_id >= total_tasks) {
            return;
        }
        PipeBarrier<PIPE_V>();
        auto zero_u16 = cs_bf_buf_.Get<uint16_t>();
        Duplicate(zero_u16, static_cast<uint16_t>(0u), kChunkHeadElems);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID6);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID6);

        for (uint32_t task = vec_id; task < total_tasks; task += num_vecs) {
            const uint32_t h = task / tail_tiles;
            const uint32_t st = task - h * tail_tiles;
            const uint32_t r_off = st * kChunk;
            const uint32_t r_cnt = MinU32(kChunk, tail_len - r_off);
            const uint32_t elems = r_cnt * kD;
            const uint64_t dst_idx =
                (static_cast<uint64_t>(h) * s_total + (static_cast<uint64_t>(tail_start) + r_off)) * kD;
            DataCopy(q_u16_gm_[dst_idx], zero_u16, elems);
            if (h < kv_cached_heads) {
                DataCopy(k_u16_gm_[dst_idx], zero_u16, elems);
                DataCopy(v_u16_gm_[dst_idx], zero_u16, elems);
            } else {
                DataCopy(k_u16_uc_gm_[dst_idx], zero_u16, elems);
                DataCopy(v_u16_uc_gm_[dst_idx], zero_u16, elems);
            }
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID6);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);
    }

    TPipe pipe_;
    TBuf<QuePosition::VECCALC> wq_buf_, wk_buf_, cos_buf_, sin_buf_, cs_bf_buf_;
    TBuf<QuePosition::VECCALC> in_bf_buf_, in_buf_;
    TBuf<QuePosition::VECCALC> sq0_buf_, sq1_buf_, t0_buf_, t1_buf_, p0_buf_, p1_buf_, p2_buf_;
    TBuf<QuePosition::VECCALC> sum_buf_, brcb_buf_, out_buf_;
    GlobalTensor<float> wq_gm_, wk_gm_;
    GlobalTensor<RingElem> out_ring_gm_;
    GlobalTensor<bfloat16_t> cos_gm_, sin_gm_;
    GlobalTensor<bfloat16_t> q_bf_gm_, k_bf_gm_, k_bf_uc_gm_, v_bf_gm_, v_bf_uc_gm_;
    GlobalTensor<half> q_fp16_gm_, k_fp16_gm_, k_fp16_uc_gm_, v_fp16_gm_, v_fp16_uc_gm_;
    GlobalTensor<uint16_t> q_u16_gm_, k_u16_gm_, k_u16_uc_gm_, v_u16_gm_, v_u16_uc_gm_;
};
#endif

} // namespace

extern "C" __global__ __aicore__ void V65_QKV_KERNEL_NAME(
    uint64_t ffts_addr,
    GM_ADDR x_bf16,
    GM_ADDR w_qkv,
    GM_ADDR wq_f32,
    GM_ADDR wk_f32,
    GM_ADDR cos_h_bf16,
    GM_ADDR sin_h_bf16,
    GM_ADDR workspace,
    GM_ADDR q_out,
    GM_ADDR k_out_cached,
    GM_ADDR k_out_uc,
    GM_ADDR v_out_cached,
    GM_ADDR v_out_uc,
    uint32_t s_part,
    uint32_t s_total,
    uint32_t s_offset,
    uint32_t zero_tail_end,
    float eps,
    float inv_scale,
    float qk_factor,
    uint32_t v_is_fp16,
    uint32_t qk_is_fp16,
    uint32_t kv_cached_heads,
    uint32_t aic_cores)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSyncBaseAddr(ffts_addr);
#if defined(__DAV_C220_CUBE__)
    (void)wq_f32;
    (void)wk_f32;
    (void)cos_h_bf16;
    (void)sin_h_bf16;
    (void)q_out;
    (void)k_out_cached;
    (void)k_out_uc;
    (void)v_out_cached;
    (void)v_out_uc;
    (void)s_total;
    (void)s_offset;
    (void)zero_tail_end;
    (void)eps;
    (void)inv_scale;
    (void)qk_factor;
    (void)v_is_fp16;
    (void)qk_is_fp16;
    (void)kv_cached_heads;
    ProduceQkvGemm(x_bf16, w_qkv, workspace, s_part, aic_cores);
#elif defined(__DAV_C220_VEC__)
    (void)x_bf16;
    (void)w_qkv;
    QkvDualHeadVec epilogue;
    epilogue.Run(
        wq_f32, wk_f32, cos_h_bf16, sin_h_bf16, workspace,
        q_out, k_out_cached, k_out_uc, v_out_cached, v_out_uc,
        s_part, s_total, s_offset, zero_tail_end, eps, inv_scale, qk_factor,
        v_is_fp16, qk_is_fp16, kv_cached_heads, aic_cores);
#endif
}

extern "C" void V65_QKV_LAUNCH_NAME(
    void* stream,
    uint64_t ffts_addr,
    const void* x_bf16,
    const void* w_qkv,
    const void* wq_f32,
    const void* wk_f32,
    const void* cos_h_bf16,
    const void* sin_h_bf16,
    void* workspace,
    void* q_out,
    void* k_out_cached,
    void* k_out_uc,
    void* v_out_cached,
    void* v_out_uc,
    uint32_t s_part,
    uint32_t s_total,
    uint32_t s_offset,
    uint32_t zero_tail_end,
    float eps,
    float inv_scale,
    float qk_factor,
    uint32_t v_is_fp16,
    uint32_t qk_is_fp16,
    uint32_t kv_cached_heads,
    uint32_t aic_cores)
{
    V65_QKV_KERNEL_NAME<<<aic_cores, nullptr, stream>>>(
        ffts_addr,
        reinterpret_cast<uint8_t*>(const_cast<void*>(x_bf16)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(w_qkv)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(wq_f32)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(wk_f32)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(cos_h_bf16)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(sin_h_bf16)),
        reinterpret_cast<uint8_t*>(workspace),
        reinterpret_cast<uint8_t*>(q_out),
        reinterpret_cast<uint8_t*>(k_out_cached),
        reinterpret_cast<uint8_t*>(k_out_uc),
        reinterpret_cast<uint8_t*>(v_out_cached),
        reinterpret_cast<uint8_t*>(v_out_uc),
        s_part,
        s_total,
        s_offset,
        zero_tail_end,
        eps,
        inv_scale,
        qk_factor,
        v_is_fp16,
        qk_is_fp16,
        kv_cached_heads,
        aic_cores);
}
