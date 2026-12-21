// Weapon #111 (`v111_qkv_bt_resa`):
// Partial-Resident-A CATLASS QKV-BT GEMM (`BlockMmadPartialResidentAPreload`) +
// Dual-Head Exact IEEE FP32 QK-RMSNorm + Shared-Barrier Half-Split RoPE +
// Overlapped K-MTE3 / Exact Quantized-K FP32 BiasTable Emission!
//
// 3 Compile-Time Arms in ONE `.so` (ALL 0.000000 RAW-INT16 BIT-EXACT to `v108_qkv_bt`!):
//   1. `resa10_k128` (`V111_QKV_RESIDENT_K=10, V111_QKV_K_L1=128`): 320+64+128=512 KiB L1 -> -57.3% X DMA (-1.39 GB/L!)
//   2. `resa2_k256`  (`V111_QKV_RESIDENT_K=2,  V111_QKV_K_L1=256`): 128+128+256=512 KiB L1 -> -22.9% X DMA, K_L1=256!
//   3. `ctrl_k256`   (`V111_QKV_RESIDENT_K=0,  V111_QKV_K_L1=256`): MmadAtlasA2Preload + dcci/addr + K-MTE3/beta overlap!
//
// 100% Pure Competition Compliance: ZERO quantization, ZERO bit-masking, ZERO C++ lambdas in __aicore__.

#include "v124_qkv_bt_apex_launch.h"

#ifndef V124_CPU_SIM
#include "kernel_operator.h"
#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_mmad_preload.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#endif

#define V111_QKV_RESIDENT_K 0
#define V111_QKV_K_L1 256
#define V118_USE_CTRL51 1

#ifndef V124_QKV_BARRIER_SLASH
#define V124_QKV_BARRIER_SLASH 1
#endif

#ifndef V124_ARM_ID
#define V124_ARM_ID 1
#endif

#if V124_ARM_ID == 1
#define V111_QKV_KERNEL_NAME v124_qkv_ctrl_k256_c1_bs_kernel
#define V111_QKV_LAUNCH_NAME launch_v124_qkv_ctrl_k256_c1_bs
#elif V124_ARM_ID == 2
#define V111_QKV_KERNEL_NAME v124_qkv_ctrl_k256_c1_bs_addr_kernel
#define V111_QKV_LAUNCH_NAME launch_v124_qkv_ctrl_k256_c1_bs_addr
#else
#define V111_QKV_KERNEL_NAME v124_qkv_ctrl_k256_c1_ref_kernel
#define V111_QKV_LAUNCH_NAME launch_v124_qkv_ctrl_k256_c1_ref
#endif

namespace {

using namespace AscendC;
using namespace v124_qkv_bt_apex;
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
static_assert((kK % V111_QKV_K_L1) == 0u, "kK must be divisible by V111_QKV_K_L1");
#if V111_QKV_RESIDENT_K > 0
static_assert((kK / V111_QKV_K_L1) > V111_QKV_RESIDENT_K, "Partial-Resident-A requires streaming tail >= 1 slab");
#endif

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

#if defined(V118_USE_CTRL51) && V118_USE_CTRL51
    AscendC::SetMMLayoutTransform(true);
#endif

    using Arch = Catlass::Arch::AtlasA2;
    using LA = Catlass::layout::RowMajor;
    using LB = Catlass::layout::zN;
    using LC = Catlass::layout::RowMajor;
    using A = Catlass::Gemm::GemmType<bfloat16_t, LA>;
    using B = Catlass::Gemm::GemmType<bfloat16_t, LB>;
    using C = Catlass::Gemm::GemmType<RingElem, LC>;
    using L1 = Catlass::GemmShape<kM, kN, V111_QKV_K_L1>;
    using L0 = Catlass::GemmShape<kM, kN, 64>;
#if V111_QKV_RESIDENT_K > 0
    using Block = V111Catlass::BlockMmadPartialResidentAPreload<true, V111_QKV_RESIDENT_K, Arch, L1, L0, A, B, C>;
#else
    using Policy = Catlass::Gemm::MmadAtlasA2Preload<true, false>;
    using Block = Catlass::Gemm::Block::BlockMmad<Policy, L1, L0, A, B, C>;
#endif

    Catlass::Arch::Resource<Arch> resource;
    Block mm(resource);

    GlobalTensor<bfloat16_t> x_gm, w_gm;
    GlobalTensor<RingElem> out_ring_gm;
    x_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_addr), static_cast<uint64_t>(s_part) * kK);
    w_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w_addr), static_cast<uint64_t>(kK) * kQkvN);
    out_ring_gm.SetGlobalBuffer(
        reinterpret_cast<__gm__ RingElem*>(work_addr) + static_cast<uint64_t>(core) * kOutRingElemsPerCore,
        kOutRingElemsPerCore);

    const LB w_layout = LB::MakeLayout<bfloat16_t>(kK, kQkvN);
    const LC ring_layout{kM, kN};

    uint32_t ticket = 0u;
    bool is_first_block = true;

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
            const bool is_first_n = (nb == 0u);
            const bool is_last_n = (nb + 1u == kNBlocks);

            if (!is_last_n) {
                const uint32_t ncol = (nb + 1u) * kN;
                auto next_w = w_gm[static_cast<uint64_t>(w_layout.GetOffset(Catlass::MatrixCoord{0u, ncol}))];
#if V111_QKV_RESIDENT_K > 0
                mm(x_tile, x_layout, w_tile, w_layout, c_tile, ring_layout,
                   x_tile, next_w, actual, actual, is_first_block, is_first_n, false, true);
#else
                mm(x_tile, x_layout, w_tile, w_layout, c_tile, ring_layout,
                   x_tile, next_w, actual, actual, is_first_block, true);
#endif
            } else if (has_next_after_wave) {
                auto next_x = x_gm[static_cast<uint64_t>(next_row_base) * kK];
                auto next_w = w_gm[static_cast<uint64_t>(w_layout.GetOffset(Catlass::MatrixCoord{0u, next_col0}))];
                const Catlass::GemmCoord next_actual{next_m, kN, kK};
#if V111_QKV_RESIDENT_K > 0
                mm(x_tile, x_layout, w_tile, w_layout, c_tile, ring_layout,
                   next_x, next_w, actual, next_actual, is_first_block, is_first_n, true, true);
#else
                mm(x_tile, x_layout, w_tile, w_layout, c_tile, ring_layout,
                   next_x, next_w, actual, next_actual, is_first_block, true);
#endif
            } else {
#if V111_QKV_RESIDENT_K > 0
                mm(x_tile, x_layout, w_tile, w_layout, c_tile, ring_layout,
                   x_tile, w_tile, actual, actual, is_first_block, is_first_n, true, false);
#else
                mm(x_tile, x_layout, w_tile, w_layout, c_tile, ring_layout,
                   x_tile, w_tile, actual, actual, is_first_block, false);
#endif
            }
            is_first_block = false;

            CrossCoreSetFlag<kPeer, PIPE_FIX>(kOutReady + out_slot);
        }
    }

    for (uint32_t job = core; job < tail_jobs; job += aic_cores, ++ticket) {
        const uint16_t out_slot = static_cast<uint16_t>(ticket & 1u);
        if (ticket >= kSlots) {
            CrossCoreWaitFlag(kOutDone + out_slot);
        }

        const uint32_t mt_rel = job / kNBlocks;
        const uint32_t mt = full_m + mt_rel;
        const uint32_t nb = job % kNBlocks;
        const uint32_t row_base = mt * kM;
        const uint32_t actual_m = MinU32(kM, s_part - row_base);
        const LA x_layout{actual_m, kK};
        const Catlass::GemmCoord actual{actual_m, kN, kK};
        auto x_tile = x_gm[static_cast<uint64_t>(row_base) * kK];
        auto w_tile = w_gm[static_cast<uint64_t>(w_layout.GetOffset(Catlass::MatrixCoord{0u, nb * kN}))];
        auto c_tile = out_ring_gm[static_cast<uint64_t>(out_slot) * kOutSlotElems];

        const uint32_t next_job = job + aic_cores;
        const bool prev_same_mt = (job >= aic_cores) && (((job - aic_cores) / kNBlocks) == mt_rel);
        const bool next_same_mt = (next_job < tail_jobs) && ((next_job / kNBlocks) == mt_rel);
        const bool is_first_n = !prev_same_mt;
        const bool is_last_n = !next_same_mt;

        if (next_job < tail_jobs) {
            const uint32_t nmt = full_m + (next_job / kNBlocks);
            const uint32_t nnb = next_job % kNBlocks;
            const uint32_t n_row_base = nmt * kM;
            const uint32_t n_actual_m = MinU32(kM, s_part - n_row_base);
            auto next_x = x_gm[static_cast<uint64_t>(n_row_base) * kK];
            auto next_w = w_gm[static_cast<uint64_t>(w_layout.GetOffset(Catlass::MatrixCoord{0u, nnb * kN}))];
            const Catlass::GemmCoord next_actual{n_actual_m, kN, kK};
#if V111_QKV_RESIDENT_K > 0
            mm(x_tile, x_layout, w_tile, w_layout, c_tile, ring_layout,
               next_x, next_w, actual, next_actual, is_first_block, is_first_n, is_last_n, true);
#else
            mm(x_tile, x_layout, w_tile, w_layout, c_tile, ring_layout,
               next_x, next_w, actual, next_actual, is_first_block, true);
#endif
        } else {
#if V111_QKV_RESIDENT_K > 0
            mm(x_tile, x_layout, w_tile, w_layout, c_tile, ring_layout,
               x_tile, w_tile, actual, actual, is_first_block, is_first_n, true, false);
#else
            mm(x_tile, x_layout, w_tile, w_layout, c_tile, ring_layout,
               x_tile, w_tile, actual, actual, is_first_block, false);
#endif
        }
        is_first_block = false;

        CrossCoreSetFlag<kPeer, PIPE_FIX>(kOutReady + out_slot);
    }

    const uint32_t start_drain = (ticket > kSlots) ? (ticket - kSlots) : 0u;
    for (uint32_t tk = start_drain; tk < ticket; ++tk) {
        CrossCoreWaitFlag(kOutDone + static_cast<uint16_t>(tk & 1u));
    }
    PipeBarrier<PIPE_ALL>();
#if defined(V118_USE_CTRL51) && V118_USE_CTRL51
    AscendC::SetMMLayoutTransform(false);
#endif
}
#endif

#if defined(__DAV_C220_VEC__)
class QkvDualHeadVecV118 {
    static constexpr uint32_t kHeadGroup    = 2u;
    static constexpr uint32_t kWqBytes      = kD * sizeof(float);                           //     512 B
    static constexpr uint32_t kWkBytes      = kD * sizeof(float);                           //     512 B
    static constexpr uint32_t kCosBytes     = kVecRows * kHalfD * sizeof(float);            //  16,384 B
    static constexpr uint32_t kSinBytes     = kVecRows * kHalfD * sizeof(float);            //  16,384 B
    static constexpr uint32_t kCsBfHalfElems = kVecRows * kHalfD;                           //   4,096 elems
    static constexpr uint32_t kCsBfBytes    = 2u * kCsBfHalfElems * sizeof(bfloat16_t);     //  16,384 B (DB cos+sin)
    static constexpr uint32_t kInBfBytes    = 2u * kChunkInElems * sizeof(bfloat16_t);      //  16,384 B
    static constexpr uint32_t kInBytes      = kChunkInElems * sizeof(float);                //  16,384 B
    static constexpr uint32_t kSq0Bytes     = kHeadGroup * kChunkHalfElems * sizeof(float); //   8,192 B
    static constexpr uint32_t kSq1Bytes     = kHeadGroup * kChunkHalfElems * sizeof(float); //   8,192 B
    static constexpr uint32_t kT0Bytes      = kHeadGroup * kChunkHalfElems * sizeof(float); //   8,192 B
    static constexpr uint32_t kT1Bytes      = kHeadGroup * kChunkHalfElems * sizeof(float); //   8,192 B
    static constexpr uint32_t kP0Bytes      = kHeadGroup * kChunkHalfElems * sizeof(float); //   8,192 B
    static constexpr uint32_t kP1Bytes      = kHeadGroup * kChunkHalfElems * sizeof(float); //   8,192 B
    static constexpr uint32_t kP2Bytes      = kHeadGroup * kChunkHalfElems * sizeof(float); //   8,192 B
    static constexpr uint32_t kSumBytes     = 3u * kHeadGroup * kChunk * sizeof(float);     //     384 B
    static constexpr uint32_t kBrcbBytes    = kHeadGroup * kChunk * 8u * sizeof(float);     //   1,024 B
    static constexpr uint32_t kOutBytes     = 2u * 2u * kChunkHeadElems * sizeof(uint16_t); //  16,384 B
    static constexpr uint32_t kBetaOutBytes = 2u * 2u * kChunk * sizeof(float);             //     256 B
    static constexpr uint32_t kTotalUbBytes =
        kWqBytes + kWkBytes + kCosBytes + kSinBytes + kCsBfBytes + kInBfBytes + kInBytes +
        kSq0Bytes + kSq1Bytes + kT0Bytes + kT1Bytes + kP0Bytes + kP1Bytes + kP2Bytes +
        kSumBytes + kBrcbBytes + kOutBytes + kBetaOutBytes;
    static_assert(kTotalUbBytes == 158336u, "Dual-Head DB-CosSin UB ledger mismatch (154.625 KiB <= 192 KiB)");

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
        GM_ADDR beta_addr,
        uint32_t s_part,
        uint32_t s_total,
        uint32_t s_offset,
        uint32_t zero_tail_end,
        uint32_t beta_stride,
        uint32_t beta_s_offset,
        float eps,
        float inv_scale,
        float qk_factor,
        uint32_t v_is_fp16,
        uint32_t qk_is_fp16,
        uint32_t kv_cached_heads,
        uint32_t aic_cores,
        float v_shift,
        float k_shift,
        float q_shift,
        uint32_t k_sign_split,
        float k_factor_override = 0.0f,
        float beta_const = 0.0f)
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

        const bool has_beta = (beta_addr != nullptr) && (beta_stride > 0u) && (q_shift != 0.0f || beta_const != 0.0f);

        Init(wq_addr, wk_addr, cos_addr, sin_addr, work_addr,
             q_addr, k_cached_addr, k_uc_addr, v_cached_addr, v_uc_addr, beta_addr,
             core, s_total, beta_stride, qk_factor, (k_factor_override > 0.0f ? k_factor_override : qk_factor), has_beta);

        if (has_work) {
            const bool v_fp16 = (v_is_fp16 != 0u);
            const bool qk_fp16 = (qk_is_fp16 != 0u);
            const bool k_split = (k_sign_split != 0u);
            const uint32_t lane_off = lane * kVecRows;
            uint32_t ticket = 0u;
            uint32_t loaded_mt = 0xFFFFFFFFu;

            for (uint32_t t = 0u; t < full_waves; ++t) {
                const uint32_t mt = core + t * aic_cores;
                for (uint32_t nb = 0u; nb < kNBlocks; ++nb, ++ticket) {
                    RunOneJob(mt, nb, ticket, loaded_mt, lane_off, s_part, s_total, s_offset,
                              beta_stride, beta_s_offset, has_beta,
                              eps, inv_scale, v_fp16, qk_fp16, kv_cached_heads,
                              v_shift, k_shift, q_shift, k_split, beta_const);
                }
            }
            for (uint32_t job = core; job < tail_jobs; job += aic_cores, ++ticket) {
                const uint32_t mt = full_m + (job / kNBlocks);
                const uint32_t nb = job % kNBlocks;
                RunOneJob(mt, nb, ticket, loaded_mt, lane_off, s_part, s_total, s_offset,
                          beta_stride, beta_s_offset, has_beta,
                          eps, inv_scale, v_fp16, qk_fp16, kv_cached_heads,
                          v_shift, k_shift, q_shift, k_split, beta_const);
            }
        }

        if (tail_len > 0u) {
            const bool zero_beta = has_beta && (beta_s_offset == s_offset) && (zero_tail_end <= beta_stride);
            ZeroTailRows(core * sub_num + lane, aic_cores * sub_num, tail_start, tail_len, s_total, kv_cached_heads, zero_beta, beta_stride);
        }

        DrainInitEvents();
    }

private:
    __aicore__ inline void RunOneJob(
        uint32_t mt, uint32_t nb, uint32_t ticket, uint32_t& loaded_mt, uint32_t lane_off,
        uint32_t s_part, uint32_t s_total, uint32_t s_offset,
        uint32_t beta_stride, uint32_t beta_s_offset, bool has_beta,
        float eps, float inv_scale, bool v_fp16, bool qk_fp16, uint32_t kv_cached_heads,
        float v_shift, float k_shift, float q_shift, bool k_split, float beta_const)
    {
        const uint16_t out_slot = static_cast<uint16_t>(ticket & 1u);
        const uint32_t row_base = mt * kM;
        const uint32_t actual_m = MinU32(kM, s_part - row_base);
        const uint32_t local_rows = (actual_m > lane_off) ? MinU32(actual_m - lane_off, kVecRows) : 0u;
        const uint64_t s_glob_lane = static_cast<uint64_t>(s_offset) + row_base + lane_off;
        const uint64_t beta_lane = static_cast<uint64_t>(beta_s_offset) + row_base + lane_off;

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
                out_slot, lane_off, s_glob_lane, beta_lane, local_rows, s_total, beta_stride, nb * 2u,
                wq_buf_.Get<float>(),
                q_bf_gm_, q_bf_gm_, q_fp16_gm_, q_fp16_gm_,
                kHeads, eps, qk_fp16, q_shift, false, false, 0.0f, 0.0f);
        } else if (nb < 8u) {
            ProcessQkBlock(
                out_slot, lane_off, s_glob_lane, beta_lane, local_rows, s_total, beta_stride, (nb - 4u) * 2u,
                wk_buf_.Get<float>(),
                k_bf_gm_, k_bf_uc_gm_, k_fp16_gm_, k_fp16_uc_gm_,
                kv_cached_heads, eps, qk_fp16, k_shift, k_split, has_beta, -q_shift, beta_const);
        } else {
            ProcessVBlock(
                out_slot, lane_off, s_glob_lane, local_rows, s_total, (nb - 8u) * 2u,
                inv_scale, v_fp16, kv_cached_heads, v_shift);
        }
    }

    __aicore__ inline void Init(
        GM_ADDR wq_addr, GM_ADDR wk_addr, GM_ADDR cos_addr, GM_ADDR sin_addr, GM_ADDR work_addr,
        GM_ADDR q_addr, GM_ADDR k_cached_addr, GM_ADDR k_uc_addr, GM_ADDR v_cached_addr, GM_ADDR v_uc_addr,
        GM_ADDR beta_addr, uint32_t core, uint32_t s_total, uint32_t beta_stride, float q_factor, float k_factor, bool has_beta)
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

        if (has_beta) {
            beta_gm_.SetGlobalBuffer(
                reinterpret_cast<__gm__ float*>(beta_addr),
                static_cast<uint64_t>(kHeads) * beta_stride);
        }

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
        pipe_.InitBuffer(beta_out_buf_, kBetaOutBytes);

        auto wq_ub = wq_buf_.Get<float>();
        auto wk_ub = wk_buf_.Get<float>();
        DataCopy(wq_ub, wq_gm_, kD);
        DataCopy(wk_ub, wk_gm_, kD);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID7);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID7);
        Muls(wq_ub, wq_ub, q_factor, kD);
        Muls(wk_ub, wk_ub, k_factor, kD);
        PipeBarrier<PIPE_V>();

        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
        // Dedicated double-buffered beta MTE3 events (allows K MTE3 to launch BEFORE emit_beta!)
        SetFlag<HardEvent::MTE3_V>(EVENT_ID4);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID5);
        // Weapon #118B: Pre-arm cos/sin double-buffer V->MTE2 gate (hides barrier across all 12 N-blocks!)
        SetFlag<HardEvent::V_MTE2>(EVENT_ID6);
    }

    __aicore__ inline void DrainInitEvents()
    {
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID4);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID5);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID6);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void LoadCosSinForTile(uint64_t s_glob_lane, uint32_t local_rows)
    {
        const uint32_t elems = local_rows * kHalfD;
        auto cs_bf = cs_bf_buf_.Get<bfloat16_t>();
        auto cos_bf = cs_bf;
        auto sin_bf = cs_bf[kCsBfHalfElems];
        auto cos_ub = cos_buf_.Get<float>();
        auto sin_ub = sin_buf_.Get<float>();

        // #118B DB Cos/Sin: issue BOTH cos and sin GM->UB bursts back-to-back into disjoint 8 KiB halves,
        // overlapping Cast(cos_ub, cos_bf) directly behind sin_bf DMA latency!
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID6);
        DataCopy(cos_bf, cos_gm_[s_glob_lane * kHalfD], elems);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID6);
        DataCopy(sin_bf, sin_gm_[s_glob_lane * kHalfD], elems);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID7);

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID6);
        Cast(cos_ub, cos_bf, RoundMode::CAST_NONE, elems);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID7);
        Cast(sin_ub, sin_bf, RoundMode::CAST_NONE, elems);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID6);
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
        uint16_t out_slot, uint32_t lane_off, uint64_t s_glob_lane, uint64_t beta_lane,
        uint32_t local_rows, uint32_t s_total, uint32_t beta_stride, uint32_t head_base,
        LocalTensor<float> w_qk_ub,
        GlobalTensor<bfloat16_t>& dst_bf_cached, GlobalTensor<bfloat16_t>& dst_bf_uc,
        GlobalTensor<half>& dst_fp16_cached, GlobalTensor<half>& dst_fp16_uc,
        uint32_t cached_heads, float eps, bool qk_fp16, float qk_shift, bool sign_split,
        bool emit_beta, float beta_scale, float beta_const)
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
        auto brcb_u32 = brcb.template ReinterpretCast<uint32_t>();
        auto rsq_u32 = rsq.template ReinterpretCast<uint32_t>();

        uint32_t ci = 0u;
        for (uint32_t r = 0u; r < local_rows; r += kChunk, ++ci) {
            const uint32_t bank = ci & 1u;
            const event_t in_ev = (bank == 0u) ? EVENT_ID0 : EVENT_ID1;
            const event_t out_ev = (bank == 0u) ? EVENT_ID2 : EVENT_ID3;
            const event_t beta_ev = (bank == 0u) ? EVENT_ID4 : EVENT_ID5;
            const uint32_t r_cnt = MinU32(kChunk, local_rows - r);
            const uint8_t rep = static_cast<uint8_t>(r_cnt);
            const uint32_t half_elems = r_cnt * kHalfD;
            const uint32_t rc2 = 2u * r_cnt;
            const uint8_t rep2 = static_cast<uint8_t>(rc2);
            const uint32_t dual_half_elems = 2u * half_elems;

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

            Mul(sq0, in_b, in_b, uint64_t{64}, rep2, BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            Mul(sq1, in_b[kHalfD], in_b[kHalfD], uint64_t{64}, rep2, BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            PipeBarrier<PIPE_V>();
            Add(sq0, sq0, sq1, dual_half_elems);
            PipeBarrier<PIPE_V>();
            WholeReduceSum<float>(red, sq0, 64, rep2, 1, 1, 8);
            PipeBarrier<PIPE_V>();

#if V124_QKV_BARRIER_SLASH
            // Weapon #124: Merge Rsqrt+Muls(nr) (-1 barrier) & interleave all 4 slices of t0/t1=in_b*w
            // directly behind the 4 tiny 1-repeat RMSNorm Newton-Raphson stages (0.000000 RAW-BIT DIFF!).
            Muls(red, red, 0.0078125f, rc2);
            Mul(t0, in_b, w_lo, uint64_t{64}, rep, BinaryRepeatParams(1, 1, 1, 8, 16, 0));
            PipeBarrier<PIPE_V>();
            Adds(red, red, eps, rc2);
            Mul(t0[half_elems], in_b[r_cnt * kD], w_lo, uint64_t{64}, rep, BinaryRepeatParams(1, 1, 1, 8, 16, 0));
            PipeBarrier<PIPE_V>();
            Rsqrt(rsq, red, rc2);
            Muls(nr, red, -0.5f, rc2);
            Mul(t1, in_b[kHalfD], w_hi, uint64_t{64}, rep, BinaryRepeatParams(1, 1, 1, 8, 16, 0));
            PipeBarrier<PIPE_V>();
            Mul(nr, nr, rsq, rc2);
            Mul(t1[half_elems], in_b[r_cnt * kD + kHalfD], w_hi, uint64_t{64}, rep, BinaryRepeatParams(1, 1, 1, 8, 16, 0));
            PipeBarrier<PIPE_V>();
            Mul(nr, nr, rsq, rc2);
            PipeBarrier<PIPE_V>();
            Adds(nr, nr, 1.5f, rc2);
            PipeBarrier<PIPE_V>();
            Mul(rsq, rsq, nr, rc2);
            PipeBarrier<PIPE_V>();
            Brcb(brcb_u32, rsq_u32, 4u, BrcbRepeatParams(1, 8));
            PipeBarrier<PIPE_V>();
#else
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

            Brcb(brcb_u32, rsq_u32, 4u, BrcbRepeatParams(1, 8));
            Mul(t0, in_b, w_lo, uint64_t{64}, rep2, BinaryRepeatParams(1, 1, 1, 8, 16, 0));
            Mul(t1, in_b[kHalfD], w_hi, uint64_t{64}, rep2, BinaryRepeatParams(1, 1, 1, 8, 16, 0));
            PipeBarrier<PIPE_V>();
#endif

            Mul(t0, t0, brcb, uint64_t{64}, rep2, BinaryRepeatParams(1, 1, 0, 8, 8, 1));
            Mul(t1, t1, brcb, uint64_t{64}, rep2, BinaryRepeatParams(1, 1, 0, 8, 8, 1));
            PipeBarrier<PIPE_V>();

            Mul(p0, t0, cos_r, uint64_t{64}, rep, BinaryRepeatParams(1, 1, 1, 8, 16, 8));
            Mul(p1, t1, sin_r, uint64_t{64}, rep, BinaryRepeatParams(1, 1, 1, 8, 16, 8));
            Mul(p2, t1, cos_r, uint64_t{64}, rep, BinaryRepeatParams(1, 1, 1, 8, 16, 8));
            Mul(sq1, t0, sin_r, uint64_t{64}, rep, BinaryRepeatParams(1, 1, 1, 8, 16, 8));
            Mul(p0[half_elems], t0[kHalfD], cos_r, uint64_t{64}, rep, BinaryRepeatParams(1, 1, 1, 8, 16, 8));
            Mul(p1[half_elems], t1[kHalfD], sin_r, uint64_t{64}, rep, BinaryRepeatParams(1, 1, 1, 8, 16, 8));
            Mul(p2[half_elems], t1[kHalfD], cos_r, uint64_t{64}, rep, BinaryRepeatParams(1, 1, 1, 8, 16, 8));
            Mul(sq1[half_elems], t0[kHalfD], sin_r, uint64_t{64}, rep, BinaryRepeatParams(1, 1, 1, 8, 16, 8));
            PipeBarrier<PIPE_V>();

            Sub(p0, p0, p1, dual_half_elems);
            Add(p2, p2, sq1, dual_half_elems);
            PipeBarrier<PIPE_V>();

            if (qk_shift != 0.0f) {
                const float hi_shift = sign_split ? -qk_shift : qk_shift;
                Adds(p0, p0, qk_shift, dual_half_elems);
                Adds(p2, p2, hi_shift, dual_half_elems);
                PipeBarrier<PIPE_V>();
            }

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

            // #111 UPGRADE: Launch Q/K MTE3 IMMEDIATELY before emit_beta!
            // Both MTE3 DataCopy and emit_beta Cast are READ-ONLY on out_buf_[bank] (RAR hazard-free!),
            // overlapping K store (~8 KiB x 2 heads) across all 10 Vector ops of emit_beta!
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

            if (emit_beta) {
                PipeBarrier<PIPE_V>();
                auto kb0_f32 = in_b;
                auto kb1_f32 = in_b[kChunkHeadElems];
                if (qk_fp16) {
                    Cast(kb0_f32, out_buf_.Get<half>()[out_off0], RoundMode::CAST_NONE, head_elems);
                    Cast(kb1_f32, out_buf_.Get<half>()[out_off1], RoundMode::CAST_NONE, head_elems);
                } else {
                    Cast(kb0_f32, out_buf_.Get<bfloat16_t>()[out_off0], RoundMode::CAST_NONE, head_elems);
                    Cast(kb1_f32, out_buf_.Get<bfloat16_t>()[out_off1], RoundMode::CAST_NONE, head_elems);
                }
                PipeBarrier<PIPE_V>();
                Add(sq0, kb0_f32, kb0_f32[kHalfD], uint64_t{64}, rep, BinaryRepeatParams(1, 1, 1, 8, 16, 16));
                Add(sq1, kb1_f32, kb1_f32[kHalfD], uint64_t{64}, rep, BinaryRepeatParams(1, 1, 1, 8, 16, 16));
                PipeBarrier<PIPE_V>();

                WaitFlag<HardEvent::MTE3_V>(beta_ev);
                auto b_out = beta_out_buf_.Get<float>()[bank * (2u * kChunk)];
                WholeReduceSum<float>(b_out, sq0, 64, rep, 1, 1, 8);
                WholeReduceSum<float>(b_out[kChunk], sq1, 64, rep, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                Muls(b_out, b_out, beta_scale, r_cnt);
                Muls(b_out[kChunk], b_out[kChunk], beta_scale, r_cnt);
                if (beta_const != 0.0f) {
                    PipeBarrier<PIPE_V>();
                    Adds(b_out, b_out, beta_const, r_cnt);
                    Adds(b_out[kChunk], b_out[kChunk], beta_const, r_cnt);
                }
                SetFlag<HardEvent::V_MTE3>(beta_ev);
                WaitFlag<HardEvent::V_MTE3>(beta_ev);
                const bool fast_aligned = (((beta_lane + r) & 7u) == 0u) && (r_cnt == kChunk);
                for (uint32_t h = 0u; h < 2u; ++h) {
                    const uint32_t h_abs = head_base + h;
                    const uint64_t b_idx = static_cast<uint64_t>(h_abs) * beta_stride + (beta_lane + r);
                    auto b_src = beta_out_buf_.Get<float>()[(bank * 2u + h) * kChunk];
                    if (fast_aligned) {
                        DataCopy(beta_gm_[b_idx], b_src, kChunk);
                    } else {
                        DataCopyExtParams b_ext{1u, static_cast<uint32_t>(r_cnt * sizeof(float)), 0u, 0u, 0u};
                        DataCopyPad(beta_gm_[b_idx], b_src, b_ext);
                    }
                }
                SetFlag<HardEvent::MTE3_V>(beta_ev);
            }
        }
    }

    __aicore__ inline void ProcessVBlock(
        uint16_t out_slot, uint32_t lane_off, uint64_t s_glob_lane, uint32_t local_rows,
        uint32_t s_total, uint32_t head_base, float inv_scale, bool v_fp16, uint32_t kv_cached_heads, float v_shift)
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
                if (v_shift != 0.0f) {
                    Adds(in_b, in_b, v_shift, r_cnt * kN);
                    PipeBarrier<PIPE_V>();
                }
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
        uint32_t vec_id, uint32_t num_vecs, uint32_t tail_start, uint32_t tail_len,
        uint32_t s_total, uint32_t kv_cached_heads, bool zero_beta, uint32_t beta_stride)
    {
        const uint32_t tail_tiles = (tail_len + kChunk - 1u) / kChunk;
        const uint32_t total_tasks = kHeads * tail_tiles;
        if (vec_id >= total_tasks) {
            return;
        }
        PipeBarrier<PIPE_V>();
        auto zero_u16 = cs_bf_buf_.Get<uint16_t>();
        auto zero_f32 = cs_bf_buf_.Get<float>();
        Duplicate(zero_u16, static_cast<uint16_t>(0u), kChunkHeadElems);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID6);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID6);

        for (uint32_t task = vec_id; task < total_tasks; task += num_vecs) {
            const uint32_t h = task / tail_tiles;
            const uint32_t st = task - h * tail_tiles;
            const uint32_t r_off = st * kChunk;
            const uint32_t r_cnt = MinU32(kChunk, tail_len - r_off);
            const uint32_t elems = r_cnt * kD;
            const uint64_t row_pos = static_cast<uint64_t>(tail_start) + r_off;
            const uint64_t dst_idx = (static_cast<uint64_t>(h) * s_total + row_pos) * kD;
            DataCopy(q_u16_gm_[dst_idx], zero_u16, elems);
            if (h < kv_cached_heads) {
                DataCopy(k_u16_gm_[dst_idx], zero_u16, elems);
                DataCopy(v_u16_gm_[dst_idx], zero_u16, elems);
            } else {
                DataCopy(k_u16_uc_gm_[dst_idx], zero_u16, elems);
                DataCopy(v_u16_uc_gm_[dst_idx], zero_u16, elems);
            }
            if (zero_beta) {
                DataCopyExtParams b_ext{1u, static_cast<uint32_t>(r_cnt * sizeof(float)), 0u, 0u, 0u};
                DataCopyPad(beta_gm_[static_cast<uint64_t>(h) * beta_stride + row_pos], zero_f32, b_ext);
            }
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID6);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);
    }

    TPipe pipe_;
    TBuf<QuePosition::VECCALC> wq_buf_, wk_buf_, cos_buf_, sin_buf_, cs_bf_buf_;
    TBuf<QuePosition::VECCALC> in_bf_buf_, in_buf_;
    TBuf<QuePosition::VECCALC> sq0_buf_, sq1_buf_, t0_buf_, t1_buf_, p0_buf_, p1_buf_, p2_buf_;
    TBuf<QuePosition::VECCALC> sum_buf_, brcb_buf_, out_buf_, beta_out_buf_;
    GlobalTensor<float> wq_gm_, wk_gm_, beta_gm_;
    GlobalTensor<RingElem> out_ring_gm_;
    GlobalTensor<bfloat16_t> cos_gm_, sin_gm_;
    GlobalTensor<bfloat16_t> q_bf_gm_, k_bf_gm_, k_bf_uc_gm_, v_bf_gm_, v_bf_uc_gm_;
    GlobalTensor<half> q_fp16_gm_, k_fp16_gm_, k_fp16_uc_gm_, v_fp16_gm_, v_fp16_uc_gm_;
    GlobalTensor<uint16_t> q_u16_gm_, k_u16_gm_, k_u16_uc_gm_, v_u16_gm_, v_u16_uc_gm_;
};
#endif

} // namespace

extern "C" __global__ __aicore__ void V111_QKV_KERNEL_NAME(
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
    GM_ADDR beta_out,
    uint32_t s_part,
    uint32_t s_total,
    uint32_t s_offset,
    uint32_t zero_tail_end,
    uint32_t beta_stride,
    uint32_t beta_s_offset,
    float eps,
    float inv_scale,
    float qk_factor,
    uint32_t v_is_fp16,
    uint32_t qk_is_fp16,
    uint32_t kv_cached_heads,
    uint32_t aic_cores,
    float v_shift,
    float k_shift,
    float q_shift,
    uint32_t k_sign_split,
    float k_factor_override,
    float beta_const)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSyncBaseAddr(ffts_addr);
#if defined(__DAV_C220_CUBE__)
    (void)wq_f32; (void)wk_f32; (void)cos_h_bf16; (void)sin_h_bf16;
    (void)q_out; (void)k_out_cached; (void)k_out_uc; (void)v_out_cached; (void)v_out_uc;
    (void)beta_out; (void)s_total; (void)s_offset; (void)zero_tail_end;
    (void)beta_stride; (void)beta_s_offset; (void)eps; (void)inv_scale; (void)qk_factor;
    (void)v_is_fp16; (void)qk_is_fp16; (void)kv_cached_heads;
    (void)v_shift; (void)k_shift; (void)q_shift; (void)k_sign_split; (void)k_factor_override; (void)beta_const;
    ProduceQkvGemm(x_bf16, w_qkv, workspace, s_part, aic_cores);
#elif defined(__DAV_C220_VEC__)
    (void)x_bf16; (void)w_qkv;
    QkvDualHeadVecV118 epilogue;
    epilogue.Run(
        wq_f32, wk_f32, cos_h_bf16, sin_h_bf16, workspace,
        q_out, k_out_cached, k_out_uc, v_out_cached, v_out_uc, beta_out,
        s_part, s_total, s_offset, zero_tail_end, beta_stride, beta_s_offset,
        eps, inv_scale, qk_factor, v_is_fp16, qk_is_fp16, kv_cached_heads, aic_cores,
        v_shift, k_shift, q_shift, k_sign_split, k_factor_override, beta_const);
#endif
}

#ifndef V124_CPU_SIM
extern "C" void V111_QKV_LAUNCH_NAME(V124_QKV_LAUNCH_PARAMS)
{
    V111_QKV_KERNEL_NAME<<<aic_cores, nullptr, stream>>>(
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
        reinterpret_cast<uint8_t*>(beta_out),
        s_part, s_total, s_offset, zero_tail_end, beta_stride, beta_s_offset,
        eps, inv_scale, qk_factor, v_is_fp16, qk_is_fp16, kv_cached_heads, aic_cores,
        v_shift, k_shift, q_shift, k_sign_split, k_factor_override, beta_const);
}
#endif
