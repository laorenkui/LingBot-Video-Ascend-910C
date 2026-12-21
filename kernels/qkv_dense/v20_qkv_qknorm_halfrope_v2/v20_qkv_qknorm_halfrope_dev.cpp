// v20_qkv_qknorm_halfrope_v2:
// Fused Pure-BF16 CATLASS QKV GEMM + Exact IEEE FP32 QK-RMSNorm + Half-Split RoPE + V Scale/Cast + BNSD + TailPad
//
// Wave 23 Upgrades over v1:
//   1. Optional Fixpipe F322BF16 out_ring (V20_QKV_C_BF16=1):
//      - Halves L2 out_ring footprint (2.5 MiB @ 20 AIC vs 5.0 MiB) & halves AIV PIPE_MTE2 read traffic!
//      - Releases MTE2 bank immediately after BF16->FP32 Cast for deeper MTE2 || V overlap!
//      - Matches F.linear(BF16) -> FP32 QK-RMSNorm + Half-Split RoPE mathematically (eliminates FP32-ring
//        chaos drift vs v18_champ baseline while keeping 100% strict IEEE FP32 norm_q/norm_k/RoPE!).
//   2. Host splits uc_out into independent uc_q (default 1) and uc_kv (default 0) matching v19_fa's
//      UC Q-read + L2-hot K/V-read access pattern (zero dirty Q L2 pollution, zero cold K/V bypass!).
//   3. Zero uint32->float casts in __aicore__ code (dav-2201 BiSheng clean).
//
// Compile-time selectors:
//   V20_QKV_B_LAYOUT == 0 -> layout::zN ([2048, 3072] BF16 FRACTAL_NZ)
//   V20_QKV_B_LAYOUT == 1 -> layout::ColumnMajor (ND [3072, 2048] BF16)
//   V20_QKV_C_BF16   == 0 -> FP32 out_ring (256 KiB/core)
//   V20_QKV_C_BF16   == 1 -> BF16 out_ring via hardware Fixpipe F322BF16 (128 KiB/core)

#include "v20_qkv_qknorm_halfrope_launch.h"
#include "kernel_operator.h"
#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_mmad_preload.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"

#ifndef V20_QKV_B_LAYOUT
#define V20_QKV_B_LAYOUT 0
#endif

#ifndef V20_QKV_C_BF16
#define V20_QKV_C_BF16 1
#endif

#ifndef V20_QKV_K_L1
#define V20_QKV_K_L1 256
#endif

#if V20_QKV_B_LAYOUT == 0 && V20_QKV_C_BF16 == 0
#define V20_QKV_KERNEL_NAME v20_qkv_v2_nz_fp32_kernel
#define V20_QKV_LAUNCH_NAME launch_v20_qkv_v2_nz_fp32
#elif V20_QKV_B_LAYOUT == 1 && V20_QKV_C_BF16 == 0
#define V20_QKV_KERNEL_NAME v20_qkv_v2_cm_fp32_kernel
#define V20_QKV_LAUNCH_NAME launch_v20_qkv_v2_cm_fp32
#elif V20_QKV_B_LAYOUT == 0 && V20_QKV_C_BF16 == 1
#define V20_QKV_KERNEL_NAME v20_qkv_v2_nz_bf16_kernel
#define V20_QKV_LAUNCH_NAME launch_v20_qkv_v2_nz_bf16
#elif V20_QKV_B_LAYOUT == 1 && V20_QKV_C_BF16 == 1
#define V20_QKV_KERNEL_NAME v20_qkv_v2_cm_bf16_kernel
#define V20_QKV_LAUNCH_NAME launch_v20_qkv_v2_cm_bf16
#else
#error "Unsupported V20_QKV_B_LAYOUT / V20_QKV_C_BF16 combination"
#endif

namespace {

using namespace AscendC;
using namespace v20_qkv_v2;
using Arch = Catlass::Arch::AtlasA2;

#if V20_QKV_C_BF16 == 1
using RingElem = bfloat16_t;
#else
using RingElem = float;
#endif

constexpr uint32_t kVecRows = kM / 2u;                 // 64 rows per AIV lane
constexpr uint32_t kChunk = 16u;                       // 16 rows per double-buffered chunk (4 chunks / lane)
constexpr uint32_t kChunkInElems = kChunk * kN;        // 4096 elems
constexpr uint32_t kChunkHalfElems = kChunk * kHalfD;  // 1024 floats (4 KiB)
constexpr uint32_t kChunkHeadElems = kChunk * kD;      // 2048 elems (4 KiB bf16/fp16)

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
    if (core >= aic_cores || core >= total_m_tiles || s_part == 0u) {
        return;
    }

    const uint32_t local_m_tiles = (total_m_tiles - 1u - core) / aic_cores + 1u;

    using LA = Catlass::layout::RowMajor;
#if V20_QKV_B_LAYOUT == 0
    using LB = Catlass::layout::zN;
#else
    using LB = Catlass::layout::ColumnMajor;
#endif
    using LC = Catlass::layout::RowMajor;
    using A = Catlass::Gemm::GemmType<bfloat16_t, LA>;
    using B = Catlass::Gemm::GemmType<bfloat16_t, LB>;
    using C = Catlass::Gemm::GemmType<RingElem, LC>;
    using L1 = Catlass::GemmShape<kM, kN, V20_QKV_K_L1>;
    using L0 = Catlass::GemmShape<kM, kN, 64>;
    using Policy = Catlass::Gemm::MmadAtlasA2Preload<true, false>;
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

#if V20_QKV_B_LAYOUT == 0
    const LB w_layout = LB::MakeLayout<bfloat16_t>(kK, kQkvN);
#else
    const LB w_layout{kK, kQkvN};
#endif
    const LC ring_layout{kM, kN};

    uint32_t ticket = 0u;
    bool is_first_block = true;

    for (uint32_t t = 0u; t < local_m_tiles; ++t) {
        const uint32_t g = core + t * aic_cores;
        const uint32_t row_base = g * kM;
        const uint32_t actual_m = MinU32(kM, s_part - row_base);
        const LA x_layout{actual_m, kK};
        const Catlass::GemmCoord actual{actual_m, kN, kK};
        auto x_tile = x_gm[static_cast<uint64_t>(row_base) * kK];

        const bool has_next_t = (t + 1u) < local_m_tiles;
        uint32_t next_row_base = row_base;
        uint32_t next_m = actual_m;
        if (has_next_t) {
            const uint32_t ng = g + aic_cores;
            next_row_base = ng * kM;
            next_m = MinU32(kM, s_part - next_row_base);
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
            } else if (has_next_t) {
                auto next_x = x_gm[static_cast<uint64_t>(next_row_base) * kK];
                auto next_w = w_gm[static_cast<uint64_t>(w_layout.GetOffset(Catlass::MatrixCoord{0u, 0u}))];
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

    const uint32_t start_drain = (ticket > kSlots) ? (ticket - kSlots) : 0u;
    for (uint32_t tk = start_drain; tk < ticket; ++tk) {
        CrossCoreWaitFlag(kOutDone + static_cast<uint16_t>(tk & 1u));
    }
    PipeBarrier<PIPE_ALL>();
}
#endif

#if defined(__DAV_C220_VEC__)
class QkvQkNormHalfRopeVecV2 {
    // Disjoint TBuf layout (ZERO UB aliasing, 117.7 KiB <= 192.0 KiB AtlasA2 UB in BOTH FP32 and BF16 ring modes!):
    static constexpr uint32_t kWqBytes    = kD * sizeof(float);                           //     512 B
    static constexpr uint32_t kWkBytes    = kD * sizeof(float);                           //     512 B
    static constexpr uint32_t kCosBytes   = kVecRows * kHalfD * sizeof(float);            //  16,384 B
    static constexpr uint32_t kSinBytes   = kVecRows * kHalfD * sizeof(float);            //  16,384 B
    static constexpr uint32_t kCsBfBytes  = kVecRows * kHalfD * sizeof(bfloat16_t);       //   8,192 B (also tail zero)
#if V20_QKV_C_BF16 == 1
    static constexpr uint32_t kInBfBytes  = 2u * kChunkInElems * sizeof(bfloat16_t);      //  16,384 B (2 banks bf16)
    static constexpr uint32_t kInBytes    = kChunkInElems * sizeof(float);                //  16,384 B (1 bank f32 cast)
#else
    static constexpr uint32_t kInBfBytes  = 0u;
    static constexpr uint32_t kInBytes    = 2u * kChunkInElems * sizeof(float);           //  32,768 B (2 banks f32)
#endif
    static constexpr uint32_t kSq0Bytes   = kChunkHalfElems * sizeof(float);              //   4,096 B
    static constexpr uint32_t kSq1Bytes   = kChunkHalfElems * sizeof(float);              //   4,096 B
    static constexpr uint32_t kT0Bytes    = kChunkHalfElems * sizeof(float);              //   4,096 B
    static constexpr uint32_t kT1Bytes    = kChunkHalfElems * sizeof(float);              //   4,096 B
    static constexpr uint32_t kP0Bytes    = kChunkHalfElems * sizeof(float);              //   4,096 B
    static constexpr uint32_t kP1Bytes    = kChunkHalfElems * sizeof(float);              //   4,096 B
    static constexpr uint32_t kP2Bytes    = kChunkHalfElems * sizeof(float);              //   4,096 B
    static constexpr uint32_t kSumBytes   = 3u * kChunk * sizeof(float);                  //     192 B
    static constexpr uint32_t kBrcbBytes  = kChunk * 8u * sizeof(float);                  //     512 B
    static constexpr uint32_t kOutBytes   = 2u * 2u * kChunkHeadElems * sizeof(uint16_t); //  16,384 B
    static constexpr uint32_t kTotalUbBytes =
        kWqBytes + kWkBytes + kCosBytes + kSinBytes + kCsBfBytes + kInBfBytes + kInBytes +
        kSq0Bytes + kSq1Bytes + kT0Bytes + kT1Bytes + kP0Bytes + kP1Bytes + kP2Bytes +
        kSumBytes + kBrcbBytes + kOutBytes; // 120,512 B (117.7 KiB)
    static_assert(kTotalUbBytes <= Arch::UB_SIZE, "QkvQkNormHalfRopeVecV2 UB exceeds 192 KiB");

public:
    __aicore__ inline void Run(
        GM_ADDR wq_addr,
        GM_ADDR wk_addr,
        GM_ADDR cos_addr,
        GM_ADDR sin_addr,
        GM_ADDR work_addr,
        GM_ADDR q_addr,
        GM_ADDR k_addr,
        GM_ADDR v_addr,
        uint32_t s_part,
        uint32_t s_total,
        uint32_t s_offset,
        uint32_t zero_tail_end,
        float eps,
        float inv_scale,
        float qk_factor,
        uint32_t v_is_fp16,
        uint32_t qk_is_fp16,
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
        if (core >= total_m_tiles && tail_len == 0u) {
            return;
        }

        Init(wq_addr, wk_addr, cos_addr, sin_addr, work_addr, q_addr, k_addr, v_addr,
             core, s_total, qk_factor);

        if (core < total_m_tiles && s_part > 0u) {
            const uint32_t local_m_tiles = (total_m_tiles - 1u - core) / aic_cores + 1u;
            const bool v_fp16 = (v_is_fp16 != 0u);
            const bool qk_fp16 = (qk_is_fp16 != 0u);
            uint32_t ticket = 0u;

            for (uint32_t t = 0u; t < local_m_tiles; ++t) {
                const uint32_t g = core + t * aic_cores;
                const uint32_t row_base = g * kM;
                const uint32_t actual_m = MinU32(kM, s_part - row_base);
                const uint32_t lane_off = lane * kVecRows;
                const uint32_t local_rows = (actual_m > lane_off) ? MinU32(actual_m - lane_off, kVecRows) : 0u;
                const uint64_t s_glob_lane = static_cast<uint64_t>(s_offset) + row_base + lane_off;

                if (local_rows > 0u) {
                    LoadCosSinForTile(s_glob_lane, local_rows);
                }

                for (uint32_t nb = 0u; nb < kNBlocks; ++nb, ++ticket) {
                    const uint16_t out_slot = static_cast<uint16_t>(ticket & 1u);
                    CrossCoreWaitFlag(kOutReady + out_slot);
                    if (local_rows == 0u) {
                        CrossCoreSetFlag<kPeer, PIPE_MTE2>(kOutDone + out_slot);
                        continue;
                    }

                    if (nb < 4u) {
                        ProcessQkBlock(
                            out_slot, lane_off, s_glob_lane, local_rows, s_total,
                            nb * 2u, wq_buf_.Get<float>(), q_bf_gm_, q_fp16_gm_, eps, qk_fp16);
                    } else if (nb < 8u) {
                        ProcessQkBlock(
                            out_slot, lane_off, s_glob_lane, local_rows, s_total,
                            (nb - 4u) * 2u, wk_buf_.Get<float>(), k_bf_gm_, k_fp16_gm_, eps, qk_fp16);
                    } else {
                        ProcessVBlock(
                            out_slot, lane_off, s_glob_lane, local_rows, s_total,
                            (nb - 8u) * 2u, inv_scale, v_fp16);
                    }
                }
            }
        }

        if (tail_len > 0u) {
            ZeroTailRows(core * sub_num + lane, aic_cores * sub_num, tail_start, tail_len, s_total);
        }

        DrainInitEvents();
    }

private:
    __aicore__ inline void Init(
        GM_ADDR wq_addr,
        GM_ADDR wk_addr,
        GM_ADDR cos_addr,
        GM_ADDR sin_addr,
        GM_ADDR work_addr,
        GM_ADDR q_addr,
        GM_ADDR k_addr,
        GM_ADDR v_addr,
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
        k_bf_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_addr), bnsd_elems);
        v_bf_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v_addr), bnsd_elems);
        q_fp16_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(q_addr), bnsd_elems);
        k_fp16_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(k_addr), bnsd_elems);
        v_fp16_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(v_addr), bnsd_elems);
        q_u16_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(q_addr), bnsd_elems);
        k_u16_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(k_addr), bnsd_elems);
        v_u16_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(v_addr), bnsd_elems);

        pipe_.InitBuffer(wq_buf_, kWqBytes);
        pipe_.InitBuffer(wk_buf_, kWkBytes);
        pipe_.InitBuffer(cos_buf_, kCosBytes);
        pipe_.InitBuffer(sin_buf_, kSinBytes);
        pipe_.InitBuffer(cs_bf_buf_, kCsBfBytes);
#if V20_QKV_C_BF16 == 1
        pipe_.InitBuffer(in_bf_buf_, kInBfBytes);
#endif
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
#if V20_QKV_C_BF16 == 1
        auto in_b = in_bf_buf_.Get<bfloat16_t>()[bank * kChunkInElems];
        DataCopy(in_b, out_ring_gm_[off], elems);
#else
        auto in_b = in_buf_.Get<float>()[bank * kChunkInElems];
        DataCopy(in_b, out_ring_gm_[off], elems);
#endif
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
        GlobalTensor<bfloat16_t>& dst_bf_gm,
        GlobalTensor<half>& dst_fp16_gm,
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
        auto rsq = red[kChunk];
        auto nr = red[2u * kChunk];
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

#if V20_QKV_C_BF16 == 1
            auto in_bf = in_bf_buf_.Get<bfloat16_t>()[bank * kChunkInElems];
            auto in_b = in_buf_.Get<float>();
            Cast(in_b, in_bf, RoundMode::CAST_NONE, r_cnt * kN);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(in_ev);
#else
            auto in_b = in_buf_.Get<float>()[bank * kChunkInElems];
#endif

            for (uint32_t h = 0u; h < 2u; ++h) {
                const uint32_t h_off = h * kD;
                Mul(sq0, in_b[h_off], in_b[h_off], uint64_t{64}, rep, BinaryRepeatParams(1, 1, 1, 8, 32, 32));
                Mul(sq1, in_b[h_off + kHalfD], in_b[h_off + kHalfD], uint64_t{64}, rep, BinaryRepeatParams(1, 1, 1, 8, 32, 32));
                PipeBarrier<PIPE_V>();
                Add(sq0, sq0, sq1, half_elems);
                PipeBarrier<PIPE_V>();
                WholeReduceSum<float>(red, sq0, 64, rep, 1, 1, 8);
                PipeBarrier<PIPE_V>();

                Muls(red, red, 0.0078125f, r_cnt); // exact 1/128 (dav-2201 forbids uint32->float cast)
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

#if V20_QKV_C_BF16 == 0
            SetFlag<HardEvent::V_MTE2>(in_ev);
#endif
            SetFlag<HardEvent::V_MTE3>(out_ev);
            WaitFlag<HardEvent::V_MTE3>(out_ev);

            const uint32_t head_elems = r_cnt * kD;
            for (uint32_t h = 0u; h < 2u; ++h) {
                const uint32_t out_off = (bank * 2u + h) * kChunkHeadElems;
                const uint64_t dst_idx =
                    (static_cast<uint64_t>(head_base + h) * s_total + (s_glob_lane + r)) * kD;
                if (qk_fp16) {
                    DataCopy(dst_fp16_gm[dst_idx], out_buf_.Get<half>()[out_off], head_elems);
                } else {
                    DataCopy(dst_bf_gm[dst_idx], out_buf_.Get<bfloat16_t>()[out_off], head_elems);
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
        bool v_fp16)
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

#if V20_QKV_C_BF16 == 1
            auto in_bf = in_bf_buf_.Get<bfloat16_t>()[bank * kChunkInElems];
            auto in_b = in_buf_.Get<float>();
            Cast(in_b, in_bf, RoundMode::CAST_NONE, r_cnt * kN);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(in_ev);
#else
            auto in_b = in_buf_.Get<float>()[bank * kChunkInElems];
#endif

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

#if V20_QKV_C_BF16 == 0
            SetFlag<HardEvent::V_MTE2>(in_ev);
#endif
            SetFlag<HardEvent::V_MTE3>(out_ev);
            WaitFlag<HardEvent::V_MTE3>(out_ev);

            const uint32_t head_elems = r_cnt * kD;
            for (uint32_t h = 0u; h < 2u; ++h) {
                const uint32_t out_off = (bank * 2u + h) * kChunkHeadElems;
                const uint64_t dst_idx =
                    (static_cast<uint64_t>(head_base + h) * s_total + (s_glob_lane + r)) * kD;
                if (v_fp16) {
                    DataCopy(v_fp16_gm_[dst_idx], out_buf_.Get<half>()[out_off], head_elems);
                } else {
                    DataCopy(v_bf_gm_[dst_idx], out_buf_.Get<bfloat16_t>()[out_off], head_elems);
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
        uint32_t s_total)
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
            DataCopy(k_u16_gm_[dst_idx], zero_u16, elems);
            DataCopy(v_u16_gm_[dst_idx], zero_u16, elems);
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID6);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);
    }

    TPipe pipe_;
    TBuf<QuePosition::VECCALC> wq_buf_, wk_buf_, cos_buf_, sin_buf_, cs_bf_buf_;
#if V20_QKV_C_BF16 == 1
    TBuf<QuePosition::VECCALC> in_bf_buf_;
#endif
    TBuf<QuePosition::VECCALC> in_buf_, sq0_buf_, sq1_buf_, t0_buf_, t1_buf_, p0_buf_, p1_buf_, p2_buf_;
    TBuf<QuePosition::VECCALC> sum_buf_, brcb_buf_, out_buf_;
    GlobalTensor<float> wq_gm_, wk_gm_;
    GlobalTensor<RingElem> out_ring_gm_;
    GlobalTensor<bfloat16_t> cos_gm_, sin_gm_, q_bf_gm_, k_bf_gm_, v_bf_gm_;
    GlobalTensor<half> q_fp16_gm_, k_fp16_gm_, v_fp16_gm_;
    GlobalTensor<uint16_t> q_u16_gm_, k_u16_gm_, v_u16_gm_;
};
#endif

} // namespace

extern "C" __global__ __aicore__ void V20_QKV_KERNEL_NAME(
    uint64_t ffts_addr,
    GM_ADDR x_bf16,
    GM_ADDR w_qkv,
    GM_ADDR wq_f32,
    GM_ADDR wk_f32,
    GM_ADDR cos_h_bf16,
    GM_ADDR sin_h_bf16,
    GM_ADDR workspace,
    GM_ADDR q_out,
    GM_ADDR k_out,
    GM_ADDR v_out,
    uint32_t s_part,
    uint32_t s_total,
    uint32_t s_offset,
    uint32_t zero_tail_end,
    float eps,
    float inv_scale,
    float qk_factor,
    uint32_t v_is_fp16,
    uint32_t qk_is_fp16,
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
    (void)k_out;
    (void)v_out;
    (void)s_total;
    (void)s_offset;
    (void)zero_tail_end;
    (void)eps;
    (void)inv_scale;
    (void)qk_factor;
    (void)v_is_fp16;
    (void)qk_is_fp16;
    ProduceQkvGemm(x_bf16, w_qkv, workspace, s_part, aic_cores);
#elif defined(__DAV_C220_VEC__)
    (void)x_bf16;
    (void)w_qkv;
    QkvQkNormHalfRopeVecV2 epilogue;
    epilogue.Run(
        wq_f32, wk_f32, cos_h_bf16, sin_h_bf16, workspace, q_out, k_out, v_out,
        s_part, s_total, s_offset, zero_tail_end, eps, inv_scale, qk_factor,
        v_is_fp16, qk_is_fp16, aic_cores);
#endif
}

extern "C" void V20_QKV_LAUNCH_NAME(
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
    void* k_out,
    void* v_out,
    uint32_t s_part,
    uint32_t s_total,
    uint32_t s_offset,
    uint32_t zero_tail_end,
    float eps,
    float inv_scale,
    float qk_factor,
    uint32_t v_is_fp16,
    uint32_t qk_is_fp16,
    uint32_t aic_cores)
{
    V20_QKV_KERNEL_NAME<<<aic_cores, nullptr, stream>>>(
        ffts_addr,
        reinterpret_cast<uint8_t*>(const_cast<void*>(x_bf16)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(w_qkv)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(wq_f32)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(wk_f32)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(cos_h_bf16)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(sin_h_bf16)),
        reinterpret_cast<uint8_t*>(workspace),
        reinterpret_cast<uint8_t*>(q_out),
        reinterpret_cast<uint8_t*>(k_out),
        reinterpret_cast<uint8_t*>(v_out),
        s_part,
        s_total,
        s_offset,
        zero_tail_end,
        eps,
        inv_scale,
        qk_factor,
        v_is_fp16,
        qk_is_fp16,
        aic_cores);
}
