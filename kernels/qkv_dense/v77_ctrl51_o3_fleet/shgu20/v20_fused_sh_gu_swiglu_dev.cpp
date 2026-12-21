// Fused Pure-BF16 CATLASS Shared-Expert Gate+Up GEMM + Exact FP32 SwiGLU (KERNEL_TYPE_MIX_AIC_1_2)
//
// Eliminates per layer:
//   - 151.2 MB sh_gu HBM write + 151.2 MB sh_gu HBM read (~116 GB/vid board-wide)
//   - Separate npu_swiglu launch & torch.cat slice copy
//   - Supports arbitrary contiguous M slices (e.g. [6144, 2048] or [24607, 2048]) writing directly into sh_act_out[lo:hi]
//
// Weight layout (zero weight value change, lossless column pairing):
//   12 N-blocks of width 256 (total 3072 columns):
//     block b (0..11): cols [0..127] = gate_proj[b*128 .. b*128+127], cols [128..255] = up_proj[b*128 .. b*128+127]
//   - V20_SH_GU_B_LAYOUT == 0: layout::zN ([2048, 3072] BF16 FRACTAL_NZ)
//   - V20_SH_GU_B_LAYOUT == 1: layout::ColumnMajor (pure ND [3072, 2048] BF16, zero format_cast, ifTranspose=false L0B)
//
// Exact Math:
//   - Cube: FP32 accumulator (MmadAtlasA2Preload<true, false>, L1 <128,256,256>, L0 <128,256,64>) -> Fixpipe F322BF16
//           into 2.5 MiB (20 AIC) / 3.0 MiB (24 AIC) L2-resident 2-slot out_ring (exact parity with F.linear BF16).
//   - AIV : 2 lanes/AIC (64 rows/lane), double-buffered 32-row chunks (96 KiB <= 192 KiB UB):
//           MTE2 strided de-interleave -> FP32 g/(1 + exp(-g)) * u -> CAST_RINT BF16 -> strided [M, 1536] store.

#include "v20_fused_sh_gu_swiglu_launch.h"
#include "kernel_operator.h"
#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_mmad_preload.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"

#ifndef V20_SH_GU_B_LAYOUT
#define V20_SH_GU_B_LAYOUT 0
#endif

#ifndef V20_SH_GU_K_L1
#define V20_SH_GU_K_L1 256
#endif

#if V20_SH_GU_B_LAYOUT == 0
#define V20_SH_GU_KERNEL_NAME v20_fused_sh_gu_swiglu_nz_kernel
#define V20_SH_GU_LAUNCH_NAME launch_v20_fused_sh_gu_swiglu_nz
#elif V20_SH_GU_B_LAYOUT == 1
#define V20_SH_GU_KERNEL_NAME v20_fused_sh_gu_swiglu_cm_kernel
#define V20_SH_GU_LAUNCH_NAME launch_v20_fused_sh_gu_swiglu_cm
#else
#error "Unsupported V20_SH_GU_B_LAYOUT (must be 0 for zN or 1 for ColumnMajor)"
#endif

namespace {

using namespace AscendC;
using namespace v20_sh_gu;
using Arch = Catlass::Arch::AtlasA2;

constexpr uint32_t kVecRows = kM / 2u;              // 64 rows per AIV lane
constexpr uint32_t kChunk = 32u;                    // 32 rows per double-buffered chunk (2 chunks / lane)
constexpr uint32_t kChunkElems = kChunk * kHalfN;   // 4,096 elems per gate/up/out chunk
constexpr uint32_t kRingRowBlks = (kN * sizeof(uint16_t)) / 32u;      // 16 blocks (512 B)
constexpr uint32_t kHalfBlks = (kHalfN * sizeof(uint16_t)) / 32u;     // 8 blocks (256 B)
constexpr uint32_t kOutRowBlks = (kInter * sizeof(uint16_t)) / 32u;   // 48 blocks (1536 B)

constexpr uint8_t kPeer = 2u;
constexpr uint16_t kOutReady = 0u; // slots 0, 1 (Cube PIPE_FIX  -> AIV)
constexpr uint16_t kOutDone  = 2u; // slots 2, 3 (AIV  PIPE_MTE2 -> Cube)

static_assert(kSlots == 2u, "2-slot L2 out_ring required");
static_assert(kVecRows == 2u * kChunk);
static_assert(kRingRowBlks == 16u && kHalfBlks == 8u && kOutRowBlks == 48u);

__aicore__ inline uint32_t MinU32(uint32_t a, uint32_t b)
{
    return (a < b) ? a : b;
}

// 2D M-strip swizzled tile decoder: groups up to kSwizzleM (4) M-tiles across all 12 N-blocks.
// Guarantees <= 1 tile imbalance across 20/24 AIC cores even on small M=6144 slices, while keeping
// simultaneous X + W_gu L2 working set <= 14 MiB << 168 MiB.
__aicore__ inline void DecodeSwizzledTile(
    uint32_t tid,
    uint32_t total_m_tiles,
    uint32_t& m_idx,
    uint32_t& n_blk)
{
    constexpr uint32_t kStripTiles = kSwizzleM * kNBlocks; // 48 tiles per full 4-M-tile strip
    const uint32_t strip = tid / kStripTiles;
    const uint32_t rem = tid - strip * kStripTiles;
    const uint32_t m_base = strip * kSwizzleM;
    const uint32_t m_in_strip = MinU32(kSwizzleM, total_m_tiles - m_base);
    n_blk = rem / m_in_strip;
    m_idx = m_base + (rem - n_blk * m_in_strip);
}

#if defined(__DAV_C220_CUBE__)
__aicore__ inline void ProduceShGuGemm(
    GM_ADDR x_addr,
    GM_ADDR w_addr,
    GM_ADDR work_addr,
    uint32_t m_rows,
    uint32_t aic_cores)
{
    const uint32_t core = GetBlockIdx();
    if (core >= aic_cores || m_rows == 0u) {
        return;
    }

    const uint32_t total_m_tiles = (m_rows + kM - 1u) / kM;
    const uint32_t total_tiles = total_m_tiles * kNBlocks;
    if (core >= total_tiles) {
        return;
    }

#if defined(V77_USE_CTRL51) && V77_USE_CTRL51
    AscendC::SetMMLayoutTransform(true);
#endif

    using LA = Catlass::layout::RowMajor;
#if V20_SH_GU_B_LAYOUT == 0
    using LB = Catlass::layout::zN;
#else
    using LB = Catlass::layout::ColumnMajor;
#endif
    using LC = Catlass::layout::RowMajor;
    using A = Catlass::Gemm::GemmType<bfloat16_t, LA>;
    using B = Catlass::Gemm::GemmType<bfloat16_t, LB>;
    using C = Catlass::Gemm::GemmType<bfloat16_t, LC>;
    using L1 = Catlass::GemmShape<kM, kN, V20_SH_GU_K_L1>;
    using L0 = Catlass::GemmShape<kM, kN, 64>;
    using Policy = Catlass::Gemm::MmadAtlasA2Preload<true, false>;
    using Block = Catlass::Gemm::Block::BlockMmad<Policy, L1, L0, A, B, C>;

    Catlass::Arch::Resource<Arch> resource;
    Block mm(resource);

    GlobalTensor<bfloat16_t> x_gm, w_gm, out_ring_gm;
    x_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_addr), static_cast<uint64_t>(m_rows) * kK);
    w_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w_addr), static_cast<uint64_t>(kK) * kGuN);
    out_ring_gm.SetGlobalBuffer(
        reinterpret_cast<__gm__ bfloat16_t*>(work_addr) + static_cast<uint64_t>(core) * kOutRingElemsPerCore,
        kOutRingElemsPerCore);

#if V20_SH_GU_B_LAYOUT == 0
    const LB w_layout = LB::MakeLayout<bfloat16_t>(kK, kGuN);
#else
    const LB w_layout{kK, kGuN};
#endif
    const LC ring_layout{kM, kN};

    uint32_t ticket = 0u;
    bool is_first_block = true;

    for (uint32_t tid = core; tid < total_tiles; tid += aic_cores, ++ticket) {
        const uint16_t out_slot = static_cast<uint16_t>(ticket & 1u);
        if (ticket >= kSlots) {
            CrossCoreWaitFlag(kOutDone + out_slot);
        }

        uint32_t m_idx = 0u;
        uint32_t n_blk = 0u;
        DecodeSwizzledTile(tid, total_m_tiles, m_idx, n_blk);

        const uint32_t row_base = m_idx * kM;
        const uint32_t actual_m = MinU32(kM, m_rows - row_base);
        const LA x_layout{actual_m, kK};
        const Catlass::GemmCoord actual{actual_m, kN, kK};

        auto x_tile = x_gm[static_cast<uint64_t>(row_base) * kK];
        auto w_tile = w_gm[static_cast<uint64_t>(w_layout.GetOffset(Catlass::MatrixCoord{0u, n_blk * kN}))];
        auto c_tile = out_ring_gm[static_cast<uint64_t>(out_slot) * kOutSlotElems];

        const uint32_t next_tid = tid + aic_cores;
        if (next_tid < total_tiles) {
            uint32_t nm_idx = 0u;
            uint32_t nn_blk = 0u;
            DecodeSwizzledTile(next_tid, total_m_tiles, nm_idx, nn_blk);
            const uint32_t nrow_base = nm_idx * kM;
            const uint32_t next_m = MinU32(kM, m_rows - nrow_base);
            auto next_x = x_gm[static_cast<uint64_t>(nrow_base) * kK];
            auto next_w = w_gm[static_cast<uint64_t>(w_layout.GetOffset(Catlass::MatrixCoord{0u, nn_blk * kN}))];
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
class ShGuSwiGluVec {
    // Disjoint TBuf layout: 96.0 KiB <= 192.0 KiB AtlasA2 UB (50.0% utilization, full ping-pong overlap).
    static constexpr uint32_t kGBfBytes   = 2u * kChunkElems * sizeof(bfloat16_t); // 16,384 B (2 banks x 32x128 bf16)
    static constexpr uint32_t kUBfBytes   = 2u * kChunkElems * sizeof(bfloat16_t); // 16,384 B (2 banks x 32x128 bf16)
    static constexpr uint32_t kOutBfBytes = 2u * kChunkElems * sizeof(bfloat16_t); // 16,384 B (2 banks x 32x128 bf16)
    static constexpr uint32_t kGF32Bytes  = kChunkElems * sizeof(float);           // 16,384 B (32x128 f32)
    static constexpr uint32_t kUF32Bytes  = kChunkElems * sizeof(float);           // 16,384 B (32x128 f32)
    static constexpr uint32_t kTmpBytes   = kChunkElems * sizeof(float);           // 16,384 B (32x128 f32)
    static constexpr uint32_t kTotalUbBytes =
        kGBfBytes + kUBfBytes + kOutBfBytes + kGF32Bytes + kUF32Bytes + kTmpBytes; // 98,304 B (96.0 KiB)
    static_assert(kTotalUbBytes <= Arch::UB_SIZE, "ShGuSwiGluVec UB exceeds 192 KiB");

public:
    __aicore__ inline void Run(
        GM_ADDR work_addr,
        GM_ADDR out_addr,
        uint32_t m_rows,
        uint32_t aic_cores)
    {
        const uint32_t sub_num = GetSubBlockNum();
        const uint32_t core = GetBlockIdx() / sub_num;
        const uint32_t lane = GetSubBlockIdx();
        if (core >= aic_cores || m_rows == 0u) {
            return;
        }

        const uint32_t total_m_tiles = (m_rows + kM - 1u) / kM;
        const uint32_t total_tiles = total_m_tiles * kNBlocks;
        if (core >= total_tiles) {
            return;
        }

        Init(work_addr, out_addr, core, m_rows);

        uint32_t ticket = 0u;
        for (uint32_t tid = core; tid < total_tiles; tid += aic_cores, ++ticket) {
            const uint16_t out_slot = static_cast<uint16_t>(ticket & 1u);
            CrossCoreWaitFlag(kOutReady + out_slot);

            uint32_t m_idx = 0u;
            uint32_t n_blk = 0u;
            DecodeSwizzledTile(tid, total_m_tiles, m_idx, n_blk);

            const uint32_t row_base = m_idx * kM;
            const uint32_t actual_m = MinU32(kM, m_rows - row_base);
            const uint32_t lane_off = lane * kVecRows;
            const uint32_t local_rows = (actual_m > lane_off) ? MinU32(actual_m - lane_off, kVecRows) : 0u;

            if (local_rows == 0u) {
                CrossCoreSetFlag<kPeer, PIPE_MTE2>(kOutDone + out_slot);
                continue;
            }

            ProcessTile(out_slot, row_base + lane_off, lane_off, local_rows, n_blk);
        }

        DrainEvents();
    }

private:
    __aicore__ inline void Init(GM_ADDR work_addr, GM_ADDR out_addr, uint32_t core, uint32_t m_rows)
    {
        out_ring_gm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(work_addr) + static_cast<uint64_t>(core) * kOutRingElemsPerCore,
            kOutRingElemsPerCore);
        act_out_gm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(out_addr),
            static_cast<uint64_t>(m_rows) * kInter);

        pipe_.InitBuffer(g_bf_buf_, kGBfBytes);
        pipe_.InitBuffer(u_bf_buf_, kUBfBytes);
        pipe_.InitBuffer(out_bf_buf_, kOutBfBytes);
        pipe_.InitBuffer(g_f32_buf_, kGF32Bytes);
        pipe_.InitBuffer(u_f32_buf_, kUF32Bytes);
        pipe_.InitBuffer(tmp_f32_buf_, kTmpBytes);

        ev_in_[0] = static_cast<event_t>(pipe_.FetchEventID(HardEvent::MTE2_V));
        ev_in_[1] = static_cast<event_t>(pipe_.FetchEventID(HardEvent::MTE2_V));
        ev_out_[0] = static_cast<event_t>(pipe_.FetchEventID(HardEvent::V_MTE3));
        ev_out_[1] = static_cast<event_t>(pipe_.FetchEventID(HardEvent::V_MTE3));

        SetFlag<HardEvent::V_MTE2>(ev_in_[0]);
        SetFlag<HardEvent::V_MTE2>(ev_in_[1]);
        SetFlag<HardEvent::MTE3_V>(ev_out_[0]);
        SetFlag<HardEvent::MTE3_V>(ev_out_[1]);
    }

    __aicore__ inline void IssueLoadChunk(
        uint32_t bank,
        uint64_t ring_base,
        uint32_t lane_off,
        uint32_t chunk_row_off,
        uint32_t rows)
    {
        auto g_bf = g_bf_buf_.Get<bfloat16_t>()[bank * kChunkElems];
        auto u_bf = u_bf_buf_.Get<bfloat16_t>()[bank * kChunkElems];

        const uint64_t src_off = ring_base + static_cast<uint64_t>(lane_off + chunk_row_off) * kN;
        DataCopyParams load_p(
            static_cast<uint16_t>(rows),
            static_cast<uint16_t>(kHalfBlks),
            static_cast<uint16_t>(kHalfBlks),
            0u);

        WaitFlag<HardEvent::V_MTE2>(ev_in_[bank]);
        DataCopy(g_bf, out_ring_gm_[src_off], load_p);
        DataCopy(u_bf, out_ring_gm_[src_off + kHalfN], load_p);
        SetFlag<HardEvent::MTE2_V>(ev_in_[bank]);
    }

    __aicore__ inline void ComputeAndStoreChunk(
        uint32_t bank,
        uint32_t global_row_start,
        uint32_t rows,
        uint32_t n_blk)
    {
        auto g_bf = g_bf_buf_.Get<bfloat16_t>()[bank * kChunkElems];
        auto u_bf = u_bf_buf_.Get<bfloat16_t>()[bank * kChunkElems];
        auto out_bf = out_bf_buf_.Get<bfloat16_t>()[bank * kChunkElems];
        auto g_f32 = g_f32_buf_.Get<float>();
        auto u_f32 = u_f32_buf_.Get<float>();
        auto tmp = tmp_f32_buf_.Get<float>();

        const uint32_t n = rows * kHalfN; // exact multiple of 128 elems (2 FP32 vector repeats/row)

        WaitFlag<HardEvent::MTE2_V>(ev_in_[bank]);
        Cast(g_f32, g_bf, RoundMode::CAST_NONE, n);
        Cast(u_f32, u_bf, RoundMode::CAST_NONE, n);
        SetFlag<HardEvent::V_MTE2>(ev_in_[bank]);
        PipeBarrier<PIPE_V>();

        // Exact IEEE-754 FP32 SwiGLU: (g / (1.0f + exp(-g))) * u -> CAST_RINT BF16
        Muls(tmp, g_f32, -1.0f, n);
        PipeBarrier<PIPE_V>();
        Exp(tmp, tmp, n);
        PipeBarrier<PIPE_V>();
        Adds(tmp, tmp, 1.0f, n);
        PipeBarrier<PIPE_V>();
        Div(tmp, g_f32, tmp, n);
        PipeBarrier<PIPE_V>();
        Mul(tmp, tmp, u_f32, n);
        PipeBarrier<PIPE_V>();

        WaitFlag<HardEvent::MTE3_V>(ev_out_[bank]);
        Cast(out_bf, tmp, RoundMode::CAST_RINT, n);
        SetFlag<HardEvent::V_MTE3>(ev_out_[bank]);

        WaitFlag<HardEvent::V_MTE3>(ev_out_[bank]);
        const uint64_t dst_off = static_cast<uint64_t>(global_row_start) * kInter + n_blk * kHalfN;
        DataCopyParams store_p(
            static_cast<uint16_t>(rows),
            static_cast<uint16_t>(kHalfBlks),
            0u,
            static_cast<uint16_t>(kOutRowBlks - kHalfBlks));
        DataCopy(act_out_gm_[dst_off], out_bf, store_p);
        SetFlag<HardEvent::MTE3_V>(ev_out_[bank]);
    }

    __aicore__ inline void ProcessTile(
        uint16_t out_slot,
        uint32_t global_row_base,
        uint32_t lane_off,
        uint32_t local_rows,
        uint32_t n_blk)
    {
        const uint64_t ring_base = static_cast<uint64_t>(out_slot) * kOutSlotElems;
        const uint32_t r0 = MinU32(kChunk, local_rows);
        const uint32_t r1 = (local_rows > kChunk) ? (local_rows - kChunk) : 0u;

        // Enqueue both chunks' MTE2 loads upfront so out_slot is freed to Cube immediately after MTE2 completes.
        IssueLoadChunk(0u, ring_base, lane_off, 0u, r0);
        if (r1 > 0u) {
            IssueLoadChunk(1u, ring_base, lane_off, kChunk, r1);
        }
        CrossCoreSetFlag<kPeer, PIPE_MTE2>(kOutDone + out_slot);

        ComputeAndStoreChunk(0u, global_row_base, r0, n_blk);
        if (r1 > 0u) {
            ComputeAndStoreChunk(1u, global_row_base + kChunk, r1, n_blk);
        }
    }

    __aicore__ inline void DrainEvents()
    {
        WaitFlag<HardEvent::V_MTE2>(ev_in_[0]);
        WaitFlag<HardEvent::V_MTE2>(ev_in_[1]);
        WaitFlag<HardEvent::MTE3_V>(ev_out_[0]);
        WaitFlag<HardEvent::MTE3_V>(ev_out_[1]);
        PipeBarrier<PIPE_ALL>();
    }

    TPipe pipe_;
    GlobalTensor<bfloat16_t> out_ring_gm_, act_out_gm_;
    TBuf<TPosition::VECCALC> g_bf_buf_, u_bf_buf_, out_bf_buf_;
    TBuf<TPosition::VECCALC> g_f32_buf_, u_f32_buf_, tmp_f32_buf_;
    event_t ev_in_[2]{}, ev_out_[2]{};
};
#endif

} // namespace

extern "C" __global__ __aicore__ void V20_SH_GU_KERNEL_NAME(
    uint64_t ffts_ctrl,
    GM_ADDR x_addr,
    GM_ADDR w_addr,
    GM_ADDR work_addr,
    GM_ADDR out_addr,
    uint32_t m_rows,
    uint32_t aic_cores)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSyncBaseAddr(ffts_ctrl);
#if defined(__DAV_C220_CUBE__)
    ProduceShGuGemm(x_addr, w_addr, work_addr, m_rows, aic_cores);
#elif defined(__DAV_C220_VEC__)
    ShGuSwiGluVec vec;
    vec.Run(work_addr, out_addr, m_rows, aic_cores);
#endif
}

extern "C" void V20_SH_GU_LAUNCH_NAME(
    void* stream,
    uint64_t ffts_ctrl,
    const void* x_bf16,
    const void* w_gu_paired,
    void* workspace,
    void* act_out_bf16,
    uint32_t m_rows,
    uint32_t aic_cores)
{
    V20_SH_GU_KERNEL_NAME<<<aic_cores, nullptr, stream>>>(
        ffts_ctrl,
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(x_bf16)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(w_gu_paired)),
        reinterpret_cast<uint8_t*>(workspace),
        reinterpret_cast<uint8_t*>(act_out_bf16),
        m_rows,
        aic_cores);
}
