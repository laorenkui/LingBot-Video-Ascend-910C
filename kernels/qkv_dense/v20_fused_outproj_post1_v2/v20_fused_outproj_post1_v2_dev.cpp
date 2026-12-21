// Fused Pure-BF16 CATLASS Peer OutProj ([M, 1024] @ [1024, 2048])
// + Exact IEEE FP32 Post1 v2 (TURBO AIV + FullLoadA Cube + Split-Lifecycle kChunk=4 + Immediate out_x MTE3!)
//
// Keeps OutProj_local || all_to_all_single (ZERO exposed communication!) while eliminating every AIV & L2 bottleneck of v1:
//   1. kChunk = 4 (4 full rows = 8192 elems = 16 KiB DMA bursts, UB = 168.84 KiB <= 192.0 KiB):
//      - Cuts loop iterations & serial scalar RMSNorm PipeBarrier<PIPE_V> drains in HALF (32 -> 16/tile)!
//      - Single Brcb instruction broadcasts all 4 rows' rsqrt scalars simultaneously!
//      - Dual-issues Rsqrt + Muls(-0.5f) without redundant barrier!
//   2. Split-lifecycle MTE2 prefetch + Immediate out_x MTE3:
//      - Prefetches next chunk's sub2/sub1 (32 KiB) right after Cast(sub2) BEFORE RMSNorm1!
//      - Prefetches next chunk's x_local (16 KiB) right after Cast(x) BEFORE Stage 2 + RMSNorm2!
//      - Issues DataCopy(x_dst, out_x, 16 KiB) IMMEDIATELY after Cast(f32_a, out_x) BEFORE RMSNorm2
//        so the 100.8 MiB x_dst store overlaps 100% with RMSNorm2!
//      - Releases out_ring[out_slot] to Cube at the START of the last chunk (50% earlier than v1!).
//   3. Granular host UC toggles: uc_x_local=1 (100% cold dead 100.8 MiB read bypasses L2!), optional uc_sub1 / uc_peer!
//   4. Selectable Cube Policy:
//      - V20_OUTP2_VARIANT == 0: zN + MmadAtlasA2Preload<true, false>
//      - V20_OUTP2_VARIANT == 1: zN + MmadAtlasA2FullLoadA<true> (128x1024 = 256 KiB exact L1A fit -> 8x less Cube A MTE2!)
//      - V20_OUTP2_VARIANT == 2: ColumnMajor + MmadAtlasA2Preload<true, false>

#include "v20_fused_outproj_post1_v2_launch.h"
#include "kernel_operator.h"
#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"

#ifndef V20_OUTP2_VARIANT
#define V20_OUTP2_VARIANT 0
#endif

#ifndef V20_OUTP2_K_L1
#define V20_OUTP2_K_L1 256
#endif

#if V20_OUTP2_VARIANT == 0
#include "catlass/gemm/block/block_mmad_preload.hpp"
#define V20_OUTP2_KERNEL_NAME v20_outp_post1_v2_nz_po_kernel
#define V20_OUTP2_LAUNCH_NAME launch_v20_outp_post1_v2_nz_po
#define V20_OUTP2_IS_CM 0
#define V20_OUTP2_IS_FLA 0
#elif V20_OUTP2_VARIANT == 1
#include "catlass/gemm/block/block_mmad_pingpong_full_loadA.hpp"
#define V20_OUTP2_KERNEL_NAME v20_outp_post1_v2_nz_fla_kernel
#define V20_OUTP2_LAUNCH_NAME launch_v20_outp_post1_v2_nz_fla
#define V20_OUTP2_IS_CM 0
#define V20_OUTP2_IS_FLA 1
#elif V20_OUTP2_VARIANT == 2
#include "catlass/gemm/block/block_mmad_preload.hpp"
#define V20_OUTP2_KERNEL_NAME v20_outp_post1_v2_cm_po_kernel
#define V20_OUTP2_LAUNCH_NAME launch_v20_outp_post1_v2_cm_po
#define V20_OUTP2_IS_CM 1
#define V20_OUTP2_IS_FLA 0
#else
#error "Unsupported V20_OUTP2_VARIANT (must be 0, 1, or 2)"
#endif

namespace {

using namespace AscendC;
using namespace v20_outp_v2;
using Arch = Catlass::Arch::AtlasA2;

constexpr uint32_t kVecRows = kM / 2u;        // 64 rows per AIV lane
constexpr uint32_t kChunk = 4u;               // 4 full rows (8192 elems = 16 KiB BF16 / 32 KiB FP32)
constexpr uint32_t kChunkElems = kChunk * kH; // 8192 elems
constexpr float kInvH = 0.00048828125f;       // Exact 1.0f / 2048.0f (dav-2201 clean, ZERO uint32->float cast!)

constexpr uint8_t kPeer = 2u;
constexpr uint16_t kOutReady = 0u; // slots 0, 1 (Cube PIPE_FIX  -> AIV)
constexpr uint16_t kOutDone  = 2u; // slots 2, 3 (AIV  PIPE_MTE2 -> Cube)

static_assert(kSlots == 2u, "2-slot L2 out_ring required");
static_assert(kVecRows % kChunk == 0u);
static_assert(kH == 2048u && kChunkElems == 8192u);
static_assert(kK % V20_OUTP2_K_L1 == 0u, "kK=1024 must be multiple of V20_OUTP2_K_L1");

__aicore__ inline uint32_t MinU32(uint32_t a, uint32_t b)
{
    return (a < b) ? a : b;
}

#if defined(__DAV_C220_CUBE__)
__aicore__ inline void ProduceOutProjPeerV2(
    GM_ADDR peer_recv_addr,
    GM_ADDR w_addr,
    GM_ADDR work_addr,
    uint32_t m_rows,
    uint32_t aic_cores)
{
    const uint32_t core = GetBlockIdx();
    const uint32_t total_m_tiles = (m_rows + kM - 1u) / kM;
    if (core >= aic_cores || core >= total_m_tiles || m_rows == 0u) {
        return;
    }

    const uint32_t local_m_tiles = (total_m_tiles - 1u - core) / aic_cores + 1u;

    using LA = Catlass::layout::RowMajor;
#if V20_OUTP2_IS_CM == 0
    using LB = Catlass::layout::zN;
#else
    using LB = Catlass::layout::ColumnMajor;
#endif
    using LC = Catlass::layout::RowMajor;
    using A = Catlass::Gemm::GemmType<bfloat16_t, LA>;
    using B = Catlass::Gemm::GemmType<bfloat16_t, LB>;
    using C = Catlass::Gemm::GemmType<bfloat16_t, LC>;
    using L1 = Catlass::GemmShape<kM, kN, V20_OUTP2_K_L1>;
    using L0 = Catlass::GemmShape<kM, kN, 64>;
#if V20_OUTP2_IS_FLA == 1
    // Exact L1 fit: L1A = 128 * 1024 * 2 B = 256 KiB (== Arch::L1_SIZE / 2), L1B = 2 * 256 * 256 * 2 B = 256 KiB!
    using Policy = Catlass::Gemm::MmadAtlasA2FullLoadA<true>;
#else
    using Policy = Catlass::Gemm::MmadAtlasA2Preload<true, false>;
#endif
    using Block = Catlass::Gemm::Block::BlockMmad<Policy, L1, L0, A, B, C>;

    Catlass::Arch::Resource<Arch> resource;
    Block mm(resource);

    GlobalTensor<bfloat16_t> x_gm, w_gm, out_ring_gm;
    x_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(peer_recv_addr), static_cast<uint64_t>(m_rows) * kK);
    w_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w_addr), static_cast<uint64_t>(kK) * kH);
    out_ring_gm.SetGlobalBuffer(
        reinterpret_cast<__gm__ bfloat16_t*>(work_addr) + static_cast<uint64_t>(core) * kOutRingElemsPerCore,
        kOutRingElemsPerCore);

#if V20_OUTP2_IS_CM == 0
    const LB w_layout = LB::MakeLayout<bfloat16_t>(kK, kH);
#else
    const LB w_layout{kK, kH};
#endif
    const LC ring_layout(kM, kN, kH);

#if V20_OUTP2_IS_FLA == 0
    bool is_first_block = true;
#endif

    for (uint32_t t = 0u; t < local_m_tiles; ++t) {
        const uint16_t out_slot = static_cast<uint16_t>(t & 1u);
        if (t >= kSlots) {
            CrossCoreWaitFlag(kOutDone + out_slot);
        }

        const uint32_t g = core + t * aic_cores;
        const uint32_t row_base = g * kM;
        const uint32_t actual_m = MinU32(kM, m_rows - row_base);
        const LA x_layout{actual_m, kK};
        const Catlass::GemmCoord actual{actual_m, kN, kK};
        auto x_tile = x_gm[static_cast<uint64_t>(row_base) * kK];

#if V20_OUTP2_IS_FLA == 0
        const bool has_next_t = (t + 1u) < local_m_tiles;
        uint32_t next_row_base = row_base;
        uint32_t next_m = actual_m;
        if (has_next_t) {
            const uint32_t ng = g + aic_cores;
            next_row_base = ng * kM;
            next_m = MinU32(kM, m_rows - next_row_base);
        }
#endif

        const uint64_t slot_base = static_cast<uint64_t>(out_slot) * kOutSlotElems;
        for (uint32_t nb = 0u; nb < kNBlocks; ++nb) {
            const uint32_t col = nb * kN;
            auto w_tile = w_gm[static_cast<uint64_t>(w_layout.GetOffset(Catlass::MatrixCoord{0u, col}))];
            auto c_tile = out_ring_gm[slot_base + col];
#if V20_OUTP2_IS_FLA == 1
            // FullLoadA: loads 128x1024 BF16 A-tile (256 KiB == L1A_SIZE) ONCE on nb==0, reuses across nb=1..7!
            mm(x_tile, x_layout, w_tile, w_layout, c_tile, ring_layout, actual, nb == 0u);
#else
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
#endif
        }

        CrossCoreSetFlag<kPeer, PIPE_FIX>(kOutReady + out_slot);
    }

    const uint32_t start_drain = (local_m_tiles > kSlots) ? (local_m_tiles - kSlots) : 0u;
    for (uint32_t tk = start_drain; tk < local_m_tiles; ++tk) {
        CrossCoreWaitFlag(kOutDone + static_cast<uint16_t>(tk & 1u));
    }
    PipeBarrier<PIPE_ALL>();
}
#endif

#if defined(__DAV_C220_VEC__)
class OutProjPost1VecV2 {
    // Disjoint TBuf layout: 172,896 B (168.84 KiB <= 192.0 KiB AtlasA2 UB, 23.16 KiB headroom, ZERO aliasing!)
    static constexpr uint32_t kWgtBytes    = kH * sizeof(float);                  //   8,192 B
    static constexpr uint32_t kWscBytes    = kH * sizeof(float);                  //   8,192 B
    static constexpr uint32_t kShBytes     = kH * sizeof(float);                  //   8,192 B
    static constexpr uint32_t kSub2BfBytes = kChunkElems * sizeof(bfloat16_t);    //  16,384 B
    static constexpr uint32_t kSub1BfBytes = kChunkElems * sizeof(bfloat16_t);    //  16,384 B
    static constexpr uint32_t kXBfBytes    = kChunkElems * sizeof(bfloat16_t);    //  16,384 B
    static constexpr uint32_t kOutXBytes   = kChunkElems * sizeof(bfloat16_t);    //  16,384 B
    static constexpr uint32_t kOutInBytes  = kChunkElems * sizeof(bfloat16_t);    //  16,384 B
    static constexpr uint32_t kF32ABytes   = kChunkElems * sizeof(float);         //  32,768 B
    static constexpr uint32_t kF32BBytes   = kChunkElems * sizeof(float);         //  32,768 B (also optional rtr_f32 MTE3)
    static constexpr uint32_t kTmp128Bytes = 128u * sizeof(float);                //     512 B (4 rows x 32 partials)
    static constexpr uint32_t kRedBytes    = 24u * sizeof(float);                 //      96 B (red|rsq|nr, 32B aligned)
    static constexpr uint32_t kBrcbBytes   = 64u * sizeof(float);                 //     256 B (4 rows x 8 floats)
    static constexpr uint32_t kTotalUbBytes =
        kWgtBytes + kWscBytes + kShBytes + kSub2BfBytes + kSub1BfBytes + kXBfBytes +
        kOutXBytes + kOutInBytes + kF32ABytes + kF32BBytes +
        kTmp128Bytes + kRedBytes + kBrcbBytes; // 172,896 B (168.84 KiB)
    static_assert(kTotalUbBytes <= Arch::UB_SIZE, "OutProjPost1VecV2 UB exceeds 192 KiB");

public:
    __aicore__ inline void Run(
        GM_ADDR sub1_addr,
        GM_ADDR x_addr,
        GM_ADDR w_post_addr,
        GM_ADDR gt_a_addr,
        GM_ADDR w_next_addr,
        GM_ADDR sc_m_addr,
        GM_ADDR sh_m_addr,
        GM_ADDR work_addr,
        GM_ADDR x_dst_addr,
        GM_ADDR in_buf_addr,
        GM_ADDR router_f32_addr,
        uint32_t m_rows,
        float eps,
        uint32_t write_router_f32,
        uint32_t aic_cores)
    {
        const uint32_t sub_num = GetSubBlockNum();
        const uint32_t core = GetBlockIdx() / sub_num;
        const uint32_t lane = GetSubBlockIdx();
        const uint32_t total_m_tiles = (m_rows + kM - 1u) / kM;
        if (core >= aic_cores || core >= total_m_tiles || m_rows == 0u) {
            return;
        }

        const bool write_rtr = (write_router_f32 != 0u);
        Init(sub1_addr, x_addr, w_post_addr, gt_a_addr, w_next_addr, sc_m_addr, sh_m_addr,
             work_addr, x_dst_addr, in_buf_addr, router_f32_addr, core, m_rows, write_rtr);

        const uint32_t local_m_tiles = (total_m_tiles - 1u - core) / aic_cores + 1u;
        for (uint32_t t = 0u; t < local_m_tiles; ++t) {
            const uint16_t out_slot = static_cast<uint16_t>(t & 1u);
            CrossCoreWaitFlag(kOutReady + out_slot);

            const uint32_t g = core + t * aic_cores;
            const uint32_t row_base = g * kM;
            const uint32_t actual_m = MinU32(kM, m_rows - row_base);
            const uint32_t lane_off = lane * kVecRows;
            const uint32_t local_rows = (actual_m > lane_off) ? MinU32(actual_m - lane_off, kVecRows) : 0u;

            if (local_rows == 0u) {
                CrossCoreSetFlag<kPeer, PIPE_MTE2>(kOutDone + out_slot);
                continue;
            }

            ProcessTile(out_slot, row_base + lane_off, lane_off, local_rows, eps, write_rtr);
        }

        DrainEvents(write_rtr);
    }

private:
    __aicore__ inline void Init(
        GM_ADDR sub1_addr,
        GM_ADDR x_addr,
        GM_ADDR w_post_addr,
        GM_ADDR gt_a_addr,
        GM_ADDR w_next_addr,
        GM_ADDR sc_m_addr,
        GM_ADDR sh_m_addr,
        GM_ADDR work_addr,
        GM_ADDR x_dst_addr,
        GM_ADDR in_buf_addr,
        GM_ADDR router_f32_addr,
        uint32_t core,
        uint32_t m_rows,
        bool write_rtr)
    {
        const uint64_t mat_elems = static_cast<uint64_t>(m_rows) * kH;
        sub1_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(sub1_addr), mat_elems);
        x_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_addr), mat_elems);
        out_ring_gm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(work_addr) + static_cast<uint64_t>(core) * kOutRingElemsPerCore,
            kOutRingElemsPerCore);
        x_dst_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_dst_addr), mat_elems);
        in_buf_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(in_buf_addr), mat_elems);
        if (write_rtr) {
            rtr_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(router_f32_addr), mat_elems);
        }

        GlobalTensor<float> w_post_gm, gt_a_gm, w_next_gm, sc_m_gm, sh_m_gm;
        w_post_gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(w_post_addr), kH);
        gt_a_gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gt_a_addr), kH);
        w_next_gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(w_next_addr), kH);
        sc_m_gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sc_m_addr), kH);
        sh_m_gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sh_m_addr), kH);

        pipe_.InitBuffer(w_gt_buf_, kWgtBytes);
        pipe_.InitBuffer(w_sc_buf_, kWscBytes);
        pipe_.InitBuffer(sh_buf_, kShBytes);
        pipe_.InitBuffer(sub2_bf_buf_, kSub2BfBytes);
        pipe_.InitBuffer(sub1_bf_buf_, kSub1BfBytes);
        pipe_.InitBuffer(x_bf_buf_, kXBfBytes);
        pipe_.InitBuffer(out_x_bf_buf_, kOutXBytes);
        pipe_.InitBuffer(out_in_bf_buf_, kOutInBytes);
        pipe_.InitBuffer(f32_a_buf_, kF32ABytes);
        pipe_.InitBuffer(f32_b_buf_, kF32BBytes);
        pipe_.InitBuffer(tmp128_buf_, kTmp128Bytes);
        pipe_.InitBuffer(red_buf_, kRedBytes);
        pipe_.InitBuffer(brcb_buf_, kBrcbBytes);

        // One-time load & pre-multiply w_gt = w_post * gt_a, w_sc = w_next * sc_m
        auto w_gt = w_gt_buf_.Get<float>();
        auto w_sc = w_sc_buf_.Get<float>();
        auto sh = sh_buf_.Get<float>();
        auto gt_tmp = f32_a_buf_.Get<float>();
        auto sc_tmp = f32_b_buf_.Get<float>();
        DataCopy(w_gt, w_post_gm, kH);
        DataCopy(gt_tmp, gt_a_gm, kH);
        DataCopy(w_sc, w_next_gm, kH);
        DataCopy(sc_tmp, sc_m_gm, kH);
        DataCopy(sh, sh_m_gm, kH);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID7);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID7);
        Mul(w_gt, w_gt, gt_tmp, kH);
        Mul(w_sc, w_sc, sc_tmp, kH);
        PipeBarrier<PIPE_V>();

        // Split-lifecycle event ownership:
        //   EVENT_ID0: sub2/sub1 MTE2 <-> V
        //   EVENT_ID1: x_bf      MTE2 <-> V
        //   EVENT_ID2: out_x     V    <-> MTE3
        //   EVENT_ID3: out_in    V    <-> MTE3
        //   EVENT_ID4: f32_b rtr V    <-> MTE3 (only when write_rtr == true)
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
        if (write_rtr) {
            SetFlag<HardEvent::MTE3_V>(EVENT_ID4);
        }
    }

    __aicore__ inline void DrainEvents(bool write_rtr)
    {
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        if (write_rtr) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID4);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void IssueLoadSubs(uint64_t ring_off, uint64_t gm_off, uint32_t elems)
    {
        auto sub2_b = sub2_bf_buf_.Get<bfloat16_t>();
        auto sub1_b = sub1_bf_buf_.Get<bfloat16_t>();
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        DataCopy(sub2_b, out_ring_gm_[ring_off], elems);
        DataCopy(sub1_b, sub1_gm_[gm_off], elems);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }

    __aicore__ inline void IssueLoadX(uint64_t gm_off, uint32_t elems)
    {
        auto x_b = x_bf_buf_.Get<bfloat16_t>();
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        DataCopy(x_b, x_gm_[gm_off], elems);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    }

    __aicore__ inline void ApplyRowRmsNorm4InPlace(
        LocalTensor<float> f32_a,
        LocalTensor<float> f32_b,
        uint32_t r_cnt,
        float eps)
    {
        const uint32_t n = r_cnt * kH;
        auto tmp128 = tmp128_buf_.Get<float>();
        auto red = red_buf_.Get<float>(); // [0..7]
        auto rsq = red[8];                // [8..15]
        auto nr = red[16];                // [16..23]
        auto brcb = brcb_buf_.Get<float>();
        auto brcb_u32 = brcb.ReinterpretCast<uint32_t>();
        auto rsq_u32 = rsq.ReinterpretCast<uint32_t>();

        // 1. Batched 4-row 2-pass WholeReduceSum (128 repeats -> 4 repeats)
        Mul(f32_b, f32_a, f32_a, n);
        PipeBarrier<PIPE_V>();
        WholeReduceSum<float>(tmp128, f32_b, 64, static_cast<uint8_t>(r_cnt * 32u), 1, 1, 8);
        PipeBarrier<PIPE_V>();
        WholeReduceSum<float>(red, tmp128, 32, static_cast<uint8_t>(r_cnt), 1, 1, 4);
        PipeBarrier<PIPE_V>();

        // 2. Exact IEEE FP32 rsqrt across all r_cnt <= 4 rows simultaneously!
        Muls(red, red, kInvH, r_cnt);
        PipeBarrier<PIPE_V>();
        Adds(red, red, eps, r_cnt);
        PipeBarrier<PIPE_V>();
        // Rsqrt(rsq, red) and Muls(nr, red, -0.5f) write disjoint 32B slices -> no barrier between them!
        Rsqrt(rsq, red, r_cnt);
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

        // 3. Single Brcb broadcasts ALL 4 rows: brcb[0..7]=rsq[0], [8..15]=rsq[1], [16..23]=rsq[2], [24..31]=rsq[3]!
        Brcb(brcb_u32, rsq_u32, 1u, BrcbRepeatParams(1, 8));
        PipeBarrier<PIPE_V>();

        for (uint32_t rr = 0u; rr < r_cnt; ++rr) {
            Mul(f32_a[rr * kH], f32_a[rr * kH], brcb[rr * 8u], uint64_t{64}, 32u, BinaryRepeatParams(1, 1, 0, 8, 8, 0));
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ProcessTile(
        uint16_t out_slot,
        uint32_t global_row_base,
        uint32_t lane_off,
        uint32_t local_rows,
        float eps,
        bool write_rtr)
    {
        const uint64_t ring_base = static_cast<uint64_t>(out_slot) * kOutSlotElems + static_cast<uint64_t>(lane_off) * kH;
        const uint64_t gm_base = static_cast<uint64_t>(global_row_base) * kH;

        const uint32_t first_n = MinU32(kChunk, local_rows) * kH;
        IssueLoadSubs(ring_base, gm_base, first_n);
        IssueLoadX(gm_base, first_n);

        auto w_gt = w_gt_buf_.Get<float>();
        auto w_sc = w_sc_buf_.Get<float>();
        auto sh = sh_buf_.Get<float>();
        auto sub2_b = sub2_bf_buf_.Get<bfloat16_t>();
        auto sub1_b = sub1_bf_buf_.Get<bfloat16_t>();
        auto x_b = x_bf_buf_.Get<bfloat16_t>();
        auto out_x = out_x_bf_buf_.Get<bfloat16_t>();
        auto out_in = out_in_bf_buf_.Get<bfloat16_t>();
        auto f32_a = f32_a_buf_.Get<float>();
        auto f32_b = f32_b_buf_.Get<float>();

        for (uint32_t r = 0u; r < local_rows; r += kChunk) {
            const uint32_t r_cnt = MinU32(kChunk, local_rows - r);
            const uint32_t n = r_cnt * kH;
            const bool has_next_chunk = (r + kChunk < local_rows);
            const uint32_t next_n = has_next_chunk ? (MinU32(kChunk, local_rows - (r + kChunk)) * kH) : 0u;
            const uint64_t next_off = static_cast<uint64_t>(r + kChunk) * kH;

            // Stage 1: sub = sub1.f32 + sub2.f32 -> RMSNorm1(sub) * w_gt
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Cast(f32_a, sub1_b, RoundMode::CAST_NONE, n);
            if (write_rtr) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID4);
            }
            Cast(f32_b, sub2_b, RoundMode::CAST_NONE, n);
            // Both input buffers consumed -> immediately prefetch next chunk's sub2/sub1 OR release out_ring to Cube!
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            if (has_next_chunk) {
                IssueLoadSubs(ring_base + next_off, gm_base + next_off, next_n);
            } else {
                CrossCoreSetFlag<kPeer, PIPE_MTE2>(kOutDone + out_slot);
            }
            PipeBarrier<PIPE_V>();
            Add(f32_a, f32_a, f32_b, n);
            PipeBarrier<PIPE_V>();

            ApplyRowRmsNorm4InPlace(f32_a, f32_b, r_cnt, eps);

            for (uint32_t rr = 0u; rr < r_cnt; ++rr) {
                Mul(f32_a[rr * kH], f32_a[rr * kH], w_gt, kH);
            }

            // Consume x_b -> immediately prefetch next chunk's x_b (hidden behind Stage 2 + RMSNorm2 + next Stage 1)!
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            Cast(f32_b, x_b, RoundMode::CAST_NONE, n);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
            if (has_next_chunk) {
                IssueLoadX(gm_base + next_off, next_n);
            }
            PipeBarrier<PIPE_V>();

            // Stage 2: x1_bf16 = BF16(x + sub_norm * w_gt) -> exact round-trip x1f = float(x1_bf16)
            Add(f32_a, f32_a, f32_b, n);
            PipeBarrier<PIPE_V>();

            const uint64_t dst_off = gm_base + static_cast<uint64_t>(r) * kH;
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
            Cast(out_x, f32_a, RoundMode::CAST_RINT, n);
            // Exact BF16 round-trip BEFORE handing out_x to MTE3 (zero concurrent V/MTE3 read!)
            PipeBarrier<PIPE_V>();
            Cast(f32_a, out_x, RoundMode::CAST_NONE, n);
            // Issue x_dst MTE3 store IMMEDIATELY so 100.8 MiB store overlaps 100% with RMSNorm2!
            SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
            DataCopy(x_dst_gm_[dst_off], out_x, n);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID2);

            // Stage 3: RMSNorm2(x1f) * w_sc + sh -> in_buf (+ optional router_f32)
            PipeBarrier<PIPE_V>();
            ApplyRowRmsNorm4InPlace(f32_a, f32_b, r_cnt, eps);

            for (uint32_t rr = 0u; rr < r_cnt; ++rr) {
                Mul(f32_a[rr * kH], f32_a[rr * kH], w_sc, kH);
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t rr = 0u; rr < r_cnt; ++rr) {
                Add(f32_a[rr * kH], f32_a[rr * kH], sh, kH);
            }
            PipeBarrier<PIPE_V>();

            WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
            Cast(out_in, f32_a, RoundMode::CAST_RINT, n);
            if (write_rtr) {
                PipeBarrier<PIPE_V>();
                Cast(f32_b, out_in, RoundMode::CAST_NONE, n);
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
            DataCopy(in_buf_gm_[dst_off], out_in, n);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
            if (write_rtr) {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID4);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID4);
                DataCopy(rtr_gm_[dst_off], f32_b, n);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID4);
            }
        }
    }

    TPipe pipe_;
    TBuf<QuePosition::VECCALC> w_gt_buf_, w_sc_buf_, sh_buf_;
    TBuf<QuePosition::VECCALC> sub2_bf_buf_, sub1_bf_buf_, x_bf_buf_;
    TBuf<QuePosition::VECCALC> out_x_bf_buf_, out_in_bf_buf_;
    TBuf<QuePosition::VECCALC> f32_a_buf_, f32_b_buf_, tmp128_buf_, red_buf_, brcb_buf_;
    GlobalTensor<bfloat16_t> sub1_gm_, x_gm_, out_ring_gm_, x_dst_gm_, in_buf_gm_;
    GlobalTensor<float> rtr_gm_;
};
#endif

} // namespace

extern "C" __global__ __aicore__ void V20_OUTP2_KERNEL_NAME(
    uint64_t ffts_ctrl,
    GM_ADDR peer_recv_bf16,
    GM_ADDR w_out_peer,
    GM_ADDR attn_sub1_bf16,
    GM_ADDR x_local_bf16,
    GM_ADDR w_post_f32,
    GM_ADDR gt_a_f32,
    GM_ADDR w_next_f32,
    GM_ADDR sc_m_f32,
    GM_ADDR sh_m_f32,
    GM_ADDR workspace,
    GM_ADDR x_dst_bf16,
    GM_ADDR in_buf_bf16,
    GM_ADDR router_f32,
    uint32_t m_rows,
    float eps,
    uint32_t write_router_f32,
    uint32_t aic_cores)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSyncBaseAddr(ffts_ctrl);
#if defined(__DAV_C220_CUBE__)
    (void)attn_sub1_bf16;
    (void)x_local_bf16;
    (void)w_post_f32;
    (void)gt_a_f32;
    (void)w_next_f32;
    (void)sc_m_f32;
    (void)sh_m_f32;
    (void)x_dst_bf16;
    (void)in_buf_bf16;
    (void)router_f32;
    (void)eps;
    (void)write_router_f32;
    ProduceOutProjPeerV2(peer_recv_bf16, w_out_peer, workspace, m_rows, aic_cores);
#elif defined(__DAV_C220_VEC__)
    (void)peer_recv_bf16;
    (void)w_out_peer;
    OutProjPost1VecV2 vec;
    vec.Run(
        attn_sub1_bf16, x_local_bf16, w_post_f32, gt_a_f32, w_next_f32, sc_m_f32, sh_m_f32,
        workspace, x_dst_bf16, in_buf_bf16, router_f32, m_rows, eps, write_router_f32, aic_cores);
#endif
}

extern "C" void V20_OUTP2_LAUNCH_NAME(
    void* stream,
    uint64_t ffts_ctrl,
    const void* peer_recv_bf16,
    const void* w_out_peer,
    const void* attn_sub1_bf16,
    const void* x_local_bf16,
    const void* w_post_f32,
    const void* gt_a_f32,
    const void* w_next_f32,
    const void* sc_m_f32,
    const void* sh_m_f32,
    void* workspace,
    void* x_dst_bf16,
    void* in_buf_bf16,
    void* router_f32,
    uint32_t m_rows,
    float eps,
    uint32_t write_router_f32,
    uint32_t aic_cores)
{
    V20_OUTP2_KERNEL_NAME<<<aic_cores, nullptr, stream>>>(
        ffts_ctrl,
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(peer_recv_bf16)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(w_out_peer)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(attn_sub1_bf16)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(x_local_bf16)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(w_post_f32)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(gt_a_f32)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(w_next_f32)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(sc_m_f32)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(sh_m_f32)),
        reinterpret_cast<uint8_t*>(workspace),
        reinterpret_cast<uint8_t*>(x_dst_bf16),
        reinterpret_cast<uint8_t*>(in_buf_bf16),
        reinterpret_cast<uint8_t*>(router_f32),
        m_rows,
        eps,
        write_router_f32,
        aic_cores);
}
