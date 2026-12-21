// Weapon #86 (`v86_dense_full_res_a`): Fused Pure-BF16 CATLASS Peer OutProj ([M, 1024] @ [1024, 2048]) + IEEE FP32 Post1
//   - V86_OUTP_USE_RESA == 0 (`ctrl`): exact #45 MmadAtlasA2FullLoadA<true> + #45 AIV (same-.so ABBA control)
//   - V86_OUTP_USE_RESA == 1 (`resa`): BlockMmadFullResidentAPreload<true, 4> (512 KiB L1 exact, ZERO cold B/A stalls,
//     8x A-DMA reduction) + Early AIV Ring Release + Overlapped MTE3 x_dst/in_buf stores!
// Strict ascending K-panel (0..3) & K64 (0..3) accumulation order -> 0.000000 RAW-INT16 BIT-EXACT!

#include "v86_dense_desc.h"
#include "kernel_operator.h"
#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"

#ifndef V86_OUTP_USE_RESA
#define V86_OUTP_USE_RESA 1
#endif
#ifndef V86_OUTP_USE_AIV_OPT
#define V86_OUTP_USE_AIV_OPT V86_OUTP_USE_RESA
#endif
#ifndef V86_OUTP_USE_BS
#define V86_OUTP_USE_BS 0
#endif
#ifndef V86_OUTP_NAME_SUFFIX
#define V86_OUTP_NAME_SUFFIX
#endif

#if V86_OUTP_USE_RESA == 1
#include "v86_block_mmad_full_resident_a_preload.hpp"
#else
#include "catlass/gemm/block/block_mmad_pingpong_full_loadA.hpp"
#endif

#if defined(V86_OUTP_CUSTOM_KERNEL_NAME) && defined(V86_OUTP_CUSTOM_LAUNCH_NAME)
#define V86_OUTP_KERNEL_NAME V86_OUTP_CUSTOM_KERNEL_NAME
#define V86_OUTP_LAUNCH_NAME V86_OUTP_CUSTOM_LAUNCH_NAME
#elif V86_OUTP_USE_RESA == 1 && V86_OUTP_USE_AIV_OPT == 1
#define V86_OUTP_KERNEL_NAME v86_outp_post1_resa_kernel
#define V86_OUTP_LAUNCH_NAME launch_v86_outp_post1_resa
#elif V86_OUTP_USE_RESA == 1 && V86_OUTP_USE_AIV_OPT == 0
#define V86_OUTP_KERNEL_NAME v86_outp_post1_cube_kernel
#define V86_OUTP_LAUNCH_NAME launch_v86_outp_post1_cube
#elif V86_OUTP_USE_RESA == 0 && V86_OUTP_USE_AIV_OPT == 1
#define V86_OUTP_KERNEL_NAME v86_outp_post1_aiv_kernel
#define V86_OUTP_LAUNCH_NAME launch_v86_outp_post1_aiv
#else
#define V86_OUTP_KERNEL_NAME v86_outp_post1_ctrl_kernel
#define V86_OUTP_LAUNCH_NAME launch_v86_outp_post1_ctrl
#endif

namespace {

using namespace AscendC;
using namespace v86_dense;
using Arch = Catlass::Arch::AtlasA2;

constexpr uint32_t kK = kOutpK;
constexpr uint32_t kVecRows = kM / 2u;
constexpr uint32_t kChunk = 4u;
constexpr uint32_t kChunkElems = kChunk * kH;
constexpr float kInvH = 0.00048828125f;

constexpr uint8_t kPeer = 2u;
constexpr uint16_t kOutReady = 0u;
constexpr uint16_t kOutDone  = 2u;

static_assert(kSlots == 2u && kH == 2048u && kK == 1024u && kNBlocks == 8u);

#if defined(__DAV_C220_CUBE__)
__aicore__ inline void ProduceOutProjPeerV86(
    GM_ADDR peer_recv_addr,
    GM_ADDR w_addr,
    GM_ADDR work_addr,
    uint32_t m_rows,
    uint32_t aic_cores,
    uint32_t tail_quantum)
{
    const uint32_t core = GetBlockIdx();
    BalancedMTailPlan plan;
    plan.Init(m_rows, aic_cores, core, tail_quantum, false);
    if (plan.local_tiles == 0u) {
        return;
    }

#if defined(V86_USE_CTRL51) && V86_USE_CTRL51
    AscendC::SetMMLayoutTransform(true);
#endif

    using LA = Catlass::layout::RowMajor;
    using LB = Catlass::layout::zN;
    using LC = Catlass::layout::RowMajor;
    using A = Catlass::Gemm::GemmType<bfloat16_t, LA>;
    using B = Catlass::Gemm::GemmType<bfloat16_t, LB>;
    using C = Catlass::Gemm::GemmType<bfloat16_t, LC>;
    using L1 = Catlass::GemmShape<kM, kN, 256>;
    using L0 = Catlass::GemmShape<kM, kN, 64>;
#if V86_OUTP_USE_RESA == 1
    using Block = V86Catlass::BlockMmadFullResidentAPreload<true, 4u, Arch, L1, L0, A, B, C>;
#else
    using Policy = Catlass::Gemm::MmadAtlasA2FullLoadA<true>;
    using Block = Catlass::Gemm::Block::BlockMmad<Policy, L1, L0, A, B, C>;
#endif

    GlobalTensor<bfloat16_t> x_gm, w_gm, out_ring_gm;
    x_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(peer_recv_addr), static_cast<uint64_t>(m_rows) * kK);
    w_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w_addr), static_cast<uint64_t>(kK) * kH);
    out_ring_gm.SetGlobalBuffer(
        reinterpret_cast<__gm__ bfloat16_t*>(work_addr) + static_cast<uint64_t>(core) * kOutRingElemsPerCore,
        kOutRingElemsPerCore);

    const LB w_layout = LB::MakeLayout<bfloat16_t>(kK, kH);
    const LC ring_layout(kM, kN, kH);

    Catlass::Arch::Resource<Arch> resource;
    {
        Block mm(resource);
#if V86_OUTP_USE_RESA == 1
        bool is_first_block = true;
#endif

        for (uint32_t t = 0u; t < plan.local_tiles; ++t) {
            const uint16_t out_slot = static_cast<uint16_t>(t & 1u);
            if (t >= kSlots) {
                CrossCoreWaitFlag(kOutDone + out_slot);
            }

            uint32_t row_base = 0u;
            uint32_t actual_m = 0u;
            plan.GetTile(t, row_base, actual_m);
            const LA x_layout{actual_m, kK};
            const Catlass::GemmCoord actual{actual_m, kN, kK};
            auto x_tile = x_gm[static_cast<uint64_t>(row_base) * kK];

#if V86_OUTP_USE_RESA == 1
            const bool has_next_t = (t + 1u) < plan.local_tiles;
            uint32_t next_row_base = row_base;
            uint32_t next_m = actual_m;
            if (has_next_t) {
                plan.GetTile(t + 1u, next_row_base, next_m);
            }
#endif

            const uint64_t slot_base = static_cast<uint64_t>(out_slot) * kOutSlotElems;
            for (uint32_t nb = 0u; nb < kNBlocks; ++nb) {
                const uint32_t col = nb * kN;
                auto w_tile = w_gm[static_cast<uint64_t>(w_layout.GetOffset(Catlass::MatrixCoord{0u, col}))];
                auto c_tile = out_ring_gm[slot_base + col];
#if V86_OUTP_USE_RESA == 1
                const bool is_first_nb = (nb == 0u);
                const bool is_last_nb = (nb + 1u == kNBlocks);
                if (!is_last_nb) {
                    const uint32_t ncol = (nb + 1u) * kN;
                    auto next_w = w_gm[static_cast<uint64_t>(w_layout.GetOffset(Catlass::MatrixCoord{0u, ncol}))];
                    mm(x_tile, x_layout, w_tile, w_layout, c_tile, ring_layout,
                       x_tile, next_w, actual, actual, is_first_block, is_first_nb, false, true);
                } else if (has_next_t) {
                    auto next_x = x_gm[static_cast<uint64_t>(next_row_base) * kK];
                    auto next_w = w_gm[static_cast<uint64_t>(w_layout.GetOffset(Catlass::MatrixCoord{0u, 0u}))];
                    const Catlass::GemmCoord next_actual{next_m, kN, kK};
                    mm(x_tile, x_layout, w_tile, w_layout, c_tile, ring_layout,
                       next_x, next_w, actual, next_actual, is_first_block, is_first_nb, true, true);
                } else {
                    mm(x_tile, x_layout, w_tile, w_layout, c_tile, ring_layout,
                       x_tile, w_tile, actual, actual, is_first_block, is_first_nb, true, false);
                }
                is_first_block = false;
#else
                mm(x_tile, x_layout, w_tile, w_layout, c_tile, ring_layout, actual, nb == 0u);
#endif
            }

            CrossCoreSetFlag<kPeer, PIPE_FIX>(kOutReady + out_slot);
        }
    }

    const uint32_t start_drain = (plan.local_tiles > kSlots) ? (plan.local_tiles - kSlots) : 0u;
    for (uint32_t tk = start_drain; tk < plan.local_tiles; ++tk) {
        CrossCoreWaitFlag(kOutDone + static_cast<uint16_t>(tk & 1u));
    }
    PipeBarrier<PIPE_ALL>();
#if defined(V86_USE_CTRL51) && V86_USE_CTRL51
    AscendC::SetMMLayoutTransform(false);
#endif
}
#endif

#if defined(__DAV_C220_VEC__)
class OutProjPost1VecV86 {
    static constexpr uint32_t kWgtBytes    = kH * sizeof(float);
    static constexpr uint32_t kWscBytes    = kH * sizeof(float);
    static constexpr uint32_t kShBytes     = kH * sizeof(float);
    static constexpr uint32_t kSub2BfBytes = kChunkElems * sizeof(bfloat16_t);
    static constexpr uint32_t kSub1BfBytes = kChunkElems * sizeof(bfloat16_t);
    static constexpr uint32_t kXBfBytes    = kChunkElems * sizeof(bfloat16_t);
    static constexpr uint32_t kOutXBytes   = kChunkElems * sizeof(bfloat16_t);
    static constexpr uint32_t kOutInBytes  = kChunkElems * sizeof(bfloat16_t);
    static constexpr uint32_t kF32ABytes   = kChunkElems * sizeof(float);
    static constexpr uint32_t kF32BBytes   = kChunkElems * sizeof(float);
    static constexpr uint32_t kTmp128Bytes = 128u * sizeof(float);
    static constexpr uint32_t kRedBytes    = 24u * sizeof(float);
    static constexpr uint32_t kBrcbBytes   = 64u * sizeof(float);
    static constexpr uint32_t kTotalUbBytes =
        kWgtBytes + kWscBytes + kShBytes + kSub2BfBytes + kSub1BfBytes + kXBfBytes +
        kOutXBytes + kOutInBytes + kF32ABytes + kF32BBytes +
        kTmp128Bytes + kRedBytes + kBrcbBytes;
    static_assert(kTotalUbBytes <= Arch::UB_SIZE, "OutProjPost1VecV86 UB exceeds 192 KiB");

public:
    __aicore__ inline void Run(
        GM_ADDR sub1_addr, GM_ADDR x_addr,
        GM_ADDR w_post_addr, GM_ADDR gt_a_addr,
        GM_ADDR w_next_addr, GM_ADDR sc_m_addr, GM_ADDR sh_m_addr,
        GM_ADDR work_addr, GM_ADDR x_dst_addr, GM_ADDR in_buf_addr, GM_ADDR router_f32_addr,
        uint32_t m_rows, float eps, uint32_t write_router_f32, uint32_t aic_cores, uint32_t tail_quantum)
    {
        const uint32_t sub_num = GetSubBlockNum();
        const uint32_t core = GetBlockIdx() / sub_num;
        const uint32_t lane = GetSubBlockIdx();
        BalancedMTailPlan plan;
        plan.Init(m_rows, aic_cores, core, tail_quantum, false);
        if (plan.local_tiles == 0u) {
            return;
        }

        const bool write_rtr = (write_router_f32 != 0u);
        Init(sub1_addr, x_addr, w_post_addr, gt_a_addr, w_next_addr, sc_m_addr, sh_m_addr,
             work_addr, x_dst_addr, in_buf_addr, router_f32_addr, core, m_rows, write_rtr);

        for (uint32_t t = 0u; t < plan.local_tiles; ++t) {
            const uint16_t out_slot = static_cast<uint16_t>(t & 1u);
            CrossCoreWaitFlag(kOutReady + out_slot);

            uint32_t row_base = 0u;
            uint32_t actual_m = 0u;
            plan.GetTile(t, row_base, actual_m);
            uint32_t lane_off = 0u;
            uint32_t local_rows = 0u;
            if (tail_quantum != 0u) {
                DualAivSplit(actual_m, lane, lane_off, local_rows);
            } else {
                lane_off = lane * kVecRows;
                local_rows = (actual_m > lane_off) ? MinU32(actual_m - lane_off, kVecRows) : 0u;
            }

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
        GM_ADDR sub1_addr, GM_ADDR x_addr,
        GM_ADDR w_post_addr, GM_ADDR gt_a_addr,
        GM_ADDR w_next_addr, GM_ADDR sc_m_addr, GM_ADDR sh_m_addr,
        GM_ADDR work_addr, GM_ADDR x_dst_addr, GM_ADDR in_buf_addr, GM_ADDR router_f32_addr,
        uint32_t core, uint32_t m_rows, bool write_rtr)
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

    __aicore__ inline void IssueLoadSubs(
        uint64_t ring_off, uint64_t gm_off, uint32_t elems, bool release_ring, uint16_t out_slot)
    {
        auto sub2_b = sub2_bf_buf_.Get<bfloat16_t>();
        auto sub1_b = sub1_bf_buf_.Get<bfloat16_t>();
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        DataCopy(sub2_b, out_ring_gm_[ring_off], elems);
#if V86_OUTP_USE_AIV_OPT == 1
        if (release_ring) {
            CrossCoreSetFlag<kPeer, PIPE_MTE2>(kOutDone + out_slot);
        }
#else
        (void)release_ring;
        (void)out_slot;
#endif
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
        LocalTensor<float> f32_a, LocalTensor<float> f32_b, uint32_t r_cnt, float eps)
    {
        const uint32_t n = r_cnt * kH;
        auto tmp128 = tmp128_buf_.Get<float>();
        auto red = red_buf_.Get<float>();
        auto rsq = red[8];
        auto nr = red[16];
        auto brcb = brcb_buf_.Get<float>();
        auto brcb_u32 = brcb.ReinterpretCast<uint32_t>();
        auto rsq_u32 = rsq.ReinterpretCast<uint32_t>();

        Mul(f32_b, f32_a, f32_a, n);
        PipeBarrier<PIPE_V>();
        WholeReduceSum<float>(tmp128, f32_b, 64, static_cast<uint8_t>(r_cnt * 32u), 1, 1, 8);
        PipeBarrier<PIPE_V>();
        WholeReduceSum<float>(red, tmp128, 32, static_cast<uint8_t>(r_cnt), 1, 1, 4);
        PipeBarrier<PIPE_V>();

        Muls(red, red, kInvH, r_cnt);
        PipeBarrier<PIPE_V>();
        Adds(red, red, eps, r_cnt);
        PipeBarrier<PIPE_V>();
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

        Brcb(brcb_u32, rsq_u32, 1u, BrcbRepeatParams(1, 8));
        PipeBarrier<PIPE_V>();

        for (uint32_t rr = 0u; rr < r_cnt; ++rr) {
            Mul(f32_a[rr * kH], f32_a[rr * kH], brcb[rr * 8u], uint64_t{64}, 32u, BinaryRepeatParams(1, 1, 0, 8, 8, 0));
        }
        PipeBarrier<PIPE_V>();
    }

#if V86_OUTP_USE_BS == 1
    __aicore__ inline void ApplyRowRmsNorm4WithCastX(
        LocalTensor<float> f32_a, LocalTensor<float> f32_b, LocalTensor<bfloat16_t> x_b,
        uint32_t r_cnt, float eps, bool has_next_chunk, uint64_t next_gm_off, uint32_t next_n)
    {
        const uint32_t n = r_cnt * kH;
        auto tmp128 = tmp128_buf_.Get<float>();
        auto red = red_buf_.Get<float>();
        auto rsq = red[8];
        auto nr = red[16];
        auto brcb = brcb_buf_.Get<float>();
        auto brcb_u32 = brcb.ReinterpretCast<uint32_t>();
        auto rsq_u32 = rsq.ReinterpretCast<uint32_t>();

        Mul(f32_b, f32_a, f32_a, n);
        PipeBarrier<PIPE_V>();
        WholeReduceSum<float>(tmp128, f32_b, 64, static_cast<uint8_t>(r_cnt * 32u), 1, 1, 8);
        PipeBarrier<PIPE_V>();

        // f32_b is now dead! Interleave all r_cnt rows of Cast(f32_b, x_b) into the 4 1-repeat NR gaps!
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        WholeReduceSum<float>(red, tmp128, 32, static_cast<uint8_t>(r_cnt), 1, 1, 4);
        Cast(f32_b, x_b, RoundMode::CAST_NONE, kH);
        PipeBarrier<PIPE_V>();

        Muls(red, red, kInvH, r_cnt);
        if (r_cnt > 1u) {
            Cast(f32_b[kH], x_b[kH], RoundMode::CAST_NONE, kH);
        }
        PipeBarrier<PIPE_V>();

        Adds(red, red, eps, r_cnt);
        if (r_cnt > 2u) {
            Cast(f32_b[2u * kH], x_b[2u * kH], RoundMode::CAST_NONE, kH);
        }
        PipeBarrier<PIPE_V>();

        Rsqrt(rsq, red, r_cnt);
        Muls(nr, red, -0.5f, r_cnt);
        if (r_cnt > 3u) {
            Cast(f32_b[3u * kH], x_b[3u * kH], RoundMode::CAST_NONE, kH);
        }
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        if (has_next_chunk) {
            IssueLoadX(next_gm_off, next_n);
        }
        PipeBarrier<PIPE_V>();

        Mul(nr, nr, rsq, r_cnt);
        PipeBarrier<PIPE_V>();
        Mul(nr, nr, rsq, r_cnt);
        PipeBarrier<PIPE_V>();
        Adds(nr, nr, 1.5f, r_cnt);
        PipeBarrier<PIPE_V>();
        Mul(rsq, rsq, nr, r_cnt);
        PipeBarrier<PIPE_V>();

        Brcb(brcb_u32, rsq_u32, 1u, BrcbRepeatParams(1, 8));
        PipeBarrier<PIPE_V>();

        for (uint32_t rr = 0u; rr < r_cnt; ++rr) {
            Mul(f32_a[rr * kH], f32_a[rr * kH], brcb[rr * 8u], uint64_t{64}, 32u, BinaryRepeatParams(1, 1, 0, 8, 8, 0));
        }
        PipeBarrier<PIPE_V>();
    }
#endif

    __aicore__ inline void ProcessTile(
        uint16_t out_slot, uint32_t global_row_base, uint32_t lane_off,
        uint32_t local_rows, float eps, bool write_rtr)
    {
        const uint64_t ring_base = static_cast<uint64_t>(out_slot) * kOutSlotElems + static_cast<uint64_t>(lane_off) * kH;
        const uint64_t gm_base = static_cast<uint64_t>(global_row_base) * kH;

        const uint32_t first_n = MinU32(kChunk, local_rows) * kH;
        IssueLoadSubs(ring_base, gm_base, first_n, kChunk >= local_rows, out_slot);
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

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Cast(f32_a, sub1_b, RoundMode::CAST_NONE, n);
            if (write_rtr) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID4);
            }
            Cast(f32_b, sub2_b, RoundMode::CAST_NONE, n);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            if (has_next_chunk) {
                const bool next_is_last = (r + 2u * kChunk >= local_rows);
                IssueLoadSubs(ring_base + next_off, gm_base + next_off, next_n, next_is_last, out_slot);
            }
#if V86_OUTP_USE_AIV_OPT == 0
            else {
                CrossCoreSetFlag<kPeer, PIPE_MTE2>(kOutDone + out_slot);
            }
#endif
            PipeBarrier<PIPE_V>();
            Add(f32_a, f32_a, f32_b, n);
            PipeBarrier<PIPE_V>();

#if V86_OUTP_USE_BS == 1
            ApplyRowRmsNorm4WithCastX(
                f32_a, f32_b, x_b, r_cnt, eps, has_next_chunk, gm_base + next_off, next_n);
            for (uint32_t rr = 0u; rr < r_cnt; ++rr) {
                Mul(f32_a[rr * kH], f32_a[rr * kH], w_gt, kH);
            }
            PipeBarrier<PIPE_V>();
#else
            ApplyRowRmsNorm4InPlace(f32_a, f32_b, r_cnt, eps);

            for (uint32_t rr = 0u; rr < r_cnt; ++rr) {
                Mul(f32_a[rr * kH], f32_a[rr * kH], w_gt, kH);
            }

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            Cast(f32_b, x_b, RoundMode::CAST_NONE, n);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
            if (has_next_chunk) {
                IssueLoadX(gm_base + next_off, next_n);
            }
            PipeBarrier<PIPE_V>();
#endif

            Add(f32_a, f32_a, f32_b, n);
            PipeBarrier<PIPE_V>();

            const uint64_t dst_off = gm_base + static_cast<uint64_t>(r) * kH;
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
            Cast(out_x, f32_a, RoundMode::CAST_RINT, n);
#if V86_OUTP_USE_AIV_OPT == 1
            // Fire MTE3 immediately while PIPE_V casts out_x back to f32_a (hazard-free RAR on out_x).
            SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
            DataCopy(x_dst_gm_[dst_off], out_x, n);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
            PipeBarrier<PIPE_V>();
            Cast(f32_a, out_x, RoundMode::CAST_NONE, n);
#else
            PipeBarrier<PIPE_V>();
            Cast(f32_a, out_x, RoundMode::CAST_NONE, n);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
            DataCopy(x_dst_gm_[dst_off], out_x, n);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
#endif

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
#if V86_OUTP_USE_AIV_OPT == 1
            SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
            DataCopy(in_buf_gm_[dst_off], out_in, n);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
            if (write_rtr) {
                PipeBarrier<PIPE_V>();
                Cast(f32_b, out_in, RoundMode::CAST_NONE, n);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID4);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID4);
                DataCopy(rtr_gm_[dst_off], f32_b, n);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID4);
            }
#else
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
#endif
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

extern "C" __global__ __aicore__ void V86_OUTP_KERNEL_NAME(
    uint64_t ffts_ctrl,
    GM_ADDR peer_recv_bf16, GM_ADDR w_out_peer,
    GM_ADDR attn_sub1_bf16, GM_ADDR x_local_bf16,
    GM_ADDR w_post_f32, GM_ADDR gt_a_f32,
    GM_ADDR w_next_f32, GM_ADDR sc_m_f32, GM_ADDR sh_m_f32,
    GM_ADDR workspace, GM_ADDR x_dst_bf16, GM_ADDR in_buf_bf16, GM_ADDR router_f32,
    uint32_t m_rows, float eps, uint32_t write_router_f32, uint32_t aic_cores, uint32_t tail_quantum)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSyncBaseAddr(ffts_ctrl);
#if defined(__DAV_C220_CUBE__)
    (void)attn_sub1_bf16; (void)x_local_bf16; (void)w_post_f32; (void)gt_a_f32;
    (void)w_next_f32; (void)sc_m_f32; (void)sh_m_f32; (void)x_dst_bf16;
    (void)in_buf_bf16; (void)router_f32; (void)eps; (void)write_router_f32;
    ProduceOutProjPeerV86(peer_recv_bf16, w_out_peer, workspace, m_rows, aic_cores, tail_quantum);
#elif defined(__DAV_C220_VEC__)
    (void)peer_recv_bf16; (void)w_out_peer;
    OutProjPost1VecV86 vec;
    vec.Run(
        attn_sub1_bf16, x_local_bf16, w_post_f32, gt_a_f32, w_next_f32, sc_m_f32, sh_m_f32,
        workspace, x_dst_bf16, in_buf_bf16, router_f32, m_rows, eps, write_router_f32, aic_cores, tail_quantum);
#endif
}

extern "C" void V86_OUTP_LAUNCH_NAME(
    void* stream, uint64_t ffts_ctrl,
    const void* peer_recv_bf16, const void* w_out_peer,
    const void* attn_sub1_bf16, const void* x_local_bf16,
    const void* w_post_f32, const void* gt_a_f32,
    const void* w_next_f32, const void* sc_m_f32, const void* sh_m_f32,
    void* workspace, void* x_dst_bf16, void* in_buf_bf16, void* router_f32,
    uint32_t m_rows, float eps, uint32_t write_router_f32, uint32_t aic_cores, uint32_t tail_quantum)
{
    V86_OUTP_KERNEL_NAME<<<aic_cores, nullptr, stream>>>(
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
        m_rows, eps, write_router_f32, aic_cores, tail_quantum);
}
