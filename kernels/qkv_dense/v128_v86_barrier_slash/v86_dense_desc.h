#pragma once

// Weapon #86 (`v86_dense_full_res_a`): Shared Full-Wave + Balanced M-Tail Plan
// & extern "C" Launch ABI for ALL THREE Dense MIX/Local operators:
//   - OutP_v2 + Post1 (`[M, 1024] @ [1024, 2048]`): ctrl (#45 FLA) vs resa (BlockMmadFullResidentAPreload<R=4> + AIV early-release)
//   - ShDn_v2 + Post2 (`[M, 768]  @ [768,  2048]`): ctrl (#45 FLA) vs resa (BlockMmadFullResidentAPreload<R=3> + AIV early-release)
//   - OutProj_local   (`[M, 1024] @ [1024, 2048]`): fla_b2 (#45 S=2) vs fla_b3 (3-stage B prefetch, 456 KiB L1)
//
// Strict ascending K-panel (0..K/256-1) & K64 (0..3) accumulation order and identical
// IEEE FP32 4-row RMSNorm / AdaLN order -> 0.000000 RAW-INT16 BIT-EXACT vs #45!

#include <cstddef>
#include <cstdint>

#ifndef V86_AICORE_INLINE
#if defined(__CCE_KT_TEST__) || defined(__DAV_C220_CUBE__) || defined(__DAV_C220_VEC__) || defined(__CCE_AICORE__)
#define V86_AICORE_INLINE __aicore__ inline
#else
#define V86_AICORE_INLINE inline
#endif
#endif

namespace v86_dense {

constexpr uint32_t kM = 128u;
constexpr uint32_t kN = 256u;
constexpr uint32_t kH = 2048u;
constexpr uint32_t kNBlocks = kH / kN; // 8
constexpr uint32_t kSlots = 2u;
constexpr uint32_t kMaxAicCores = 32u;

// OutP / ShDn L2-resident 2-slot out_ring: 1 MiB / AIC core (20 MiB @ 20c, 24 MiB @ 24c)
constexpr uint32_t kOutSlotElems = kM * kH;                                          // 262,144 bf16 (512 KiB)
constexpr uint32_t kOutRingElemsPerCore = kSlots * kOutSlotElems;                    // 524,288 bf16 (1024 KiB)
constexpr std::size_t kTotalWsBytesPerCore =
    static_cast<std::size_t>(kOutRingElemsPerCore) * sizeof(uint16_t);               // 1,048,576 B (1 MiB)

// Dense K dimensions & OutProj_local limits
constexpr uint32_t kOutpK = 1024u;
constexpr uint32_t kShdnK = 768u;
constexpr uint32_t kOlKA = 256u;
constexpr uint32_t kOlKB = 128u;
constexpr uint32_t kOlMaxK = 1024u;
constexpr uint32_t kOlMaxN = 2048u;

V86_AICORE_INLINE uint32_t MinU32(uint32_t a, uint32_t b)
{
    return (a < b) ? a : b;
}

// Balanced Dual-AIV Lane Split preserving exact 4-row RMSNorm grouping.
// For actual_m == 128: cut == 64; for actual_m <= 127: splits evenly at 4-row boundaries.
V86_AICORE_INLINE void DualAivSplit(uint32_t actual_m, uint32_t lane, uint32_t& lane_off, uint32_t& local_rows)
{
    const uint32_t cut = MinU32(actual_m, 4u * ((actual_m + 7u) / 8u));
    if (lane == 0u) {
        lane_off = 0u;
        local_rows = cut;
    } else {
        lane_off = cut;
        local_rows = actual_m - cut;
    }
}

struct BalancedMTailPlan {
    uint32_t m_rows;
    uint32_t aic_cores;
    uint32_t core;
    uint32_t full_waves;
    uint32_t full_rows;
    uint32_t rem_rows;
    uint32_t tail_rows;
    uint32_t local_tiles;
    bool is_stock_strided;
    bool has_tail;
    bool rev_m;

    V86_AICORE_INLINE void Init(
        uint32_t m,
        uint32_t cores,
        uint32_t c,
        uint32_t quantum,
        bool reverse_order = false)
    {
        m_rows = m;
        aic_cores = cores;
        core = c;
        rev_m = reverse_order;
        is_stock_strided = (quantum == 0u);

        if (m == 0u || cores == 0u || c >= cores) {
            full_waves = 0u;
            full_rows = 0u;
            rem_rows = 0u;
            tail_rows = 0u;
            local_tiles = 0u;
            has_tail = false;
            return;
        }

        if (is_stock_strided) {
            const uint32_t total_m_tiles = (m + kM - 1u) / kM;
            full_waves = (c < total_m_tiles) ? ((total_m_tiles - 1u - c) / cores + 1u) : 0u;
            full_rows = m;
            rem_rows = 0u;
            tail_rows = 0u;
            has_tail = false;
            local_tiles = full_waves;
            return;
        }

        const uint32_t wave_rows = cores * kM;
        full_waves = m / wave_rows;
        full_rows = full_waves * wave_rows;
        rem_rows = m - full_rows;
        if (rem_rows == 0u) {
            tail_rows = 0u;
            has_tail = false;
        } else {
            const uint32_t denom = quantum * cores;
            uint32_t tr = ((rem_rows + denom - 1u) / denom) * quantum;
            if (tr > kM) {
                tr = kM;
            }
            tail_rows = tr;
            has_tail = (c * tail_rows) < rem_rows;
        }
        local_tiles = full_waves + (has_tail ? 1u : 0u);
    }

    V86_AICORE_INLINE void GetTile(uint32_t t, uint32_t& row_base, uint32_t& actual_m) const
    {
        const uint32_t ord = rev_m ? (local_tiles - 1u - t) : t;
        if (is_stock_strided) {
            const uint32_t g = core + ord * aic_cores;
            row_base = g * kM;
            actual_m = MinU32(kM, m_rows - row_base);
            return;
        }
        if (ord < full_waves) {
            const uint32_t g = core + ord * aic_cores;
            row_base = g * kM;
            actual_m = kM;
        } else {
            const uint32_t tail_begin = core * tail_rows;
            row_base = full_rows + tail_begin;
            actual_m = MinU32(tail_rows, rem_rows - tail_begin);
        }
    }
};

} // namespace v86_dense

extern "C" {

void launch_v86_outp_post1_ctrl(
    void* stream, uint64_t ffts_ctrl,
    const void* peer_recv_bf16, const void* w_out_peer,
    const void* attn_sub1_bf16, const void* x_local_bf16,
    const void* w_post_f32, const void* gt_a_f32,
    const void* w_next_f32, const void* sc_m_f32, const void* sh_m_f32,
    void* workspace, void* x_dst_bf16, void* in_buf_bf16, void* router_f32,
    uint32_t m_rows, float eps, uint32_t write_router_f32, uint32_t aic_cores, uint32_t tail_quantum);

void launch_v86_outp_post1_cube(
    void* stream, uint64_t ffts_ctrl,
    const void* peer_recv_bf16, const void* w_out_peer,
    const void* attn_sub1_bf16, const void* x_local_bf16,
    const void* w_post_f32, const void* gt_a_f32,
    const void* w_next_f32, const void* sc_m_f32, const void* sh_m_f32,
    void* workspace, void* x_dst_bf16, void* in_buf_bf16, void* router_f32,
    uint32_t m_rows, float eps, uint32_t write_router_f32, uint32_t aic_cores, uint32_t tail_quantum);

void launch_v86_outp_post1_aiv(
    void* stream, uint64_t ffts_ctrl,
    const void* peer_recv_bf16, const void* w_out_peer,
    const void* attn_sub1_bf16, const void* x_local_bf16,
    const void* w_post_f32, const void* gt_a_f32,
    const void* w_next_f32, const void* sc_m_f32, const void* sh_m_f32,
    void* workspace, void* x_dst_bf16, void* in_buf_bf16, void* router_f32,
    uint32_t m_rows, float eps, uint32_t write_router_f32, uint32_t aic_cores, uint32_t tail_quantum);

void launch_v86_outp_post1_resa(
    void* stream, uint64_t ffts_ctrl,
    const void* peer_recv_bf16, const void* w_out_peer,
    const void* attn_sub1_bf16, const void* x_local_bf16,
    const void* w_post_f32, const void* gt_a_f32,
    const void* w_next_f32, const void* sc_m_f32, const void* sh_m_f32,
    void* workspace, void* x_dst_bf16, void* in_buf_bf16, void* router_f32,
    uint32_t m_rows, float eps, uint32_t write_router_f32, uint32_t aic_cores, uint32_t tail_quantum);

void launch_v86_shdn_post2_ctrl(
    void* stream, uint64_t ffts_ctrl,
    const void* sh_act_bf16, const void* w_dn_nz,
    const void* sub1_bf16, const void* sub2_bf16, const void* x_local_bf16,
    const void* w_post_f32, const void* gt_m_f32,
    const void* w_next_f32, const void* sc_a_f32, const void* sh_a_f32,
    void* workspace, void* x_dst2_bf16, void* in_buf_bf16,
    uint32_t m_rows, float eps, uint32_t has_next_adaln, uint32_t aic_cores, uint32_t tail_quantum);

void launch_v86_shdn_post2_cube(
    void* stream, uint64_t ffts_ctrl,
    const void* sh_act_bf16, const void* w_dn_nz,
    const void* sub1_bf16, const void* sub2_bf16, const void* x_local_bf16,
    const void* w_post_f32, const void* gt_m_f32,
    const void* w_next_f32, const void* sc_a_f32, const void* sh_a_f32,
    void* workspace, void* x_dst2_bf16, void* in_buf_bf16,
    uint32_t m_rows, float eps, uint32_t has_next_adaln, uint32_t aic_cores, uint32_t tail_quantum);

void launch_v86_shdn_post2_aiv(
    void* stream, uint64_t ffts_ctrl,
    const void* sh_act_bf16, const void* w_dn_nz,
    const void* sub1_bf16, const void* sub2_bf16, const void* x_local_bf16,
    const void* w_post_f32, const void* gt_m_f32,
    const void* w_next_f32, const void* sc_a_f32, const void* sh_a_f32,
    void* workspace, void* x_dst2_bf16, void* in_buf_bf16,
    uint32_t m_rows, float eps, uint32_t has_next_adaln, uint32_t aic_cores, uint32_t tail_quantum);

void launch_v86_shdn_post2_resa(
    void* stream, uint64_t ffts_ctrl,
    const void* sh_act_bf16, const void* w_dn_nz,
    const void* sub1_bf16, const void* sub2_bf16, const void* x_local_bf16,
    const void* w_post_f32, const void* gt_m_f32,
    const void* w_next_f32, const void* sc_a_f32, const void* sh_a_f32,
    void* workspace, void* x_dst2_bf16, void* in_buf_bf16,
    uint32_t m_rows, float eps, uint32_t has_next_adaln, uint32_t aic_cores, uint32_t tail_quantum);

void launch_v86_outproj_local_fla_b2(
    void* stream,
    const void* a_bf16, const void* w_t_nz, const void* bias_f32, void* c_bf16,
    uint32_t m_rows, uint32_t n_cols, uint32_t k_dim,
    uint32_t has_bias, uint32_t rev_m, uint32_t aic_cores, uint32_t tail_quantum);

void launch_v86_outproj_local_fla_b3(
    void* stream,
    const void* a_bf16, const void* w_t_nz, const void* bias_f32, void* c_bf16,
    uint32_t m_rows, uint32_t n_cols, uint32_t k_dim,
    uint32_t has_bias, uint32_t rev_m, uint32_t aic_cores, uint32_t tail_quantum);

// Weapon #128-V86-BarrierSlash new arms (0-diff AIV NR-interleaved Cast(x_b) + ADDR=0 ablations):
void launch_v86_outp_post1_bs(
    void* stream, uint64_t ffts_ctrl,
    const void* peer_recv_bf16, const void* w_out_peer,
    const void* attn_sub1_bf16, const void* x_local_bf16,
    const void* w_post_f32, const void* gt_a_f32,
    const void* w_next_f32, const void* sc_m_f32, const void* sh_m_f32,
    void* workspace, void* x_dst_bf16, void* in_buf_bf16, void* router_f32,
    uint32_t m_rows, float eps, uint32_t write_router_f32, uint32_t aic_cores, uint32_t tail_quantum);
void launch_v86_outp_post1_bs_noaddr(
    void* stream, uint64_t ffts_ctrl,
    const void* peer_recv_bf16, const void* w_out_peer,
    const void* attn_sub1_bf16, const void* x_local_bf16,
    const void* w_post_f32, const void* gt_a_f32,
    const void* w_next_f32, const void* sc_m_f32, const void* sh_m_f32,
    void* workspace, void* x_dst_bf16, void* in_buf_bf16, void* router_f32,
    uint32_t m_rows, float eps, uint32_t write_router_f32, uint32_t aic_cores, uint32_t tail_quantum);
void launch_v86_outp_post1_resa_noaddr(
    void* stream, uint64_t ffts_ctrl,
    const void* peer_recv_bf16, const void* w_out_peer,
    const void* attn_sub1_bf16, const void* x_local_bf16,
    const void* w_post_f32, const void* gt_a_f32,
    const void* w_next_f32, const void* sc_m_f32, const void* sh_m_f32,
    void* workspace, void* x_dst_bf16, void* in_buf_bf16, void* router_f32,
    uint32_t m_rows, float eps, uint32_t write_router_f32, uint32_t aic_cores, uint32_t tail_quantum);
void launch_v86_shdn_post2_bs(
    void* stream, uint64_t ffts_ctrl,
    const void* sh_act_bf16, const void* w_dn,
    const void* sub1_bf16, const void* sub2_bf16, const void* x_local_bf16,
    const void* w_post_f32, const void* gt_m_f32,
    const void* w_next_f32, const void* sc_a_f32, const void* sh_a_f32,
    void* workspace, void* x_dst2_bf16, void* in_buf_bf16,
    uint32_t m_rows, float eps, uint32_t has_next_adaln, uint32_t aic_cores, uint32_t tail_quantum);
void launch_v86_shdn_post2_bs_noaddr(
    void* stream, uint64_t ffts_ctrl,
    const void* sh_act_bf16, const void* w_dn,
    const void* sub1_bf16, const void* sub2_bf16, const void* x_local_bf16,
    const void* w_post_f32, const void* gt_m_f32,
    const void* w_next_f32, const void* sc_a_f32, const void* sh_a_f32,
    void* workspace, void* x_dst2_bf16, void* in_buf_bf16,
    uint32_t m_rows, float eps, uint32_t has_next_adaln, uint32_t aic_cores, uint32_t tail_quantum);
void launch_v86_shdn_post2_resa_noaddr(
    void* stream, uint64_t ffts_ctrl,
    const void* sh_act_bf16, const void* w_dn,
    const void* sub1_bf16, const void* sub2_bf16, const void* x_local_bf16,
    const void* w_post_f32, const void* gt_m_f32,
    const void* w_next_f32, const void* sc_a_f32, const void* sh_a_f32,
    void* workspace, void* x_dst2_bf16, void* in_buf_bf16,
    uint32_t m_rows, float eps, uint32_t has_next_adaln, uint32_t aic_cores, uint32_t tail_quantum);
void launch_v86_outproj_local_fla_b3_noaddr(
    void* stream,
    const void* a_bf16, const void* w_t_nz, const void* bias_f32, void* c_bf16,
    uint32_t m_rows, uint32_t n_cols, uint32_t k_dim,
    uint32_t has_bias, uint32_t rev_m, uint32_t aic_cores, uint32_t tail_quantum);

} // extern "C"
