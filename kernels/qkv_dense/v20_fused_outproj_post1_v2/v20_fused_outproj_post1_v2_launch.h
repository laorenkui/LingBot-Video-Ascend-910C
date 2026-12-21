#pragma once

#include <cstdint>

namespace v20_outp_v2 {

constexpr uint32_t kK = 1024u;           // TP=2 half hidden_dim (peer_recv width)
constexpr uint32_t kH = 2048u;           // Full hidden_dim (output width & RMSNorm dim)
constexpr uint32_t kM = 128u;            // Cube M tile (64 rows / AIV lane)
constexpr uint32_t kN = 256u;            // Cube N tile
constexpr uint32_t kNBlocks = kH / kN;   // 8 N-blocks = full 2048 row
constexpr uint32_t kSlots = 2u;          // 2-slot L2-resident BF16 ping-pong ring
constexpr uint32_t kMaxAicCores = 24u;

// Per-AIC-core L2-resident BF16 out_ring:
//   2 slots x [128, 2048] BF16 = 2 x 512 KiB = 1.0 MiB / AIC core
//   Total: 20.0 MiB @ 20 AIC, 24.0 MiB @ 24 AIC (reuses idle laser_ws!)
constexpr uint32_t kOutSlotElems = kM * kH;                                         // 262,144 bf16 (512 KiB)
constexpr uint32_t kOutRingElemsPerCore = kSlots * kOutSlotElems;                   // 524,288 bf16
constexpr uint32_t kTotalWsBytesPerCore = kOutRingElemsPerCore * sizeof(uint16_t);  // 1,048,576 B (1 MiB)

static_assert(kH == 2048u && kK == 1024u && kNBlocks == 8u);
static_assert(kTotalWsBytesPerCore == 1048576u);

} // namespace v20_outp_v2

#define V20_OUTP2_LAUNCH_DECL(name) \
    extern "C" void name( \
        void* stream, \
        uint64_t ffts_ctrl, \
        const void* peer_recv_bf16, \
        const void* w_out_peer, \
        const void* attn_sub1_bf16, \
        const void* x_local_bf16, \
        const void* w_post_f32, \
        const void* gt_a_f32, \
        const void* w_next_f32, \
        const void* sc_m_f32, \
        const void* sh_m_f32, \
        void* workspace, \
        void* x_dst_bf16, \
        void* in_buf_bf16, \
        void* router_f32, \
        uint32_t m_rows, \
        float eps, \
        uint32_t write_router_f32, \
        uint32_t aic_cores)

V20_OUTP2_LAUNCH_DECL(launch_v20_outp_post1_v2_nz_po);
V20_OUTP2_LAUNCH_DECL(launch_v20_outp_post1_v2_nz_fla);
V20_OUTP2_LAUNCH_DECL(launch_v20_outp_post1_v2_cm_po);
