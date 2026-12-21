#pragma once
#include <cstdint>
#ifndef V15_KX
#define V15_KX 32
#endif
#ifndef V15_ROWS
#define V15_ROWS 4
#endif
#ifndef V15_CORE_STRIDE_PAD
#define V15_CORE_STRIDE_PAD 16896
#endif
#ifndef V15_CUBE_PREFETCH
#define V15_CUBE_PREFETCH 1
#endif
#ifndef V15_VEC_PREFETCH
#define V15_VEC_PREFETCH 1
#endif
#ifndef V15_VEC_BANKS
#define V15_VEC_BANKS (V15_VEC_PREFETCH ? 3 : 2)
#endif
#ifndef V15_LIGHT_MERGE
#define V15_LIGHT_MERGE V15_VEC_PREFETCH
#endif
#ifndef V15_KEEP_Q
#define V15_KEEP_Q 1
#endif
#ifndef V15_COMPACT
#define V15_COMPACT ((V15_KX == 32 || V15_KX == 24) && V15_CORE_STRIDE_PAD > 0)
#endif

#ifndef T12_HEIGHT
#define T12_HEIGHT 2
#endif
#ifndef T12_SYNC_K_PHASE
#define T12_SYNC_K_PHASE 0
#endif
#ifndef T12_HALF_D
#define T12_HALF_D 0
#endif
#ifndef V21_KMAJOR
#define V21_KMAJOR 0
#endif
#ifndef V21_KM_GAP
#define V21_KM_GAP 0
#endif
#ifndef V21_SPLIT_READY
#define V21_SPLIT_READY 0
#endif
#ifndef V21_P0_LEAD
#define V21_P0_LEAD 0
#endif
#ifndef V22_KM0_32ND
#define V22_KM0_32ND 0
#endif
#ifndef V22_V0_PREFETCH
#define V22_V0_PREFETCH 0
#endif
#ifndef V23_SKIPO_1ROW
#define V23_SKIPO_1ROW 0
#endif
#if V23_SKIPO_1ROW != 0
#error "V23_SKIPO_1ROW is permanently banned after live 30B S=50176 hang!"
#endif
#ifndef V23_KX32_FAST
#define V23_KX32_FAST 0
#endif
#ifndef V24_SP_PAD
#define V24_SP_PAD V15_CORE_STRIDE_PAD
#endif
#ifndef V24_PARITY_GAP_PER_CORE
#define V24_PARITY_GAP_PER_CORE 0
#endif
#ifndef V24_EARLY_V0_K0BANK
#define V24_EARLY_V0_K0BANK 0
#endif
#ifndef V24_SKIPO_HYBRID
#define V24_SKIPO_HYBRID 0
#endif
#if V24_SKIPO_HYBRID != 0
#error "V24_SKIPO_HYBRID is permanently banned after live 30B S=50176 hang!"
#endif
#ifndef V25_SP_PHASE_MAP
#define V25_SP_PHASE_MAP 0
#endif
#ifndef V25_R8_DMA
#define V25_R8_DMA 0
#endif
#ifndef V25_R8_MERGE_PIPE_ALL
#define V25_R8_MERGE_PIPE_ALL 0
#endif
#ifndef V26_V_NZ16
#define V26_V_NZ16 0
#endif
#ifndef V26_K0_LEAD
#define V26_K0_LEAD 1
#endif
#ifndef V27_SPLIT_TICKET_A
#define V27_SPLIT_TICKET_A 0
#endif
#ifndef V27_SPLIT_TICKET_B
#define V27_SPLIT_TICKET_B 0
#endif
#ifndef V31_HEAD_PHASE_SWAP
#define V31_HEAD_PHASE_SWAP 0
#endif
#ifndef V32_EARLY_Q0
#define V32_EARLY_Q0 0
#endif
#ifndef V32_Q0_LEAD
#define V32_Q0_LEAD 2
#endif
#ifndef V37_LATE_P0
#define V37_LATE_P0 0
#endif
#ifndef V37_P0_HALF_READY
#define V37_P0_HALF_READY 0
#endif
#ifndef V37_P0_HALF_LEAD
#define V37_P0_HALF_LEAD 4
#endif
#ifndef V37_ODD_SHIFT_BYTES
#define V37_ODD_SHIFT_BYTES 0
#endif
#ifndef V41_K0_STAGGER_MODE
#define V41_K0_STAGGER_MODE 0
#endif
#ifndef V44_TICKET_QUARTERS
#define V44_TICKET_QUARTERS 4
#endif
#ifndef V49_P_QUARTERS
#define V49_P_QUARTERS V44_TICKET_QUARTERS
#endif
#ifndef V49_V_QUARTERS
#define V49_V_QUARTERS V44_TICKET_QUARTERS
#endif
#ifndef V49_V_PHASE_OFFSET
#define V49_V_PHASE_OFFSET 0
#endif
#ifndef V49_SAFE_PROB_LOCKSTEP
#define V49_SAFE_PROB_LOCKSTEP 0
#endif
#ifndef V50_LIVE_Q
#define V50_LIVE_Q 0
#endif
#ifndef V50_SKIP_DEAD_K
#define V50_SKIP_DEAD_K 0
#endif
#ifndef V55_ND_PHASE_STEP
#define V55_ND_PHASE_STEP 0
#endif
#ifndef V55_ND_PHASE_MOD
#define V55_ND_PHASE_MOD 4
#endif
#ifndef V55_PV_P_FIRST
#define V55_PV_P_FIRST 0
#endif
#if V55_PV_P_FIRST != 0
#error "V55_PV_P_FIRST is permanently banned after live 910C A3 silicon -610 ms/vid regression!"
#endif
#ifndef V55_HOIST_PV_ADDR
#define V55_HOIST_PV_ADDR 0
#endif
#ifndef V55_DEAD_V_HALF
#define V55_DEAD_V_HALF 0
#endif
#ifndef V55_CONT_SLOT
#define V55_CONT_SLOT 0
#endif
#ifndef V55_DEFER_PACK
#define V55_DEFER_PACK 0
#endif
#ifndef V55_OVERLAP_LJ_CONV
#define V55_OVERLAP_LJ_CONV 0
#endif
#ifndef V61_PHASE16
#define V61_PHASE16 0
#endif
#ifndef V61_ROTATE_GROUPS
#define V61_ROTATE_GROUPS 0
#endif
#ifndef V67_MAX2_MODE
#define V67_MAX2_MODE 0
#endif
#ifndef V68_PV_EARLY_V1
#define V68_PV_EARLY_V1 0
#endif
#ifndef V72_K_NZ128
#define V72_K_NZ128 0
#endif
#ifndef V71_UB_BG_STAGGER
#define V71_UB_BG_STAGGER 0
#endif
#ifndef V78_FA_CTRL51
#define V78_FA_CTRL51 0
#endif
#ifndef V78_L0C_DB
#define V78_L0C_DB 0
#endif
#ifndef V73_HIT_PROBE
#define V73_HIT_PROBE 0
#endif
#ifndef V73_DUAL_TREE
#define V73_DUAL_TREE 0
#endif
#ifndef V79_SUM0_AHEAD
#define V79_SUM0_AHEAD 0
#endif
#ifndef V79_ACK_AFTER_P15
#define V79_ACK_AFTER_P15 0
#endif
#ifndef V79_H1_LAST_WAVE
#define V79_H1_LAST_WAVE 0
#endif
#ifndef V80_EPILOGUE_SUB_OVERLAP
#define V80_EPILOGUE_SUB_OVERLAP 0
#endif
#ifndef V80_MERGE_DUAL_SCALE
#define V80_MERGE_DUAL_SCALE 0
#endif
#ifndef V80_HOIST_SEC_RING
#define V80_HOIST_SEC_RING 0
#endif
#ifndef V80_EARLY_DIFF_ONLY
#define V80_EARLY_DIFF_ONLY 0
#endif
#ifndef V80_INIT_PAIR
#define V80_INIT_PAIR 0
#endif
#ifndef V81_DUAL_PAIR
#define V81_DUAL_PAIR 0
#endif
#ifndef V81_HEAD_CURSOR
#define V81_HEAD_CURSOR 0
#endif
#ifndef V89_EARLY_BANK0
#define V89_EARLY_BANK0 0
#endif
#ifndef V89_SHORT_DUAL4
#define V89_SHORT_DUAL4 0
#endif
#ifndef V90_TAIL_QROW16
#define V90_TAIL_QROW16 0
#endif
#ifndef V90_SHORT_DB_DUAL
#define V90_SHORT_DB_DUAL 0
#endif
#ifndef V102_FP32_SUM
#define V102_FP32_SUM 0
#endif
#ifndef V108_BT_BIAS
#define V108_BT_BIAS 0
#endif
#ifndef V108_BT_MODE
#define V108_BT_MODE 1
#endif
#ifndef V121_INTERLEAVE_LEAF
#define V121_INTERLEAVE_LEAF 0
#endif
static_assert(V121_INTERLEAVE_LEAF == 0 || V121_INTERLEAVE_LEAF == 1, "V121_INTERLEAVE_LEAF must be 0 or 1");
#ifndef V123_FP32_EPILOGUE_OVERLAP
#define V123_FP32_EPILOGUE_OVERLAP 0
#endif
static_assert(V123_FP32_EPILOGUE_OVERLAP == 0 || V123_FP32_EPILOGUE_OVERLAP == 1, "V123_FP32_EPILOGUE_OVERLAP must be 0 or 1");
static_assert(!V123_FP32_EPILOGUE_OVERLAP || (V102_FP32_SUM == 1 && !V80_EPILOGUE_SUB_OVERLAP && !V80_EARLY_DIFF_ONLY && T9_SKIPO == 1 && V15_BATCH_ALPHA == 1 && !V23_SKIPO_1ROW && V24_SKIPO_HYBRID == 0), "V123_FP32_EPILOGUE_OVERLAP requires V102_FP32_SUM=1 + standard T9_SKIPO");
#ifndef V123_MERGE_ONE_RELEASE
#define V123_MERGE_ONE_RELEASE 0
#endif
static_assert(V123_MERGE_ONE_RELEASE == 0 || V123_MERGE_ONE_RELEASE == 1, "V123_MERGE_ONE_RELEASE must be 0 or 1");
#ifndef V127_PHASE_SHIFT_SUM
#define V127_PHASE_SHIFT_SUM 0
#endif
static_assert(V127_PHASE_SHIFT_SUM == 0 || V127_PHASE_SHIFT_SUM == 1, "V127_PHASE_SHIFT_SUM must be 0 or 1");
static_assert(!V127_PHASE_SHIFT_SUM || (V73_DUAL_TREE == 2 && V81_DUAL_PAIR == 0 && V102_FP32_SUM == 1 && !V79_SUM0_AHEAD && !V80_EPILOGUE_SUB_OVERLAP && !V80_EARLY_DIFF_ONLY), "V127_PHASE_SHIFT_SUM requires V73=2 + V102_FP32_SUM and !V79_SUM0_AHEAD");
#ifndef V127_PREFETCH_BETA
#define V127_PREFETCH_BETA 0
#endif
static_assert(V127_PREFETCH_BETA == 0 || V127_PREFETCH_BETA == 1, "V127_PREFETCH_BETA must be 0 or 1");
static_assert(!V127_PREFETCH_BETA || (V108_BT_BIAS == 1 && V21_SPLIT_READY == 1 && T12_HEIGHT == 2 && V15_PV256 == 1 && !T13_NZ && !T13_RING), "V127_PREFETCH_BETA requires V108_BT_BIAS=1 + V21_SPLIT_READY=1 + H2 PV256 ND");
#ifndef V127_MERGE_FLOW
#define V127_MERGE_FLOW 0
#endif
static_assert(V127_MERGE_FLOW == 0 || V127_MERGE_FLOW == 1, "V127_MERGE_FLOW must be 0 or 1");
static_assert(!V127_MERGE_FLOW || (F4_MERGE_PREFETCH == 1 && !V80_MERGE_DUAL_SCALE), "V127_MERGE_FLOW requires F4_MERGE_PREFETCH=1 and !V80_MERGE_DUAL_SCALE");
#ifndef V127_ONES_ONCE
#define V127_ONES_ONCE 0
#endif
static_assert(V127_ONES_ONCE == 0 || V127_ONES_ONCE == 1, "V127_ONES_ONCE must be 0 or 1");
static_assert(!V127_ONES_ONCE || (!T13_RING && !V73_HIT_PROBE && F2_DIRECT_BROADCAST == 1 && T9_SKIPO == 1), "V127_ONES_ONCE requires !T13_RING, !V73_HIT_PROBE, F2_DIRECT_BROADCAST=1, T9_SKIPO=1");
#ifndef V130_GATHER_SREC
#define V130_GATHER_SREC 0
#endif
static_assert(V130_GATHER_SREC == 0 || V130_GATHER_SREC == 1, "V130_GATHER_SREC must be 0 or 1");
static_assert(!V130_GATHER_SREC || (V102_FP32_SUM == 1 && V55_OVERLAP_LJ_CONV == 1 && T9_SKIPO == 1 && V15_ROWS == 4 && !V80_EARLY_DIFF_ONLY && !V80_EPILOGUE_SUB_OVERLAP && !V123_FP32_EPILOGUE_OVERLAP),
              "V130_GATHER_SREC requires V102_FP32_SUM=1, V55_OVERLAP_LJ_CONV=1, T9_SKIPO=1, ROWS=4, clean epilogue");
#ifndef V131_GATHER_ALPHA
#define V131_GATHER_ALPHA 0
#endif
static_assert(V131_GATHER_ALPHA == 0 || V131_GATHER_ALPHA == 1, "V131_GATHER_ALPHA must be 0 or 1");
static_assert(!V131_GATHER_ALPHA || (V130_GATHER_SREC == 1 && V15_BATCH_ALPHA == 1 && T9_SKIPO == 1 &&
              V55_OVERLAP_LJ_CONV == 1 && V15_ROWS == 4 && !V23_SKIPO_1ROW && V24_SKIPO_HYBRID == 0 &&
              !V80_EARLY_DIFF_ONLY && !V80_EPILOGUE_SUB_OVERLAP && !V123_FP32_EPILOGUE_OVERLAP),
              "V131_GATHER_ALPHA requires V130_GATHER_SREC=1 + standard T9_SKIPO batch-alpha path");
#ifndef V131_EARLY_L1_REL
#define V131_EARLY_L1_REL 0
#endif
#ifndef V132_LOCAL_BARRIER
#define V132_LOCAL_BARRIER 0
#endif
#ifndef V132_EARLY_L1_PLUS
#define V132_EARLY_L1_PLUS 0
#endif
#ifndef V132_PHASE20_MODE
#define V132_PHASE20_MODE 0
#endif
#ifndef V132_DUAL_KERNEL_DISPATCH
#define V132_DUAL_KERNEL_DISPATCH 0
#endif
static_assert(V132_PHASE20_MODE == 0 || V132_PHASE20_MODE == 24 || V132_PHASE20_MODE == 16);
static_assert(V132_DUAL_KERNEL_DISPATCH == 0 || V132_DUAL_KERNEL_DISPATCH == 1);
static_assert(V132_PHASE20_MODE == 0 || (T14_CONT_HEAD == 1 && V15_KX == 32 && T12_HEIGHT == 2 && !V81_HEAD_CURSOR && !V50_LIVE_Q && !V79_H1_LAST_WAVE && !V90_TAIL_QROW16 && V31_HEAD_PHASE_SWAP == 0),
              "V132_PHASE20_MODE requires T14_CONT_HEAD, KX=32, H2, mono without cursor/liveQ/tail16");
static_assert(V132_LOCAL_BARRIER == 0 || V132_LOCAL_BARRIER == 1);
static_assert(V132_EARLY_L1_PLUS == 0 || V132_EARLY_L1_PLUS == 1);
static_assert(!V132_LOCAL_BARRIER || (V55_OVERLAP_LJ_CONV && V15_BATCH_ALPHA && T9_SKIPO),
              "V132_LOCAL_BARRIER requires V55_OVERLAP_LJ_CONV && V15_BATCH_ALPHA && T9_SKIPO (trailing line-5257 PIPE_V barrier)");
static_assert(!V132_EARLY_L1_PLUS || (V131_EARLY_L1_REL && V15_L0Q && V32_EARLY_Q0),
              "V132_EARLY_L1_PLUS requires V131_EARLY_L1_REL && V15_L0Q && V32_EARLY_Q0");
static_assert(V131_EARLY_L1_REL == 0 || V131_EARLY_L1_REL == 1, "V131_EARLY_L1_REL must be 0 or 1");
static_assert(V89_EARLY_BANK0 == 0 || V89_EARLY_BANK0 == 1, "V89_EARLY_BANK0 must be 0 or 1");
static_assert(V89_SHORT_DUAL4 == 0 || V89_SHORT_DUAL4 == 1, "V89_SHORT_DUAL4 must be 0 or 1");
static_assert(V90_TAIL_QROW16 == 0 || V90_TAIL_QROW16 == 1, "V90_TAIL_QROW16 must be 0 or 1");
static_assert(V90_SHORT_DB_DUAL == 0 || V90_SHORT_DB_DUAL == 1, "V90_SHORT_DB_DUAL must be 0 or 1");
static_assert(V102_FP32_SUM == 0 || V102_FP32_SUM == 1, "V102_FP32_SUM must be 0 or 1");
static_assert(V108_BT_BIAS == 0 || V108_BT_BIAS == 1, "V108_BT_BIAS must be 0 or 1");
static_assert(V108_BT_MODE >= 1 && V108_BT_MODE <= 3, "V108_BT_MODE must be 1, 2, or 3");
static_assert(!V108_BT_BIAS || (T12_HEIGHT == 2 && (V15_KX == 32 || V15_KX == 24) && !T13_NZ && !T13_RING),
              "V108_BT_BIAS targets H2 KX=32 ND non-ring path");
static_assert(!V102_FP32_SUM ||
              (V73_DUAL_TREE == 2 && V81_DUAL_PAIR == 0 && !V80_EPILOGUE_SUB_OVERLAP && !V89_SHORT_DUAL4 &&
               T12_HEIGHT == 2 && V15_ROWS == 4 && (V15_KX == 32 || V15_KX == 24) && V15_VEC_BANKS == 3 &&
               !T13_NZ && !V21_KMAJOR && T9_SKIPO == 1 && V15_BATCH_ALPHA == 1),
              "V102_FP32_SUM targets pure #73 DB_DUAL / #90-S ND H2 T9_SKIPO path");
static_assert(!(V90_SHORT_DB_DUAL && V89_SHORT_DUAL4), "V90_SHORT_DB_DUAL and V89_SHORT_DUAL4 are mutually exclusive");
static_assert(!V90_SHORT_DB_DUAL ||
              (V73_DUAL_TREE == 2 && V81_DUAL_PAIR == 0 && T12_HEIGHT == 2 && V15_ROWS == 4 &&
               (V15_KX == 32 || V15_KX == 24) && V15_VEC_BANKS == 3 && !T13_NZ && !V21_KMAJOR && !V55_CONT_SLOT && !V55_DEFER_PACK),
              "V90_SHORT_DB_DUAL targets pure #73 DB_DUAL (V73_DUAL_TREE=2, V81_DUAL_PAIR=0) ND H2");
static_assert(!V90_TAIL_QROW16 ||
              (T14_CONT_HEAD == 1 && !V50_LIVE_Q && !V79_H1_LAST_WAVE && !V21_KMAJOR &&
               !T13_NZ && !T13_RING && T12_HEIGHT == 2 && F1_Q_MULTI_ND == 1 &&
               V49_SAFE_PROB_LOCKSTEP == 1 && !V37_P0_HALF_READY && !V37_LATE_P0 &&
               (V31_HEAD_PHASE_SWAP == 0) && !V55_CONT_SLOT && !V55_DEFER_PACK && !V68_PV_EARLY_V1),
              "V90_TAIL_QROW16 requires T14_CONT_HEAD, ND H2, F1_Q_MULTI_ND=1, SAFE_PROB_LOCKSTEP=1");
static_assert(V37_LATE_P0 == 0 || V37_LATE_P0 == 1);
static_assert(V37_P0_HALF_READY == 0 || V37_P0_HALF_READY == 1);
static_assert(V37_ODD_SHIFT_BYTES % 512 == 0, "V37_ODD_SHIFT_BYTES must be 512B aligned");
static_assert(V37_ODD_SHIFT_BYTES >= -V24_SP_PAD && V37_ODD_SHIFT_BYTES <= V24_SP_PAD,
              "V37_ODD_SHIFT_BYTES out of [-V24_SP_PAD, V24_SP_PAD]");
static_assert(V41_K0_STAGGER_MODE == 0 || V41_K0_STAGGER_MODE == 1 || V41_K0_STAGGER_MODE == 2,
              "V41_K0_STAGGER_MODE must be 0 (uniform), 1 (e2o1), or 2 (e1o2)");
static_assert(V41_K0_STAGGER_MODE == 0 || F3_L1_K0_PREFETCH == 1,
              "V41_K0_STAGGER_MODE>0 requires F3_L1_K0_PREFETCH=1");
static_assert(V44_TICKET_QUARTERS >= 0 && V44_TICKET_QUARTERS <= 4,
              "V44_TICKET_QUARTERS must be in [0, 4]");
static_assert(V49_P_QUARTERS >= 0 && V49_P_QUARTERS <= 4,
              "V49_P_QUARTERS must be in [0, 4]");
static_assert(V49_V_QUARTERS >= 0 && V49_V_QUARTERS <= 4,
              "V49_V_QUARTERS must be in [0, 4]");
static_assert(V49_V_PHASE_OFFSET >= 0 && V49_V_PHASE_OFFSET <= 3,
              "V49_V_PHASE_OFFSET must be in [0, 3]");
static_assert(V49_SAFE_PROB_LOCKSTEP == 0 || V49_SAFE_PROB_LOCKSTEP == 1,
              "V49_SAFE_PROB_LOCKSTEP must be 0 or 1");
static_assert(!V49_SAFE_PROB_LOCKSTEP || V21_SPLIT_READY == 1,
              "V49_SAFE_PROB_LOCKSTEP requires V21_SPLIT_READY=1");
static_assert(!V21_SPLIT_READY || V49_P_QUARTERS == 4 || V49_SAFE_PROB_LOCKSTEP == 1,
              "P_QUARTERS < 4 requires V49_SAFE_PROB_LOCKSTEP=1");
static_assert(!V37_P0_HALF_READY || V49_P_QUARTERS == 4,
              "V37_P0_HALF_READY requires V49_P_QUARTERS=4");
static_assert(V50_LIVE_Q == 0 || V50_LIVE_Q == 1, "V50_LIVE_Q must be 0 or 1");
static_assert(!V50_LIVE_Q || (T14_CONT_HEAD == 1 && !V21_KMAJOR && !T13_NZ && !T13_RING && T12_HEIGHT == 2 &&
                              V49_SAFE_PROB_LOCKSTEP == 1 && !V37_P0_HALF_READY && !V37_LATE_P0),
              "V50_LIVE_Q requires T14_CONT_HEAD, ND H2, SAFE_PROB_LOCKSTEP=1, no half_ready/late_p0");
static_assert(V50_SKIP_DEAD_K >= 0 && V50_SKIP_DEAD_K <= 2, "V50_SKIP_DEAD_K must be 0, 1 (QK), or 2 (QK+PV)");
static_assert(!V50_SKIP_DEAD_K || (T14_CONT_HEAD == 1 && !V21_KMAJOR && !T13_NZ && !T13_RING && T12_HEIGHT == 2),
              "V50_SKIP_DEAD_K requires T14_CONT_HEAD, ND H2");
static_assert(V55_ND_PHASE_MOD == 4 || V55_ND_PHASE_MOD == 8 || V55_ND_PHASE_MOD == 16 || V55_ND_PHASE_MOD == 32,
              "V55_ND_PHASE_MOD must be 4 or 8");
static_assert(V55_ND_PHASE_STEP >= 0 && V55_ND_PHASE_STEP <= 8192 && (V55_ND_PHASE_STEP % 512) == 0,
              "V55_ND_PHASE_STEP must be a 512B-aligned value in [0, 8192]");
static_assert(V55_ND_PHASE_STEP == 0 ||
              (V21_KMAJOR == 0 && V25_SP_PHASE_MAP == 0 && V24_SP_PAD == V15_CORE_STRIDE_PAD &&
               V24_SP_PAD >= 512 && V24_SP_PAD <= 32768 && (V24_SP_PAD % 512) == 0 &&
               (V55_ND_PHASE_MOD - 1) * V55_ND_PHASE_STEP <= V24_SP_PAD &&
               (V55_ND_PHASE_MOD - 1) * V55_ND_PHASE_STEP <= V24_SP_PAD + V37_ODD_SHIFT_BYTES &&
               (V55_ND_PHASE_MOD - 1) * V55_ND_PHASE_STEP + V37_ODD_SHIFT_BYTES <= V24_SP_PAD),
              "V55_ND_PHASE_STEP / V55_ND_PHASE_MOD / V37_ODD_SHIFT_BYTES violates S/P non-overlap guard");
static_assert(V55_PV_P_FIRST == 0, "V55_PV_P_FIRST is permanently banned");
static_assert(V55_HOIST_PV_ADDR == 0 || V55_HOIST_PV_ADDR == 1, "V55_HOIST_PV_ADDR must be 0 or 1");
static_assert(V55_DEAD_V_HALF == 0 || V55_DEAD_V_HALF == 1, "V55_DEAD_V_HALF must be 0 or 1");
static_assert(!V55_DEAD_V_HALF || (V50_SKIP_DEAD_K >= 2 && T12_HEIGHT == 2 && V15_PV256 == 1 && !T13_RING),
              "V55_DEAD_V_HALF requires V50_SKIP_DEAD_K>=2, H2, PV256, !T13_RING");
static_assert(V55_CONT_SLOT == 0 || V55_CONT_SLOT == 1, "V55_CONT_SLOT must be 0 or 1");
static_assert(!V55_CONT_SLOT || (V21_SPLIT_READY == 1 && T12_HEIGHT == 2 && V15_VEC_PREFETCH == 1 && V15_VEC_BANKS == 3 && !T13_RING && !V25_R8_DMA),
              "V55_CONT_SLOT requires SplitReady H2 3-bank ND vec prefetch");
static_assert(V55_DEFER_PACK == 0 || V55_DEFER_PACK == 1, "V55_DEFER_PACK must be 0 or 1");
static_assert(!V55_DEFER_PACK || (F4_MERGE_PREFETCH == 1 && T12_HEIGHT == 2 && V15_VEC_BANKS == 3 && !T13_RING),
              "V55_DEFER_PACK requires F4_MERGE_PREFETCH=1, H2, 3-bank UB");
static_assert(V55_OVERLAP_LJ_CONV == 0 || V55_OVERLAP_LJ_CONV == 1, "V55_OVERLAP_LJ_CONV must be 0 or 1");
static_assert(V61_PHASE16 == 0 || V61_PHASE16 == 1, "V61_PHASE16 must be 0 or 1");
static_assert(!V61_PHASE16 || (V21_KMAJOR == 0 && V25_SP_PHASE_MAP == 0 && V55_ND_PHASE_STEP == 0 &&
                               V37_ODD_SHIFT_BYTES == -8192 && V24_SP_PAD == 16896),
              "V61_PHASE16 requires ND KMAJOR=0, PHASE_MAP=0, ND_PHASE_STEP=0, ODD_SHIFT=-8192, SP_PAD=16896");
static_assert(V61_ROTATE_GROUPS == 0 || V61_ROTATE_GROUPS == 1, "V61_ROTATE_GROUPS must be 0 or 1");
static_assert(!V61_ROTATE_GROUPS || (!T13_NZ && !T13_RING && V15_ROWS == 4 && V15_KX == 32),
              "V61_ROTATE_GROUPS requires ND ROWS=4 KX=32");
static_assert(V67_MAX2_MODE >= 0 && V67_MAX2_MODE <= 2, "V67_MAX2_MODE must be 0 (legacy), 1 (stride32), or 2 (fold16)");
static_assert(!V67_MAX2_MODE || (!T13_NZ && !T13_RING && V15_ROWS == 4 && V15_KX == 32),
              "V67_MAX2_MODE requires ND ROWS=4 KX=32");
static_assert(V68_PV_EARLY_V1 == 0 || V68_PV_EARLY_V1 == 1, "V68_PV_EARLY_V1 must be 0 or 1");
static_assert(!V68_PV_EARLY_V1 || (!V55_PV_P_FIRST && T12_HEIGHT == 2 && V15_PV256 == 1),
              "V68_PV_EARLY_V1 requires V-first (V55_PV_P_FIRST=0), H2, PV256");
static_assert(V72_K_NZ128 == 0 || V72_K_NZ128 == 1, "V72_K_NZ128 must be 0 or 1");
static_assert(!V72_K_NZ128 || (F1_K_MULTI_ND == 1 && V15_K256 == 1 && !T13_NZ && !T13_RING),
              "V72_K_NZ128 requires F1_K_MULTI_ND=1, V15_K256=1, !T13_NZ, !T13_RING");
static_assert(V71_UB_BG_STAGGER == 0 || V71_UB_BG_STAGGER == 1, "V71_UB_BG_STAGGER must be 0 or 1");
static_assert(!V71_UB_BG_STAGGER || (T12_HEIGHT == 2 && V15_ROWS == 4 && V15_KX == 32 && V15_VEC_BANKS == 3),
              "V71_UB_BG_STAGGER requires H2, ROWS=4, KX=32, 3-bank UB");
static_assert(V73_DUAL_TREE >= 0 && V73_DUAL_TREE <= 2, "V73_DUAL_TREE must be 0 (off), 1 (db_only), or 2 (db_dual)");
static_assert(!V73_DUAL_TREE ||
              (T12_HEIGHT == 2 && V15_ROWS == 4 && (V15_KX == 32 || V15_KX == 24) && V15_VEC_BANKS == 3 &&
               V15_VEC_PREFETCH == 1 && F2_DIRECT_BROADCAST == 1 && V4_DIRECT_REDUCE == 1 &&
               V15_BATCH_ALPHA == 1 && !T13_NZ && !T13_COND_RESCALE && !V55_CONT_SLOT && !V55_DEFER_PACK),
              "V73_DUAL_TREE requires H2, ROWS=4, KX=32, 3-bank UB, ND, F2_DIRECT_BROADCAST, V15_BATCH_ALPHA");
static_assert(V78_FA_CTRL51 == 0 || V78_FA_CTRL51 == 1, "V78_FA_CTRL51 must be 0 or 1");
static_assert(V78_L0C_DB == 0 || V78_L0C_DB == 1, "V78_L0C_DB must be 0 or 1");
static_assert(!V78_L0C_DB || (!V55_PV_P_FIRST && !V68_PV_EARLY_V1),
              "V78_L0C_DB requires V55_PV_P_FIRST=0 and V68_PV_EARLY_V1=0");
static_assert(V73_HIT_PROBE == 0 || V73_HIT_PROBE == 1, "V73_HIT_PROBE must be 0 or 1");
static_assert(V79_SUM0_AHEAD == 0 || V79_SUM0_AHEAD == 1, "V79_SUM0_AHEAD must be 0 or 1");
static_assert(!V79_SUM0_AHEAD || V73_DUAL_TREE == 2, "V79_SUM0_AHEAD requires V73_DUAL_TREE=2");
static_assert(V79_ACK_AFTER_P15 == 0 || V79_ACK_AFTER_P15 == 1, "V79_ACK_AFTER_P15 must be 0 or 1");
static_assert(!V79_ACK_AFTER_P15 || (V73_DUAL_TREE == 2 && F4_EARLY_ACK == 1 && !V37_P0_HALF_READY && !V55_CONT_SLOT),
              "V79_ACK_AFTER_P15 requires V73_DUAL_TREE=2, F4_EARLY_ACK=1, !V37_P0_HALF_READY, !V55_CONT_SLOT");
static_assert(V79_H1_LAST_WAVE == 0 || V79_H1_LAST_WAVE == 1, "V79_H1_LAST_WAVE must be 0 or 1");
static_assert(!V79_H1_LAST_WAVE || (T14_CONT_HEAD == 1 && !V50_LIVE_Q && !V21_KMAJOR && !T13_NZ && !T13_RING &&
                                    T12_HEIGHT == 2 && V49_SAFE_PROB_LOCKSTEP == 1 && !V37_P0_HALF_READY && !V37_LATE_P0),
              "V79_H1_LAST_WAVE requires T14_CONT_HEAD, !V50_LIVE_Q, ND H2, SAFE_PROB_LOCKSTEP=1, no half_ready/late_p0");
static_assert(V80_EPILOGUE_SUB_OVERLAP == 0 || V80_EPILOGUE_SUB_OVERLAP == 1,
              "V80_EPILOGUE_SUB_OVERLAP must be 0 or 1");
static_assert(!V80_EPILOGUE_SUB_OVERLAP ||
              (V73_DUAL_TREE == 2 && V15_BATCH_ALPHA == 1 && T9_SKIPO == 1 && !T13_RING && !V23_SKIPO_1ROW && !V24_SKIPO_HYBRID),
              "V80_EPILOGUE_SUB_OVERLAP requires V73_DUAL_TREE=2, V15_BATCH_ALPHA=1, T9_SKIPO=1, !T13_RING");
static_assert(V80_MERGE_DUAL_SCALE == 0 || V80_MERGE_DUAL_SCALE == 1,
              "V80_MERGE_DUAL_SCALE must be 0 or 1");
static_assert(!V80_MERGE_DUAL_SCALE || (F4_MERGE_PREFETCH == 1 && T9_SKIPO == 1 && !V55_DEFER_PACK),
              "V80_MERGE_DUAL_SCALE requires F4_MERGE_PREFETCH=1, T9_SKIPO=1, !V55_DEFER_PACK");
static_assert(V80_HOIST_SEC_RING == 0 || V80_HOIST_SEC_RING == 1,
              "V80_HOIST_SEC_RING must be 0 or 1");
static_assert(!V80_HOIST_SEC_RING || V21_SPLIT_READY == 1,
              "V80_HOIST_SEC_RING requires V21_SPLIT_READY=1");
static_assert(V80_EARLY_DIFF_ONLY == 0 || V80_EARLY_DIFF_ONLY == 1,
              "V80_EARLY_DIFF_ONLY must be 0 or 1");
static_assert(!(V80_EARLY_DIFF_ONLY && V80_EPILOGUE_SUB_OVERLAP),
              "V80_EARLY_DIFF_ONLY and V80_EPILOGUE_SUB_OVERLAP are mutually exclusive");
static_assert(!V80_EARLY_DIFF_ONLY || (V73_DUAL_TREE == 2 && V15_BATCH_ALPHA == 1 && T9_SKIPO == 1),
              "V80_EARLY_DIFF_ONLY requires V73_DUAL_TREE=2, V15_BATCH_ALPHA=1, T9_SKIPO=1");
static_assert(V80_INIT_PAIR == 0 || V80_INIT_PAIR == 1,
              "V80_INIT_PAIR must be 0 or 1");
static_assert(V81_DUAL_PAIR == 0 || V81_DUAL_PAIR == 1 || V81_DUAL_PAIR == 2,
              "V81_DUAL_PAIR must be 0 (off), 1 (#81-A1 128-barrier), or 2 (#81-A2 100-barrier)");
static_assert(!V81_DUAL_PAIR ||
              (V73_DUAL_TREE == 2 && !V80_EPILOGUE_SUB_OVERLAP && !V80_EARLY_DIFF_ONLY && !V79_SUM0_AHEAD),
              "V81_DUAL_PAIR requires V73_DUAL_TREE=2 and no V80 epilogue/diff/sum0 overrides");
static_assert(V81_HEAD_CURSOR == 0 || V81_HEAD_CURSOR == 1,
              "V81_HEAD_CURSOR must be 0 or 1");
static_assert(!V81_HEAD_CURSOR || (T9_L2HEAD == 1 && T14_CONT_HEAD == 1),
              "V81_HEAD_CURSOR requires T9_L2HEAD=1 and T14_CONT_HEAD=1");
static_assert(!V37_LATE_P0 || (V21_SPLIT_READY == 1 && V21_P0_LEAD > 0), "V37_LATE_P0 requires V21_SPLIT_READY=1 and V21_P0_LEAD>0");
static_assert(!V37_P0_HALF_READY || (V21_SPLIT_READY == 1 && V21_P0_LEAD == 1 && V21_KMAJOR == 0 && V37_P0_HALF_LEAD > V21_P0_LEAD && 2 * V37_P0_HALF_LEAD < V15_KX),
              "V37_P0_HALF_READY requires split-ready ND P0_LEAD=1 and 1 < HALF_LEAD < KX/2");
#ifndef V32_PV1_PREFETCH
#define V32_PV1_PREFETCH 0
#endif
static_assert(!V127_PREFETCH_BETA || (V32_PV1_PREFETCH && F3_L1_K0_PREFETCH),
              "P0-127-01: V127_PREFETCH_BETA requires V32_PV1_PREFETCH=1 and F3_L1_K0_PREFETCH=1");
#ifndef V32_K0_SPLIT_PV
#define V32_K0_SPLIT_PV 0
#endif
#ifndef V33_V_STRIP_ROWS
#define V33_V_STRIP_ROWS 256
#endif
namespace V15 {
constexpr int height = T12_HEIGHT;
constexpr int slots = 2*height;
constexpr int scoreRatio = 1;
constexpr int kx = V15_KX;
constexpr int rows = V15_ROWS;
constexpr int banks = V15_VEC_BANKS;
static_assert(banks == 2 || banks == 3);
constexpr int pad = V15_CORE_STRIDE_PAD;  // bytes
constexpr int KiB = 1024;
constexpr int baseCores = 20;
constexpr int records = 2 * baseCores;
constexpr int score = height * kx * 128 * 128 * 2 * scoreRatio;
constexpr int pairBytes = height * 128 * 128 * 4;
constexpr bool compact = V15_COMPACT;
static_assert(height==2 && (kx==32 || kx==24));
static_assert(!T12_HALF_D || height==4);
static_assert(!T12_SYNC_K_PHASE || height==4);
static_assert(rows == 4);
constexpr int l0cBytes = 128 * KiB;
constexpr int fullTileBytes = 128 * 128 * sizeof(float);
static_assert(2 * fullTileBytes == l0cBytes);
static_assert(4 * 128 * 64 * sizeof(float) == l0cBytes);
static_assert(rows * kx <= 128);
static_assert(pad >= 0 && pad <= 65536 && pad % 512 == 0);
static_assert(V15_KEEP_Q == 0 || V15_KEEP_Q == 1);
static_assert(V15_VEC_PREFETCH == 0 || V15_VEC_PREFETCH == 1);
static_assert(V15_CUBE_PREFETCH == 0 || V15_CUBE_PREFETCH == 1);

// Ordinary: [parity][core][score+pad], [parity][core][4 O tiles+pad].
// Compact: height primary O tiles per parity, one extra group per core for
// a split round. PV(r) follows ACK(r), hence merge(r-2) is complete.
// With at least 2*kx K blocks, r and r-1 cannot both split. Shorter
// sequences keep the original two full records, without any padding.
// For >32 KiB of compact padding, put the primary pair after its score.
constexpr bool interleave = compact && pad > 32 * KiB;
constexpr int pitchS = score + pad + (interleave ? pairBytes : 0);
constexpr int spPad = V24_SP_PAD;
constexpr int spPitch = score + spPad;
constexpr int parityGapPerCore = V24_PARITY_GAP_PER_CORE;
static_assert(spPad >= 0 && spPad % 512 == 0, "V24_SP_PAD must be >= 0 and 512B-aligned");
static_assert(parityGapPerCore >= 0 && parityGapPerCore % 512 == 0, "V24_PARITY_GAP_PER_CORE must be >= 0 and 512B-aligned");
static_assert(2 * spPitch + parityGapPerCore <= 2 * pitchS, "V24 S/P layout must stay inside reserved [0, 2*C*pitchS)");
constexpr int kmGapBytes = V21_KMAJOR ? V21_KM_GAP : 0;
constexpr int kmRecordBytes = 2 * 128 * 128 * 2 + kmGapBytes;
constexpr int kmRecordElems = kmRecordBytes / 2;
static_assert(V21_KMAJOR == 0 || V21_KMAJOR == 1);
static_assert(V21_KM_GAP >= 0 && V21_KM_GAP % 32 == 0);
static_assert(!V21_KMAJOR || (kx * kmRecordBytes <= spPitch), "K-major records must fit inside spPitch");
static_assert(V21_SPLIT_READY == 0 || V21_SPLIT_READY == 1);
static_assert(V21_P0_LEAD >= 0 && V21_P0_LEAD <= 4);
static_assert(V21_P0_LEAD == 0 || V21_SPLIT_READY == 1, "P0 prefetch requires V21_SPLIT_READY=1");
static_assert(V22_KM0_32ND == 0 || V22_KM0_32ND == 1);
static_assert(!V22_KM0_32ND || (V21_KMAJOR == 1 && V21_KM_GAP == 0), "32-ND requires KM0 (Gap=0)");
static_assert(V22_V0_PREFETCH == 0 || V22_V0_PREFETCH == 1);
static_assert(!V22_V0_PREFETCH || V21_SPLIT_READY == 1, "V0 prefetch requires V21_SPLIT_READY=1");
constexpr int pitchO = interleave ? pitchS : (compact ? pairBytes : 2 * pairBytes) + pad;
constexpr int offsetO = interleave ? score : records * pitchS;
constexpr int offsetExtra = records * (pitchS + (interleave ? 0 : pitchO));
constexpr int used = offsetExtra + (compact ? baseCores * pairBytes : 0);
constexpr int plain = records * (score + 2 * pairBytes);
// At H4 the shortest supported S is already 2*KX*128, so there is no
// unpadded short ring. Allocate exactly the compact layout, including padding.
constexpr int required = height==4 ? used : plain;
static_assert(used <= required && (height==4 || plain<=required));
static_assert(required%baseCores==0);
static_assert(required==(height==4 ? 100966400 : (kx==24 ? 70*1024*KiB : 90*1024*KiB)));
static_assert(required<=100*1024*KiB && (required/baseCores)*24<=120*1024*KiB);
static_assert(required+1024*KiB<=105*1024*KiB);
static_assert((required/baseCores)*24+1024*KiB<=126*1024*KiB);
static_assert(used % baseCores == 0 && plain % baseCores == 0);

#ifdef V15_DEVICE
__aicore__ inline bool shortRing(int seq) {
    return compact && seq < 2 * kx * 128;
}
__aicore__ inline bool useKMajor(int seq) {
    return (V21_KMAJOR != 0) && !shortRing(seq);
}
__aicore__ inline int scorePitchHalf(int seq) {
    return (shortRing(seq) ? score : spPitch) / 2;
}
__aicore__ inline int scoreParityHalf(int seq, int cores) {
    if (shortRing(seq)) {
        return cores * (score / 2);
    }
    const int base = cores * ((spPitch + parityGapPerCore) / 2);
#if V37_ODD_SHIFT_BYTES != 0
    static_assert(V21_KMAJOR == 0, "V37_ODD_SHIFT_BYTES requires ND t14 (V21_KMAJOR=0)");
    static_assert(V25_SP_PHASE_MAP == 0, "V37_ODD_SHIFT_BYTES requires V25_SP_PHASE_MAP=0");
    static_assert(V24_PARITY_GAP_PER_CORE == 0, "V37_ODD_SHIFT_BYTES requires V24_PARITY_GAP_PER_CORE=0");
    static_assert(V24_SP_PAD == V15_CORE_STRIDE_PAD && V24_SP_PAD >= 512 && V24_SP_PAD <= 32768 && (V24_SP_PAD % 512) == 0,
                  "V37_ODD_SHIFT_BYTES requires V24_SP_PAD == V15_CORE_STRIDE_PAD in [512, 32768]");
    return base + V37_ODD_SHIFT_BYTES / 2;
#else
    return base;
#endif
}
__aicore__ inline int phaseKiB(int core, int cores) {
    const bool is24 = (cores == 24);
    uint64_t word = 0ULL;
    if (core < 8) {
        word = is24 ? 0x0b0a090806040200ULL : 0x0c0a090806040200ULL;
    } else if (core < 16) {
        word = is24 ? 0x232221200f0e0d0cULL : 0x2725242321200e0dULL;
    } else {
        word = is24 ? 0x2f2d2b2927262524ULL : 0x000000002f2d2b29ULL;
    }
    const unsigned shift = static_cast<unsigned>(core & 7) * 8u;
    return static_cast<int>((word >> shift) & 0xffULL);
}
__aicore__ inline int phase16_bytes(int core) {
    const unsigned c = static_cast<unsigned>(core);
    const unsigned group = (c >> 3) & 1u;
    const unsigned phase = (2u * (c & 7u) + 3u * group) & 15u;
    return static_cast<int>(phase << 9);
}
__aicore__ inline int scoreCoreBaseHalf(int seq, int core, int cores) {
#if V25_SP_PHASE_MAP > 0
    if (useKMajor(seq) && kmGapBytes == 0 && (cores == 20 || cores == 24)) {
        return core * (score / 2) + phaseKiB(core, cores) * (KiB / 2);
    }
#endif
#if V61_PHASE16
    if (!shortRing(seq)) {
        return core * scorePitchHalf(seq) + phase16_bytes(core) / 2;
    }
#endif
#if V55_ND_PHASE_STEP > 0
    if (!shortRing(seq)) {
        return core * scorePitchHalf(seq) + ((core & (V55_ND_PHASE_MOD - 1)) * V55_ND_PHASE_STEP) / 2;
    }
#endif
    return core * scorePitchHalf(seq);
}
__aicore__ inline int scoreParityMappedHalf(int seq, int cores) {
#if V25_SP_PHASE_MAP == 2
    if (useKMajor(seq) && kmGapBytes == 0 && (cores == 20 || cores == 24)) {
        const int guardKiB = (cores == 20) ? 81 : 72;
        return cores * (score / 2) + guardKiB * (KiB / 2);
    }
#endif
    return scoreParityHalf(seq, cores);
}
__aicore__ inline int partialFloat(int seq, int core, int r, int fragment, int cores) {
    const int count = 2 * cores;
    int record = (r & 1) * cores + core;
    if (shortRing(seq)) {
        return (count * score + (2 * record + fragment) * pairBytes) / 4;
    }
    if (compact && fragment == 1) {
        return (count * (pitchS + (interleave ? 0 : pitchO)) + core * pairBytes) / 4;
    }
    return ((interleave ? score : count * pitchS) + record * pitchO + fragment * pairBytes) / 4;
}
#endif
} // namespace V15

#ifndef V15_K256
#define V15_K256 1
#endif
#ifndef V15_PV256
#define V15_PV256 1
#endif
#ifndef V15_L0Q
#define V15_L0Q 1
#endif
#ifndef V15_BATCH_ALPHA
#define V15_BATCH_ALPHA 0
#endif
static_assert(V15_KEEP_Q == 1 && V15_CUBE_PREFETCH == 1);
static_assert(V15_KX % 2 == 0);
static_assert(V15_K256 == 0 || V15_K256 == 1);
static_assert(V15_PV256 == 0 || V15_PV256 == 1);
static_assert(V15_L0Q == 0 || V15_L0Q == 1);
static_assert(V15_BATCH_ALPHA == 0 || V15_BATCH_ALPHA == 1);

#ifndef V4_DIRECT_REDUCE
#define V4_DIRECT_REDUCE 0
#endif
static_assert(V4_DIRECT_REDUCE == 0 || V4_DIRECT_REDUCE == 1);
static_assert(V15_ROWS != 16 || (V4_DIRECT_REDUCE && V15_BATCH_ALPHA));
static_assert(V15::compact && V15_L0Q == 1);
#ifndef V5_TAIL128
#define V5_TAIL128 0
#endif
static_assert(V5_TAIL128 == 0, "Tail height comes from mapHead");
// Caller reserves up to 1 MiB before the aligned workspace view.

#ifndef T9_L2HEAD
#define T9_L2HEAD 0
#endif
#ifndef T9_SNAKE
#define T9_SNAKE 0
#endif
#ifndef T9_SKIPO
#define T9_SKIPO 0
#endif
static_assert(!T9_SNAKE || T9_L2HEAD);
static_assert(V4_DIRECT_REDUCE && V15_BATCH_ALPHA && T9_L2HEAD && T9_SKIPO && !T9_SNAKE);
static_assert(V15_ROWS*V15_KX == (T12_HEIGHT==4 ? 64 : (V15_KX==24 ? 96 : 128)));
static_assert(V15_VEC_BANKS == (T12_HEIGHT==4 ? 2 : 3));
static_assert(V15_K256 && V15_PV256 == (T12_HEIGHT==2));

// Package A (F1 Multi-ND Fractal Direct Layout + F2 AIV Direct Brcb/Gather +
// F3 L1 [448K,512K) K0 Prefetch across PV->QK and split-QK boundaries) flags on Turn 9.
// All default to 0 (bit-exact Turn 9 baseline). When T9_SKIPO=1, F2_ALPHA_GATHER yields
// cleanly to T9_SKIPO's uint64 word-compact + live-row bitmask while F1, F2_DIRECT_BROADCAST,
// and F3_L1_K0_PREFETCH remain fully active.
#ifndef F1_K_MULTI_ND
#define F1_K_MULTI_ND 0
#endif
#ifndef F1_P_MULTI_ND
#define F1_P_MULTI_ND 0
#endif
#ifndef F1_V_MULTI_ND
#define F1_V_MULTI_ND 0
#endif
#ifndef F1_Q_MULTI_ND
#define F1_Q_MULTI_ND 0
#endif
#ifndef F1_SKIP_PV_EVENT7
#define F1_SKIP_PV_EVENT7 0
#endif
#ifndef F2_DIRECT_BROADCAST
#define F2_DIRECT_BROADCAST 0
#endif
#ifndef F2_ALPHA_GATHER
#define F2_ALPHA_GATHER 0
#endif
#ifndef F3_L1_K0_PREFETCH
#define F3_L1_K0_PREFETCH 0
#endif
#ifndef F4_EARLY_ACK
#define F4_EARLY_ACK 0
#endif
#ifndef F4_MERGE_PREFETCH
#define F4_MERGE_PREFETCH 0
#endif
#ifndef F4_CLEAN_BARRIERS
#define F4_CLEAN_BARRIERS 0
#endif
static_assert(F1_K_MULTI_ND == 0 || F1_K_MULTI_ND == 1);
static_assert(F1_P_MULTI_ND == 0 || F1_P_MULTI_ND == 1);
static_assert(F1_V_MULTI_ND == 0 || F1_V_MULTI_ND == 1);
static_assert(F1_Q_MULTI_ND == 0 || F1_Q_MULTI_ND == 1);
static_assert(F1_SKIP_PV_EVENT7 == 0 || F1_SKIP_PV_EVENT7 == 1);
static_assert(F2_DIRECT_BROADCAST == 0 || F2_DIRECT_BROADCAST == 1);
static_assert(F2_ALPHA_GATHER == 0 || F2_ALPHA_GATHER == 1);
static_assert(F3_L1_K0_PREFETCH == 0 || F3_L1_K0_PREFETCH == 1);
static_assert(F4_EARLY_ACK == 0 || F4_EARLY_ACK == 1);
static_assert(F4_MERGE_PREFETCH == 0 || F4_MERGE_PREFETCH == 1);
static_assert(F4_CLEAN_BARRIERS == 0 || F4_CLEAN_BARRIERS == 1);
static_assert(!F1_K_MULTI_ND || V15_K256 == 1, "F1_K_MULTI_ND requires V15_K256=1");

static_assert(F1_K_MULTI_ND && (F1_P_MULTI_ND != T13_NZ) && F3_L1_K0_PREFETCH);

static_assert(F1_SKIP_PV_EVENT7 && F2_DIRECT_BROADCAST && F4_EARLY_ACK);
static_assert(!T13_COND_RESCALE && !T13_NZ && !T13_RING, "TP2, ND and ordinary running max only");
static_assert(T14_INIT_ONCE==0 || T14_INIT_ONCE==1);
static_assert(T14_CONT_HEAD==0 || T14_CONT_HEAD==1);
static_assert(!F2_ALPHA_GATHER);
static_assert(V23_SKIPO_1ROW == 0 || V23_SKIPO_1ROW == 1);
static_assert(V23_KX32_FAST == 0 || V23_KX32_FAST == 1);
static_assert(V24_EARLY_V0_K0BANK == 0 || (V21_SPLIT_READY == 1 && F3_L1_K0_PREFETCH == 1 && (V24_EARLY_V0_K0BANK % 2 == 0) && V24_EARLY_V0_K0BANK >= 2 && V24_EARLY_V0_K0BANK <= 30), "V24_EARLY_V0_K0BANK requires SplitReady + K0Prefetch and even start in [2,30]");
static_assert(!(V22_V0_PREFETCH && V24_EARLY_V0_K0BANK > 0), "V22_V0_PREFETCH and V24_EARLY_V0_K0BANK are mutually exclusive");
static_assert(V24_SKIPO_HYBRID >= 0 && V24_SKIPO_HYBRID <= 32);
static_assert(!(V23_SKIPO_1ROW && V24_SKIPO_HYBRID > 0), "V23_SKIPO_1ROW and V24_SKIPO_HYBRID are mutually exclusive");
static_assert(T12_HEIGHT==2 || F1_Q_MULTI_ND);
static_assert(V15::l0cBytes==131072, "dav-2201 L0C address limit");
static_assert(2*128*128*2 == 64*1024, "two K tiles in L0B or two Q tiles in L0A");
static_assert(2*V15::height*(V15_PV256 ? 2 : 1)*32 == 256, "P ping-pong in KiB");
static_assert(384 + V15::height*32 + (T12_HEIGHT==2 ? 64 : 0) <= 512, "L1 Q and K0");
static_assert(!V21_KMAJOR || (T12_HEIGHT == 2 && !T13_NZ && !T13_RING), "K-major targets H2 ND dense path");
static_assert(V25_SP_PHASE_MAP == 0 || V25_SP_PHASE_MAP == 1 || V25_SP_PHASE_MAP == 2);
#if V25_SP_PHASE_MAP > 0
static_assert(V21_KMAJOR == 1 && V21_KM_GAP == 0, "V25_SP_PHASE_MAP requires KM0");
static_assert(V15::height == 2 && V15::kx == 32 && V15::scoreRatio == 1 && V15::compact && !V15::interleave);
static_assert((81 + 47) * V15::KiB <= 2 * 20 * V15::pad, "20c PhaseMap tight parity must fit inside reserved S/P");
static_assert((72 + 47) * V15::KiB <= 2 * 24 * V15::pad, "24c PhaseMap tight parity must fit inside reserved S/P");
#if V25_SP_PHASE_MAP == 1
static_assert(20 * (V15::spPad + V15::parityGapPerCore) >= 47 * V15::KiB, "20c PhaseMap orig parity must clear core 19 phase");
static_assert(24 * (V15::spPad + V15::parityGapPerCore) >= 47 * V15::KiB, "24c PhaseMap orig parity must clear core 23 phase");
static_assert(20 * (V15::spPad + V15::parityGapPerCore) + 47 * V15::KiB <= 2 * 20 * V15::pad, "20c PhaseMap orig parity must fit in S/P");
static_assert(24 * (V15::spPad + V15::parityGapPerCore) + 47 * V15::KiB <= 2 * 24 * V15::pad, "24c PhaseMap orig parity must fit in S/P");
#endif
#endif
static_assert(V25_R8_DMA == 0 || V25_R8_DMA == 1 || V25_R8_DMA == 2);
#if V25_R8_DMA > 0
static_assert(V21_KMAJOR == 1 && V21_KM_GAP == 0, "V25_R8_DMA requires KM0 (V21_KMAJOR=1, V21_KM_GAP=0)");
static_assert(V15::height == 2 && V15::kx == 32 && V15::rows == 4 && V15::banks == 3, "V25_R8_DMA targets H2 KX32 R4-state layout");
static_assert(F2_DIRECT_BROADCAST == 1 && V4_DIRECT_REDUCE == 1 && V15_BATCH_ALPHA == 1 && T9_SKIPO == 1 && !T13_NZ && !T13_COND_RESCALE);
#endif
static_assert(V25_R8_MERGE_PIPE_ALL == 0 || V25_R8_MERGE_PIPE_ALL == 1);
static_assert(V26_V_NZ16 == 0 || V26_V_NZ16 == 1, "V26_V_NZ16 must be 0 or 1");
static_assert(!(V26_V_NZ16 && F1_V_MULTI_ND), "V26_V_NZ16 replaces F1_V_MULTI_ND");
static_assert(V26_K0_LEAD == 1 || V26_K0_LEAD == 2 || V26_K0_LEAD == 4 || V26_K0_LEAD == 6,
              "V26_K0_LEAD must be 1, 2, 4, or 6");
static_assert(V26_K0_LEAD == 1 || F3_L1_K0_PREFETCH == 1, "V26_K0_LEAD>1 requires F3_L1_K0_PREFETCH=1");
static_assert(V32_EARLY_Q0 == 0 || V32_EARLY_Q0 == 1, "V32_EARLY_Q0 must be 0 or 1");
static_assert(!V32_EARLY_Q0 || (V15_KEEP_Q == 1 && V15_L0Q == 1 && T12_HEIGHT == 2 && !T13_RING),
              "V32_EARLY_Q0 requires V15_KEEP_Q=1, V15_L0Q=1, H=2, !T13_RING");
static_assert(V32_Q0_LEAD == 1 || V32_Q0_LEAD == 2 || V32_Q0_LEAD == 4 || V32_Q0_LEAD == 6,
              "V32_Q0_LEAD must be 1, 2, 4, or 6");
static_assert(V32_PV1_PREFETCH == 0 || V32_PV1_PREFETCH == 1, "V32_PV1_PREFETCH must be 0 or 1");
static_assert(!V32_PV1_PREFETCH || (T12_HEIGHT == 2 && V15_PV256 == 1 && !T13_RING),
              "V32_PV1_PREFETCH requires H=2, PV256=1, !T13_RING");
static_assert(V32_K0_SPLIT_PV == 0 || V32_K0_SPLIT_PV == 1, "V32_K0_SPLIT_PV must be 0 or 1");
static_assert(V33_V_STRIP_ROWS == 256 || V33_V_STRIP_ROWS == 128 ||
              V33_V_STRIP_ROWS == 64  || V33_V_STRIP_ROWS == 32,
              "V33_V_STRIP_ROWS must be 256, 128, 64, or 32");
static_assert(V33_V_STRIP_ROWS == 256 ||
              (T12_HEIGHT == 2 && V15_PV256 == 1 && !T13_RING && !V26_V_NZ16 && !F1_V_MULTI_ND),
              "V33_V_STRIP_ROWS < 256 requires H2, PV256, !T13_RING, !V26_V_NZ16, !F1_V_MULTI_ND");
static_assert(V27_SPLIT_TICKET_A == 0 || V27_SPLIT_TICKET_A == 1, "V27_SPLIT_TICKET_A must be 0 or 1");
static_assert(V27_SPLIT_TICKET_B == 0 || V27_SPLIT_TICKET_B == 1, "V27_SPLIT_TICKET_B must be 0 or 1");
static_assert(!V27_SPLIT_TICKET_B || V22_V0_PREFETCH == 1, "V27_SPLIT_TICKET_B requires V22_V0_PREFETCH=1");
static_assert(!(V27_SPLIT_TICKET_A || V27_SPLIT_TICKET_B) ||
              (V21_SPLIT_READY == 1 && V24_EARLY_V0_K0BANK == 0 &&
               T12_HEIGHT == 2 && V15_K256 == 1 && V15_PV256 == 1 && !T13_RING),
              "V27 split-fragment ticket requires V21_SPLIT_READY=1, V24_EARLY_V0_K0BANK=0, H2, K256, PV256, !T13_RING");
static_assert(V31_HEAD_PHASE_SWAP == 0 || V31_HEAD_PHASE_SWAP == 1 || V31_HEAD_PHASE_SWAP == 2,
              "V31_HEAD_PHASE_SWAP must be 0, 1 (±P), or 2 (±2P)");
static_assert(!V31_HEAD_PHASE_SWAP || (T14_CONT_HEAD == 1 && V15::kx == 32 && V15::height == 2),
              "V31_HEAD_PHASE_SWAP requires T14_CONT_HEAD=1, KX=32, H=2");
