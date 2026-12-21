/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 * MindIE is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */
#ifndef __CUBEFORWARD_H__
#define __CUBEFORWARD_H__

#include <cstdint>
#include <limits>
#include "matmul_const.h"
#include "AddressMappingForwardOnline_l1d.h"
#include "kernel_operator.h"

#ifdef __DAV_C220_CUBE__
namespace CUBE_FORWARD_ONLINE {

constexpr int32_t SIZE_16 = 16;
constexpr int32_t SIZE_32 = 32;
constexpr int32_t SIZE_256 = 256;
constexpr int32_t SIZE_128 = 128;

template <typename TYPE, bool IF_BF16, typename WORKSPACE_TYPE, int HeadDim = 128> class CubeForward {
  public:
    using PvType = half;
    __aicore__ inline CubeForward(){};
    __aicore__ inline void Init(
        GM_ADDR q, GM_ADDR k, GM_ADDR v,
        GM_ADDR score, __gm__ float *partial, int s, int pad, int cores, int heads=8,
        const __gm__ int16_t *tile_map = nullptr, int32_t wave_begin = 0, int32_t wave_end = 0,
        GM_ADDR beta = nullptr
    ) {
        static_assert(HeadDim == 128);

        gm_Q = reinterpret_cast<__gm__ TYPE *>(q);
        gm_K = reinterpret_cast<__gm__ TYPE *>(k);
        gm_V = reinterpret_cast<__gm__ PvType *>(v);
        gm_S = reinterpret_cast<__gm__ WORKSPACE_TYPE *>(score);
        gm_beta = reinterpret_cast<__gm__ float *>(beta);

        partial_o_gm = partial;
        cur_core_index = get_block_idx();
        seq_len_ = s;

        address.init(1, T13_RING ? heads : 8, s, s, 128, T13_RING ? heads : 8, false, 0, 0, pad);
        address.set_seg(tile_map, wave_begin, wave_end);
        address.set_tiling(cores, cur_core_index, V15::height * V15::kx, V15::height);
    }
    __aicore__ inline void Run();
    __aicore__ inline void PresetFlag();
    __aicore__ inline void ClearFlag();

  private:

    static constexpr int TILE = 128 * 128;
    static_assert(64*1024 + TILE*sizeof(float) <= V15::l0cBytes, "QK MAD and Fixpipe");
    static_assert(32*1024 + TILE*sizeof(TYPE) <= 64*1024, "QK L0A/B");
    static constexpr int QK_GROUP = V15_K256 ? 2 : 1;
    static constexpr int PV_GROUP = V15_PV256 ? 2 : 1;

    // H2 L1 byte ranges: P0 [0,128K), P1 [128K,256K), K/V0 [256K,320K),
    // K/V1 [320K,384K), Q [384K,448K), K0 prefetch [448K,512K) (F3_L1_K0_PREFETCH).
    // K and V use B tokens (EVENT_ID0/1); K0 prefetch uses dedicated EVENT_ID5.
    __aicore__ inline __cbuf__ PvType *p_bank(int a) {
        return reinterpret_cast<__cbuf__ PvType *>(uintptr_t(a * 128 * 1024));
    }
    __aicore__ inline __cbuf__ TYPE *b_bank(int b) {
        return reinterpret_cast<__cbuf__ TYPE *>(uintptr_t((256 + b * 64) * 1024));
    }
#if F3_L1_K0_PREFETCH
    __aicore__ inline __cbuf__ TYPE *k0_bank() {
        return reinterpret_cast<__cbuf__ TYPE *>(uintptr_t((T12_HEIGHT==4 ? 320 : 448) * 1024));
    }
#endif

    __aicore__ inline void issue_k_copy(__cbuf__ TYPE *dst, __gm__ TYPE *k, int remaining=2) {
#if V72_K_NZ128
        // Weapon #72: K pre-packed as [H, S/128, D/16=8, 128, 16] (identical L1 NZ layout to 2x 128x128 Multi-ND).
        // 1x contiguous 64 KiB (2048 x 32B) or 32 KiB (1024 x 32B) copy_gm_to_cbuf: ZERO repeated ND2NZ!
        const int group = (T13_RING || (V50_SKIP_DEAD_K >= 1)) && remaining == 1 ? 1 : 2;
        copy_gm_to_cbuf(
            (__cbuf__ void *)dst,
            (__gm__ void *)k,
            (int8_t)0,
            1,
            static_cast<uint16_t>(group * 1024),
            0, 0,
            (pad_t)0);
#elif F1_K_MULTI_ND && V15_K256
        // 2 contiguous 128x128 NZ matrices so load_k becomes 1 contiguous 64-fractal load.
        copy_gm_to_cbuf_multi_nd2nz_b16(dst, k, 0, (T13_RING || (V50_SKIP_DEAD_K >= 1)) && remaining==1 ? 1 : 2,
            128, 128, 128 * 128, 128, 128, 1, 128 * 128);
#else
        copy_gm_to_cbuf_multi_nd2nz_b16(dst, k, 0, 1,
            QK_GROUP * 128, 128, 0, 128, QK_GROUP * 128, 1, 0);
#endif
    }

    __aicore__ inline void issue_k(__gm__ TYPE *k, int b, int remaining=2) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, b);
        issue_k_copy(b_bank(b), k, remaining);
        set_flag(PIPE_MTE2, PIPE_MTE1, b);
    }

#if F3_L1_K0_PREFETCH
    __aicore__ inline void issue_k0(__gm__ TYPE *k) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
        issue_k_copy(k0_bank(), k);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
    }
#endif

#if V32_EARLY_Q0
    __aicore__ inline void issue_q0(__gm__ TYPE *q) {
        auto qa = reinterpret_cast<__cbuf__ TYPE *>(uintptr_t(384 * 1024));
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
#if F1_Q_MULTI_ND
        copy_gm_to_cbuf_multi_nd2nz_b16(qa, q, 0, V15::height * 8,
            16, 128, 16 * 128, 128, 16, 1, 16 * 128);
#else
        copy_gm_to_cbuf_multi_nd2nz_b16(qa, q, 0, 1,
            V15::height * 128, 128, 0, 128, V15::height * 128, 1, 0);
#endif
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
    }
#endif

    // ColumnCount is a template constant: every possible L0C address has
    // a checked exclusive end. Full-width and half-width passes never alias
    // two live accumulators. UnitFlag 3 releases a tile after its Fixpipe.
    template<int ColumnCount, int Slot>
    __aicore__ inline __cc__ float *acc_slot() {
        static_assert(ColumnCount==64 || ColumnCount==128);
        constexpr int bytes = 128 * ColumnCount * sizeof(float);
        constexpr int offset = Slot * bytes;
        static_assert(Slot >= 0 && offset + bytes <= V15::l0cBytes);
        return reinterpret_cast<__cc__ float *>(uintptr_t(offset));
    }

    template<int N>
    __aicore__ inline __cbuf__ PvType *v_bank(int b) {
        constexpr int bytes = PV_GROUP * 128 * N * sizeof(PvType);
        static_assert(256*1024+2*bytes <= (T12_HEIGHT==4 ? 320 : 384)*1024);
        return reinterpret_cast<__cbuf__ PvType *>(uintptr_t(256*1024 + b*bytes));
    }

    struct P0Ticket {
        int round;
        int bank;
        bool valid;
        int v0_bank;
        bool v0_valid;
        bool v0_in_k0;
        int p0_rem;
        bool prob_waited;
    };

    __aicore__ inline void issue_p_row(__cbuf__ PvType *pb, __gm__ PvType *p, int stride, int row_j, int remaining) {
        const int group = T13_RING && remaining == 1 ? 1 : 2;
        copy_gm_to_cbuf_multi_nd2nz_b16(pb + row_j * PV_GROUP * TILE, p + row_j * stride, 0,
            group * 8, 16, 128, 16 * 128, 128, 16, 1, 16 * 128);
    }

    template<int Rows>
    __aicore__ inline void issue_p_only(__gm__ PvType *p, int stride, int a, int remaining, int m_total = Rows * 128) {
        static_assert(Rows * PV_GROUP * TILE * sizeof(PvType) <= 128*1024);
        auto pb = p_bank(a);
        const int group = (T13_RING || (V50_SKIP_DEAD_K >= 2)) && remaining == 1 ? 1 : 2;
        wait_flag(PIPE_MTE1, PIPE_MTE2, a + 2);
        if (V15::useKMajor(seq_len_)) {
            (void)m_total;
#if V22_KM0_32ND
            if (group == 2 && Rows == 2) {
                // KM0 (Gap=0): all 4 contiguous tiles [K0Q0, K0Q1, K1Q0, K1Q1] = 32 strips in ONE MTE2 descriptor!
                copy_gm_to_cbuf_multi_nd2nz_b16(
                    pb, p, 0,
                    32, 16, 128, 16 * 128, 128, 16, 1, 16 * 128);
            } else {
                for (int h = 0; h < group; ++h) {
                    copy_gm_to_cbuf_multi_nd2nz_b16(
                        pb + h * Rows * TILE,
                        p + h * stride,
                        0,
                        Rows * 8, 16, 128, 16 * 128, 128, 16, 1, 16 * 128);
                }
            }
#else
            for (int h = 0; h < group; ++h) {
                copy_gm_to_cbuf_multi_nd2nz_b16(
                    pb + h * Rows * TILE,
                    p + h * stride,
                    0,
                    Rows * 8, 16, 128, 16 * 128, 128, 16, 1, 16 * 128);
            }
#endif
        } else {
            for (int j = 0; j < Rows; ++j) {
#if T13_NZ
                (void)m_total;
                copy_gm_to_cbuf(pb + j*PV_GROUP*TILE, p + j*stride, 0, 1,
                                PV_GROUP*1024, 0, 0, (pad_t)0);
#elif V90_TAIL_QROW16
                const int m_j = (j == 0) ? ((m_total >= 128) ? 128 : m_total) : (m_total - 128);
                if (m_j < 128) {
                    const int strips = m_j >> 4;
                    for (int h = 0; h < group; ++h) {
                        copy_gm_to_cbuf_multi_nd2nz_b16(
                            pb + (j * PV_GROUP + h) * TILE,
                            p + j * stride + h * TILE,
                            0, strips, 16, 128, 16 * 128, 128, 16, 1, 16 * 128);
                    }
                } else {
                    copy_gm_to_cbuf_multi_nd2nz_b16(pb + j*PV_GROUP*TILE, p + j*stride, 0,
                        group*8, 16, 128, 16*128, 128, 16, 1, 16*128);
                }
#else
                (void)m_total;
                copy_gm_to_cbuf_multi_nd2nz_b16(pb + j*PV_GROUP*TILE, p + j*stride, 0,
                    group*8, 16, 128, 16*128, 128, 16, 1, 16*128);
#endif
            }
        }
        set_flag(PIPE_MTE2, PIPE_MTE1, a + 2);
    }

    __aicore__ inline void issue_v_copy(__cbuf__ PvType *vb, __gm__ PvType *v, int remaining) {
        const int group = (T13_RING || (V55_DEAD_V_HALF && (V50_SKIP_DEAD_K >= 2))) && remaining == 1 ? 1 : 2;
#ifdef V55_DEBUG_COUNTERS
        if (V55_DEAD_V_HALF && group == 1) v55_debug_on_dead_v_half();
#endif
#if V26_V_NZ16
        // V-NZ16 GM layout: [H, S/16, d1=8, s0=16, d0=16] (identical byte layout to 16-strip Multi-ND in L1).
        // 1x contiguous 64 KiB (2048 x 32B) copy_gm_to_cbuf: ZERO ND2NZ layout conversion!
        copy_gm_to_cbuf(
            (__cbuf__ void *)vb,
            (__gm__ void *)v,
            (int8_t)0,
            1,
            static_cast<uint16_t>(group * 1024),
            0, 0,
            (pad_t)0);
#elif F1_V_MULTI_ND
        copy_gm_to_cbuf_multi_nd2nz_b16(vb, v, 0, group * 8,
            16, 128, 16*128, 128, 16, 1, 16*128);
#elif V33_V_STRIP_ROWS < 256
        constexpr int kVStripRows = V33_V_STRIP_ROWS;
        const int kVNdNum = (group * 128) / kVStripRows;
        copy_gm_to_cbuf_multi_nd2nz_b16(vb, v, 0, kVNdNum,
            kVStripRows, 128, kVStripRows * 128, 128, kVStripRows, 1, kVStripRows * 128);
#else
        copy_gm_to_cbuf_multi_nd2nz_b16(vb, v, 0, 1,
            group*128, 128, 0, 128, group*128, 1, 0);
#endif
    }

    __aicore__ inline void load_v_half(__cb__ PvType *bv, __cbuf__ PvType *vb, int halfIndex, bool single_group) {
        if constexpr (F1_V_MULTI_ND || V26_V_NZ16) {
            (void)single_group;
            load_cbuf_to_cb(bv, vb + halfIndex * TILE, 0, 64, 1, 0, 0, true, inc);
        } else if constexpr (V33_V_STRIP_ROWS < 256) {
            (void)single_group;
            constexpr int kVPitch = V33_V_STRIP_ROWS / 16;
            for (int row = 0; row < 8; ++row) {
                const int strip = halfIndex * 8 + row;
                const int baseFractal = (strip / kVPitch) * (8 * kVPitch) + (strip % kVPitch);
                load_cbuf_to_cb(bv + row * 2048, vb + baseFractal * 256,
                                0, 8, kVPitch, 0, 0, true, inc);
            }
        } else {
            const int src_stride = single_group ? 8 : 16;
            for (int row = 0; row < 8; ++row) {
                load_cbuf_to_cb(bv + row * 2048, vb + halfIndex * 2048 + row * 256,
                                0, 8, src_stride, 0, 0, true, inc);
            }
        }
    }

    __aicore__ inline void issue_v_only(__gm__ PvType *v, int b, int remaining) {
        auto vb = v_bank<128>(b);
        wait_flag(PIPE_MTE1, PIPE_MTE2, b);
        issue_v_copy(vb, v, remaining);
        set_flag(PIPE_MTE2, PIPE_MTE1, b);
    }

    template<int Rows>
    __aicore__ inline void issue_pv(__gm__ PvType *p, __gm__ PvType *v,
                                   int stride, int a, int b, int remaining) {
        issue_p_only<Rows>(p, stride, a, remaining);
        issue_v_only(v, b, remaining);
    }

    // A: eight fractal rows, each gathering eight 16x16 blocks (or 1 contiguous call with MultiNd).
    template <typename T, int Group, bool MultiNd = false>
    __aicore__ inline void load_a(__ca__ T *dst, __cbuf__ T *src, int halfIndex, int m_rows = 128) {
        if constexpr (MultiNd) {
            load_cbuf_to_ca(dst, src + halfIndex * TILE, 0, m_rows >> 1, 1, 0, 0, false, inc);
        } else {
            (void)m_rows;
            for (int row = 0; row < 8; ++row) {
                load_cbuf_to_ca(dst + row * 2048,
                    src + halfIndex * 2048 + row * 256,
                    0, 8, Group * 8, 0, 0, false, inc);
            }
        }
    }

    template <int Rows>
    __aicore__ inline void load_pv_p(__ca__ PvType *ap, __cbuf__ PvType *pb, int halfIndex, int j, bool km, int m_rows = 128) {
#if T13_NZ
        (void)km; (void)m_rows;
        load_a<PvType, 1, false>(ap, pb + (j * PV_GROUP + halfIndex) * TILE, 0);
#else
        if (km) {
            load_a<PvType, PV_GROUP, true>(ap, pb + halfIndex * Rows * TILE, j, m_rows);
        } else {
            load_a<PvType, PV_GROUP, true>(ap, pb + j * PV_GROUP * TILE, halfIndex, m_rows);
        }
#endif
    }

    __aicore__ inline void load_k(__cb__ TYPE *dst, __cbuf__ TYPE *src, int halfIndex) {
        if constexpr (QK_GROUP == 1) {
            load_cbuf_to_cb(dst, src, 0, 64, 1, 0, 0, false, inc);
        } else {
#if F1_K_MULTI_ND && V15_K256
            load_cbuf_to_cb(dst, src + halfIndex * TILE, 0, 64, 1, 0, 0, false, inc);
#else
            // [8,16,16,16] NZ. Each of eight column groups contributes
            // eight adjacent fractals of the selected 128-row half.
            for (int col = 0; col < 8; ++col) {
                load_cbuf_to_cb(dst + col * 2048,
                    src + col * 4096 + halfIndex * 2048,
                    0, 8, 1, 0, 0, false, inc);
            }
#endif
        }
    }
    template<int Rows, int N, typename Part>
    __aicore__ inline void pv_pass(const Part &part, int firstQ, int firstD, __gm__ TYPE *nextK0,
                                   bool use_p0 = false, bool use_v0 = false, bool use_v0_in_k0 = false,
                                   __gm__ TYPE *nextQ0 = nullptr,
                                   __gm__ PvType *nextPvP0 = nullptr, __gm__ PvType *nextPvV0 = nullptr,
                                   int nextPvStride = 0, int nextPvRem = 0,
                                   __gm__ float *nextBeta = nullptr, int nextBetaLen = 0) {
        // ND output has a fixed 128-element pitch even when N is only 64.
        static_assert(Rows>=1 && Rows<=2 && N==128);
        static_assert(Rows * 128 * N * sizeof(float) <= V15::l0cBytes);
        static_assert(32*1024 + 128*N*sizeof(PvType) <= 64*1024);
        const bool km = V15::useKMajor(seq_len_);
        const int length = part.kx;
#if V50_SKIP_DEAD_K >= 2
        const int math_len = part.deadKTail ? (length - 1) : length;
#else
        const int math_len = length;
#endif
        const int stride = part.lineStride * V15::scoreRatio;
        auto p = km ? (part.left + firstQ * TILE) : (part.left + firstQ * stride);
        auto v = part.right + firstD;
        auto out = part.out + firstQ * TILE + firstD;
        const int v_len = V55_DEAD_V_HALF ? math_len : length;
        if (!use_p0) {
            issue_p_only<Rows>(p, stride, ping_pong_flag_l1_a_, math_len, part.mRows);
        }
        if (!use_v0) {
            issue_v_only(v, ping_pong_flag_l1_b_, v_len);
        }
        for (int start = 0; start < length; start += PV_GROUP) {
            const int a = ping_pong_flag_l1_a_;
            const int b = ping_pong_flag_l1_b_;
            if (start + PV_GROUP < length) {
                const int nextK = start + PV_GROUP;
                auto p_next = km ? (p + nextK * stride) : (p + nextK * TILE * V15::scoreRatio);
                issue_p_only<Rows>(p_next, stride, 1 - a, math_len - nextK, part.mRows);
                issue_v_only(v + nextK * TILE, 1 - b, v_len - nextK);
            }
#if V32_PV1_PREFETCH
            else if (nextPvP0 != nullptr) {
                issue_pv<Rows>(nextPvP0, nextPvV0, nextPvStride, 1 - a, 1 - b, nextPvRem);
#ifdef V32_DEBUG_COUNTERS
                v32_debug_on_pv1();
#endif
            }
#if V127_PREFETCH_BETA
            else if (nextBeta != nullptr && nextBetaLen > 0) {
                // Weapon #127: Overlap next QK fragment's 16 KiB FP32 beta L2->L1 load into idle p_bank(1 - a)
                // behind the final PV iteration! Zero extra L1, zero conflict with V32_PV1_PREFETCH.
                const int ab = 1 - a;
                wait_flag(PIPE_MTE1, PIPE_MTE2, ab + 2);
                copy_gm_to_cbuf(
                    reinterpret_cast<__cbuf__ void *>(p_bank(ab)),
                    reinterpret_cast<__gm__ void *>(nextBeta),
                    (int8_t)0,
                    1,
                    static_cast<uint16_t>(nextBetaLen * 16),
                    0, 0,
                    (pad_t)0);
                set_flag(PIPE_MTE2, PIPE_MTE1, ab + 2);
            }
#else
            (void)nextBeta; (void)nextBetaLen;
#endif
#else
            (void)nextPvP0; (void)nextPvV0; (void)nextPvStride; (void)nextPvRem;
            (void)nextBeta; (void)nextBetaLen;
#endif
#if F3_L1_K0_PREFETCH
            if (nextK0 != nullptr) {
#if V41_K0_STAGGER_MODE == 1
                const int eff_k0_lead = ((cur_core_index & 1) == 0) ? 2 : 1;
#elif V41_K0_STAGGER_MODE == 2
                const int eff_k0_lead = ((cur_core_index & 1) == 0) ? 1 : 2;
#else
                const int eff_k0_lead = V26_K0_LEAD;
#endif
                const bool allow_k_lead = (eff_k0_lead > 1) && ((length & 1) == 0) &&
                    (V32_K0_SPLIT_PV ? (length >= 2 * eff_k0_lead) : (length == V15::kx));
                const int k_fire = allow_k_lead
                    ? (length - eff_k0_lead * PV_GROUP)
                    : (((length - 1) / PV_GROUP) * PV_GROUP);
                if (start == k_fire) {
                    issue_k0(nextK0);
                }
            }
#endif
#if V32_EARLY_Q0
            if (nextQ0 != nullptr) {
                const bool allow_q_lead = (V32_Q0_LEAD > 1) && ((length & 1) == 0) && (length >= 2 * V32_Q0_LEAD);
                const int q_fire = allow_q_lead
                    ? (length - V32_Q0_LEAD * PV_GROUP)
                    : (((length - 1) / PV_GROUP) * PV_GROUP);
                if (start == q_fire) {
                    issue_q0(nextQ0);
#ifdef V32_DEBUG_COUNTERS
                    v32_debug_on_q0_pv();
#endif
                }
            }
#else
            (void)nextQ0;
#endif
#if F3_L1_K0_PREFETCH && (V24_EARLY_V0_K0BANK > 0)
            const bool cur_v_in_k0 = (start == 0) && use_v0_in_k0;
            const event_t v_ev = cur_v_in_k0 ? EVENT_ID5 : static_cast<event_t>(b);
            auto pb = p_bank(a);
            auto vb = cur_v_in_k0 ? reinterpret_cast<__cbuf__ PvType *>(k0_bank()) : v_bank<N>(b);
#else
            (void)use_v0_in_k0;
            const event_t v_ev = static_cast<event_t>(b);
            auto pb = p_bank(a);
            auto vb = v_bank<N>(b);
#endif
            const bool single_v_group = (T13_RING || (V55_DEAD_V_HALF && (V50_SKIP_DEAD_K >= 2))) && ((v_len - start) == 1);
#if V55_PV_P_FIRST
            // P-priority L0A preload: wait for P first and load P(halfIndex=0, j=0..Rows-1) into L0A
            // on PIPE_MTE1 CONCURRENTLY while V arrives over PIPE_MTE2 (zero L0A stall on P100_V0!).
            wait_flag(PIPE_MTE2, PIPE_MTE1, a + 2);
            if (start < math_len) {
#ifdef V55_DEBUG_COUNTERS
                v55_debug_on_pv_pfirst();
#endif
                int at_arr[Rows];
                __ca__ PvType *ap_arr[Rows];
                for (int j = 0; j < Rows; ++j) {
                    const int at = ping_pong_flag_l0_a_;
                    at_arr[j] = at;
                    auto ap = reinterpret_cast<__ca__ PvType *>(at ? l0_a_pong_ : l0_a_ping_);
                    ap_arr[j] = ap;
                    wait_flag(PIPE_M, PIPE_MTE1, at);
#if T13_NZ
                    load_a<PvType,1,false>(ap, pb + (j * PV_GROUP + 0) * TILE, 0);
#else
                    if (km) {
                        load_a<PvType,PV_GROUP,true>(ap, pb + 0 * Rows * TILE, j);
                    } else {
                        load_a<PvType,PV_GROUP,true>(ap, pb + j * PV_GROUP * TILE, 0);
                    }
#endif
                    set_flag(PIPE_MTE1, PIPE_M, at);
                    ping_pong_flag_l0_a_ = 1 - at;
                }
                wait_flag(PIPE_MTE2, PIPE_MTE1, v_ev);
                const bool last0 = (start == math_len - 1);
                const int bt0 = ping_pong_flag_l0_b_;
                auto bv0 = reinterpret_cast<__cb__ PvType *>(bt0 ? l0_b_pong_ : l0_b_ping_);
                wait_flag(PIPE_M, PIPE_MTE1, bt0 + 2);
                load_v_half(bv0, vb, 0, single_v_group);
                set_flag(PIPE_MTE1, PIPE_M, bt0 + 2);
                wait_flag(PIPE_MTE1, PIPE_M, bt0 + 2);
                for (int j = 0; j < Rows; ++j) {
                    const int at = at_arr[j];
                    auto ap = ap_arr[j];
                    __cc__ float *acc = (j == 0) ? acc_slot<N, 1>() : acc_slot<N, 0>();
                    wait_flag(PIPE_MTE1, PIPE_M, at);
                    mad(acc, ap, bv0, 128, 128, N, last0 ? 3 : 2, 0, 0, start == 0);
                    if (last0) {
                        copy_matrix_cc_to_gm(out + j * TILE, acc, 0, N, 128, 128,
                                             128, 3, NoQuant, 0, false, true);
                    }
                    set_flag(PIPE_M, PIPE_MTE1, at);
                    ping_pong_flag_l0_c_ = 1 - ping_pong_flag_l0_c_;
                }
                set_flag(PIPE_M, PIPE_MTE1, bt0 + 2);
                ping_pong_flag_l0_b_ = 1 - bt0;

                if constexpr (PV_GROUP == 2) {
                    const int i1 = start + 1;
                    if (i1 < math_len) {
                        const bool last1 = (i1 == math_len - 1);
                        const int bt1 = ping_pong_flag_l0_b_;
                        auto bv1 = reinterpret_cast<__cb__ PvType *>(bt1 ? l0_b_pong_ : l0_b_ping_);
                        wait_flag(PIPE_M, PIPE_MTE1, bt1 + 2);
                        load_v_half(bv1, vb, 1, false);
                        set_flag(PIPE_MTE1, PIPE_M, bt1 + 2);
                        wait_flag(PIPE_MTE1, PIPE_M, bt1 + 2);
                        set_flag(PIPE_MTE1, PIPE_MTE2, v_ev);
                        for (int j = 0; j < Rows; ++j) {
                            const int at = ping_pong_flag_l0_a_;
                            auto ap = reinterpret_cast<__ca__ PvType *>(at ? l0_a_pong_ : l0_a_ping_);
                            __cc__ float *acc = (j == 0) ? acc_slot<N, 1>() : acc_slot<N, 0>();
                            wait_flag(PIPE_M, PIPE_MTE1, at);
#if T13_NZ
                            load_a<PvType,1,false>(ap, pb + (j * PV_GROUP + 1) * TILE, 0);
#else
                            if (km) {
                                load_a<PvType,PV_GROUP,true>(ap, pb + 1 * Rows * TILE, j);
                            } else {
                                load_a<PvType,PV_GROUP,true>(ap, pb + j * PV_GROUP * TILE, 1);
                            }
#endif
                            if (j == Rows - 1) {
                                set_flag(PIPE_MTE1, PIPE_MTE2, a + 2);
                            }
                            set_flag(PIPE_MTE1, PIPE_M, at);
                            wait_flag(PIPE_MTE1, PIPE_M, at);
                            mad(acc, ap, bv1, 128, 128, N, last1 ? 3 : 2, 0, 0, false);
                            if (last1) {
                                copy_matrix_cc_to_gm(out + j * TILE, acc, 0, N, 128, 128,
                                                     128, 3, NoQuant, 0, false, true);
                            }
                            set_flag(PIPE_M, PIPE_MTE1, at);
                            ping_pong_flag_l0_a_ = 1 - at;
                            ping_pong_flag_l0_c_ = 1 - ping_pong_flag_l0_c_;
                        }
                        set_flag(PIPE_M, PIPE_MTE1, bt1 + 2);
                        ping_pong_flag_l0_b_ = 1 - bt1;
                    } else {
#ifdef V50_DEBUG_COUNTERS
                        if (V50_SKIP_DEAD_K >= 2) v50_debug_on_pv_skip_dead_k();
#endif
                        set_flag(PIPE_MTE1, PIPE_MTE2, v_ev);
                        set_flag(PIPE_MTE1, PIPE_MTE2, a + 2);
                    }
                } else {
                    set_flag(PIPE_MTE1, PIPE_MTE2, v_ev);
                    set_flag(PIPE_MTE1, PIPE_MTE2, a + 2);
                }
            } else {
                wait_flag(PIPE_MTE2, PIPE_MTE1, v_ev);
                set_flag(PIPE_MTE1, PIPE_MTE2, v_ev);
                set_flag(PIPE_MTE1, PIPE_MTE2, a + 2);
            }
#else
            wait_flag(PIPE_MTE2, PIPE_MTE1, v_ev);
            wait_flag(PIPE_MTE2, PIPE_MTE1, a + 2);
#if V68_PV_EARLY_V1
            bool v68_done = false;
            if constexpr (Rows == 2 && N == 128 && PV_GROUP == 2) {
                if (!single_v_group && (start + 1 < math_len)) {
#ifdef V68_DEBUG_COUNTERS
                    v68_debug_on_early_v1();
#endif
                    // Weapon #68: V-first L0B Early Issue (`V0->P00->[MAD00]->P01->V1(early v_ev)->[MAD01]->P10->[MAD10]->P11(early p_ev)->[MAD11]`).
                    // Hides all 8 strided V1 `load_cbuf_to_cb` behind MAD00/MAD01 with 0 extra L0/L1/UB/GM!
                    const int bt0 = ping_pong_flag_l0_b_;
                    const int bt1 = 1 - bt0;
                    const int at0 = ping_pong_flag_l0_a_;
                    const int at1 = 1 - at0;
                    auto bv0 = reinterpret_cast<__cb__ PvType *>(bt0 ? l0_b_pong_ : l0_b_ping_);
                    auto bv1 = reinterpret_cast<__cb__ PvType *>(bt1 ? l0_b_pong_ : l0_b_ping_);
                    auto ap0 = reinterpret_cast<__ca__ PvType *>(at0 ? l0_a_pong_ : l0_a_ping_);
                    auto ap1 = reinterpret_cast<__ca__ PvType *>(at1 ? l0_a_pong_ : l0_a_ping_);
                    auto acc0 = acc_slot<N, 1>();
                    auto acc1 = acc_slot<N, 0>();
                    const bool init0 = (start == 0);
                    const bool last1 = (start + 1 == math_len - 1);

                    // 1. Half 0, Q0: V0 + P00 -> MAD00
                    wait_flag(PIPE_M, PIPE_MTE1, bt0 + 2);
                    load_v_half(bv0, vb, 0, false);
                    set_flag(PIPE_MTE1, PIPE_M, bt0 + 2);
                    wait_flag(PIPE_M, PIPE_MTE1, at0);
                    load_pv_p<Rows>(ap0, pb, 0, 0, km);
                    set_flag(PIPE_MTE1, PIPE_M, at0);
                    wait_flag(PIPE_MTE1, PIPE_M, bt0 + 2);
                    wait_flag(PIPE_MTE1, PIPE_M, at0);
                    mad(acc0, ap0, bv0, 128, 128, N, 2, 0, 0, init0);
                    set_flag(PIPE_M, PIPE_MTE1, at0);

                    // 2. Overlap P01 + EARLY V1 + early L1 V bank release behind MAD00/MAD01!
                    wait_flag(PIPE_M, PIPE_MTE1, at1);
                    load_pv_p<Rows>(ap1, pb, 0, 1, km);
                    set_flag(PIPE_MTE1, PIPE_M, at1);
                    wait_flag(PIPE_M, PIPE_MTE1, bt1 + 2);
                    load_v_half(bv1, vb, 1, false);
                    set_flag(PIPE_MTE1, PIPE_M, bt1 + 2);
                    set_flag(PIPE_MTE1, PIPE_MTE2, v_ev);

                    // 3. Half 0, Q1: MAD01 -> release L0B V0 bank
                    wait_flag(PIPE_MTE1, PIPE_M, at1);
                    mad(acc1, ap1, bv0, 128, 128, N, 2, 0, 0, init0);
                    set_flag(PIPE_M, PIPE_MTE1, at1);
                    set_flag(PIPE_M, PIPE_MTE1, bt0 + 2);

                    // 4. Half 1, Q0: P10 -> MAD10 (V1 already preloaded in L0B[bt1]!)
                    wait_flag(PIPE_M, PIPE_MTE1, at0);
                    load_pv_p<Rows>(ap0, pb, 1, 0, km);
                    set_flag(PIPE_MTE1, PIPE_M, at0);
                    wait_flag(PIPE_MTE1, PIPE_M, bt1 + 2);
                    wait_flag(PIPE_MTE1, PIPE_M, at0);
                    mad(acc0, ap0, bv1, 128, 128, N, last1 ? 3 : 2, 0, 0, false);
                    if (last1) {
                        copy_matrix_cc_to_gm(out + 0 * TILE, acc0, 0, N, 128, 128,
                                             128, 3, NoQuant, 0, false, true);
                    }
                    set_flag(PIPE_M, PIPE_MTE1, at0);

                    // 5. Half 1, Q1: P11 + early L1 P bank release -> MAD11 -> release L0B V1 bank
                    wait_flag(PIPE_M, PIPE_MTE1, at1);
                    load_pv_p<Rows>(ap1, pb, 1, 1, km);
                    set_flag(PIPE_MTE1, PIPE_MTE2, a + 2);
                    set_flag(PIPE_MTE1, PIPE_M, at1);
                    wait_flag(PIPE_MTE1, PIPE_M, at1);
                    mad(acc1, ap1, bv1, 128, 128, N, last1 ? 3 : 2, 0, 0, false);
                    if (last1) {
                        copy_matrix_cc_to_gm(out + 1 * TILE, acc1, 0, N, 128, 128,
                                             128, 3, NoQuant, 0, false, true);
                    }
                    set_flag(PIPE_M, PIPE_MTE1, at1);
                    set_flag(PIPE_M, PIPE_MTE1, bt1 + 2);
                    v68_done = true;
                }
            }
            if (!v68_done)
#endif
            {
#if V131_EARLY_L1_REL
            bool v131_v_rel = false;
            bool v131_p_rel = false;
#endif
            for (int halfIndex = 0; halfIndex < PV_GROUP; ++halfIndex) {
                const int i = start + halfIndex;
                if ((T13_RING || (V50_SKIP_DEAD_K >= 2)) && i >= math_len) {
#ifdef V50_DEBUG_COUNTERS
                    if (V50_SKIP_DEAD_K >= 2) v50_debug_on_pv_skip_dead_k();
#endif
                    break;
                }
                const bool last = (i == math_len - 1);
#if V131_EARLY_L1_REL
                const bool last_in_grp = (halfIndex == PV_GROUP - 1) || last;
#endif
                const int bt = ping_pong_flag_l0_b_;
                auto bv = reinterpret_cast<__cb__ PvType *>(bt ? l0_b_pong_ : l0_b_ping_);
                wait_flag(PIPE_M, PIPE_MTE1, bt + 2);
                load_v_half(bv, vb, halfIndex, single_v_group);
#if V131_EARLY_L1_REL
                if (last_in_grp) {
                    set_flag(PIPE_MTE1, PIPE_MTE2, v_ev);
                    v131_v_rel = true;
                }
#endif
                set_flag(PIPE_MTE1, PIPE_M, bt + 2);
                wait_flag(PIPE_MTE1, PIPE_M, bt + 2);
                for (int j = 0; j < Rows; ++j) {
#if V90_TAIL_QROW16
                    const int m_j = (j == 0) ? ((part.mRows >= 128) ? 128 : part.mRows) : (part.mRows - 128);
#else
                    constexpr int m_j = 128;
#endif
                    const int at = ping_pong_flag_l0_a_;
                    auto ap = reinterpret_cast<__ca__ PvType *>(at ? l0_a_pong_ : l0_a_ping_);
                    __cc__ float *acc;
#if V78_L0C_DB
                    // Weapon #78 L0C Explicit Double-Buffering: j=0->slot0 (already free after QK j=1->slot1!), j=1->slot1.
                    const int pv_cslot = (j == 0) ? 0 : 1;
                    acc = (j == 0) ? acc_slot<N, 0>() : acc_slot<N, 1>();
#else
                    if constexpr (N==64) {
                        if (j<2) acc = j==0 ? acc_slot<N,0>() : acc_slot<N,1>();
                        else acc = j==2 ? acc_slot<N,2>() : acc_slot<N,3>();
                    } else {
                        acc = j==0 ? acc_slot<N,1>() : acc_slot<N,0>();
                    }
#endif
                    wait_flag(PIPE_M, PIPE_MTE1, at);
                    load_pv_p<Rows>(ap, pb, halfIndex, j, km, m_j);
#if V131_EARLY_L1_REL
                    if (last_in_grp && j == Rows - 1) {
                        set_flag(PIPE_MTE1, PIPE_MTE2, a + 2);
                        v131_p_rel = true;
                    }
#endif
                    set_flag(PIPE_MTE1, PIPE_M, at);
                    wait_flag(PIPE_MTE1, PIPE_M, at);
#if V78_L0C_DB
                    if (i == 0) {
                        wait_flag(PIPE_FIX, PIPE_M, pv_cslot);
                    }
                    mad(acc, ap, bv, m_j, 128, N, 0, 0, 0, i == 0);
                    if (last) {
                        set_flag(PIPE_M, PIPE_FIX, pv_cslot);
                        wait_flag(PIPE_M, PIPE_FIX, pv_cslot);
                        copy_matrix_cc_to_gm(out + j * TILE, acc, 0, N, m_j, 128,
                                             m_j, 0, NoQuant, 0, false, true);
                        set_flag(PIPE_FIX, PIPE_M, pv_cslot);
                    }
#else
                    mad(acc, ap, bv, m_j, 128, N, last ? 3 : 2, 0, 0, i == 0);
                    if (last) {
                        // dav_c220: nSize, mSize, dstStride in elements,
                        // srcStride in C0 units (16 floats per NZ row).
                        copy_matrix_cc_to_gm(out + j * TILE, acc, 0, N, m_j, 128,
                                             m_j, 3, NoQuant, 0, false, true);
                    }
#endif
                    set_flag(PIPE_M, PIPE_MTE1, at);
                    ping_pong_flag_l0_a_ = 1 - at;
                    ping_pong_flag_l0_c_ = 1 - ping_pong_flag_l0_c_;
                }
                set_flag(PIPE_M, PIPE_MTE1, bt + 2);
                ping_pong_flag_l0_b_ = 1 - bt;
            }
#if V131_EARLY_L1_REL
            if (!v131_v_rel) {
                set_flag(PIPE_MTE1, PIPE_MTE2, v_ev);
            }
            if (!v131_p_rel) {
                set_flag(PIPE_MTE1, PIPE_MTE2, a + 2);
            }
#else
            set_flag(PIPE_MTE1, PIPE_MTE2, v_ev);
            set_flag(PIPE_MTE1, PIPE_MTE2, a + 2);
#endif
            }
#endif
            ping_pong_flag_l1_a_ = 1 - a;
            ping_pong_flag_l1_b_ = 1 - b;
        }
    }

    template<int Height, typename Part>
    __aicore__ inline void pv_fragment(const Part &part, __gm__ TYPE *nextK0 = nullptr,
                                       bool use_p0 = false, bool use_v0 = false, bool use_v0_in_k0 = false,
                                       __gm__ TYPE *nextQ0 = nullptr,
                                       __gm__ PvType *nextPvP0 = nullptr, __gm__ PvType *nextPvV0 = nullptr,
                                       int nextPvStride = 0, int nextPvRem = 0,
                                       __gm__ float *nextBeta = nullptr, int nextBetaLen = 0) {
        pv_pass<Height,128>(part,0,0,nextK0,use_p0,use_v0,use_v0_in_k0,nextQ0,nextPvP0,nextPvV0,nextPvStride,nextPvRem,nextBeta,nextBetaLen);
    }

#if V108_BT_BIAS
    __aicore__ inline void load_bt_128(uint32_t bt_byte_off, uint32_t l1_byte_off) {
#if V108_BT_MODE == 1
        AscendC::LocalTensor<float> l1_b_lt(AscendC::TPosition::C1, l1_byte_off, 128);
        AscendC::LocalTensor<float> bt_lt(AscendC::TPosition::C2, bt_byte_off, 128);
        AscendC::DataCopy(bt_lt, l1_b_lt, AscendC::DataCopyParams(1, 8, 0, 0));
#elif V108_BT_MODE == 2
        AscendC::LocalTensor<float> l1_b_lt(AscendC::TPosition::A1, l1_byte_off, 128);
        AscendC::LocalTensor<float> bt_lt(AscendC::TPosition::C2, bt_byte_off, 128);
        AscendC::DataCopy(bt_lt, l1_b_lt, AscendC::DataCopyParams(1, 8, 0, 0));
#elif V108_BT_MODE == 3
        copy_cbuf_to_bt(
            static_cast<uint64_t>(bt_byte_off),
            reinterpret_cast<__cbuf__ float *>(uintptr_t(l1_byte_off)),
            0, 1, 8, 0, 0);
#endif
    }

    __aicore__ inline void mad_qk_with_bt(int qk_cslot, int at, int bt, int m_j, uint8_t uflag) {
        AscendC::LocalTensor<float> c_lt(AscendC::TPosition::CO1, static_cast<uint32_t>(qk_cslot) * 65536u, 128 * 128);
        AscendC::LocalTensor<TYPE> a_lt(AscendC::TPosition::A2, static_cast<uint32_t>(at) * 32768u, 128 * 128);
        AscendC::LocalTensor<TYPE> b_lt(AscendC::TPosition::B2, static_cast<uint32_t>(bt) * 32768u, 128 * 128);
        AscendC::LocalTensor<float> bt_lt(AscendC::TPosition::C2, static_cast<uint32_t>(bt) * 512u, 128);
        AscendC::MmadParams mp;
        mp.m = static_cast<uint16_t>(m_j);
        mp.n = 128u;
        mp.k = 128u;
        mp.unitFlag = uflag;
        mp.cmatrixInitVal = false;
#if V108_BT_MODE == 1 || V108_BT_MODE == 3
        mp.cmatrixSource = true;
        mp.isBias = true;
#endif
        AscendC::Mmad(c_lt, a_lt, b_lt, bt_lt, mp);
    }
#endif

    template<int Height, typename Part>
    __aicore__ inline void qk_group_compute(const Part &part, __cbuf__ TYPE *qa,
                                            __cbuf__ TYPE *kb, int start, int length,
                                            bool use_beta = false, uint32_t bias_l1_byte_off = 0u,
                                            event_t k_rel_ev = EVENT_ID0, bool early_k_rel = false,
                                            event_t beta_rel_ev = EVENT_ID2, bool *beta_rel_out = nullptr,
                                            bool *q_rel_out = nullptr) {
#if V50_SKIP_DEAD_K >= 1
        const int math_len = part.deadKTail ? (length - 1) : length;
#else
        const int math_len = length;
#endif
#if !V108_BT_BIAS
        (void)use_beta;
        (void)bias_l1_byte_off;
#endif
#if V131_EARLY_L1_REL
        bool v131_k_rel = false;
#else
        (void)k_rel_ev; (void)early_k_rel;
#endif
        for (int halfIndex = 0; halfIndex < QK_GROUP; ++halfIndex) {
            const int i = start + halfIndex;
            if ((T13_RING || (V50_SKIP_DEAD_K >= 1)) && i >= math_len) {
#ifdef V50_DEBUG_COUNTERS
                if (V50_SKIP_DEAD_K >= 1) v50_debug_on_qk_skip_dead_k();
#endif
                break;
            }
            const int bt = ping_pong_flag_l0_b_;
            auto bk = bt ? l0_b_pong_ : l0_b_ping_;
            wait_flag(PIPE_M, PIPE_MTE1, bt + 2);
            load_k(bk, kb, halfIndex);
#if V131_EARLY_L1_REL
            if (early_k_rel && ((halfIndex == QK_GROUP - 1) || (i == math_len - 1))) {
                set_flag(PIPE_MTE1, PIPE_MTE2, k_rel_ev);
                v131_k_rel = true;
            }
#endif
#if V108_BT_BIAS
            if (use_beta) {
                load_bt_128(static_cast<uint32_t>(bt) * 512u, bias_l1_byte_off + static_cast<uint32_t>(i) * 512u);
#if V132_EARLY_L1_PLUS
                if (beta_rel_out != nullptr && (i == math_len - 1)) {
                    set_flag(PIPE_MTE1, PIPE_MTE2, beta_rel_ev);
                    *beta_rel_out = true;
                }
#endif
            }
#endif
#if !V132_EARLY_L1_PLUS
            (void)beta_rel_ev; (void)beta_rel_out; (void)q_rel_out;
#endif
            set_flag(PIPE_MTE1, PIPE_M, bt + 2);
            wait_flag(PIPE_MTE1, PIPE_M, bt + 2);

            // Q stays in its L0A bank(s) for this fragment. PV uses
            // them again after the two M->MTE1 releases on the final K.
            for (int j = 0; j < Height; ++j) {
#if V90_TAIL_QROW16
                const int m_j = (j == 0) ? ((part.mRows >= 128) ? 128 : part.mRows) : (part.mRows - 128);
#else
                constexpr int m_j = 128;
#endif
                const int at = ping_pong_flag_l0_a_;
                auto aq = at ? l0_a_pong_ : l0_a_ping_;
                const int qk_cslot = static_cast<int>(ping_pong_flag_l0_c_);
                auto acc = qk_cslot ? acc_slot<128,1>() : acc_slot<128,0>();
                if (!V15_L0Q || i == 0) {
                    wait_flag(PIPE_M, PIPE_MTE1, at);
                    load_a<TYPE, Height, (F1_Q_MULTI_ND != 0)>(aq, qa, j, m_j);
#if V132_EARLY_L1_PLUS
                    if (q_rel_out != nullptr && part.onEndSection && i == 0 && j == Height - 1) {
                        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
                        *q_rel_out = true;
                    }
#endif
                    set_flag(PIPE_MTE1, PIPE_M, at);
                    wait_flag(PIPE_MTE1, PIPE_M, at);
                }
#if V78_L0C_DB
                wait_flag(PIPE_FIX, PIPE_M, qk_cslot);
#if V108_BT_BIAS
                if (use_beta) {
                    mad_qk_with_bt(qk_cslot, at, bt, m_j, 0u);
                } else {
                    mad(acc, aq, bk, m_j, 128, 128, 0, 0, 0, 1);
                }
#else
                mad(acc, aq, bk, m_j, 128, 128, 0, 0, 0, 1);
#endif
                set_flag(PIPE_M, PIPE_FIX, qk_cslot);
#else
#if V108_BT_BIAS
                if (use_beta) {
                    mad_qk_with_bt(qk_cslot, at, bt, m_j, 3u);
                } else {
                    mad(acc, aq, bk, m_j, 128, 128, 3, 0, 0, 1);
                }
#else
                mad(acc, aq, bk, m_j, 128, 128, 3, 0, 0, 1);
#endif
#endif
                if (!V15_L0Q || i == math_len - 1) {
                    set_flag(PIPE_M, PIPE_MTE1, at);
                }
                auto score = V15::useKMajor(seq_len_)
                    ? (part.out + i * part.lineStride + j * TILE)
                    : (part.out + j * part.lineStride + i * TILE);
#if V78_L0C_DB
                wait_flag(PIPE_M, PIPE_FIX, qk_cslot);
                copy_matrix_cc_to_gm(score, acc, 0, 128, m_j, 128, m_j, 0, F322F16, 0, false, !T13_NZ);
                set_flag(PIPE_FIX, PIPE_M, qk_cslot);
#else
                copy_matrix_cc_to_gm(score, acc, 0, 128, m_j, 128, m_j, 3, F322F16, 0, false, !T13_NZ);
#endif
                if constexpr (Height == 2) ping_pong_flag_l0_a_ = 1 - at;
                ping_pong_flag_l0_c_ = 1 - ping_pong_flag_l0_c_;
            }
            set_flag(PIPE_M, PIPE_MTE1, bt + 2);
            ping_pong_flag_l0_b_ = 1 - bt;
        }
#if V131_EARLY_L1_REL
        if (early_k_rel && !v131_k_rel) {
            set_flag(PIPE_MTE1, PIPE_MTE2, k_rel_ev);
        }
#endif
    }

    template<int Height, typename Part>
    __aicore__ inline void qk_fragment(const Part &part, bool use_k0 = false, __gm__ TYPE *nextK0 = nullptr,
                                       __gm__ PvType *p0_ptr = nullptr, __gm__ PvType *v0_ptr = nullptr,
                                       int p0_stride = 0, int p0_round = -1, P0Ticket *p0_ticket = nullptr,
                                       int p0_rem = V15::kx, bool use_q0 = false, __gm__ TYPE *nextQ0 = nullptr,
                                       bool p0_half_ready = false, bool use_beta_pref = false) {
        auto qa = reinterpret_cast<__cbuf__ TYPE *>(uintptr_t(384 * 1024));
        const int length = part.kx;
#if V50_SKIP_DEAD_K >= 1
        const int math_len = part.deadKTail ? (length - 1) : length;
#else
        const int math_len = length;
#endif
#if V108_BT_BIAS
        // #108A-BT + #127 Beta Prefetch:
        // If PV prefetched beta into p_bank(ping_pong_flag_l1_a_), flip ping_pong_flag_l1_a_ so:
        //   - a_bias = 1 - ping_pong_flag_l1_a_ points to ALREADY-HOT beta bank (0 cold stall!)
        //   - ping_pong_flag_l1_a_ points to the just-freed PV bank for fire_p0!
        const bool use_beta = (part.beta != nullptr) && (math_len > 0);
#if V127_PREFETCH_BETA
        if (use_beta && use_beta_pref) {
            ping_pong_flag_l1_a_ = 1u - ping_pong_flag_l1_a_;
        }
#else
        (void)use_beta_pref;
#endif
        const int a_bias = 1 - static_cast<int>(ping_pong_flag_l1_a_);
        const uint32_t bias_l1_byte_off = static_cast<uint32_t>(a_bias) * 128u * 1024u;
        if (use_beta
#if V127_PREFETCH_BETA
            && !use_beta_pref
#endif
        ) {
            wait_flag(PIPE_MTE1, PIPE_MTE2, a_bias + 2);
            copy_gm_to_cbuf(
                reinterpret_cast<__cbuf__ void *>(p_bank(a_bias)),
                reinterpret_cast<__gm__ void *>(part.beta),
                (int8_t)0,
                1,
                static_cast<uint16_t>(math_len * 16),
                0, 0,
                (pad_t)0);
            set_flag(PIPE_MTE2, PIPE_MTE1, a_bias + 2);
        }
#else
        (void)use_beta_pref;
        constexpr bool use_beta = false;
        constexpr uint32_t bias_l1_byte_off = 0u;
#endif
        if (part.onStartSection) {
#if V32_EARLY_Q0
            if (!use_q0) {
                wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
#if F1_Q_MULTI_ND
#if V90_TAIL_QROW16
                const int q_strips = part.mRows >> 4;
                copy_gm_to_cbuf_multi_nd2nz_b16(qa, part.left, 0, q_strips,
                    16, 128, 16 * 128, 128, 16, 1, 16 * 128);
#else
                copy_gm_to_cbuf_multi_nd2nz_b16(qa, part.left, 0, Height * 8,
                    16, 128, 16 * 128, 128, 16, 1, 16 * 128);
#endif
#else
                copy_gm_to_cbuf_multi_nd2nz_b16(qa, part.left, 0, 1,
                    Height * 128, 128, 0, 128, Height * 128, 1, 0);
#endif
                set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
            }
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
#else
            (void)use_q0;
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
#if F1_Q_MULTI_ND
#if V90_TAIL_QROW16
            const int q_strips = part.mRows >> 4;
            copy_gm_to_cbuf_multi_nd2nz_b16(qa, part.left, 0, q_strips,
                16, 128, 16 * 128, 128, 16, 1, 16 * 128);
#else
            copy_gm_to_cbuf_multi_nd2nz_b16(qa, part.left, 0, Height * 8,
                16, 128, 16 * 128, 128, 16, 1, 16 * 128);
#endif
#else
            copy_gm_to_cbuf_multi_nd2nz_b16(qa, part.left, 0, 1,
                Height * 128, 128, 0, 128, Height * 128, 1, 0);
#endif
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
#endif
        }
        int start = 0;
#if V132_EARLY_L1_PLUS
        bool v132_beta_rel = false;
        bool v132_q_rel = false;
#endif
#if F3_L1_K0_PREFETCH
        if (use_k0) {
            if (QK_GROUP < length) {
                issue_k(part.right + QK_GROUP * TILE, ping_pong_flag_l1_b_, math_len - QK_GROUP);
            }
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
#if V108_BT_BIAS
            if (use_beta) {
                wait_flag(PIPE_MTE2, PIPE_MTE1, a_bias + 2);
            }
#endif
#if V132_EARLY_L1_PLUS
            qk_group_compute<Height>(part, qa, k0_bank(), 0, length, use_beta, bias_l1_byte_off, EVENT_ID5, true,
                                     static_cast<event_t>(a_bias + 2), &v132_beta_rel, &v132_q_rel);
            if (part.onEndSection && !v132_q_rel) {
                set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
                v132_q_rel = true;
            }
#else
            qk_group_compute<Height>(part, qa, k0_bank(), 0, length, use_beta, bias_l1_byte_off, EVENT_ID5, true);
#if V32_EARLY_Q0
            if (part.onEndSection) {
                // With V15_L0Q=1, qa [384K,448K) was only read at i==0; release EVENT_ID4 right after start==0!
                set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
            }
#endif
#endif
#if !V131_EARLY_L1_REL
            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
#endif
            if (QK_GROUP >= length && nextK0 != nullptr) {
                issue_k0(nextK0);
            }
            start = QK_GROUP;
        } else {
            issue_k(part.right, ping_pong_flag_l1_b_, math_len);
        }
#else
        (void)use_k0;
        (void)nextK0;
        issue_k(part.right, ping_pong_flag_l1_b_, math_len);
#endif
        for (; start < length; start += QK_GROUP) {
            const int b = ping_pong_flag_l1_b_;
            if (start + QK_GROUP < length) {
                issue_k(part.right + (start + QK_GROUP) * TILE, 1 - b, math_len - start - QK_GROUP);
            }
#if F3_L1_K0_PREFETCH
            if (nextK0 != nullptr) {
                const bool allow_k_qk = (V32_K0_SPLIT_PV != 0) && (V26_K0_LEAD > 1) &&
                    ((length & 1) == 0) && (length >= 2 * V26_K0_LEAD + QK_GROUP);
                const int k_fire_qk = allow_k_qk
                    ? (length - V26_K0_LEAD * QK_GROUP)
                    : (((length - 1) / QK_GROUP) * QK_GROUP);
                if (start == k_fire_qk) {
                    issue_k0(nextK0);
                }
            }
#endif
#if V32_EARLY_Q0
            if (nextQ0 != nullptr && start > 0) {
                const bool allow_q_qk = (V32_Q0_LEAD > 1) && ((length & 1) == 0) &&
                    (length >= 2 * V32_Q0_LEAD + QK_GROUP);
                const int q_fire_qk = allow_q_qk
                    ? (length - V32_Q0_LEAD * QK_GROUP)
                    : (((length - 1) / QK_GROUP) * QK_GROUP);
                if (start == q_fire_qk) {
                    // start > 0 guarantees start==0 already finished load_a and set EVENT_ID4 (MTE1->MTE2)!
                    issue_q0(nextQ0);
#ifdef V32_DEBUG_COUNTERS
                    v32_debug_on_q0_qk();
#endif
                }
            }
#else
            (void)nextQ0;
#endif
#if V21_SPLIT_READY && V22_V0_PREFETCH
            // Issue V0 FIRST (zero cross-core AIV dependency!) at the final K-pair (start == length - QK_GROUP),
            // reusing completely idle b_bank(1 - b) which is the EXACT v_bank PV(r-1) consumes first!
            if (v0_ptr != nullptr && p0_ticket != nullptr && start == length - QK_GROUP) {
                const int b_pref = 1 - b;
                issue_v_only(v0_ptr, b_pref, p0_rem);
                p0_ticket->round = p0_round;
                p0_ticket->v0_bank = b_pref;
                p0_ticket->v0_valid = true;
                p0_ticket->v0_in_k0 = false;
                p0_ticket->p0_rem = p0_rem;
            }
#elif V21_SPLIT_READY && (V24_EARLY_V0_K0BANK > 0)
            // Reuse freed k0_bank() [448K, 512K) (EVENT_ID5) at start == V24_EARLY_V0_K0BANK
            // so V0 DMA launches BEFORE P0(LEAD=2) waits on PROB_READY!
            if (v0_ptr != nullptr && p0_ticket != nullptr && nextK0 == nullptr &&
                length == V15::kx && start == V24_EARLY_V0_K0BANK) {
                wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
                issue_v_copy(reinterpret_cast<__cbuf__ PvType *>(k0_bank()), v0_ptr, p0_rem);
                set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
                p0_ticket->round = p0_round;
                p0_ticket->v0_bank = -1;
                p0_ticket->v0_valid = true;
                p0_ticket->v0_in_k0 = true;
                p0_ticket->p0_rem = p0_rem;
            }
#else
            (void)v0_ptr;
#endif
#if V21_SPLIT_READY && V37_P0_HALF_READY
            if (p0_half_ready && p0_ptr != nullptr && p0_ticket != nullptr &&
                start == length - QK_GROUP * V37_P0_HALF_LEAD) {
                const int a_pref = static_cast<int>(ping_pong_flag_l1_a_);
                wait_flag_dev(static_cast<int>(V37_P_HEAD_READY_BASE + static_cast<uint64_t>(p0_round & 1)));
                wait_flag(PIPE_MTE1, PIPE_MTE2, a_pref + 2);
                issue_p_row(p_bank(a_pref), p0_ptr, p0_stride, 0, p0_rem);
#ifdef V37_DEBUG_COUNTERS
                v37_debug_on_half_wait();
#endif
            }
#else
            (void)p0_half_ready;
#endif
#if V21_SPLIT_READY && (V21_P0_LEAD > 0)
            const bool fire_p0 = (p0_ptr != nullptr && p0_ticket != nullptr && start == length - QK_GROUP * V21_P0_LEAD);
#if !V37_LATE_P0
            if (fire_p0) {
                const int a_pref = static_cast<int>(ping_pong_flag_l1_a_);
                wait_flag_dev(static_cast<int>(V21_PROB_READY_BASE + static_cast<uint64_t>(p0_round & 1)));
#ifdef V49_DEBUG_COUNTERS
                v49_debug_on_early_prob_wait();
#endif
#if V37_P0_HALF_READY
                if (p0_half_ready) {
                    issue_p_row(p_bank(a_pref), p0_ptr, p0_stride, 1, p0_rem);
                    set_flag(PIPE_MTE2, PIPE_MTE1, a_pref + 2);
                } else {
                    issue_p_only<Height>(p0_ptr, p0_stride, a_pref, p0_rem);
                }
#else
                issue_p_only<Height>(p0_ptr, p0_stride, a_pref, p0_rem);
#endif
                p0_ticket->round = p0_round;
                p0_ticket->bank = a_pref;
                p0_ticket->valid = true;
                p0_ticket->p0_rem = p0_rem;
                p0_ticket->prob_waited = true;
            }
#endif
#else
            (void)p0_ptr;
            (void)p0_stride;
#endif
#if !(V21_SPLIT_READY && (V21_P0_LEAD > 0 || V22_V0_PREFETCH || V24_EARLY_V0_K0BANK > 0))
            (void)p0_round;
            (void)p0_ticket;
            (void)p0_rem;
#endif
            wait_flag(PIPE_MTE2, PIPE_MTE1, b);
#if V108_BT_BIAS
            if (use_beta && start == 0) {
                wait_flag(PIPE_MTE2, PIPE_MTE1, a_bias + 2);
            }
#endif
#if V132_EARLY_L1_PLUS
            qk_group_compute<Height>(part, qa, b_bank(b), start, length, use_beta, bias_l1_byte_off, static_cast<event_t>(b), true,
                                     static_cast<event_t>(a_bias + 2), &v132_beta_rel, (start == 0) ? &v132_q_rel : nullptr);
            if (start == 0 && part.onEndSection && !v132_q_rel) {
                set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
                v132_q_rel = true;
            }
#else
            qk_group_compute<Height>(part, qa, b_bank(b), start, length, use_beta, bias_l1_byte_off, static_cast<event_t>(b), true);
#if V32_EARLY_Q0
            if (start == 0 && part.onEndSection) {
                set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
            }
#endif
#endif
#if !V131_EARLY_L1_REL
            set_flag(PIPE_MTE1, PIPE_MTE2, b);
#endif
#if V21_SPLIT_READY && (V21_P0_LEAD > 0) && V37_LATE_P0
            if (fire_p0) {
                const int a_pref = static_cast<int>(ping_pong_flag_l1_a_);
                wait_flag_dev(static_cast<int>(V21_PROB_READY_BASE + static_cast<uint64_t>(p0_round & 1)));
#ifdef V49_DEBUG_COUNTERS
                v49_debug_on_early_prob_wait();
#endif
#if V37_P0_HALF_READY
                if (p0_half_ready) {
                    issue_p_row(p_bank(a_pref), p0_ptr, p0_stride, 1, p0_rem);
                    set_flag(PIPE_MTE2, PIPE_MTE1, a_pref + 2);
                } else {
                    issue_p_only<Height>(p0_ptr, p0_stride, a_pref, p0_rem);
                }
#else
                issue_p_only<Height>(p0_ptr, p0_stride, a_pref, p0_rem);
#endif
                p0_ticket->round = p0_round;
                p0_ticket->bank = a_pref;
                p0_ticket->valid = true;
                p0_ticket->p0_rem = p0_rem;
                p0_ticket->prob_waited = true;
#ifdef V37_DEBUG_COUNTERS
                v37_debug_on_late_p0();
#endif
            }
#endif
            ping_pong_flag_l1_b_ = 1 - b;
        }
#if !V32_EARLY_Q0
        if (part.onEndSection) {
            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
        }
#endif
#if V108_BT_BIAS
#if V132_EARLY_L1_PLUS
        if (use_beta && !v132_beta_rel) {
            set_flag(PIPE_MTE1, PIPE_MTE2, a_bias + 2);
        }
#else
        if (use_beta) {
            set_flag(PIPE_MTE1, PIPE_MTE2, a_bias + 2);
        }
#endif
#endif
    }

    template <typename T_LEFT, typename T_RIGHT, typename T_OUTPUT>
    __aicore__ __inline__ void cube1_matmul_op(
        const Address::PhyAddrForwardCube1Online<T_LEFT, T_RIGHT, T_OUTPUT> *src, int64_t src_len,
        bool first_k0_ready = false,
        __gm__ PvType *p0_ptr = nullptr, __gm__ PvType *v0_ptr = nullptr, int p0_stride = 0,
        int p0_round = -1, P0Ticket *p0_ticket = nullptr, int p0_rem = V15::kx,
        bool first_q0_ready = false, bool p0_half_ready = false, bool first_beta_ready = false);


    template <typename T_LEFT, typename T_RIGHT, typename T_OUTPUT>
    __aicore__ __inline__ void cube2_matmul_op(const Address::PhyAddrForwardCube2Online<T_LEFT, T_RIGHT, T_OUTPUT> *src,
        int64_t src_len, int64_t vcore_num_per_head, int64_t roundId, __gm__ TYPE *nextK0 = nullptr,
        bool use_p0 = false, bool use_v0 = false, bool use_v0_in_k0 = false,
        __gm__ TYPE *nextQ0 = nullptr, __gm__ float *nextBeta = nullptr, int nextBetaLen = 0);
  private:
    __gm__ TYPE *__restrict__ gm_Q; // gm_a_cube1;
    __gm__ TYPE *__restrict__ gm_K; // gm_b_cube1;
    __gm__ PvType *__restrict__ gm_V; // gm_b_cube2;
    __gm__ WORKSPACE_TYPE *__restrict__ gm_S; // gm_c_cube1;
    __gm__ float *__restrict__ gm_beta = nullptr; // #108A-BT per-key FP32 bias [H, S]
    __gm__ float *partial_o_gm;

    __ca__ TYPE *l0_a_ping_ = reinterpret_cast<__ca__ TYPE *>((uintptr_t)0);
    __ca__ TYPE *l0_a_pong_ = reinterpret_cast<__ca__ TYPE *>((uintptr_t)(32 * 1024));
    __cb__ TYPE *l0_b_ping_ = reinterpret_cast<__cb__ TYPE *>((uintptr_t)0);
    __cb__ TYPE *l0_b_pong_ = reinterpret_cast<__cb__ TYPE *>((uintptr_t)(32 * 1024));

    uint32_t ping_pong_flag_l1_a_ = 0;
    uint32_t ping_pong_flag_l1_b_ = 0;
    uint32_t ping_pong_flag_l0_a_ = 0;
    uint32_t ping_pong_flag_l0_b_ = 0;
    uint32_t ping_pong_flag_l0_c_ = 0;
    int32_t cur_core_index;
    int32_t seq_len_ = 0;
    Address::AddressMappingForwardOnline<TYPE, HeadDim> address;
};

template <typename TYPE, bool IF_BF16, typename WORKSPACE_TYPE, int HeadDim>
template <typename T_LEFT, typename T_RIGHT, typename T_OUTPUT>
__aicore__ __inline__ void CubeForward<TYPE, IF_BF16, WORKSPACE_TYPE, HeadDim>::cube2_matmul_op(
    const Address::PhyAddrForwardCube2Online<T_LEFT, T_RIGHT, T_OUTPUT> *src, int64_t src_len,
    int64_t vcore_num_per_head, int64_t roundId, __gm__ TYPE *nextK0, bool use_p0, bool use_v0, bool use_v0_in_k0,
    __gm__ TYPE *nextQ0, __gm__ float *nextBeta, int nextBetaLen) {
    static_assert(HeadDim == 128 && IF_BF16);
    bool prev_pref_pv1 = false;
    for (int frag = 0; frag < src_len; ++frag) {
        __gm__ TYPE *k0 = (frag + 1 == src_len) ? nextK0 : nullptr;
        __gm__ TYPE *q0 = (frag + 1 == src_len) ? nextQ0 : nullptr;
        __gm__ float *nbeta = (frag + 1 == src_len) ? nextBeta : nullptr;
        const int nbeta_len = (frag + 1 == src_len) ? nextBetaLen : 0;
        const bool frag_p0 = (frag == 0) ? use_p0 : prev_pref_pv1;
        const bool frag_v0 = (frag == 0) ? use_v0 : prev_pref_pv1;
        const bool frag_v0_k0 = (frag == 0) ? use_v0_in_k0 : false;
        __gm__ PvType *np_p0 = nullptr;
        __gm__ PvType *np_v0 = nullptr;
        int np_stride = 0;
        int np_rem = 0;
        prev_pref_pv1 = false;
#if V32_PV1_PREFETCH
        if ((frag + 1 < src_len) && src[frag].ky == 2 && src[frag + 1].ky == 2 &&
            src[frag].mRows == 256 && src[frag + 1].mRows == 256 &&
            src[frag].kx >= 2 && ((src[frag].kx & 1) == 0) && src[frag + 1].kx >= 2) {
            np_p0 = src[frag + 1].left;
            np_v0 = src[frag + 1].right;
            np_stride = src[frag + 1].lineStride * V15::scoreRatio;
            np_rem = src[frag + 1].kx;
            prev_pref_pv1 = true;
        }
#endif
#ifdef V90_DEBUG_COUNTERS
        if (V90_TAIL_QROW16 && src[frag].mRows < 256) {
            v90_debug_on_pv_tail16(src[frag].mRows);
        }
#endif
#if T13_RING || V50_LIVE_Q || V79_H1_LAST_WAVE || V90_TAIL_QROW16
        if (src[frag].ky == 1) {
#ifdef V24_DEBUG_TICKET_ASSERT
            assert(!frag_p0 && !frag_v0 && q0 == nullptr && np_p0 == nullptr && np_v0 == nullptr);
#endif
#ifdef V50_DEBUG_COUNTERS
            v50_debug_on_pv_h1();
#endif
            pv_fragment<1>(src[frag], k0, frag_p0, frag_v0, frag_v0_k0, nullptr, nullptr, nullptr, 0, 0, nbeta, nbeta_len);
            continue;
        }
#endif
        pv_fragment<2>(src[frag], k0, frag_p0, frag_v0, frag_v0_k0, q0, np_p0, np_v0, np_stride, np_rem, nbeta, nbeta_len);
    }
}

template <typename TYPE, bool IF_BF16, typename WORKSPACE_TYPE, int HeadDim>
template <typename T_LEFT, typename T_RIGHT, typename T_OUTPUT>
__aicore__ __inline__ void CubeForward<TYPE, IF_BF16, WORKSPACE_TYPE, HeadDim>::cube1_matmul_op(
    const Address::PhyAddrForwardCube1Online<T_LEFT, T_RIGHT, T_OUTPUT> *src, int64_t src_len,
    bool first_k0_ready, __gm__ PvType *p0_ptr, __gm__ PvType *v0_ptr, int p0_stride, int p0_round,
    P0Ticket *p0_ticket, int p0_rem, bool first_q0_ready, bool p0_half_ready, bool first_beta_ready) {
    static_assert(HeadDim == 128 && IF_BF16);
    bool prev_pref_q0 = false;
    for (int frag = 0; frag < src_len; ++frag) {
        const bool use_beta_pref = (frag == 0) ? first_beta_ready : false;
#if F3_L1_K0_PREFETCH
        const bool use_k0 = (frag == 0) ? first_k0_ready : true;
        __gm__ TYPE *nextK0 = (frag + 1 < src_len) ? src[frag + 1].right : nullptr;
#else
        (void)first_k0_ready;
        const bool use_k0 = false;
        __gm__ TYPE *nextK0 = nullptr;
#endif
        const bool use_q0 = (frag == 0) ? first_q0_ready : prev_pref_q0;
        __gm__ TYPE *nextQ0 = nullptr;
        prev_pref_q0 = false;
#if V32_EARLY_Q0
        if ((frag + 1 < src_len) && src[frag].ky == 2 && src[frag + 1].ky == 2 &&
            src[frag].mRows == 256 && src[frag + 1].mRows == 256 &&
            src[frag].onEndSection && src[frag + 1].onStartSection &&
            src[frag].kx > QK_GROUP) {
            nextQ0 = src[frag + 1].left;
            prev_pref_q0 = true;
        }
#endif
        const bool last_frag = (frag + 1 == src_len);
#ifdef V90_DEBUG_COUNTERS
        if (V90_TAIL_QROW16 && src[frag].mRows < 256) {
            v90_debug_on_qk_tail16(src[frag].mRows);
        }
#endif
#if T13_RING || V50_LIVE_Q || V79_H1_LAST_WAVE || V90_TAIL_QROW16
        if (src[frag].ky == 1) {
#ifdef V24_DEBUG_TICKET_ASSERT
            assert(!(last_frag && (p0_ptr != nullptr || v0_ptr != nullptr)) && !use_q0 && nextQ0 == nullptr);
#endif
#ifdef V50_DEBUG_COUNTERS
            v50_debug_on_qk_h1();
#endif
            qk_fragment<1>(src[frag], use_k0, nextK0, nullptr, nullptr, 0, -1, nullptr, V15::kx, false, nullptr, false, use_beta_pref);
            continue;
        }
#endif
        qk_fragment<2>(src[frag], use_k0, nextK0,
                       last_frag ? p0_ptr : nullptr, last_frag ? v0_ptr : nullptr,
                       p0_stride, p0_round, p0_ticket, p0_rem, use_q0, nextQ0,
                       last_frag && p0_half_ready, use_beta_pref);
    }
}

template <typename TYPE, bool IF_BF16, typename WORKSPACE_TYPE, int HeadDim>
__aicore__ inline void CubeForward<TYPE, IF_BF16, WORKSPACE_TYPE, HeadDim>::Run() {
    if (!address.core_active()) {
        return;
    }
    set_padding(0);
    uint64_t config = 0x1;
    set_nd_para(config);

    const int rounds = address.get_total_rounds();

    PresetFlag();

#if V15_KEEP_Q
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
#endif

#if V21_SPLIT_READY
    P0Ticket p0_ticket{-1, -1, false, -1, false, false, 0, false};
#if V55_HOIST_PV_ADDR
    Address::PhyAddrForwardCube2Online<PvType, PvType, float> cached_pv[2];
    int64_t cached_pv_cnt = 0;
    int cached_pv_round = -1;
#endif
    for (int r = 0; r < rounds + 2; ++r) {
        const bool has_qk = (r < rounds) && address.is_running(r);
        Address::PhyAddrForwardCube1Online<TYPE, TYPE, WORKSPACE_TYPE> qk[2];
        int64_t qk_count = 0;
        if (has_qk) {
            address.addrMapping_cube1(gm_Q, gm_K, gm_S, qk, qk_count, r, gm_beta);
        }
        bool k0_ready = false;
        bool q0_ready = false;
        bool beta_ready = false;

        if (r >= 2) {
            const int old = r - 2;
            const uint64_t oslot = static_cast<uint64_t>(old & 1);
            const bool use_p0 = (V21_P0_LEAD > 0) && p0_ticket.valid && (p0_ticket.round == old);
            const bool use_v0 = ((V22_V0_PREFETCH != 0) || (V24_EARLY_V0_K0BANK > 0)) &&
                                p0_ticket.v0_valid && (p0_ticket.round == old);
            const bool use_v0_in_k0 = (V24_EARLY_V0_K0BANK > 0) && use_v0 && p0_ticket.v0_in_k0;
            const bool prob_already_waited = p0_ticket.prob_waited && (p0_ticket.round == old);
#ifdef V24_DEBUG_TICKET_ASSERT
            assert(!use_p0 || (p0_ticket.bank == static_cast<int>(ping_pong_flag_l1_a_) &&
                               p0_ticket.round == old &&
                               p0_ticket.prob_waited &&
                               p0_ticket.p0_rem >= 2 && (p0_ticket.p0_rem & 1) == 0));
            assert(!use_v0 || (p0_ticket.round == old &&
                               p0_ticket.p0_rem >= 2 && (p0_ticket.p0_rem & 1) == 0 &&
                               (use_v0_in_k0 ? (p0_ticket.v0_bank == -1)
                                             : (p0_ticket.v0_bank == static_cast<int>(ping_pong_flag_l1_b_)))));
#endif
#ifdef V27_DEBUG_COUNTERS
            if (use_p0) v27_debug_on_p0_consumed();
            if (use_v0) v27_debug_on_v0_consumed();
#endif
#if V55_HOIST_PV_ADDR
            Address::PhyAddrForwardCube2Online<PvType, PvType, float> pv[2];
            int64_t count = 0;
            const bool old_run = address.is_running(old);
            if (old_run) {
                if (cached_pv_round == old) {
                    count = cached_pv_cnt;
                    for (int64_t ci = 0; ci < count; ++ci) {
                        pv[ci] = cached_pv[ci];
                    }
#ifdef V55_DEBUG_COUNTERS
                    v55_debug_on_pv_addr_cache_hit();
#endif
                } else {
                    address.addrMapping_cube2(
                        reinterpret_cast<__gm__ PvType *>(gm_S), gm_V, partial_o_gm, pv, count, old);
                }
            }
            if (!use_p0 && !prob_already_waited) {
                wait_flag_dev(static_cast<int>(V21_PROB_READY_BASE + oslot));
#ifdef V49_DEBUG_COUNTERS
                v49_debug_on_ordinary_prob_wait();
#endif
            }
            if (old_run) {
#else
            if (!use_p0 && !prob_already_waited) {
                wait_flag_dev(static_cast<int>(V21_PROB_READY_BASE + oslot));
#ifdef V49_DEBUG_COUNTERS
                v49_debug_on_ordinary_prob_wait();
#endif
            }
            if (address.is_running(old)) {
                Address::PhyAddrForwardCube2Online<PvType, PvType, float> pv[2];
                int64_t count = 0;
                address.addrMapping_cube2(
                    reinterpret_cast<__gm__ PvType *>(gm_S), gm_V, partial_o_gm, pv, count, old);
#endif
#ifdef V24_DEBUG_TICKET_ASSERT
                if (use_p0 || use_v0) {
                    assert(count >= 1 && pv[0].ky == 2 && pv[0].kx == p0_ticket.p0_rem);
                }
#endif
#if F3_L1_K0_PREFETCH
                __gm__ TYPE *nextK0 = (has_qk && qk_count > 0) ? qk[0].right : nullptr;
#if V32_EARLY_Q0
                __gm__ TYPE *nextQ0 = (has_qk && qk_count > 0 && qk[0].onStartSection &&
                                       qk[0].ky == 2 && qk[0].mRows == 256 &&
                                       count > 0 && pv[count - 1].ky == 2 && pv[count - 1].mRows == 256)
                    ? qk[0].left : nullptr;
#else
                __gm__ TYPE *nextQ0 = nullptr;
#endif
#if V127_PREFETCH_BETA
                const int nextBetaLen = (has_qk && qk_count > 0 && qk[0].beta != nullptr)
                    ? ((V50_SKIP_DEAD_K >= 1 && qk[0].deadKTail) ? (qk[0].kx - 1) : qk[0].kx)
                    : 0;
                __gm__ float *nextBeta = (nextBetaLen > 0) ? qk[0].beta : nullptr;
                cube2_matmul_op(pv, count, 1, old, nextK0, use_p0, use_v0, use_v0_in_k0, nextQ0, nextBeta, nextBetaLen);
                beta_ready = (count > 0 && nextBeta != nullptr && nextBetaLen > 0);
#else
                cube2_matmul_op(pv, count, 1, old, nextK0, use_p0, use_v0, use_v0_in_k0, nextQ0);
                (void)beta_ready;
#endif
                k0_ready = (count > 0 && nextK0 != nullptr);
                q0_ready = (count > 0 && nextQ0 != nullptr);
#else
                cube2_matmul_op(pv, count, 1, old, nullptr, use_p0, use_v0, use_v0_in_k0);
#endif
            }
            p0_ticket.valid = false;
            p0_ticket.v0_valid = false;
            p0_ticket.v0_in_k0 = false;
            p0_ticket.p0_rem = 0;
            p0_ticket.prob_waited = false;
            ffts_cross_core_sync(PIPE_FIX, 1ULL | (2ULL << 4) | ((V21_PARTIAL_READY_BASE + oslot) << 8));
        }

        if (r < rounds) {
            if (has_qk) {
                __gm__ PvType *p0_ptr = nullptr;
                __gm__ PvType *v0_ptr = nullptr;
                int p0_stride = 0;
                int p0_round = -1;
                int p0_rem = V15::kx;
                bool p0_half_ready = false;
#if (V21_P0_LEAD > 0) || V22_V0_PREFETCH || (V24_EARLY_V0_K0BANK > 0)
                const unsigned p_phase =
                    (static_cast<unsigned>(cur_core_index) + (static_cast<unsigned>(r) >> 1)) & 3u;
                const unsigned v_phase =
                    (p_phase + static_cast<unsigned>(V49_V_PHASE_OFFSET)) & 3u;
                const bool allow_p = (V21_P0_LEAD > 0) && (p_phase < static_cast<unsigned>(V49_P_QUARTERS));
                const bool allow_v = ((V22_V0_PREFETCH != 0) || (V24_EARLY_V0_K0BANK > 0)) &&
                                     (v_phase < static_cast<unsigned>(V49_V_QUARTERS));
#ifdef V49_DEBUG_COUNTERS
                const bool check_cand = true;
#else
                const bool check_cand = (allow_p || allow_v);
#endif
                if (r >= 1 && check_cand && address.is_running(r - 1)) {
                    constexpr int kMinSplitQkKx = (V21_P0_LEAD > 2) ? (2 * V21_P0_LEAD + 2) : 6;
                    const bool qk_full = (qk_count == 1 && qk[0].kx == V15::kx && qk[0].ky == 2 && qk[0].mRows == 256);
                    const bool qk_split_a = (V27_SPLIT_TICKET_A != 0) &&
                        (qk_count == 2 && qk[1].ky == 2 && qk[1].mRows == 256 &&
                         qk[1].kx >= kMinSplitQkKx && ((qk[1].kx & 1) == 0));
                    if (qk_full || qk_split_a) {
#if V55_HOIST_PV_ADDR
                        address.addrMapping_cube2(
                            reinterpret_cast<__gm__ PvType *>(gm_S), gm_V, partial_o_gm, cached_pv, cached_pv_cnt, r - 1);
                        cached_pv_round = r - 1;
                        auto &prev_pv = cached_pv;
                        const int64_t prev_cnt = cached_pv_cnt;
#else
                        Address::PhyAddrForwardCube2Online<PvType, PvType, float> prev_pv[2];
                        int64_t prev_cnt = 0;
                        address.addrMapping_cube2(
                            reinterpret_cast<__gm__ PvType *>(gm_S), gm_V, partial_o_gm, prev_pv, prev_cnt, r - 1);
#endif
                        const bool prev_full = (prev_cnt == 1 && prev_pv[0].kx == V15::kx && prev_pv[0].ky == 2 && prev_pv[0].mRows == 256);
                        const bool prev_split_b = (V27_SPLIT_TICKET_B != 0) && qk_full &&
                            (prev_cnt == 2 && prev_pv[0].ky == 2 && prev_pv[0].mRows == 256 &&
                             prev_pv[0].kx >= 2 && ((prev_pv[0].kx & 1) == 0)) &&
                            !(V55_DEAD_V_HALF && prev_pv[0].deadKTail && prev_pv[0].kx == 2);
                        if (prev_full || prev_split_b) {
                            if (allow_p || allow_v) {
                                p0_ptr = allow_p ? prev_pv[0].left : nullptr;
                                v0_ptr = allow_v ? prev_pv[0].right : nullptr;
                                p0_stride = prev_pv[0].lineStride * V15::scoreRatio;
                                p0_round = r - 1;
                                p0_rem = prev_pv[0].kx;
#if V37_P0_HALF_READY
                                p0_half_ready = allow_p && address.can_half_ready(r - 1, rounds);
#ifdef V24_DEBUG_TICKET_ASSERT
                                assert(!p0_half_ready || (qk_full && prev_full && !V15::useKMajor(seq_len_)));
#endif
#endif
                            }
#ifdef V49_DEBUG_COUNTERS
                            v49_debug_on_ticket_state(
                                qk_full && prev_full, qk_split_a && prev_full, qk_full && prev_split_b,
                                allow_p, allow_v);
#elif defined(V27_DEBUG_COUNTERS)
                            if (allow_p || allow_v) {
                                v27_debug_on_ticket_created(qk_full && prev_full, qk_split_a && prev_full, qk_full && prev_split_b);
                            }
#endif
                        }
                    }
                }
#endif
                cube1_matmul_op(qk, qk_count, k0_ready, p0_ptr, v0_ptr, p0_stride, p0_round, &p0_ticket, p0_rem, q0_ready, p0_half_ready, beta_ready);
            }
#if V49_SAFE_PROB_LOCKSTEP
            if (r >= 1 && !(p0_ticket.prob_waited && p0_ticket.round == r - 1)) {
                wait_flag_dev(static_cast<int>(V21_PROB_READY_BASE + static_cast<uint64_t>((r - 1) & 1)));
                p0_ticket.round = r - 1;
                p0_ticket.prob_waited = true;
#ifdef V49_DEBUG_COUNTERS
                v49_debug_on_safe_prob_lockstep();
#endif
            }
#endif
            const uint64_t sslot = static_cast<uint64_t>(r & 1);
            ffts_cross_core_sync(PIPE_FIX, 1ULL | (2ULL << 4) | ((V21_SCORE_READY_BASE + sslot) << 8));
        }
    }
#else
    constexpr uint64_t ready =
        1ULL | (2ULL << 4) | (AIC2AIVFLAGID << 8);

    for (int r = 0; r < rounds + 2; ++r) {
#if F3_L1_K0_PREFETCH
        const bool has_qk = (r < rounds) && address.is_running(r);
        Address::PhyAddrForwardCube1Online<
            TYPE, TYPE, WORKSPACE_TYPE
        > qk[2];
        int64_t qk_count = 0;
        if (has_qk) {
            address.addrMapping_cube1(
                gm_Q,
                gm_K,
                gm_S,
                qk,
                qk_count,
                r,
                gm_beta
            );
        }
        bool k0_ready = false;
#endif

        if (r >= 2) {
            wait_flag_dev(AIV2AICFLAGID);

            if (r - 1 < rounds) {
                ffts_cross_core_sync(PIPE_FIX, ready);
            }

            if (address.is_running(r - 2)) {
                Address::PhyAddrForwardCube2Online<
                    PvType, PvType, float
                > pv[2];

                int64_t count = 0;

                address.addrMapping_cube2(
                    reinterpret_cast<__gm__ PvType *>(gm_S),
                    gm_V,
                    partial_o_gm,
                    pv,
                    count,
                    r - 2
                );

#if F3_L1_K0_PREFETCH
                __gm__ TYPE *nextK0 = (has_qk && qk_count > 0) ? qk[0].right : nullptr;
                cube2_matmul_op(pv, count, 1, r - 2, nextK0);
                k0_ready = (count > 0 && nextK0 != nullptr);
#else
                cube2_matmul_op(pv, count, 1, r - 2);
#endif
            }
        }

#if F3_L1_K0_PREFETCH
        if (has_qk) {
            cube1_matmul_op(qk, qk_count, k0_ready);
        }
#else
        if (r < rounds && address.is_running(r)) {
            Address::PhyAddrForwardCube1Online<
                TYPE, TYPE, WORKSPACE_TYPE
            > qk[2];

            int64_t count = 0;

            address.addrMapping_cube1(
                gm_Q,
                gm_K,
                gm_S,
                qk,
                count,
                r,
                gm_beta
            );

            cube1_matmul_op(qk, count);
        }
#endif

        if (r == 0) {
            ffts_cross_core_sync(PIPE_FIX, ready);
        }
    }

    ffts_cross_core_sync(PIPE_FIX, ready);
#endif

#if V15_KEEP_Q
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
#endif

    ClearFlag();
}
template <typename TYPE, bool IF_BF16, typename WORKSPACE_TYPE, int HeadDim>
__aicore__ inline void CubeForward<TYPE, IF_BF16, WORKSPACE_TYPE, HeadDim>::PresetFlag() {
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
#if F3_L1_K0_PREFETCH
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
#endif

    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
#if V78_L0C_DB
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
#endif
}

template <typename TYPE, bool IF_BF16, typename WORKSPACE_TYPE, int HeadDim>
__aicore__ inline void CubeForward<TYPE, IF_BF16, WORKSPACE_TYPE, HeadDim>::ClearFlag() {
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
#if F3_L1_K0_PREFETCH
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
#endif

    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
#if V78_L0C_DB
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
#endif
}

} // namespace

#endif

#endif // __CUBEFORWARD_H__
