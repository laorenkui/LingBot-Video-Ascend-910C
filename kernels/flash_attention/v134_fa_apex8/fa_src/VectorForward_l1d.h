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
#ifndef __VECTORFORWARD_H__
#define __VECTORFORWARD_H__

#include "matmul_const.h"
#include "ub_layout.h"
#include "AddressMappingVectorForwardOnline.h"

#ifdef __DAV_C220_VEC__
#define ROUND_UP_8(x) (((x) + 7) / 8 * 8)

constexpr size_t MASK_BASE = 128;
constexpr size_t MASK_HALF_BASE = 64;

template <typename INPUT_T, bool IF_BF16, typename WORKSPACE_T> class VectorForward {
public:
    __aicore__ inline VectorForward() {};
    __aicore__ inline void Init(
        GM_ADDR scores,
        __gm__ float *partial,
        GM_ADDR out,
        int seq,
        int pad,
        float scale,
        float outScale,
        int cores, int heads=8, int mode=0, GM_ADDR os=nullptr,
        GM_ADDR ms=nullptr, GM_ADDR ls=nullptr,
        const __gm__ int16_t *tile_map = nullptr, int32_t wave_begin = 0, int32_t wave_end = 0,
        GM_ADDR hit_buf = nullptr,
        float outBias = 0.0f
    ) {
        attn_mask_gm = nullptr;
#if V73_HIT_PROBE
        hit_probe_gm = reinterpret_cast<__gm__ float *>(hit_buf);
        v73_local_hits = 0;
#else
        (void)hit_buf;
#endif

        attn_score_gm =
            reinterpret_cast<__gm__ WORKSPACE_T *>(scores);

        partial_o_gm = partial;
        dst = reinterpret_cast<__gm__ half *>(out);

        q_seq_len = k_seq_len = seq;
        head_num = T13_RING ? heads : 8;
        passMode = mode;
        stateO = reinterpret_cast<__gm__ float *>(os);
        stateM = reinterpret_cast<__gm__ half *>(ms);
        stateL = reinterpret_cast<__gm__ float *>(ls);
        batch_num = 1;
        qk_triangle = maskSeqLength = 0;

        SCALE = scale;
        outputScale = outScale;
        outputBias = outBias;
        aicCount = cores;
        windowLen = pad;

        address.init(
            1, head_num, seq, seq,
            0, false, 0, 0, V15::height * V15::kx, V15::height, pad
        );

        address.set_core_info(
            cores,
            get_block_idx(),
            get_subblockid()
        );

        address.set_seg(tile_map, wave_begin, wave_end);
        address.start();
    }
    __aicore__ __inline__ void __set_mask(int32_t len)
    {
        if (len >= 128) {    // 128 is len
            set_vector_mask((uint64_t)-1, (uint64_t)-1);
            return;
        }
        int32_t highMask = len - 64 > 0 ? len - 64 : 0;
        int32_t lowMask = len - 64 >= 0 ? 64 : len;
        if (len < MASK_HALF_BASE) {    // 64 is len
            set_vector_mask(0x0, ((uint64_t)1 << lowMask) - 1);
        } else {
            set_vector_mask(((uint64_t)1 << highMask) - 1, 0xffffffffffffffff);
        }
    }

    __aicore__ __inline__ void __set_reverse_mask(int32_t len)
    {
        if (len >= MASK_BASE) {
            set_vector_mask((uint64_t)-1, (uint64_t)-1);
            return;
        }
        int32_t lowMask = len - 64 > 0 ? len -64 : 0;
        int32_t highMask = len - 64 >= 0 ? 64 : len;
        if (len < MASK_HALF_BASE) {
            set_vector_mask(0xffffffffffffffff, ~(((uint64_t)1 << highMask) - 1));
        } else {
        set_vector_mask(
            ~uint64_t(0) << lowMask,
            uint64_t(0)
        );
        }
    }


    struct UB_FOR_SHORT_LEN_ATTN_SCORE {
        __ubuf__ float* cur_buf_for_vbrcb_rowmax_fp32;
        __ubuf__ INPUT_T* buf_for_load_attn_score_fp16;
        __ubuf__ INPUT_T* buf_for_subMaxValueResult_fp16;
        __ubuf__ float* buf_for_diag_fp32;
        __ubuf__ INPUT_T* buf_for_load_one_block_tri_mask_fp16;

        __ubuf__ float* buf_for_cacl_final_rowmax_fp32;
        __ubuf__ INPUT_T* buf_for_cacl_final_rowmax_fp16;
        __ubuf__ float* buf_for_cacl_rowmax_fp32;
        __ubuf__ INPUT_T* buf_for_cacl_rowmax_fp16;
        __ubuf__ float* buf_for_vbrcb_rowmax_fp32;
        __ubuf__ INPUT_T* buf_for_vbrcb_rowmax_fp16;
        __ubuf__ float* buf_for_record_rowmax_fp32;
        __ubuf__ INPUT_T* buf_for_record_rowmax_fp16;
        // ping-pong buffer
        // Score
        __ubuf__ INPUT_T* pp_buf_for_attn_score_fp16[3];

        __ubuf__ INPUT_T* pp_buf_for_load_one_block_tri_mask_fp16[2];

        __ubuf__ INPUT_T* maxJVectorUbAddr;
        __ubuf__ INPUT_T* lastMaxJVectorUbAddr;
        __ubuf__ INPUT_T* subMaxValueResultVectorUbAddr;
        __ubuf__ float* subMaxValueResultVectorUbAddr_fp32;
        __ubuf__ INPUT_T* ljVectorUbAddr;
        __ubuf__ float* ljVectorUbAddr_fp32;
        __ubuf__ float* lastLjVectorUbAddr ;
    };

    struct UB_FOR_NORMALIZE {
        __ubuf__ float* buf_for_load_O_fp32;            // 装载计算好的O
        __ubuf__ float* buf_for_load_rowsum_fp32;       // 装载计算好的rowsum
        __ubuf__ float* buf_for_brcb_rowsum_fp32;      // 32字节对齐的rowsum

        int32_t o_ping_pong_interval;
        int32_t rowsum_ping_pong_interval;
        int32_t rowsum_brcb_ping_pong_interval;
    };  // UB空间划分，求归一化

    struct PARAM_MEDIUM_SEQ_EXP {
        int32_t block_num_per_step;                 // 当前处理的块数量（对齐MAX_BLOCK_PER_ONE_PROC）
        int32_t block_num_for_last;                 // 最后一次ping-pong（不满MAX_BLOCK_PER_ONE_PROC时）
        int32_t last_padding_block_num;              // 当前需要padding的块数量
        int32_t section_start_line_offset;      // 记录当前行的起始地址
        int32_t section_mask_offset;
        int32_t total_frag_num;                     // 总分段数量
        int32_t cur_frag;                      // 当前分段id
        bool tail_block;
        int32_t tri_matrix_num;              // 三角阵的数量  0-非三角阵；1-三角阵，非unirow；2-三角阵，unirow
        int32_t apply_tri_mask;
        int32_t buf_offset;                 // 存score * scal的偏移
        int32_t record_rowmax_offset;
    };

    struct PARAM_SHORT_SEQ_MAX {
        int32_t section_block_num;
        int32_t section_padding_block_num;
        int32_t section_start_line_offset;          //  attn score 起始地址
        int32_t section_mask_offset;                //  mask的地址 （两个secion的相同）
        int32_t record_rowmax_offset;               // 记录rowmax的偏移
        int32_t apply_tri_mask;
        bool is_head_section;
        bool is_tail_section;
    };

    struct PARAM_LONG_SEQ_EXP {
        int32_t section_block_num;                  // 当前处理的块数量
        int32_t section_padding_block_num;          // 当前需要padding的块数量

        int32_t section_start_line_offset;          //  attn score 起始地址
        int32_t section_mask_offset;                //  mask的地址 （两个secion的相同）

        int32_t total_frag_num;                     // 总分段数量
        int32_t cur_frag;                           // 当前分段id

        int32_t tri_matrix_num;                     // 三角阵的数量  0-非三角阵；1-三角阵，非unirow；2-三角阵，unirow
        int32_t apply_tri_mask;
    };

    struct UB_FOR_LN_ROWSUM {
        __ubuf__ float* ub_buf_for_rowsum;
        __ubuf__ float* ub_buf_for_rowsum_res;
    };

private:
    __aicore__ __inline__ void initWorkSpace();
    __aicore__ __inline__ void allocate_ubuf_for_norm (UB_FOR_NORMALIZE *ub_norm);
    __aicore__ inline void get_sub_seq_length_per_proc(int32_t k_seq_len,
                                                        int32_t block_num_per_full_line,
                                                        int32_t *sub_seq_length_per_proc);
    __aicore__ __inline__ void get_padding_info_for_row_max(int32_t total_block_num,   // 当前总共需要处理的block数量
                                                            int32_t *padding_block_num);
    __aicore__ __inline__ void padding_for_row_max_or_rowsum(int32_t total_block_num,
                                                    int32_t padding_block_num,
                                                    int32_t ping_pong_flag,
                                                    int32_t paddingType,
                                                    __ubuf__ float * pp_buf_for_attn_score_fp16[]);
    __aicore__ __inline__ void padding_for_row_max_or_rowsum2(int32_t total_block_num,
                                                    int32_t padding_block_num,
                                                    int32_t ping_pong_flag,
                                                    int32_t paddingType,
                                                    __ubuf__ INPUT_T * pp_buf_for_attn_score_fp16[]);
    __aicore__ __inline__ void process_cacl_max(int32_t basic_block_num,
                                            int32_t padding_block_num,
                                            bool pp_first_section,
                                            __ubuf__ INPUT_T * cur_buf_for_attn_score,
                                            __ubuf__ INPUT_T * cur_buf_for_rowmax,
                                            __ubuf__ INPUT_T * buf_for_cacl_final_rowmax_fp16
                                            );
    __aicore__ __inline__ void cacl_max(__ubuf__ INPUT_T * buf_for_cacl, int32_t _block_num);

    __aicore__ __inline__ void process_calc_sum(int32_t qk_triangle,
                                            PARAM_SHORT_SEQ_MAX param,
                                            int32_t ping_pong_flag,
                                            bool first_line,
                                            __gm__ WORKSPACE_T * attn_score_gm,
                                            __gm__ INPUT_T * attn_mask_gm,
                                            UB_FOR_SHORT_LEN_ATTN_SCORE ub_attn,
                                            bool sparse_flag,
                                            int32_t lines);

    __aicore__ __inline__ void process_line_phase_one_for_short_seq_max(bool is_head_section,
        bool is_tail_section, int32_t qk_triangle, PARAM_SHORT_SEQ_MAX param,
        int32_t ping_pong_flag, bool first_line, __gm__ WORKSPACE_T * attn_score_gm,
        __gm__ INPUT_T * attn_mask_gm, UB_FOR_SHORT_LEN_ATTN_SCORE ub_attn, bool sparse_flag, int32_t lines,
        __ubuf__ INPUT_T* maxJVectorUbAddr, __ubuf__ INPUT_T* lastMaxJVectorUbAddr,
        __ubuf__ INPUT_T* subMaxValueResultVectorUbAddr, int rowsPerDiag, int rowmax_build_step);
    __aicore__ __inline__ void process_line_phase_one_for_short_seq_exp_and_rowsum(int32_t qk_triangle,
                                                                    PARAM_SHORT_SEQ_MAX param,
                                                                    int32_t ping_pong_flag,
                                                                    __gm__ WORKSPACE_T * attn_score_gm,
                                                                    __gm__ INPUT_T * attn_mask_gm,
                                                                     UB_FOR_SHORT_LEN_ATTN_SCORE ub_attn,
                                                                    int32_t offset,
                                                                    int32_t lines,
                                                                    bool sparse_flag);
    __aicore__ __inline__ void attention_score_short_double_line_one(int32_t sectionLoop, int32_t sectionNum,
        int32_t qk_triangle,  int32_t section_block_nums, int32_t tri_matrix_mask_offset,   // 128*128的三角阵中取第n行
        int32_t each_vector_proc_line_num, int32_t local_section_start_line_offset, bool isa_head_section,
        bool is_tail_section, bool mask_tail, int32_t diag_offset, __gm__ WORKSPACE_T * __restrict__ attn_score_gm,
        __gm__ INPUT_T * __restrict__ attn_mask_gm, UB_FOR_SHORT_LEN_ATTN_SCORE ub_attn,
        bool sparse_flag, bool early_ack = false, uint64_t ack_flag_id = AIV2AICFLAGID,
        bool cont_init_flags = true, bool cont_drain_flags = true, int32_t cont_next_slot_offset = -1,
        int32_t cont_start_bank = 0, bool cont_first_prefetched = false);
    __aicore__ __inline__ void backupMaxandSum(__ubuf__ float* ljVectorUbAddr,
                                                __ubuf__ float* lastLjVectorUbAddr,
                                                __ubuf__ INPUT_T* maxJVectorUbAddr,
                                                __ubuf__ INPUT_T* lastMaxJVectorUbAddr);
    __aicore__ __inline__ void updateRowsum(__ubuf__ float* ljVectorUbAddr,
                                            __ubuf__ float* lastLjVectorUbAddr,
                                            __ubuf__ float* subMaxValueResultVectorUbAddr,
                                            __ubuf__ float* tempUbAddr);

    __aicore__ __inline__ void cacl_wrap(__ubuf__ INPUT_T * buf_for_cacl, int32_t _block_num, int32_t optcode);
    __aicore__ __inline__ void add_max_wrap(__ubuf__ INPUT_T * dest_addr, __ubuf__ INPUT_T * src_addr,
                                            __ubuf__ INPUT_T * src_addr2, int32_t rpt, int32_t dst_stride,
                                            int32_t src_stride, int32_t src_stride2, int32_t dst_rpt_stride,
                                            int32_t src_rpt_stride, int32_t src_rpt_stride2, int32_t optcode);
    template <int32_t OPT, bool EARLY_BANK0>
    __aicore__ __inline__ void dual4_short_reduce_pair(
        __ubuf__ INPUT_T *dst0, __ubuf__ INPUT_T *src0,
        __ubuf__ INPUT_T *dst1, __ubuf__ INPUT_T *src1,
        int32_t all_blks, bool issue_next,
        __gm__ WORKSPACE_T *attn_score_gm,
        const PARAM_SHORT_SEQ_MAX *param_pp,
        UB_FOR_SHORT_LEN_ATTN_SCORE &ub_attn)
    {
        constexpr int32_t kStep = BASE_BLOCK_SIDE_LEN * 4; // 512 halfs = 1 KiB
        if (all_blks == 32) {
            add_max_wrap(dst0, src0, src0 + 16 * kStep, 64, 1, 1, 1, 8, 8, 8, OPT);
            if constexpr (OPT == 1 && EARLY_BANK0) {
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                if (issue_next) {
                    issue_score(attn_score_gm, param_pp[0], 0, ub_attn);
                }
            }
            add_max_wrap(dst1, src1, src1 + 16 * kStep, 64, 1, 1, 1, 8, 8, 8, OPT);
            pipe_barrier(PIPE_V);
            if constexpr (OPT == 1) {
                if constexpr (!EARLY_BANK0) {
                    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                }
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
                if (issue_next) {
                    if constexpr (!EARLY_BANK0) {
                        issue_score(attn_score_gm, param_pp[0], 0, ub_attn);
                    }
                    issue_score(attn_score_gm, param_pp[1], 1, ub_attn);
                }
            }
            add_max_wrap(dst0, dst0, dst0 + 8 * kStep, 32, 1, 1, 1, 8, 8, 8, OPT);
            add_max_wrap(dst1, dst1, dst1 + 8 * kStep, 32, 1, 1, 1, 8, 8, 8, OPT);
            pipe_barrier(PIPE_V);
            add_max_wrap(dst0, dst0, dst0 + 4 * kStep, 16, 1, 1, 1, 8, 8, 8, OPT);
            add_max_wrap(dst1, dst1, dst1 + 4 * kStep, 16, 1, 1, 1, 8, 8, 8, OPT);
            pipe_barrier(PIPE_V);
            add_max_wrap(dst0, dst0, dst0 + 2 * kStep, 8, 1, 1, 1, 8, 8, 8, OPT);
            add_max_wrap(dst1, dst1, dst1 + 2 * kStep, 8, 1, 1, 1, 8, 8, 8, OPT);
            pipe_barrier(PIPE_V);
            add_max_wrap(dst0, dst0, dst0 + 1 * kStep, 4, 1, 1, 1, 8, 8, 8, OPT);
            add_max_wrap(dst1, dst1, dst1 + 1 * kStep, 4, 1, 1, 1, 8, 8, 8, OPT);
            pipe_barrier(PIPE_V);
        } else if (all_blks > 16) {
            // Exact First-16 || Tail-(2/4/8) parallel fold in disjoint dst[0..8K) and dst[8..12K),
            // preserving exact original FP16 reduction tree + final merge order op(first16, tail)!
            const int32_t t_half = (all_blks - 16) / 2; // 1 (all=18), 2 (all=20), or 4 (all=24)
            add_max_wrap(dst0,           src0,            src0 + 8 * kStep,            32,         1, 1, 1, 8, 8, 8, OPT);
            add_max_wrap(dst0 + 8*kStep, src0 + 16*kStep, src0 + (16 + t_half)*kStep,  t_half * 4, 1, 1, 1, 8, 8, 8, OPT);
            if constexpr (OPT == 1 && EARLY_BANK0) {
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                if (issue_next) {
                    issue_score(attn_score_gm, param_pp[0], 0, ub_attn);
                }
            }
            add_max_wrap(dst1,           src1,            src1 + 8 * kStep,            32,         1, 1, 1, 8, 8, 8, OPT);
            add_max_wrap(dst1 + 8*kStep, src1 + 16*kStep, src1 + (16 + t_half)*kStep,  t_half * 4, 1, 1, 1, 8, 8, 8, OPT);
            pipe_barrier(PIPE_V);
            if constexpr (OPT == 1) {
                if constexpr (!EARLY_BANK0) {
                    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                }
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
                if (issue_next) {
                    if constexpr (!EARLY_BANK0) {
                        issue_score(attn_score_gm, param_pp[0], 0, ub_attn);
                    }
                    issue_score(attn_score_gm, param_pp[1], 1, ub_attn);
                }
            }
            add_max_wrap(dst0, dst0, dst0 + 4 * kStep, 16, 1, 1, 1, 8, 8, 8, OPT);
            add_max_wrap(dst1, dst1, dst1 + 4 * kStep, 16, 1, 1, 1, 8, 8, 8, OPT);
            if (t_half >= 2) {
                const int32_t th2 = t_half / 2;
                add_max_wrap(dst0 + 8*kStep, dst0 + 8*kStep, dst0 + (8 + th2)*kStep, th2 * 4, 1, 1, 1, 8, 8, 8, OPT);
                add_max_wrap(dst1 + 8*kStep, dst1 + 8*kStep, dst1 + (8 + th2)*kStep, th2 * 4, 1, 1, 1, 8, 8, 8, OPT);
            }
            pipe_barrier(PIPE_V);
            add_max_wrap(dst0, dst0, dst0 + 2 * kStep, 8, 1, 1, 1, 8, 8, 8, OPT);
            add_max_wrap(dst1, dst1, dst1 + 2 * kStep, 8, 1, 1, 1, 8, 8, 8, OPT);
            if (t_half == 4) {
                add_max_wrap(dst0 + 8*kStep, dst0 + 8*kStep, dst0 + 9 * kStep, 4, 1, 1, 1, 8, 8, 8, OPT);
                add_max_wrap(dst1 + 8*kStep, dst1 + 8*kStep, dst1 + 9 * kStep, 4, 1, 1, 1, 8, 8, 8, OPT);
            }
            pipe_barrier(PIPE_V);
            add_max_wrap(dst0, dst0, dst0 + 1 * kStep, 4, 1, 1, 1, 8, 8, 8, OPT);
            add_max_wrap(dst1, dst1, dst1 + 1 * kStep, 4, 1, 1, 1, 8, 8, 8, OPT);
            pipe_barrier(PIPE_V);
            add_max_wrap(dst0, dst0, dst0 + 8 * kStep, 4, 1, 1, 1, 8, 8, 8, OPT);
            add_max_wrap(dst1, dst1, dst1 + 8 * kStep, 4, 1, 1, 1, 8, 8, 8, OPT);
            pipe_barrier(PIPE_V);
        } else {
            // Exact power-of-2 fold: all_blks in {2, 4, 8, 16}
            const int32_t h0 = all_blks / 2;
            add_max_wrap(dst0, src0, src0 + h0 * kStep, h0 * 4, 1, 1, 1, 8, 8, 8, OPT);
            if constexpr (OPT == 1 && EARLY_BANK0) {
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                if (issue_next) {
                    issue_score(attn_score_gm, param_pp[0], 0, ub_attn);
                }
            }
            add_max_wrap(dst1, src1, src1 + h0 * kStep, h0 * 4, 1, 1, 1, 8, 8, 8, OPT);
            pipe_barrier(PIPE_V);
            if constexpr (OPT == 1) {
                if constexpr (!EARLY_BANK0) {
                    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                }
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
                if (issue_next) {
                    if constexpr (!EARLY_BANK0) {
                        issue_score(attn_score_gm, param_pp[0], 0, ub_attn);
                    }
                    issue_score(attn_score_gm, param_pp[1], 1, ub_attn);
                }
            }
            for (int32_t h = h0 / 2; h >= 1; h /= 2) {
                add_max_wrap(dst0, dst0, dst0 + h * kStep, h * 4, 1, 1, 1, 8, 8, 8, OPT);
                add_max_wrap(dst1, dst1, dst1 + h * kStep, h * 4, 1, 1, 1, 8, 8, 8, OPT);
                pipe_barrier(PIPE_V);
            }
        }
    }

    template <bool DO_SUM, bool DO_MAX>
    __aicore__ __inline__ void db_dual_short_reduce(
        __ubuf__ INPUT_T *dst_sum, __ubuf__ INPUT_T *src_sum,
        __ubuf__ INPUT_T *dst_max, __ubuf__ INPUT_T *src_max,
        int32_t all_blks, int32_t sum_bank, event_t sum_ev, bool issue_next,
        __gm__ WORKSPACE_T *attn_score_gm,
        const PARAM_SHORT_SEQ_MAX *param_pp,
        UB_FOR_SHORT_LEN_ATTN_SCORE &ub_attn)
    {
        constexpr int32_t kStep = BASE_BLOCK_SIDE_LEN * 4;
        if (all_blks == 32) {
            if constexpr (DO_SUM) {
                vadd(dst_sum, src_sum, src_sum + 16 * kStep, 64, 1, 1, 1, 8, 8, 8);
            }
            if constexpr (DO_MAX) {
                vmax(dst_max, src_max, src_max + 16 * kStep, 64, 1, 1, 1, 8, 8, 8);
            }
            pipe_barrier(PIPE_V);
            if constexpr (DO_SUM) {
                set_flag(PIPE_V, PIPE_MTE2, sum_ev);
                if (issue_next) {
                    issue_score(attn_score_gm, param_pp[sum_bank], sum_bank, ub_attn);
                }
            }
            if constexpr (DO_SUM) vadd(dst_sum, dst_sum, dst_sum + 8 * kStep, 32, 1, 1, 1, 8, 8, 8);
            if constexpr (DO_MAX) vmax(dst_max, dst_max, dst_max + 8 * kStep, 32, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            if constexpr (DO_SUM) vadd(dst_sum, dst_sum, dst_sum + 4 * kStep, 16, 1, 1, 1, 8, 8, 8);
            if constexpr (DO_MAX) vmax(dst_max, dst_max, dst_max + 4 * kStep, 16, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            if constexpr (DO_SUM) vadd(dst_sum, dst_sum, dst_sum + 2 * kStep, 8, 1, 1, 1, 8, 8, 8);
            if constexpr (DO_MAX) vmax(dst_max, dst_max, dst_max + 2 * kStep, 8, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            if constexpr (DO_SUM) vadd(dst_sum, dst_sum, dst_sum + 1 * kStep, 4, 1, 1, 1, 8, 8, 8);
            if constexpr (DO_MAX) vmax(dst_max, dst_max, dst_max + 1 * kStep, 4, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        } else if (all_blks >= 16) {
            const int32_t tail = all_blks - 16; // 0, 2, 4, or 8
            if constexpr (DO_SUM) {
                vadd(dst_sum, src_sum, src_sum + 8 * kStep, 32, 1, 1, 1, 8, 8, 8);
                if (tail > 0) {
                    const int32_t th0 = tail >> 1;
                    vadd(dst_sum + 8 * kStep, src_sum + 16 * kStep, src_sum + (16 + th0) * kStep,
                         th0 * 4, 1, 1, 1, 8, 8, 8);
                }
            }
            if constexpr (DO_MAX) {
                vmax(dst_max, src_max, src_max + 8 * kStep, 32, 1, 1, 1, 8, 8, 8);
                if (tail > 0) {
                    const int32_t th0 = tail >> 1;
                    vmax(dst_max + 8 * kStep, src_max + 16 * kStep, src_max + (16 + th0) * kStep,
                         th0 * 4, 1, 1, 1, 8, 8, 8);
                }
            }
            pipe_barrier(PIPE_V);
            if constexpr (DO_SUM) {
                set_flag(PIPE_V, PIPE_MTE2, sum_ev);
                if (issue_next) {
                    issue_score(attn_score_gm, param_pp[sum_bank], sum_bank, ub_attn);
                }
            }
            if constexpr (DO_SUM) {
                vadd(dst_sum, dst_sum, dst_sum + 4 * kStep, 16, 1, 1, 1, 8, 8, 8);
                if (tail >= 4) {
                    const int32_t th1 = tail >> 2;
                    vadd(dst_sum + 8 * kStep, dst_sum + 8 * kStep, dst_sum + (8 + th1) * kStep,
                         th1 * 4, 1, 1, 1, 8, 8, 8);
                }
            }
            if constexpr (DO_MAX) {
                vmax(dst_max, dst_max, dst_max + 4 * kStep, 16, 1, 1, 1, 8, 8, 8);
                if (tail >= 4) {
                    const int32_t th1 = tail >> 2;
                    vmax(dst_max + 8 * kStep, dst_max + 8 * kStep, dst_max + (8 + th1) * kStep,
                         th1 * 4, 1, 1, 1, 8, 8, 8);
                }
            }
            pipe_barrier(PIPE_V);
            if constexpr (DO_SUM) {
                vadd(dst_sum, dst_sum, dst_sum + 2 * kStep, 8, 1, 1, 1, 8, 8, 8);
                if (tail == 8) {
                    vadd(dst_sum + 8 * kStep, dst_sum + 8 * kStep, dst_sum + 9 * kStep, 4, 1, 1, 1, 8, 8, 8);
                }
            }
            if constexpr (DO_MAX) {
                vmax(dst_max, dst_max, dst_max + 2 * kStep, 8, 1, 1, 1, 8, 8, 8);
                if (tail == 8) {
                    vmax(dst_max + 8 * kStep, dst_max + 8 * kStep, dst_max + 9 * kStep, 4, 1, 1, 1, 8, 8, 8);
                }
            }
            pipe_barrier(PIPE_V);
            if constexpr (DO_SUM) vadd(dst_sum, dst_sum, dst_sum + 1 * kStep, 4, 1, 1, 1, 8, 8, 8);
            if constexpr (DO_MAX) vmax(dst_max, dst_max, dst_max + 1 * kStep, 4, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            if (tail > 0) {
                if constexpr (DO_SUM) vadd(dst_sum, dst_sum, dst_sum + 8 * kStep, 4, 1, 1, 1, 8, 8, 8);
                if constexpr (DO_MAX) vmax(dst_max, dst_max, dst_max + 8 * kStep, 4, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
            }
        } else {
            const int32_t h0 = all_blks >> 1; // 1, 2, or 4
            if constexpr (DO_SUM) vadd(dst_sum, src_sum, src_sum + h0 * kStep, h0 * 4, 1, 1, 1, 8, 8, 8);
            if constexpr (DO_MAX) vmax(dst_max, src_max, src_max + h0 * kStep, h0 * 4, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            if constexpr (DO_SUM) {
                set_flag(PIPE_V, PIPE_MTE2, sum_ev);
                if (issue_next) {
                    issue_score(attn_score_gm, param_pp[sum_bank], sum_bank, ub_attn);
                }
            }
            for (int32_t h = h0 / 2; h >= 1; h /= 2) {
                if constexpr (DO_SUM) vadd(dst_sum, dst_sum, dst_sum + h * kStep, h * 4, 1, 1, 1, 8, 8, 8);
                if constexpr (DO_MAX) vmax(dst_max, dst_max, dst_max + h * kStep, h * 4, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
            }
        }
    }

    __aicore__ __inline__ void process_cacl_wrap(int32_t basic_block_num,
                                            int32_t padding_block_num,
                                            bool pp_first_section,
                                            __ubuf__ INPUT_T * cur_buf_for_attn_score,
                                            __ubuf__ INPUT_T * cur_buf_for_rowmax,
                                            __ubuf__ INPUT_T * buf_for_cacl_final_rowmax_fp16, int32_t optcode);
    __aicore__ __inline__ void get_uni_rowmax_seq_info_per_proc(int32_t block_num_per_full_line,
                                                        int32_t sub_seq_length_per_proc,       // 一次处理处理的长度
                                                        int32_t *ping_block_offset_num,         // ping起始块
                                                        int32_t *pong_block_offset_num,         // pong起始块
                                                        int32_t *tail_block_offset_num,         // tail起始块
                                                        int32_t *tail_block_num,                // tail的块数
                                                        int32_t *ping_pong_times                // pingpang的循环次数
                                                        );
    __aicore__ __inline__ void allocate_ubuf_for_short_seq_attn_score(
        UB_FOR_SHORT_LEN_ATTN_SCORE* ub_attn_score);

    __gm__ float *partial_o_gm;
    __gm__ half *dst;

    int passMode;
    __gm__ float *stateO;
    __gm__ half *stateM;
    __gm__ float *stateL;
    float outputScale;
    float outputBias;
    int aicCount;

    // Unused [0, 512) UB region holds persistent F2_ALPHA_GATHER byte-offset table + scratch
    // (strictly disjoint from Turn 9 T9_SKIPO alphaRows/subMaxValueResultVectorUbAddr).
    static constexpr int ALPHA_GATHER_OFF = 0;    // [0, 256): 64 x uint32_t byte offsets
    static constexpr int ALPHA_GATHER_TMP = 256;  // [256, 384): 64 x half gathered scratch
    static constexpr int V131_ALPHA_GATHER_OFF = V15::UB::brc + 4096; // [195328, 195584): 64 x uint32_t half byte offsets
    static_assert(ALPHA_GATHER_TMP + 128 <= 512);
#if V131_GATHER_ALPHA
    static_assert((V131_ALPHA_GATHER_OFF & 31) == 0 && (V131_ALPHA_GATHER_OFF + 256) <= V15::UB::limit,
                  "V131_ALPHA_GATHER_OFF must fit 32B-aligned above Dual BRC inside 192 KiB UB");
#endif

    static constexpr int TMP = V15::UB::temp;
    static constexpr int PACK = V15::UB::pack;
    static constexpr int CARRY = V15::UB::carry;
    static constexpr int ALPHA = V15::UB::alpha;
    static constexpr int INV = V15::UB::inv;
    static constexpr int BRC = V15::UB::brc;

    __aicore__ inline __ubuf__ uint32_t *up(int offset) {
        return reinterpret_cast<__ubuf__ uint32_t *>(uintptr_t(offset));
    }

    __aicore__ inline __ubuf__ INPUT_T *hp(int offset) {
        return reinterpret_cast<__ubuf__ INPUT_T *>(uintptr_t(offset));
    }

#if T13_RING
    // m is padded to 16 halfs per group of four in UB. State in GM is dense.
    __aicore__ inline void restore_stats(UB_FOR_SHORT_LEN_ATTN_SCORE &u, int slot, int row) {
        auto compact = hp(V15::UB::ones);
        auto prior = u.lastMaxJVectorUbAddr + (slot%2)*256;
        pipe_barrier(PIPE_ALL);
        copy_gm_to_ubuf(compact, stateM+row, 0,1,4,0,0);
        copy_gm_to_ubuf(u.lastLjVectorUbAddr+(slot%2)*64,stateL+row,0,1,8,0,0);
        vector_dup(prior,INPUT_T(0),2,1,1,8,1);
        pipe_barrier(PIPE_ALL);
        auto words = reinterpret_cast<__ubuf__ uint64_t *>(prior);
        auto packed = reinterpret_cast<__ubuf__ uint64_t *>(compact);
        for (int i=0;i<16;++i) words[4*i]=packed[i];
        pipe_barrier(PIPE_ALL);
    }

    __aicore__ inline void save_stats(UB_FOR_SHORT_LEN_ATTN_SCORE &u, int row) {
        auto compact = hp(V15::UB::ones);
        pipe_barrier(PIPE_ALL);
        auto words = reinterpret_cast<__ubuf__ uint64_t *>(u.maxJVectorUbAddr);
        auto packed = reinterpret_cast<__ubuf__ uint64_t *>(compact);
        for (int i=0;i<16;++i) packed[i]=words[4*i];
        pipe_barrier(PIPE_ALL);
        copy_ubuf_to_gm(stateM+row,compact,0,1,4,0,0);
        copy_ubuf_to_gm(stateL+row,u.ljVectorUbAddr_fp32,0,1,8,0,0);
        pipe_barrier(PIPE_ALL);
    }

    __aicore__ inline void transfer_carry(__ubuf__ float *carry, int row, bool save) {
        int token = row%q_seq_len;
        auto ptr = stateO + token*(head_num*128) + (row/q_seq_len)*128;
        pipe_barrier(PIPE_ALL);
        if (save) copy_ubuf_to_gm(ptr,carry,0,64,16,0,(head_num-1)*16);
        else copy_gm_to_ubuf(carry,ptr,0,64,16,(head_num-1)*16,0);
        pipe_barrier(PIPE_ALL);
    }
#endif

    __aicore__ inline event_t score_event(int bank) {
        return bank == 0 ? EVENT_ID0 : (bank == 1 ? EVENT_ID1 : EVENT_ID2);
    }

    __aicore__ inline void drain_deferred_pack() {
#if V55_DEFER_PACK
        if (pending_pack_6_) {
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);
            pending_pack_6_ = false;
        }
        if (pending_pack_7_) {
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            pending_pack_7_ = false;
        }
#endif
    }

    __aicore__ inline void issue_score(__gm__ WORKSPACE_T *gm,
            const PARAM_SHORT_SEQ_MAX &param, int bank, UB_FOR_SHORT_LEN_ATTN_SCORE &u) {
#if V55_DEFER_PACK
        // PACK aliases bank 1 [52736, 85504); drain deferred PACK MTE3 right before bank 1 is touched!
        if (bank == 1 && (pending_pack_6_ || pending_pack_7_)) {
            drain_deferred_pack();
        }
#endif
        auto event = score_event(bank);
        // Both the rowsum reader and the GM writer must release this bank.
        wait_flag(PIPE_MTE3, PIPE_MTE2, event);
        wait_flag(PIPE_V, PIPE_MTE2, event);
#if T13_NZ
        // One burst descriptor gathers four rows of each C1 strip, in NZ order.
        copy_gm_to_ubuf(u.pp_buf_for_attn_score_fp16[bank],
                        gm + param.section_start_line_offset, 0, param.section_block_num*8,
                        rowPerTime, 128-rowPerTime, 0);
#else
        const int gmGap32 = V15::useKMajor(q_seq_len)
            ? (V15::kmRecordBytes / 32 - rowPerTime * 8)
            : (1024 - rowPerTime * 8);
        copy_gm_to_ubuf(u.pp_buf_for_attn_score_fp16[bank],
                        gm + param.section_start_line_offset, 0, param.section_block_num,
                        rowPerTime * 8, gmGap32, 0);
#endif
        set_flag(PIPE_MTE2, PIPE_V, event);
    }

#if V25_R8_DMA > 0
    __aicore__ inline void run_r8_dma_r4_state(
        int32_t local_section_start_line_offset,
        bool is_head_section,
        __gm__ WORKSPACE_T * __restrict__ attn_score_gm,
        __ubuf__ INPUT_T * maxJVectorUbAddr,
        __ubuf__ INPUT_T * lastMaxJVectorUbAddr,
        __ubuf__ INPUT_T * ljVectorUbAddr,
        bool early_ack,
        uint64_t ack_flag_id
    ) {
        static_assert(V15::UB::raw + 3 * 32768 <= V15::UB::peak, "R8 UB layout overflow");
        static_assert(V15::UB::broadcast + 512 <= V15::UB::ones, "R8 Brcb layout overflow");
        constexpr int kRawLoOff = V15::UB::raw;
        constexpr int kRawHiOff = V15::UB::raw + 32768;
        constexpr int kFoldOff  = V15::UB::raw + 65536;
        constexpr int kBrc0Off  = V15::UB::broadcast;
        constexpr int kBrc1Off  = V15::UB::broadcast + 256;
        constexpr int kGmGap32  = V15::kmRecordBytes / 32 - 64;  // 2048 - 64 = 1984 (2 KiB bursts!)
        constexpr int kHalfKOff = 16 * V15::kmRecordElems;

        auto raw_lo  = hp(kRawLoOff);
        auto raw_hi  = hp(kRawHiOff);
        auto fold_r8 = hp(kFoldOff);
        auto brc0    = hp(kBrc0Off);
        auto brc1    = hp(kBrc1Off);

#if V25_R8_DMA == 1
        // Mode 1 (`r8_32burst`): Single 32x2KiB DMA burst (-50% descriptors), early g+1 MTE2 overlapped with vadd(64..8)+vcadd!
        copy_gm_to_ubuf(raw_lo, attn_score_gm + local_section_start_line_offset, 0, 32, 64, kGmGap32, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        for (int g = 0; g < 8; ++g) {
            const int32_t base_off = local_section_start_line_offset + g * 8 * 128;
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

            // Exact binary-tree rowmax reduction: 32 -> 16 -> 8 -> 4 -> 2 -> 1 (matches R4 bit-for-bit!)
            vmax(fold_r8, raw_lo, raw_hi, 128, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmax(fold_r8, fold_r8, fold_r8 + 8 * 1024, 64, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmax(fold_r8, fold_r8, fold_r8 + 4 * 1024, 32, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmax(fold_r8, fold_r8, fold_r8 + 2 * 1024, 16, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmax(fold_r8, fold_r8, fold_r8 + 1 * 1024,  8, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            const int rec0 = (2 * g) * 16;
            const int rec1 = (2 * g + 1) * 16;
            vcmax(maxJVectorUbAddr + rec0, fold_r8,       4, 1, 1, 8, (Order_t)0b10);
            vcmax(maxJVectorUbAddr + rec1, fold_r8 + 512, 4, 1, 1, 8, (Order_t)0b10);
            pipe_barrier(PIPE_V);

            if (!is_head_section) {
                __set_mask(4);
                vmax(maxJVectorUbAddr + rec0, maxJVectorUbAddr + rec0, lastMaxJVectorUbAddr + rec0, 1, 1, 1, 1, 8, 8, 8);
                vmax(maxJVectorUbAddr + rec1, maxJVectorUbAddr + rec1, lastMaxJVectorUbAddr + rec1, 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                set_vector_mask(~uint64_t(0), ~uint64_t(0));
            }

            {
                AscendC::LocalTensor<INPUT_T> s0(AscendC::TPosition::VECCALC, V15::UB::peak + (2 * g) * 32, 8);
                AscendC::LocalTensor<INPUT_T> d0(AscendC::TPosition::VECCALC, kBrc0Off, 128);
                AscendC::LocalTensor<INPUT_T> s1(AscendC::TPosition::VECCALC, V15::UB::peak + (2 * g + 1) * 32, 8);
                AscendC::LocalTensor<INPUT_T> d1(AscendC::TPosition::VECCALC, kBrc1Off, 128);
                AscendC::BrcbRepeatParams bp;
                bp.dstBlkStride = 1;
                bp.dstRepStride = 8;
                AscendC::Brcb(d0, s0, 1, bp);
                AscendC::Brcb(d1, s1, 1, bp);
                set_vector_mask(~uint64_t(0), ~uint64_t(0));
                pipe_barrier(PIPE_V);
            }

            // 8 vsub across all 32 K-blocks (rep=32, stride=64 <= 255) + 2x 128-repeat vexp (<= 255!)
            for (int i = 0; i < 4; ++i) {
                auto rptr = raw_lo + i * 128;
                vsub(rptr, rptr, brc0 + i * 16, 32, 1, 1, 0, 64, 64, 0);
            }
            for (int i = 0; i < 4; ++i) {
                auto rptr = raw_lo + (i + 4) * 128;
                vsub(rptr, rptr, brc1 + i * 16, 32, 1, 1, 0, 64, 64, 0);
            }
            pipe_barrier(PIPE_V);
            vexp(raw_lo, raw_lo, 128, 1, 1, 8, 8);
            vexp(raw_hi, raw_hi, 128, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);

            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            copy_ubuf_to_gm(attn_score_gm + base_off, raw_lo, 0, 32, 64, 0, kGmGap32);
#if F4_EARLY_ACK
            if (g == 7 && early_ack) {
                const uint64_t ack_early = 1ULL | (2ULL << 4) | (ack_flag_id << 8);
                ffts_cross_core_sync(PIPE_MTE3, ack_early);
            }
#endif
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);

            // First sum fold reads raw_lo + raw_hi (concurrent with MTE3 read); immediately release both pipes!
            vadd(fold_r8, raw_lo, raw_hi, 128, 1, 1, 1, 8, 8, 8);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            pipe_barrier(PIPE_V);

            // Overlap next group's 64 KiB MTE2 load with remaining sum tree + vcadd on fold_r8!
            if (g + 1 < 8) {
                wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                copy_gm_to_ubuf(raw_lo, attn_score_gm + base_off + 8 * 128, 0, 32, 64, kGmGap32, 0);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            }

            vadd(fold_r8, fold_r8, fold_r8 + 8 * 1024, 64, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(fold_r8, fold_r8, fold_r8 + 4 * 1024, 32, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(fold_r8, fold_r8, fold_r8 + 2 * 1024, 16, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(fold_r8, fold_r8, fold_r8 + 1 * 1024,  8, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            vcadd(ljVectorUbAddr + g * 8,     fold_r8,       4, 1, 1, 8, false);
            vcadd(ljVectorUbAddr + g * 8 + 4, fold_r8 + 512, 4, 1, 1, 8, false);
            pipe_barrier(PIPE_V);
        }
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
#elif V25_R8_DMA == 2
        // Mode 2 (`r8_split16`): Split 16+16 2KiB bursts overlapping MTE3(P_lo) with vsub+vexp(raw_hi)
        // AND overlapping g+1 MTE2 with vadd(64..8)+vcadd!
        copy_gm_to_ubuf(raw_lo, attn_score_gm + local_section_start_line_offset, 0, 16, 64, kGmGap32, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        copy_gm_to_ubuf(raw_hi, attn_score_gm + local_section_start_line_offset + kHalfKOff, 0, 16, 64, kGmGap32, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

        for (int g = 0; g < 8; ++g) {
            const int32_t base_off = local_section_start_line_offset + g * 8 * 128;
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

            vmax(fold_r8, raw_lo, raw_hi, 128, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmax(fold_r8, fold_r8, fold_r8 + 8 * 1024, 64, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmax(fold_r8, fold_r8, fold_r8 + 4 * 1024, 32, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmax(fold_r8, fold_r8, fold_r8 + 2 * 1024, 16, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmax(fold_r8, fold_r8, fold_r8 + 1 * 1024,  8, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            const int rec0 = (2 * g) * 16;
            const int rec1 = (2 * g + 1) * 16;
            vcmax(maxJVectorUbAddr + rec0, fold_r8,       4, 1, 1, 8, (Order_t)0b10);
            vcmax(maxJVectorUbAddr + rec1, fold_r8 + 512, 4, 1, 1, 8, (Order_t)0b10);
            pipe_barrier(PIPE_V);

            if (!is_head_section) {
                __set_mask(4);
                vmax(maxJVectorUbAddr + rec0, maxJVectorUbAddr + rec0, lastMaxJVectorUbAddr + rec0, 1, 1, 1, 1, 8, 8, 8);
                vmax(maxJVectorUbAddr + rec1, maxJVectorUbAddr + rec1, lastMaxJVectorUbAddr + rec1, 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                set_vector_mask(~uint64_t(0), ~uint64_t(0));
            }

            {
                AscendC::LocalTensor<INPUT_T> s0(AscendC::TPosition::VECCALC, V15::UB::peak + (2 * g) * 32, 8);
                AscendC::LocalTensor<INPUT_T> d0(AscendC::TPosition::VECCALC, kBrc0Off, 128);
                AscendC::LocalTensor<INPUT_T> s1(AscendC::TPosition::VECCALC, V15::UB::peak + (2 * g + 1) * 32, 8);
                AscendC::LocalTensor<INPUT_T> d1(AscendC::TPosition::VECCALC, kBrc1Off, 128);
                AscendC::BrcbRepeatParams bp;
                bp.dstBlkStride = 1;
                bp.dstRepStride = 8;
                AscendC::Brcb(d0, s0, 1, bp);
                AscendC::Brcb(d1, s1, 1, bp);
                set_vector_mask(~uint64_t(0), ~uint64_t(0));
                pipe_barrier(PIPE_V);
            }

            // Compute P_lo -> fire MTE3(P_lo) immediately while PIPE_V computes P_hi!
            for (int i = 0; i < 4; ++i) {
                auto rptr = raw_lo + i * 128;
                vsub(rptr, rptr, brc0 + i * 16, 16, 1, 1, 0, 64, 64, 0);
            }
            for (int i = 0; i < 4; ++i) {
                auto rptr = raw_lo + (i + 4) * 128;
                vsub(rptr, rptr, brc1 + i * 16, 16, 1, 1, 0, 64, 64, 0);
            }
            pipe_barrier(PIPE_V);
            vexp(raw_lo, raw_lo, 128, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            copy_ubuf_to_gm(attn_score_gm + base_off, raw_lo, 0, 16, 64, 0, kGmGap32);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);

            for (int i = 0; i < 4; ++i) {
                auto rptr = raw_hi + i * 128;
                vsub(rptr, rptr, brc0 + i * 16, 16, 1, 1, 0, 64, 64, 0);
            }
            for (int i = 0; i < 4; ++i) {
                auto rptr = raw_hi + (i + 4) * 128;
                vsub(rptr, rptr, brc1 + i * 16, 16, 1, 1, 0, 64, 64, 0);
            }
            pipe_barrier(PIPE_V);
            vexp(raw_hi, raw_hi, 128, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            copy_ubuf_to_gm(attn_score_gm + base_off + kHalfKOff, raw_hi, 0, 16, 64, 0, kGmGap32);
#if F4_EARLY_ACK
            if (g == 7 && early_ack) {
                const uint64_t ack_early = 1ULL | (2ULL << 4) | (ack_flag_id << 8);
                ffts_cross_core_sync(PIPE_MTE3, ack_early);
            }
#endif
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);

            vadd(fold_r8, raw_lo, raw_hi, 128, 1, 1, 1, 8, 8, 8);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            pipe_barrier(PIPE_V);

            if (g + 1 < 8) {
                wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                copy_gm_to_ubuf(raw_lo, attn_score_gm + base_off + 8 * 128, 0, 16, 64, kGmGap32, 0);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
                copy_gm_to_ubuf(raw_hi, attn_score_gm + base_off + 8 * 128 + kHalfKOff, 0, 16, 64, kGmGap32, 0);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
            }

            vadd(fold_r8, fold_r8, fold_r8 + 8 * 1024, 64, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(fold_r8, fold_r8, fold_r8 + 4 * 1024, 32, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(fold_r8, fold_r8, fold_r8 + 2 * 1024, 16, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(fold_r8, fold_r8, fold_r8 + 1 * 1024,  8, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            vcadd(ljVectorUbAddr + g * 8,     fold_r8,       4, 1, 1, 8, false);
            vcadd(ljVectorUbAddr + g * 8 + 4, fold_r8 + 512, 4, 1, 1, 8, false);
            pipe_barrier(PIPE_V);
        }
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
#endif
    }
#endif
    __aicore__ inline __ubuf__ float *fp(int offset) {
        return reinterpret_cast<__ubuf__ float *>(
            uintptr_t(offset)
        );
    }


#if T9_SKIPO
    // merge(r-2) consumes its mask before r reuses the parity/slot.
    uint64_t alphaRows[2*V15::slots];
#endif
    __aicore__ inline void row_scale(
        __ubuf__ float *data,
        __ubuf__ float *factor, uint64_t active = ~uint64_t(0), int32_t laneRows = 64
    ) {
#if T9_SKIPO
        if (active == 0) return;
#endif
        auto broad = fp(BRC);

        set_vector_mask(
            ~uint64_t(0),
            ~uint64_t(0)
        );

        vbrcb(
            reinterpret_cast<__ubuf__ uint32_t *>(broad),
            reinterpret_cast<__ubuf__ uint32_t *>(factor),
            1,
            8,
            8
        );

        pipe_barrier(PIPE_V);

        __set_mask(64);

#if T9_SKIPO
        if (active != ~uint64_t(0)) {
#if V23_SKIPO_1ROW || (V24_SKIPO_HYBRID > 0)
            // Run-coalesced row_scale: under V24_SKIPO_HYBRID, active is exact 1-row mask when <=N runs
            // and 8-row group mask otherwise, so vmul count is ALWAYS <= max(N, 4) pairs AND 0.0 bit-exact!
            uint64_t m = active;
            while (m) {
                const int r0 = __builtin_ctzll(m);
                const uint64_t shifted = m >> r0;
                const uint64_t inv_s = ~shifted;
                const int run = inv_s ? __builtin_ctzll(inv_s) : (64 - r0);
                auto row = data + r0 * 128;
                auto a = broad + r0 * 8;
                vmul(row, row, a, run, 1, 1, 0, 16, 16, 1);
                vmul(row + 64, row + 64, a, run, 1, 1, 0, 16, 16, 1);
                if (r0 + run >= 64) {
                    break;
                }
                m &= ~(((1ULL << run) - 1ULL) << r0);
            }
#else
            // vbrcb expands a row factor into one 32-byte block.
            const int n_g8 = laneRows >> 3;
            for (int g = 0; g < n_g8; ++g) {
                if ((active >> (8*g)) & 1) {
                    auto row = data + g*8*128;
                    auto a = broad + g*8*8;
                    vmul(row,row,a,8,1,1,0,16,16,1);
                    vmul(row+64,row+64,a,8,1,1,0,16,16,1);
                }
            }
#endif
            pipe_barrier(PIPE_V);
            return;
        }
#endif
        vmul(
            data,
            data,
            broad,
            laneRows,
            1, 1, 0,
            16, 16, 1
        );

        vmul(
            data + 64,
            data + 64,
            broad,
            laneRows,
            1, 1, 0,
            16, 16, 1
        );

        pipe_barrier(PIPE_V);
    }

#if V80_MERGE_DUAL_SCALE
    // GPT Turn 23 #80-D paired BRC0 + BRC1 dual-slot row_scale (191232+4096 = 195328 <= 196608 B):
    // Shares ONE barrier after both vbrcb's and ONE barrier after both vmul sets!
    __aicore__ inline void row_scale_pair(
        __ubuf__ float *data0, __ubuf__ float *factor0, uint64_t active0,
        __ubuf__ float *data1, __ubuf__ float *factor1, uint64_t active1
    ) {
        static_assert(V15::UB::brc + 4096 <= V15::UB::limit, "Dual BRC0+BRC1 exceeds 192 KiB UB");
        if (active0 == 0 && active1 == 0) {
            return;
        }
        if (active0 == 0) {
            row_scale(data1, factor1, active1);
            return;
        }
        if (active1 == 0) {
            row_scale(data0, factor0, active0);
            return;
        }
        auto broad0 = fp(BRC);
        auto broad1 = fp(BRC + 2048);
        set_vector_mask(~uint64_t(0), ~uint64_t(0));
        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(broad0), reinterpret_cast<__ubuf__ uint32_t *>(factor0), 1, 8, 8);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(broad1), reinterpret_cast<__ubuf__ uint32_t *>(factor1), 1, 8, 8);
        pipe_barrier(PIPE_V);

        __set_mask(64);
        if (active0 != ~uint64_t(0)) {
            for (int g = 0; g < 8; ++g) {
                if ((active0 >> (8 * g)) & 1) {
                    auto row = data0 + g * 8 * 128;
                    auto a = broad0 + g * 8 * 8;
                    vmul(row, row, a, 8, 1, 1, 0, 16, 16, 1);
                    vmul(row + 64, row + 64, a, 8, 1, 1, 0, 16, 16, 1);
                }
            }
        } else {
            vmul(data0, data0, broad0, 64, 1, 1, 0, 16, 16, 1);
            vmul(data0 + 64, data0 + 64, broad0, 64, 1, 1, 0, 16, 16, 1);
        }
        if (active1 != ~uint64_t(0)) {
            for (int g = 0; g < 8; ++g) {
                if ((active1 >> (8 * g)) & 1) {
                    auto row = data1 + g * 8 * 128;
                    auto a = broad1 + g * 8 * 8;
                    vmul(row, row, a, 8, 1, 1, 0, 16, 16, 1);
                    vmul(row + 64, row + 64, a, 8, 1, 1, 0, 16, 16, 1);
                }
            }
        } else {
            vmul(data1, data1, broad1, 64, 1, 1, 0, 16, 16, 1);
            vmul(data1 + 64, data1 + 64, broad1, 64, 1, 1, 0, 16, 16, 1);
        }
        pipe_barrier(PIPE_V);
    }
#endif

    static constexpr int32_t kV102FtmpHalfOff = 8192;     // 16,384 B inside bank 2 (32B aligned, disjoint from [0..16384))
    static constexpr int32_t kV102SumRecsHalfOff = 9728;  // 19,456 B inside bank 2 (16 groups x 32 B = 512 B, 32B aligned)
    static_assert(kV102SumRecsHalfOff * 2 + 16 * 8 * 4 <= V15::UB::bankBytes,
                  "V102_FP32_SUM scratch must fit inside bank 2 upper half");

    __aicore__ inline void fp32_leaf_sum_to_rec(
        __ubuf__ float *dst_rec32,
        __ubuf__ INPUT_T *leaf_h,
        __ubuf__ float *ftmp
    ) {
        auto last = ftmp + 512;
        __set_mask(64);
        vconv_f162f32(ftmp, leaf_h, 8, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
        vadd(last, ftmp, ftmp + 64, 4, 1, 1, 1, 8, 16, 16);
        pipe_barrier(PIPE_V);
        vcadd(dst_rec32, last, 4, 1, 1, 8, false);
        set_vector_mask((uint64_t)-1, (uint64_t)-1);
    }

    template<bool OUT_LAYOUT_2D>
    __aicore__ inline void write_rows(
        int carryByte,
        int row,
        int32_t laneRows = 64
    ) {
        const int elems = laneRows * 128;
        set_vector_mask(
            ~uint64_t(0),
            ~uint64_t(0)
        );

        AscendC::LocalTensor<float> src(
            AscendC::TPosition::VECCALC,
            carryByte,
            elems
        );

        if (outputBias != 0.0f) {
            AscendC::Adds(src, src, outputBias, elems);
            pipe_barrier(PIPE_V);
            set_vector_mask(
                ~uint64_t(0),
                ~uint64_t(0)
            );
        }

        AscendC::LocalTensor<bfloat16_t> packed(
            AscendC::TPosition::VECCALC,
            PACK,
            elems
        );

        AscendC::Cast(
            packed,
            src,
            AscendC::RoundMode::CAST_RINT,
            elems
        );

        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);

        auto bits = reinterpret_cast<__ubuf__ half *>(
            uintptr_t(PACK)
        );

        if constexpr (OUT_LAYOUT_2D) {
            int head = row / q_seq_len;
            int token = row % q_seq_len;

            copy_ubuf_to_gm(
                dst + token * (head_num*128) + head * 128,
                bits,
                0,
                laneRows,
                8,
                0,
                (head_num-1)*8
            );
        } else {
            copy_ubuf_to_gm(
                dst + row * 128,
                bits,
                0,
                1,
                laneRows * 8,
                0,
                0
            );
        }

        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
    }

#if F4_MERGE_PREFETCH
    template<bool OUT_LAYOUT_2D>
    __aicore__ inline void write_rows_async(
        int carryByte,
        int packByte,
        int row,
        event_t ev,
        int32_t laneRows = 64
    ) {
        const int elems = laneRows * 128;
        set_vector_mask(
            ~uint64_t(0),
            ~uint64_t(0)
        );

        AscendC::LocalTensor<float> src(
            AscendC::TPosition::VECCALC,
            carryByte,
            elems
        );

        if (outputBias != 0.0f) {
            AscendC::Adds(src, src, outputBias, elems);
            pipe_barrier(PIPE_V);
            set_vector_mask(
                ~uint64_t(0),
                ~uint64_t(0)
            );
        }

        AscendC::LocalTensor<bfloat16_t> packed(
            AscendC::TPosition::VECCALC,
            packByte,
            elems
        );

        AscendC::Cast(
            packed,
            src,
            AscendC::RoundMode::CAST_RINT,
            elems
        );

        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);

        auto bits = hp(packByte);

        if constexpr (OUT_LAYOUT_2D) {
            int head = row / q_seq_len;
            int token = row % q_seq_len;

            copy_ubuf_to_gm(
                dst + token * (head_num*128) + head * 128,
                bits,
                0,
                laneRows,
                8,
                0,
                (head_num-1)*8
            );
        } else {
            copy_ubuf_to_gm(
                dst + row * 128,
                bits,
                0,
                1,
                laneRows * 8,
                0,
                0
            );
        }

        set_flag(PIPE_MTE3, PIPE_V, ev);
        set_flag(PIPE_MTE3, PIPE_MTE2, ev);
    }
#endif

    template<bool OUT_LAYOUT_2D>
    __aicore__ inline void merge_partial_round_info(
        int32_t r,
        const Address::FORWARD_SECTION_INFO &info
    ) {
        int lane = get_subblockid();

        auto temp = fp(TMP);

#if !V15_LIGHT_MERGE
        pipe_barrier(PIPE_ALL);
#endif

#if F4_MERGE_PREFETCH
        auto temp1 = fp(PACK + 32768);
        for (int base = 0; base < info.sectionNum; base += 2) {
#if V55_DEFER_PACK
            drain_deferred_pack();
#endif
            const int s0 = base;
            if (!(info.validMask & (1u << s0))) {
                continue;
            }
            const bool has_s1 = ((info.validMask & (1u << (base + 1))) != 0u);
            const int s1 = base + 1;

            const int carryByte0 = CARRY + (s0 & 1) * 32768;
            auto carry0 = fp(carryByte0);
            const int32_t lr0 = info.laneRows[s0];
            auto src0 =
                partial_o_gm
                + V15::partialFloat(q_seq_len, get_block_idx(), r, s0 / 2, aicCount)
                + (s0 & 1) * 16384
                + lane * (lr0 * 128);
            const int factor0 = ((r & 1) * 4 + s0) * 64;
            const bool first0 = info.isHeadSection[s0];

#if V80_MERGE_DUAL_SCALE
            // Single V->MTE2 fence covers BOTH src0 and src1 DMAs (temp and temp1 are both ready on PIPE_V).
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
            copy_gm_to_ubuf(first0 ? carry0 : temp, src0, 0, 1, lr0 * 16, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);

            int carryByte1 = CARRY;
            __ubuf__ float *carry1 = nullptr;
            int factor1 = 0;
            bool first1 = false;
            int32_t lr1 = 64;
            if (has_s1) {
                carryByte1 = CARRY + (s1 & 1) * 32768;
                carry1 = fp(carryByte1);
                lr1 = info.laneRows[s1];
                auto src1 =
                    partial_o_gm
                    + V15::partialFloat(q_seq_len, get_block_idx(), r, s1 / 2, aicCount)
                    + (s1 & 1) * 16384
                    + lane * (lr1 * 128);
                factor1 = ((r & 1) * 4 + s1) * 64;
                first1 = info.isHeadSection[s1];
                copy_gm_to_ubuf(first1 ? carry1 : temp1, src1, 0, 1, lr1 * 16, 0, 0);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
            }

            // Hide BOTH carry0 and carry1 row_scale (paired BRC0+BRC1!) behind the 64 KiB GM->UB DMA latency!
            if (has_s1 && !first0 && !first1 && lr0 == 64 && lr1 == 64) {
                row_scale_pair(
                    carry0, fp(ALPHA) + factor0, alphaRows[factor0 / 64],
                    carry1, fp(ALPHA) + factor1, alphaRows[factor1 / 64]
                );
            } else {
                if (!first0) {
                    row_scale(carry0, fp(ALPHA) + factor0, alphaRows[factor0 / 64], lr0);
                }
                if (has_s1 && !first1) {
                    row_scale(carry1, fp(ALPHA) + factor1, alphaRows[factor1 / 64], lr1);
                }
            }

            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
            const bool tail0 = info.isTailSection[s0];
            const bool tail1 = has_s1 && info.isTailSection[s1];
            bool mte3_0 = false;
            bool mte3_1 = false;
            if (has_s1 && !tail0 && !tail1) {
                if (!first0) {
                    __set_mask(64);
                    vadd(carry0, carry0, temp, lr0 * 2, 1, 1, 1, 8, 8, 8);
                }
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
                if (!first1) {
                    __set_mask(64);
                    vadd(carry1, carry1, temp1, lr1 * 2, 1, 1, 1, 8, 8, 8);
                }
                if (!first0 || !first1) {
                    pipe_barrier(PIPE_V);
                }
            } else {
                if (!first0) {
                    __set_mask(64);
                    vadd(carry0, carry0, temp, lr0 * 2, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                }
                if (tail0) {
                    row_scale(carry0, fp(INV) + factor0, ~uint64_t(0), lr0);
                    write_rows_async<OUT_LAYOUT_2D>(carryByte0, PACK, info.rowmaxOffset[s0], EVENT_ID6, lr0);
                    mte3_0 = true;
                }
                if (has_s1) {
                    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
                    if (!first1) {
                        __set_mask(64);
                        vadd(carry1, carry1, temp1, lr1 * 2, 1, 1, 1, 8, 8, 8);
                        pipe_barrier(PIPE_V);
                    }
                    if (tail1) {
                        row_scale(carry1, fp(INV) + factor1, ~uint64_t(0), lr1);
                        write_rows_async<OUT_LAYOUT_2D>(carryByte1, PACK + 16384, info.rowmaxOffset[s1], EVENT_ID7, lr1);
                        mte3_1 = true;
                    }
                }
            }
#else
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
            copy_gm_to_ubuf(first0 ? carry0 : temp, src0, 0, 1, lr0 * 16, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);

            int carryByte1 = CARRY;
            __ubuf__ float *carry1 = nullptr;
            int factor1 = 0;
            bool first1 = false;
            int32_t lr1 = 64;
            if (has_s1) {
                carryByte1 = CARRY + (s1 & 1) * 32768;
                carry1 = fp(carryByte1);
                lr1 = info.laneRows[s1];
                auto src1 =
                    partial_o_gm
                    + V15::partialFloat(q_seq_len, get_block_idx(), r, s1 / 2, aicCount)
                    + (s1 & 1) * 16384
                    + lane * (lr1 * 128);
                factor1 = ((r & 1) * 4 + s1) * 64;
                first1 = info.isHeadSection[s1];

#if !V123_MERGE_ONE_RELEASE
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
#endif
                copy_gm_to_ubuf(first1 ? carry1 : temp1, src1, 0, 1, lr1 * 16, 0, 0);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
            }

            if (!first0) {
#if T9_SKIPO
                row_scale(carry0, fp(ALPHA) + factor0, alphaRows[factor0 / 64], lr0);
#else
                row_scale(carry0, fp(ALPHA) + factor0, ~uint64_t(0), lr0);
#endif
            }
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
            if (!first0) {
                __set_mask(64);
                vadd(carry0, carry0, temp, lr0 * 2, 1, 1, 1, 8, 8, 8);
#if V127_MERGE_FLOW
                if (info.isTailSection[s0] || !has_s1 || first1) {
                    pipe_barrier(PIPE_V);
                }
#else
                pipe_barrier(PIPE_V);
#endif
            }
            bool mte3_0 = false;
            if (info.isTailSection[s0]) {
                row_scale(carry0, fp(INV) + factor0, ~uint64_t(0), lr0);
                write_rows_async<OUT_LAYOUT_2D>(carryByte0, PACK, info.rowmaxOffset[s0], EVENT_ID6, lr0);
                mte3_0 = true;
            }

            bool mte3_1 = false;
            if (has_s1) {
                if (!first1) {
#if T9_SKIPO
                    row_scale(carry1, fp(ALPHA) + factor1, alphaRows[factor1 / 64], lr1);
#else
                    row_scale(carry1, fp(ALPHA) + factor1, ~uint64_t(0), lr1);
#endif
                }
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
                if (!first1) {
                    __set_mask(64);
                    vadd(carry1, carry1, temp1, lr1 * 2, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                }
                if (info.isTailSection[s1]) {
                    row_scale(carry1, fp(INV) + factor1, ~uint64_t(0), lr1);
                    write_rows_async<OUT_LAYOUT_2D>(carryByte1, PACK + 16384, info.rowmaxOffset[s1], EVENT_ID7, lr1);
                    mte3_1 = true;
                }
            }
#endif

#if V55_DEFER_PACK
            if (mte3_0) {
                pending_pack_6_ = true;
#ifdef V55_DEBUG_COUNTERS
                v55_debug_on_defer_pack();
#endif
            }
            if (mte3_1) {
                pending_pack_7_ = true;
#ifdef V55_DEBUG_COUNTERS
                v55_debug_on_defer_pack();
#endif
            }
#else
            if (mte3_0) {
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
                wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);
            }
            if (mte3_1) {
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
                wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            }
#endif
        }
#else
        for (
            int slot = 0;
            slot < info.sectionNum;
            ++slot
        ) {
            if (!(info.validMask & (1u << slot))) {
                continue;
            }
            int carryByte =
                CARRY + (slot % V15::height) * 32768;

            auto carry = fp(carryByte);

            const int32_t lr = info.laneRows[slot];
            auto source =
                partial_o_gm
                + V15::partialFloat(q_seq_len, get_block_idx(), r, slot / V15::height, aicCount)
                + (slot % V15::height) * 16384
                + lane * (lr * 128);

            int factor =
                ((r & 1) * V15::slots + slot) * 64;

            bool first = info.isHeadSection[slot];
#if T13_RING
            if (first && passMode==2) {
                transfer_carry(carry,info.rowmaxOffset[slot],false);
                first=false;
            }
#endif

            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);

            copy_gm_to_ubuf(
                first ? carry : temp,
                source,
                0,
                1,
                lr * 16,
                0,
                0
            );

            if (!first) {
#if T9_SKIPO
                row_scale(carry,fp(ALPHA)+factor,alphaRows[factor/64],lr);
#else
                row_scale(carry,fp(ALPHA)+factor,~uint64_t(0),lr);
#endif
            }

            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);

            if (!first) {
                __set_mask(64);

                vadd(
                    carry,
                    carry,
                    temp,
                    lr * 2,
                    1, 1, 1,
                    8, 8, 8
                );

                pipe_barrier(PIPE_V);
            }

            if (info.isTailSection[slot]) {
#if T13_RING
                if (passMode==1) {
                    transfer_carry(carry,info.rowmaxOffset[slot],true);
                    continue;
                }
#endif
                row_scale(
                    carry,
                    fp(INV) + factor,
                    ~uint64_t(0),
                    lr
                );

                write_rows<OUT_LAYOUT_2D>(
                    carryByte,
                    info.rowmaxOffset[slot],
                    lr
                );
            }
        }
#endif

#if !V15_LIGHT_MERGE
        pipe_barrier(PIPE_ALL);
#endif

        set_vector_mask(
            ~uint64_t(0),
            ~uint64_t(0)
        );
    }

    template<bool OUT_LAYOUT_2D>
    __aicore__ inline void merge_partial_round(
        int32_t r
    ) {
        if (!address.is_running(r)) {
            return;
        }
        Address::FORWARD_SECTION_INFO info;
        address.get_section_info(r, info);
        merge_partial_round_info<OUT_LAYOUT_2D>(r, info);
    }

public:
    template<bool OUT_LAYOUT_2D>
    __aicore__ inline void Run() {
        if (!address.core_active()) {
#if V73_HIT_PROBE
            emit_hit_probe();
#endif
            return;
        }
        set_atomic_none();
        set_mask_norm();

        set_vector_mask(
            ~uint64_t(0),
            ~uint64_t(0)
        );

#if F2_ALPHA_GATHER && !T9_SKIPO && (V15_ROWS == 4)
        // One-time initialization of 64-entry byte-offset table at UB+0 [0,256).
        // Inactive when T9_SKIPO=1 (which performs uint64 word-compaction + live-row masking).
        {
            auto gatherOffs = up(ALPHA_GATHER_OFF);
            for (int j = 0; j < 64; ++j) {
                gatherOffs[j] = static_cast<uint32_t>(((j / 4) * 16 + (j % 4)) * sizeof(INPUT_T));
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID4);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID4);
        }
#endif
#if V130_GATHER_SREC
        // Weapon #130/#131: One-time init of 64-entry FP32 srec->sum32 (and half diff->alphaTmp) Gather byte offsets.
        {
            auto srecOffs = up(ALPHA_GATHER_OFF);
            for (int j = 0; j < 64; ++j) {
                srecOffs[j] = static_cast<uint32_t>(((j >> 2) * 8 + (j & 3)) * sizeof(float));
            }
#if V131_GATHER_ALPHA
            auto alphaOffs = up(V131_ALPHA_GATHER_OFF);
            for (int j = 0; j < 64; ++j) {
                alphaOffs[j] = static_cast<uint32_t>(((j >> 2) * 16 + (j & 3)) * sizeof(INPUT_T));
            }
#endif
            set_flag(PIPE_S, PIPE_V, EVENT_ID4);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID4);
        }
#endif

        UB_FOR_SHORT_LEN_ATTN_SCORE buffers{};

        allocate_ubuf_for_short_seq_attn_score(
            &buffers
        );

#if T14_INIT_ONCE || V127_ONES_ONCE
#if T14_INIT_ONCE
        // One-time zero-init of maxJ (keeps unused lanes [4..15] zero) & lj; live lanes
        // are completely overwritten every section by vcmax/vcadd before being read.
        vector_dup(buffers.maxJVectorUbAddr, 0, 2, 1, 1, 8, 1);
        vector_dup(buffers.ljVectorUbAddr, 0, 1, 1, 1, 8, 1);
#endif
#if V127_ONES_ONCE
        __set_mask(64);
        vector_dup(buffers.buf_for_record_rowmax_fp32, outputScale, 1, 1, 1, 8, 1);
        set_vector_mask(~uint64_t(0), ~uint64_t(0));
#endif
        pipe_barrier(PIPE_V);
#endif

        const int rounds = address.get_total_round();

#if V21_SPLIT_READY
#if V80_HOIST_SEC_RING
        Address::FORWARD_SECTION_INFO v80_sec_ring[2];
        bool v80_sec_run[2] = {false, false};
#endif
        for (int r = 0; r < rounds + 2; ++r) {
            if (r >= 2) {
                const int old = r - 2;
                const int oslot = old & 1;
                wait_flag_dev(static_cast<int>(V21_PARTIAL_READY_BASE) + oslot);
#if V80_HOIST_SEC_RING
                if (v80_sec_run[oslot]) {
                    merge_partial_round_info<OUT_LAYOUT_2D>(old, v80_sec_ring[oslot]);
                }
#else
                merge_partial_round<OUT_LAYOUT_2D>(old);
#endif
#if V25_R8_DMA > 0
                if (r < rounds) {
#if V25_R8_MERGE_PIPE_ALL
                    pipe_barrier(PIPE_ALL);
#else
                    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
                    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
#endif
                }
#endif
            }

            if (r < rounds) {
                const int sslot = r & 1;
                const uint64_t ack_flag = V21_PROB_READY_BASE + static_cast<uint64_t>(sslot);
#if V80_HOIST_SEC_RING
                const bool cur_run = address.is_running(r);
                v80_sec_run[sslot] = cur_run;
                if (cur_run) {
                    address.get_section_info(r, v80_sec_ring[sslot]);
                }
                wait_flag_dev(static_cast<int>(V21_SCORE_READY_BASE) + sslot);

                bool acked = false;
                if (cur_run) {
                    const Address::FORWARD_SECTION_INFO &section = v80_sec_ring[sslot];
#else
                wait_flag_dev(static_cast<int>(V21_SCORE_READY_BASE) + sslot);

                bool acked = false;
                if (address.is_running(r)) {
                    Address::FORWARD_SECTION_INFO section;
                    address.get_section_info(r, section);
#endif
#if V37_P0_HALF_READY
                    const bool emit_half = address.can_half_ready(r, rounds);
                    const uint64_t head_flag = V37_P_HEAD_READY_BASE + static_cast<uint64_t>(sslot);
#ifdef V24_DEBUG_TICKET_ASSERT
                    assert(!emit_half || (section.sectionNum == 2 && section.sectionBlockNums[0] == V15::kx && section.sectionBlockNums[1] == V15::kx));
#endif
#else
                    const bool emit_half = false;
                    const uint64_t head_flag = ack_flag;
#endif

                    const bool can_join =
                        (V55_CONT_SLOT != 0) &&
                        !V25_R8_DMA &&
                        !T13_RING &&
                        section.sectionNum == 2 &&
                        section.validMask == 3u &&
                        section.lastValid == 1 &&
                        section.sectionBlockNums[0] == V15::kx &&
                        section.sectionBlockNums[1] == V15::kx &&
                        section.laneRows[0] == 64 &&
                        section.laneRows[1] == 64 &&
                        !section.maskTail[0] &&
                        !section.maskTail[1] &&
                        !section.isTailSection[0] &&
                        !section.isTailSection[1] &&
                        !emit_half;
#ifdef V55_DEBUG_COUNTERS
                    if (can_join) {
                        v55_debug_on_cont_slot_join();
                    }
#endif
                    for (int slot = 0; slot < section.sectionNum; ++slot) {
                        if (!(section.validMask & (1u << slot))) {
                            continue;
                        }
                        int factor = ((r & 1) * V15::slots + slot) * 64;
                        bool start = section.isHeadSection[slot];
                        const bool slot_is_last = (slot == section.lastValid);
                        const bool slot_emit_head = emit_half && (slot == 0);
                        const bool slot_ack = slot_is_last || slot_emit_head;
                        const uint64_t slot_flag = slot_emit_head ? head_flag : ack_flag;
#ifdef V37_DEBUG_COUNTERS
                        if (slot_emit_head && get_subblockid() == 0) {
                            v37_debug_on_half_emit();
                        }
#endif
                        const bool c_init = (!can_join) || (slot == 0);
                        const bool c_drain = (!can_join) || (slot == 1);
                        const int32_t v61_next_rot_off =
                            (V61_ROTATE_GROUPS != 0 && !T13_NZ)
                                ? (((3 * static_cast<int>(get_block_idx())) & 15) * 128 * 4)
                                : 0;
                        const int32_t c_next_off = (can_join && slot == 0) ? (section.sectionBlockOffset[1] + v61_next_rot_off) : -1;
                        const int32_t c_start_bank = (can_join && slot == 1) ? 1 : 0;
                        const bool c_prefetched = (can_join && slot == 1);
                        attention_score_short_double_line_one(
                            slot,
                            section.sectionNum,
                            0,
                            section.sectionBlockNums[slot],
                            0,
                            section.laneRows[slot],
                            section.sectionBlockOffset[slot],
                            start,
                            section.isTailSection[slot],
                            section.maskTail[slot],
                            factor,
                            attn_score_gm + section.attentionScoreOffset,
                            nullptr,
                            buffers,
                            false,
                            slot_ack,
                            slot_flag,
                            c_init,
                            c_drain,
                            c_next_off,
                            c_start_bank,
                            c_prefetched
                        );

                        if (section.isTailSection[slot]) {
                            auto ones = buffers.buf_for_record_rowmax_fp32;
                            __set_mask(section.laneRows[slot]);
#if !V127_ONES_ONCE
                            vector_dup(ones, outputScale, 1, 1, 1, 8, 1);
                            pipe_barrier(PIPE_V);
#endif
                            vdiv(fp(INV) + factor, ones, buffers.ljVectorUbAddr_fp32, 1, 1, 1, 1, 8, 8, 8);
                            pipe_barrier(PIPE_V);
                            set_vector_mask(~uint64_t(0), ~uint64_t(0));
                        }
                    }
                    acked = (section.validMask != 0u);
                }

#if F4_EARLY_ACK
                if (!acked) {
                    ffts_cross_core_sync(PIPE_MTE3, 1ULL | (2ULL << 4) | (ack_flag << 8));
                }
#else
                (void)acked;
                ffts_cross_core_sync(PIPE_MTE3, 1ULL | (2ULL << 4) | (ack_flag << 8));
#endif
            }
        }
#else
        constexpr uint64_t ack =
            1ULL
            | (2ULL << 4)
            | (AIV2AICFLAGID << 8);

        for (int r = 0; r < rounds; ++r) {
            wait_flag_dev(AIC2AIVFLAGID);

            if (r >= 2) {
                merge_partial_round<OUT_LAYOUT_2D>(
                    r - 2
                );
#if V25_R8_DMA > 0
#if V25_R8_MERGE_PIPE_ALL
                pipe_barrier(PIPE_ALL);
#else
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
#endif
#endif
            }

            bool acked = false;
            if (address.is_running(r)) {
                Address::FORWARD_SECTION_INFO section;

                address.get_section_info(r, section);

                for (
                    int slot = 0;
                    slot < section.sectionNum;
                    ++slot
                ) {
                    if (!(section.validMask & (1u << slot))) {
                        continue;
                    }
                    int factor =
                        ((r & 1) * V15::slots + slot) * 64;

                    bool start = section.isHeadSection[slot];
#if T13_RING
                    if (start && passMode==2) {
                        restore_stats(buffers,slot,section.rowmaxOffset[slot]);
                        start=false;
                    }
#endif
                    attention_score_short_double_line_one(
                        slot,
                        section.sectionNum,
                        0,
                        section.sectionBlockNums[slot],
                        0,
                        section.laneRows[slot],
                        section.sectionBlockOffset[slot],
                        start,
                        section.isTailSection[slot],
                        section.maskTail[slot],
                        factor,
                        attn_score_gm
                            + section.attentionScoreOffset,
                        nullptr,
                        buffers,
                        false,
                        (slot == section.lastValid),
                        AIV2AICFLAGID
                    );

                    if (section.isTailSection[slot]) {
#if T13_RING
                        if (passMode==1) {
                            save_stats(buffers,section.rowmaxOffset[slot]);
                            continue;
                        }
#endif
                        auto ones =
                            buffers.buf_for_record_rowmax_fp32;

                        __set_mask(section.laneRows[slot]);

                        vector_dup(
                            ones,
                            outputScale,
                            1,
                            1, 1,
                            8, 1
                        );

                        pipe_barrier(PIPE_V);

#if T13_COND_RESCALE
                        // Empty rows have zero numerator. Guard 0/0 only at finalization.
                        auto denom = buffers.ljVectorUbAddr_fp32;
                        vector_dup(fp(INV)+factor,1.e-20f,1,1,1,8,1);
                        pipe_barrier(PIPE_V);
                        vmax(denom,denom,fp(INV)+factor,1,1,1,1,8,8,8);
                        pipe_barrier(PIPE_V);
#endif
                        vdiv(
                            fp(INV) + factor,
                            ones,
                            buffers.ljVectorUbAddr_fp32,
                            1,
                            1, 1, 1,
                            8, 8, 8
                        );

                        pipe_barrier(PIPE_V);

                        set_vector_mask(
                            ~uint64_t(0),
                            ~uint64_t(0)
                        );
                    }
                }
                acked = (section.sectionNum > 0);
            }

#if F4_EARLY_ACK
            if (!acked) {
                ffts_cross_core_sync(PIPE_MTE3, ack);
            }
#else
            (void)acked;
            ffts_cross_core_sync(PIPE_MTE3, ack);
#endif
        }

        wait_flag_dev(AIC2AIVFLAGID);

        if (rounds >= 2) {
            merge_partial_round<OUT_LAYOUT_2D>(
                rounds - 2
            );
        }

        merge_partial_round<OUT_LAYOUT_2D>(
            rounds - 1
        );
#endif

#if V55_DEFER_PACK
        drain_deferred_pack();
#endif
#if V73_HIT_PROBE
        emit_hit_probe();
#endif
        pipe_barrier(PIPE_ALL);
    }

private:
#if V73_HIT_PROBE
    __gm__ float *hit_probe_gm = nullptr;
    int32_t v73_local_hits = 0;
    int32_t v90_short_hits = 0;
    int32_t fallback_hits = 0;

    __aicore__ inline void emit_hit_probe() {
        if (hit_probe_gm == nullptr) {
            return;
        }
        const int32_t v_id = static_cast<int32_t>(get_block_idx() * 2 + get_subblockid());
        pipe_barrier(PIPE_ALL);
        __ubuf__ float *dst = fp(V15::UB::ones);
        __set_mask(8);
        vector_dup(dst, 0.0f, 1, 1, 1, 8, 1);
        set_flag(PIPE_V, PIPE_S, EVENT_ID6);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
        dst[0] = static_cast<float>(v73_local_hits);
        dst[1] = static_cast<float>(v90_short_hits);
        dst[2] = static_cast<float>(fallback_hits);
        dst[3] = static_cast<float>(v73_local_hits + v90_short_hits + fallback_hits);
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID6);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID6);
        copy_ubuf_to_gm(hit_probe_gm + v_id * 8, dst, 0, 1, 1, 0, 0);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
        set_vector_mask(~uint64_t(0), ~uint64_t(0));
    }
#endif
#if V55_DEFER_PACK
    bool pending_pack_6_ = false;
    bool pending_pack_7_ = false;
#endif
    __gm__ INPUT_T* __restrict__ attn_mask_gm;
    __gm__ WORKSPACE_T* __restrict__ attn_score_gm;
    // int32_t seq_len;
    int32_t q_seq_len;
    int32_t k_seq_len;
    int32_t head_num;
    int32_t batch_num;
    int32_t y_cube_num_per_line;
    int32_t qk_triangle;
    int32_t V_num;
    int32_t softSyncTimesCount = 0;
    bool use_soft_sync = false;
    bool isHighPrecision = true;
    int32_t maskSeqLength;
    static constexpr int rowPerTime = V15::rows;
    float SCALE;
    // INPUT_T SCALE;
    INPUT_T FP16_SMALL_NUM =
        static_cast<INPUT_T>(0x1p-24f);
    static constexpr int block_per_core = 2 * V15::kx;
    int32_t ky = 2;
    int32_t SIZE_FP32 = 4;
    int32_t SIZE_FP16 = 2;
    int32_t BLOCK_NUM_8 = 8;
    int32_t BYTES_PER_BLOCK = 32;
    int32_t data_num_per_blk = BYTES_PER_BLOCK / SIZE_FP16;
    int32_t windowLen;

    // 注入寻址模块
    Address::AddressMappingVectorForwardOnline address;
};

template <typename INPUT_T, bool IF_BF16, typename WORKSPACE_T> __aicore__ __inline__ void VectorForward<INPUT_T,
    IF_BF16, WORKSPACE_T>
::allocate_ubuf_for_short_seq_attn_score(UB_FOR_SHORT_LEN_ATTN_SCORE * ub_attn_score)
{

    static_assert(V15::kx * V15::rows * 128 <= 16384);
    auto &u = *ub_attn_score;
#if T13_COND_RESCALE
    __set_mask(4);
    vector_dup(hp(V15::UB::gapLimit), INPUT_T(2.5f),1,1,1,8,1);
    pipe_barrier(PIPE_V);
    __set_mask(128);
#endif
    u.buf_for_cacl_rowmax_fp16 = hp(V15::UB::fold);
    u.buf_for_cacl_final_rowmax_fp16 = hp(V15::UB::fold);
    u.buf_for_record_rowmax_fp32 = fp(V15::UB::ones);
    u.cur_buf_for_vbrcb_rowmax_fp32 = fp(V15::UB::ones);
    u.buf_for_vbrcb_rowmax_fp16 = hp(V15::UB::broadcast);
    u.buf_for_load_attn_score_fp16 = hp(V15::UB::raw);
    for (int b=0;b<V15::banks;++b) {
        u.pp_buf_for_attn_score_fp16[b] = hp(V15::UB::raw+b*V15::UB::bankStride);
    }
    u.maxJVectorUbAddr = hp(V15::UB::peak);
    u.lastMaxJVectorUbAddr = hp(V15::UB::prev);
    u.subMaxValueResultVectorUbAddr = hp(V15::UB::diff);
    u.ljVectorUbAddr = hp(V15::UB::sum);
    u.ljVectorUbAddr_fp32 = fp(V15::UB::sum32);
    u.lastLjVectorUbAddr = fp(V15::UB::oldSum);
}

template <typename INPUT_T, bool IF_BF16, typename WORKSPACE_T> __aicore__ __inline__ void VectorForward<INPUT_T,
    IF_BF16, WORKSPACE_T>::allocate_ubuf_for_norm (UB_FOR_NORMALIZE *ub_norm)
{
    int32_t offset = 512;

    int32_t sizeof_buf_for_load_O_fp32 = MAX_LENG_PER_UB_PROC * 4 * 2;  // ~ 64k        // 8192个FP32 + ping-pong
    int32_t sizeof_buf_for_load_rowsum_fp32 = MAX_LENG_PER_UB_PROC / HEAD_DIM * 4 * 2;      // ~0.5K 128个O对应1个rowsum
    int32_t sizeof_buf_for_brcb_rowsum_fp32 = MAX_LENG_PER_UB_PROC / HEAD_DIM * 2 * 4  * (32 / 4) ;   // 展开成32字节对齐

    ub_norm -> buf_for_load_O_fp32 = reinterpret_cast<__ubuf__ float *>((uintptr_t)offset);
    offset += sizeof_buf_for_load_O_fp32;

    ub_norm -> buf_for_load_rowsum_fp32 = reinterpret_cast<__ubuf__ float *>((uintptr_t)offset);
    offset += sizeof_buf_for_load_rowsum_fp32;

    ub_norm -> buf_for_brcb_rowsum_fp32 = reinterpret_cast<__ubuf__ float *>((uintptr_t)offset);
    offset += sizeof_buf_for_brcb_rowsum_fp32;

    ub_norm -> o_ping_pong_interval = MAX_LENG_PER_UB_PROC;
    ub_norm -> rowsum_ping_pong_interval = MAX_LENG_PER_UB_PROC / HEAD_DIM;
    ub_norm -> rowsum_brcb_ping_pong_interval = ub_norm -> rowsum_ping_pong_interval * (32 /4);
}

/**
UB每次处理信号的长度
三角阵拼接后，即使按左右两个section计算，也按最长的预留空间
**/
template <typename INPUT_T, bool IF_BF16, typename WORKSPACE_T> __aicore__ inline void VectorForward<INPUT_T,
                                                   IF_BF16, WORKSPACE_T>::get_sub_seq_length_per_proc(int32_t k_seq_len,
                                                   int32_t block_num_per_full_line,
                                                   int32_t *sub_seq_length_per_proc) {

    // 分两个section处理，不会总是2的幂；求max时用折半的方法，就不行
    *sub_seq_length_per_proc = k_seq_len > MAX_LENG_PER_UB_PROC * 1 ? MAX_LENG_PER_UB_PROC: k_seq_len;

    // 序列小于MAX_LENG_PER_UB_PROC, 需要减半以支持ping-pong
    if (*sub_seq_length_per_proc < MAX_LENG_PER_UB_PROC && block_num_per_full_line > 1)
    {
        *sub_seq_length_per_proc = *sub_seq_length_per_proc / 2;   // (256)
    }
}


/***
非2的幂次长度，为了折半求vmax，需要进行padding
*/
template <typename INPUT_T, bool IF_BF16, typename WORKSPACE_T> __aicore__ __inline__ void VectorForward<INPUT_T,
    IF_BF16, WORKSPACE_T>::get_padding_info_for_row_max(int32_t total_block_num,   // 当前总共需要处理的block数量
                                                    int32_t *padding_block_num)
{
    auto tail_num = total_block_num % BLOCK_NUM_FOR_VMAX;  // 满足最大长度倍数的部分不需要padding

    if (tail_num == 0)
    {
        *padding_block_num = 0;
        return;
    }

    int32_t total_block = 2;

    while (total_block < BLOCK_NUM_FOR_VMAX) {
        if (tail_num <= total_block) {
            break;
        }
        total_block *= 2;
    }

    *padding_block_num = total_block - tail_num;
}

template <typename INPUT_T, bool IF_BF16, typename WORKSPACE_T> __aicore__ __inline__ void VectorForward<INPUT_T,
    IF_BF16, WORKSPACE_T>::padding_for_row_max_or_rowsum(int32_t total_block_num,
    int32_t padding_block_num, int32_t ping_pong_flag, int32_t paddingType,
    __ubuf__ float * pp_buf_for_attn_score_fp16[]
                                           )
{
    if (padding_block_num == 0) {
        return;
    }

    auto tail_num = total_block_num % MAX_BLOCK_PER_ONE_PROC;
    __ubuf__ float *cur_buf_for_attn_score  = pp_buf_for_attn_score_fp16[ping_pong_flag];

    if (paddingType == 0)
        vector_dup(cur_buf_for_attn_score + tail_num * BASE_BLOCK_SIDE_LEN * rowPerTime,
        float(PADDING_FOR_MAX), padding_block_num * rowPerTime * 2, 1, 1, 8, 8);
    else
        vector_dup(cur_buf_for_attn_score + tail_num * BASE_BLOCK_SIDE_LEN * rowPerTime,
        float(0), padding_block_num * rowPerTime * 2, 1, 1, 8, 8);

    pipe_barrier(PIPE_V);
}

template <typename INPUT_T, bool IF_BF16, typename WORKSPACE_T> __aicore__ __inline__ void VectorForward<INPUT_T,
    IF_BF16, WORKSPACE_T>::padding_for_row_max_or_rowsum2(int32_t total_block_num,
    int32_t padding_block_num, int32_t ping_pong_flag, int32_t paddingType,
    __ubuf__ INPUT_T * pp_buf_for_attn_score_fp16[])
{
    if (padding_block_num == 0) {
        return;
    }

    auto tail_num = total_block_num % MAX_BLOCK_PER_ONE_PROC;
    __ubuf__ INPUT_T *cur_buf_for_attn_score  = pp_buf_for_attn_score_fp16[ping_pong_flag];

    if (paddingType == 0)
        vector_dup(cur_buf_for_attn_score + tail_num * BASE_BLOCK_SIDE_LEN * rowPerTime,
        INPUT_T(PADDING_FOR_MAX2), padding_block_num * rowPerTime, 1, 1, 8, 8);
    else
        vector_dup(cur_buf_for_attn_score + tail_num * BASE_BLOCK_SIDE_LEN * rowPerTime,
        INPUT_T(0), padding_block_num * rowPerTime, 1, 1, 8, 8);

    pipe_barrier(PIPE_V);
}

template <typename INPUT_T, bool IF_BF16, typename WORKSPACE_T> __aicore__ __inline__ void VectorForward<INPUT_T,
    IF_BF16, WORKSPACE_T>
::cacl_max(__ubuf__ INPUT_T * buf_for_cacl, int32_t _block_num)
{
    // Tag：cur_block_num实际含义是次数，表面对折cur_block_num次后为2个block长度，即2 * 128
    auto cur_block_num = _block_num;


    while (cur_block_num > 1)
    {
        vmax(buf_for_cacl, buf_for_cacl, buf_for_cacl + BASE_BLOCK_SIDE_LEN * cur_block_num * rowPerTime,
            BASE_BLOCK_SIDE_LEN * cur_block_num * rowPerTime / BLOCK_NUM_8 / data_num_per_blk,
            1, 1, 1, 8, 8, 8);  // ~~ fp32
        pipe_barrier(PIPE_V);

        cur_block_num = cur_block_num / 2;
    }

    vmax(buf_for_cacl, buf_for_cacl, buf_for_cacl + BASE_BLOCK_SIDE_LEN * rowPerTime,
        BASE_BLOCK_SIDE_LEN * 1 * rowPerTime / BLOCK_NUM_8 / data_num_per_blk,
        1, 1, 1, 8, 8, 8);  // ~~ fp32
    pipe_barrier(PIPE_V);
}


// modi
/**
* 64个基本块以下求max
*/
template <typename INPUT_T, bool IF_BF16, typename WORKSPACE_T> __aicore__ __inline__ void VectorForward<INPUT_T,
    IF_BF16, WORKSPACE_T>
::process_cacl_max(int32_t basic_block_num,
                                            int32_t padding_block_num,
                                            bool pp_first_section,
                                            __ubuf__ INPUT_T * cur_buf_for_attn_score,
                                            __ubuf__ INPUT_T * cur_buf_for_rowmax,
                                            __ubuf__ INPUT_T * buf_for_cacl_final_rowmax_fp16
                                            )
{
    // vmax:2k;  1k, 1k -->1k;  512, 512; ... ;64个数-->vcmax
    // vadd:                                            vcadd
#if V23_KX32_FAST
    if (basic_block_num == 32 && padding_block_num == 0) {
        constexpr int step = BASE_BLOCK_SIDE_LEN * rowPerTime;
        vmax(cur_buf_for_rowmax, cur_buf_for_attn_score, cur_buf_for_attn_score + 16 * step, 16 * rowPerTime, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmax(cur_buf_for_rowmax, cur_buf_for_rowmax, cur_buf_for_rowmax + 8 * step, 8 * rowPerTime, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmax(cur_buf_for_rowmax, cur_buf_for_rowmax, cur_buf_for_rowmax + 4 * step, 4 * rowPerTime, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmax(cur_buf_for_rowmax, cur_buf_for_rowmax, cur_buf_for_rowmax + 2 * step, 2 * rowPerTime, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmax(cur_buf_for_rowmax, cur_buf_for_rowmax, cur_buf_for_rowmax + 1 * step, 1 * rowPerTime, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        return;
    }
#endif
    int32_t all_block_num = basic_block_num + padding_block_num;
    int32_t tail_block_num = all_block_num % 16;
    int32_t done_block_num = all_block_num / 16 * 16;
    bool from_buf_for_attn_score = false;

    if (all_block_num == 64)  // 写死就好
    {   // 64 blk to 32 blk
        vmax(cur_buf_for_rowmax,
             cur_buf_for_attn_score,
             cur_buf_for_attn_score + BASE_BLOCK_SIDE_LEN * 32,
            32 * BASE_BLOCK_SIDE_LEN/ BLOCK_NUM_8 / data_num_per_blk,  // repeat
            1, 1, 1, 8, 8, 8);

        pipe_barrier(PIPE_V);
        cacl_max(cur_buf_for_rowmax, 16);
    }
    else if (all_block_num >= 48)  // 48(0)\50(2)\52(4)\56(8)
    {   // first 32 blk to 16 blk
        vmax(cur_buf_for_rowmax,
             cur_buf_for_attn_score,
             cur_buf_for_attn_score + BASE_BLOCK_SIDE_LEN * 16,
            16 * BASE_BLOCK_SIDE_LEN/ BLOCK_NUM_8 / data_num_per_blk, // repeat
            1, 1, 1, 8, 8, 8);  // ~~ fp32
        pipe_barrier(PIPE_V);

        // blks between 32 and 48 compare with the previous 16 blk
        vmax(cur_buf_for_rowmax,
             cur_buf_for_rowmax,
             cur_buf_for_attn_score + BASE_BLOCK_SIDE_LEN * 32,
            16 * BASE_BLOCK_SIDE_LEN/ BLOCK_NUM_8 / data_num_per_blk,
            1, 1, 1, 8, 8, 8);      // ~~ fp32
        pipe_barrier(PIPE_V);

        // comparing the last 8 blks with previous 16 blk
        vmax(cur_buf_for_rowmax,
             cur_buf_for_rowmax,
             cur_buf_for_rowmax + BASE_BLOCK_SIDE_LEN * 8,
            8 * BASE_BLOCK_SIDE_LEN/ BLOCK_NUM_8 / data_num_per_blk,
            1, 1, 1, 8, 8, 8);           // ~~ fp32
        pipe_barrier(PIPE_V);

        cacl_max(cur_buf_for_rowmax, 4);
    }
    else if (all_block_num >= 32)  // 32(0)\34(2)\36(4)\40(8)
    {
        // 32 blk to 16 blk
        vmax(cur_buf_for_rowmax,
             cur_buf_for_attn_score,
             cur_buf_for_attn_score + BASE_BLOCK_SIDE_LEN * 16 * rowPerTime,
            BASE_BLOCK_SIDE_LEN * 16 * rowPerTime / BLOCK_NUM_8 / data_num_per_blk,
            1, 1, 1, 8, 8, 8);  // ~~ fp32
        pipe_barrier(PIPE_V);
        cacl_max(cur_buf_for_rowmax, 8);
    }
    else if (all_block_num >= 16)   // 16(0)\18(2)\20(4)\24(8)
    {
        // 16 blk to 8 blk
        vmax(cur_buf_for_rowmax,
             cur_buf_for_attn_score,
             cur_buf_for_attn_score + BASE_BLOCK_SIDE_LEN * 8 * rowPerTime,
            BASE_BLOCK_SIDE_LEN * 8 * rowPerTime / BLOCK_NUM_8 / data_num_per_blk,        // repeat
            1, 1, 1, 8, 8, 8);   // ~~ fp32
        pipe_barrier(PIPE_V);
        cacl_max(cur_buf_for_rowmax, 4);
    }


    if (tail_block_num == 8)
    {
        if (all_block_num < 16)
        {
            vmax(cur_buf_for_rowmax,
                 cur_buf_for_attn_score + BASE_BLOCK_SIDE_LEN * done_block_num * rowPerTime,
                 cur_buf_for_attn_score + BASE_BLOCK_SIDE_LEN * (done_block_num + 4) * rowPerTime,
                BASE_BLOCK_SIDE_LEN * 4 * rowPerTime / BLOCK_NUM_8 / data_num_per_blk,
                1, 1, 1, 8, 8, 8);  // ~~ fp32
            pipe_barrier(PIPE_V);

            vmax(cur_buf_for_rowmax,
                 cur_buf_for_rowmax,
                 cur_buf_for_rowmax + BASE_BLOCK_SIDE_LEN * 2 * rowPerTime,
                BASE_BLOCK_SIDE_LEN * 2 * rowPerTime / BLOCK_NUM_8 / data_num_per_blk,
                1, 1, 1, 8, 8, 8);                // ~~ fp32
            pipe_barrier(PIPE_V);
        }
        else
        {
            vmax(cur_buf_for_rowmax + BASE_BLOCK_SIDE_LEN * rowPerTime,
                 cur_buf_for_attn_score + BASE_BLOCK_SIDE_LEN * done_block_num * rowPerTime,
                 cur_buf_for_attn_score + BASE_BLOCK_SIDE_LEN * (done_block_num + 4) * rowPerTime,
                BASE_BLOCK_SIDE_LEN * 4 * rowPerTime / BLOCK_NUM_8 / data_num_per_blk,
                1, 1, 1, 8, 8, 8);  // ~~ fp32
            pipe_barrier(PIPE_V);

            vmax(cur_buf_for_rowmax + BASE_BLOCK_SIDE_LEN * rowPerTime,
                 cur_buf_for_rowmax + BASE_BLOCK_SIDE_LEN * rowPerTime,
                 cur_buf_for_rowmax + BASE_BLOCK_SIDE_LEN * 3 * rowPerTime,
                BASE_BLOCK_SIDE_LEN * 2 * rowPerTime / BLOCK_NUM_8 / data_num_per_blk,
                1, 1, 1, 8, 8, 8);                         // ~~ fp32
            pipe_barrier(PIPE_V);


            vmax(cur_buf_for_rowmax + BASE_BLOCK_SIDE_LEN * rowPerTime,
                 cur_buf_for_rowmax + BASE_BLOCK_SIDE_LEN * rowPerTime,
                 cur_buf_for_rowmax + BASE_BLOCK_SIDE_LEN * 2 * rowPerTime,
                BASE_BLOCK_SIDE_LEN * 1 * rowPerTime / BLOCK_NUM_8 / data_num_per_blk,
                1, 1, 1, 8, 8, 8);                         // ~~ fp32
            pipe_barrier(PIPE_V);
        }

        vmax(cur_buf_for_rowmax,
             cur_buf_for_rowmax,
             cur_buf_for_rowmax + BASE_BLOCK_SIDE_LEN * rowPerTime,
            BASE_BLOCK_SIDE_LEN * 1 * rowPerTime / BLOCK_NUM_8 / data_num_per_blk,
            1, 1, 1, 8, 8, 8);                 // ~~ fp32  剩下128个FP32, 2组
        pipe_barrier(PIPE_V);
    }
    else if (tail_block_num == 4)
    {
        if (all_block_num < 16)
        {
            vmax(cur_buf_for_rowmax,
                 cur_buf_for_attn_score + BASE_BLOCK_SIDE_LEN * done_block_num * rowPerTime,
                 cur_buf_for_attn_score + BASE_BLOCK_SIDE_LEN * (done_block_num + 2) * rowPerTime,
                BASE_BLOCK_SIDE_LEN * 2 * rowPerTime / BLOCK_NUM_8 / data_num_per_blk,
                1, 1, 1, 8, 8, 8);  // ~~ fp32
            pipe_barrier(PIPE_V);
        }
        else
        {
            vmax(cur_buf_for_rowmax + BASE_BLOCK_SIDE_LEN * rowPerTime,
                 cur_buf_for_attn_score + BASE_BLOCK_SIDE_LEN * done_block_num * rowPerTime,
                 cur_buf_for_attn_score + BASE_BLOCK_SIDE_LEN * (done_block_num + 2) * rowPerTime,
                BASE_BLOCK_SIDE_LEN * 2 * rowPerTime / BLOCK_NUM_8 / data_num_per_blk,
                1, 1, 1, 8, 8, 8);      // ~~ fp32
            pipe_barrier(PIPE_V);

            vmax(cur_buf_for_rowmax + BASE_BLOCK_SIDE_LEN * rowPerTime,
                 cur_buf_for_rowmax + BASE_BLOCK_SIDE_LEN * rowPerTime,
                 cur_buf_for_rowmax + BASE_BLOCK_SIDE_LEN * 2 * rowPerTime,
                BASE_BLOCK_SIDE_LEN * 1 * rowPerTime / BLOCK_NUM_8 / data_num_per_blk,
                1, 1, 1, 8, 8, 8);                // ~~ fp32
            pipe_barrier(PIPE_V);
        }

        vmax(cur_buf_for_rowmax,
             cur_buf_for_rowmax,
             cur_buf_for_rowmax + BASE_BLOCK_SIDE_LEN * rowPerTime,
            BASE_BLOCK_SIDE_LEN * 1 * rowPerTime / BLOCK_NUM_8 / data_num_per_blk,
            1, 1, 1, 8, 8, 8);                // ~~ fp32
        pipe_barrier(PIPE_V);
    }
    else if (tail_block_num == 2)
    {
        if (all_block_num < 16)
        {
            vmax(cur_buf_for_rowmax,
                 cur_buf_for_attn_score + BASE_BLOCK_SIDE_LEN * done_block_num * rowPerTime,
	    		 cur_buf_for_attn_score + BASE_BLOCK_SIDE_LEN * (done_block_num + 1) * rowPerTime,
                BASE_BLOCK_SIDE_LEN * 1 * rowPerTime / BLOCK_NUM_8 / data_num_per_blk,
                1, 1, 1, 8, 8, 8);   // ~~ fp32
            pipe_barrier(PIPE_V);
        }
        else
        {
            vmax(cur_buf_for_rowmax + BASE_BLOCK_SIDE_LEN * rowPerTime,
                 cur_buf_for_attn_score + BASE_BLOCK_SIDE_LEN * done_block_num * rowPerTime,
	    		 cur_buf_for_attn_score + BASE_BLOCK_SIDE_LEN * (done_block_num + 1) * rowPerTime,
                 BASE_BLOCK_SIDE_LEN * 1 * rowPerTime / BLOCK_NUM_8 / data_num_per_blk,
                 1, 1, 1, 8, 8, 8);   // ~~ fp32
            pipe_barrier(PIPE_V);

            vmax(cur_buf_for_rowmax,
                 cur_buf_for_rowmax,
                 cur_buf_for_rowmax + BASE_BLOCK_SIDE_LEN * rowPerTime,
                BASE_BLOCK_SIDE_LEN * 1 * rowPerTime / BLOCK_NUM_8 / data_num_per_blk,
                1, 1, 1, 8, 8, 8);   // ~~ fp32
            pipe_barrier(PIPE_V);
        }

    } // 没有其他分支了

#if !V4_DIRECT_REDUCE
    auto src_buf = from_buf_for_attn_score ? cur_buf_for_attn_score : cur_buf_for_rowmax;

    if (pp_first_section)
    {
        copy_ubuf_to_ubuf(buf_for_cacl_final_rowmax_fp16,
                      src_buf,
                      0,   // sid
                      rowPerTime,   // nBurst
                      128/16,   // lenBurst
                      0,   // srcStride
                      0);  // dstStride
        pipe_barrier(PIPE_V);
    }
#endif
}


template <typename INPUT_T, bool IF_BF16, typename WORKSPACE_T> __aicore__ __inline__ void VectorForward<INPUT_T,
    IF_BF16, WORKSPACE_T>::process_calc_sum(int32_t qk_triangle, PARAM_SHORT_SEQ_MAX param, int32_t ping_pong_flag,
    bool first_line, __gm__ WORKSPACE_T * attn_score_gm,
    __gm__ INPUT_T * attn_mask_gm, UB_FOR_SHORT_LEN_ATTN_SCORE ub_attn,
    bool sparse_flag, int32_t lines)
// 折半求
{
    // 8192段序列，一定会遇到末尾三角阵
    auto event_id = score_event(ping_pong_flag);

    // 原始atten score;
    __ubuf__ INPUT_T * cur_buf_for_attn_score = ub_attn.pp_buf_for_attn_score_fp16[ping_pong_flag];

    // 这里可以复用，最后的结果存在 buf_for_cacl_short_(second)_final_rowmax_fp16
    __ubuf__ INPUT_T * cur_buf_for_rowmax = ub_attn.buf_for_cacl_rowmax_fp16;

    // 得到最后128个最大值 (section one & tow 会连着存放)
    // Each valid section has an even number of blocks. The final 4x128
    // fold is already contiguous at UB+512, with a V barrier in the fold.
#if V4_DIRECT_REDUCE
    __ubuf__ INPUT_T * cur_buf_for_final_rowmax = cur_buf_for_rowmax;
#else
    __ubuf__ INPUT_T * cur_buf_for_final_rowmax = ub_attn.buf_for_cacl_final_rowmax_fp16;
#endif

    __ubuf__ INPUT_T * ljVectorUbAddr=ub_attn.ljVectorUbAddr;

    // 计算section one
    if (param.section_padding_block_num != 0)
    {
        padding_for_row_max_or_rowsum2(param.section_block_num, param.section_padding_block_num, ping_pong_flag,
            PADDING_TYPE_ROWSUM, ub_attn.pp_buf_for_attn_score_fp16);
    }

    // 输出rowPertime*64
#if V23_KX32_FAST
    if (param.section_block_num == 32 && param.section_padding_block_num == 0) {
        constexpr int step = BASE_BLOCK_SIDE_LEN * rowPerTime;
        vadd(cur_buf_for_rowmax, cur_buf_for_attn_score, cur_buf_for_attn_score + 16 * step, 16 * rowPerTime, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(cur_buf_for_rowmax, cur_buf_for_rowmax, cur_buf_for_rowmax + 8 * step, 8 * rowPerTime, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(cur_buf_for_rowmax, cur_buf_for_rowmax, cur_buf_for_rowmax + 4 * step, 4 * rowPerTime, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(cur_buf_for_rowmax, cur_buf_for_rowmax, cur_buf_for_rowmax + 2 * step, 2 * rowPerTime, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(cur_buf_for_rowmax, cur_buf_for_rowmax, cur_buf_for_rowmax + 1 * step, 1 * rowPerTime, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    } else
#endif
    process_cacl_wrap(param.section_block_num, param.section_padding_block_num, true,
        cur_buf_for_attn_score, cur_buf_for_rowmax, cur_buf_for_final_rowmax, 1);  // 最后的结果在 cur_buf_for_final_rowmax
    // 保存UB位置offset, 跟lines相关；
    vcadd(ljVectorUbAddr+lines, cur_buf_for_final_rowmax, rowPerTime, 1, T13_NZ ? 4 : 1, T13_NZ ? 1 : 8, false);
    pipe_barrier(PIPE_V);
}


/**
* 8192长度以下的序列计算max
*/
template <typename INPUT_T, bool IF_BF16, typename WORKSPACE_T> __aicore__ __inline__ void VectorForward<INPUT_T,
    IF_BF16, WORKSPACE_T>::process_line_phase_one_for_short_seq_max(bool is_head_section,
    bool is_tail_section, int32_t qk_triangle, PARAM_SHORT_SEQ_MAX param, int32_t ping_pong_flag,
    bool first_line, __gm__ WORKSPACE_T * attn_score_gm, __gm__ INPUT_T * attn_mask_gm,
    UB_FOR_SHORT_LEN_ATTN_SCORE ub_attn, bool sparse_flag,
    int32_t lines, __ubuf__ INPUT_T* maxJVectorUbAddr,
    __ubuf__ INPUT_T* lastMaxJVectorUbAddr,
    __ubuf__ INPUT_T* subMaxValueResultVectorUbAddr,
    int rowsPerDiag,
    int rowmax_build_step)
// 折半求
{
    event_t event_ids[] = {EVENT_ID1, EVENT_ID2, EVENT_ID3, EVENT_ID4, EVENT_ID5, EVENT_ID6};
    // 8192段序列，一定会遇到末尾三角阵
    auto event_id = score_event(ping_pong_flag);

    // 原始atten score;
    __ubuf__ INPUT_T * cur_buf_for_attn_score_fp16 = ub_attn.pp_buf_for_attn_score_fp16[ping_pong_flag];

    // 这里可以复用，最后的结果存在 buf_for_cacl_short_(second)_final_rowmax_fp16
    __ubuf__ INPUT_T * cur_buf_for_rowmax = ub_attn.buf_for_cacl_rowmax_fp16;

    // 得到最后128个最大值 (section one & tow 会连着存放)
    // Each valid section has an even number of blocks. The final 4x128
    // fold is already contiguous at UB+512, with a V barrier in the fold.
#if V4_DIRECT_REDUCE
    __ubuf__ INPUT_T * cur_buf_for_final_rowmax = cur_buf_for_rowmax;
#else
    __ubuf__ INPUT_T * cur_buf_for_final_rowmax = ub_attn.buf_for_cacl_final_rowmax_fp16;
#endif

    // 32B对齐的最大值
    __ubuf__ INPUT_T *  cur_buf_for_vbrcb_rowmax_fp16 = ub_attn.buf_for_vbrcb_rowmax_fp16;

    // 存储最大值，最终需要返回到GM上
    __ubuf__ float * cur_buf_for_record_rowmax = ub_attn.buf_for_record_rowmax_fp32; // 16ok; 8ok
    __ubuf__ float * cur_buf_for_vbrcb_rowmax_fp32 = ub_attn.cur_buf_for_vbrcb_rowmax_fp32;

    wait_flag(PIPE_MTE2, PIPE_V, event_id);
    if (SCALE != 1.0f) {
        vmuls(cur_buf_for_attn_score_fp16, cur_buf_for_attn_score_fp16,
              (INPUT_T)SCALE, param.section_block_num * rowPerTime, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }

    if ((is_tail_section) && (windowLen != 0))
    {
#if T13_NZ
        // Last partial strip: mask the same suffix of all four rows.
        int tail = windowLen & 15;
        int whole = windowLen / 16;
        auto end = cur_buf_for_attn_score_fp16 + (param.section_block_num*8-whole)*64;
        if (whole) {
            __set_mask(64);
            vector_dup(end, INPUT_T(-__builtin_inff()), whole, 1, 1, 4, 1);
        }
        if (tail) {
            uint64_t suffix = (0xffffULL << (16-tail)) & 0xffffULL;
            set_vector_mask(0, suffix * 0x0001000100010001ULL);
            vector_dup(end-64, INPUT_T(-__builtin_inff()), 1, 1, 1, 4, 1);
        }
        pipe_barrier(PIPE_V);
        __set_mask(128);
#else
        int align_size = 256;
        int tailLen = (align_size - windowLen) % BASE_BLOCK_SIDE_LEN;
        int pad_block_num = 1;
        half PADDING_VAL = T13_COND_RESCALE ? half(-__builtin_inff()) : half(-60000);
        if (windowLen >= 128) {
            vector_dup(cur_buf_for_attn_score_fp16 + rowPerTime * (param.section_block_num - 1) * BASE_BLOCK_SIDE_LEN,
            (INPUT_T)PADDING_VAL,
            rowPerTime,
            1,
            1,
            8,
            1);
            pipe_barrier(PIPE_V);
            pad_block_num = 2;
        }
        if (tailLen != 0) {
            __set_reverse_mask(tailLen);
            vector_dup(cur_buf_for_attn_score_fp16 + rowPerTime *
                (param.section_block_num - pad_block_num) * BASE_BLOCK_SIDE_LEN,
                (INPUT_T)PADDING_VAL,
                rowPerTime,
                1,
                1,
                8,
                1);
        }
        pipe_barrier(PIPE_V);
        set_vector_mask((uint64_t)-1, (uint64_t)-1);
#endif
    }

    // 计算section one
    if (param.section_padding_block_num != 0) {
        padding_for_row_max_or_rowsum2(param.section_block_num, param.section_padding_block_num,
            ping_pong_flag, PADDING_TYPE_ROWMAX, ub_attn.pp_buf_for_attn_score_fp16);
    }

#if V67_MAX2_MODE > 0
    const bool v67_use_max2 =
        (param.section_block_num == 32) &&
        (param.section_padding_block_num == 0) &&
        (!is_tail_section || windowLen == 0) &&
        (SCALE == 1.0f) &&
        (rowPerTime == 4) &&
        !T13_NZ;
    if (v67_use_max2) {
#ifdef V67_DEBUG_COUNTERS
        v67_debug_on_max2();
#endif
#if V67_MAX2_MODE == 1
        // Weapon #67A (max2_stride32): 2-stage horizontal vcmax on [32 K-blocks, 4 rows, 128 half].
        // Eliminates 5-level vmax tree (-62,976 B/group = -68.86 GB/L = -26.44 TB/vid/Die UB traffic & power!).
        for (int r = 0; r < 4; ++r) {
            vcmax(cur_buf_for_rowmax + r * 32,
                  cur_buf_for_attn_score_fp16 + r * 128,
                  32, 1, 1, 32, (Order_t)0b10);
        }
        pipe_barrier(PIPE_V);
        __set_mask(32);
        vcmax(maxJVectorUbAddr, cur_buf_for_rowmax, 4, 1, 1, 2, (Order_t)0b10);
        pipe_barrier(PIPE_V);
        __set_mask(128);
#elif V67_MAX2_MODE == 2
        // Weapon #67B (max2_fold16): 1 contiguous vmax (32->16, zero stride-32 first pass) + 2-stage vcmax.
        // Uses dead cur_buf_for_vbrcb_rowmax_fp16 (128 B <= 256 B) for [4, 16] intermediate (0 extra UB!).
        vmax(cur_buf_for_rowmax,
             cur_buf_for_attn_score_fp16,
             cur_buf_for_attn_score_fp16 + 16 * 4 * 128,
             64, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        for (int r = 0; r < 4; ++r) {
            vcmax(cur_buf_for_vbrcb_rowmax_fp16 + r * 16,
                  cur_buf_for_rowmax + r * 128,
                  16, 1, 1, 32, (Order_t)0b10);
        }
        pipe_barrier(PIPE_V);
        __set_mask(16);
        vcmax(maxJVectorUbAddr, cur_buf_for_vbrcb_rowmax_fp16, 4, 1, 1, 1, (Order_t)0b10);
        pipe_barrier(PIPE_V);
        __set_mask(128);
#endif
    } else
#endif
    {
        process_cacl_max(param.section_block_num, param.section_padding_block_num, true, cur_buf_for_attn_score_fp16,
            cur_buf_for_rowmax, cur_buf_for_final_rowmax);  // 最后的结果在 cur_buf_for_final_rowmax

#if !F4_CLEAN_BARRIERS
        pipe_barrier(PIPE_V);
#endif

        // 4个max;
        vcmax(maxJVectorUbAddr, cur_buf_for_final_rowmax, rowPerTime, 1, T13_NZ ? 4 : 1, T13_NZ ? 1 : 8, (Order_t)0b10);
        pipe_barrier(PIPE_V);
    }

    if (!is_head_section) {
        // 更新rowmax：
        int BLOCK_SIZE_64=64;
        int BLOCK_SIZE_8=8;
        event_t event_ids[] = {EVENT_ID1, EVENT_ID2, EVENT_ID3, EVENT_ID4, EVENT_ID5, EVENT_ID6};

        __set_mask(rowPerTime);
        #if T13_COND_RESCALE
        // vcmp_gt writes CMPMASK directly. vcmpv_gt writes a UB tensor.
        // Only the first four half lanes in each 32-byte max record are live.
        vadds(subMaxValueResultVectorUbAddr, lastMaxJVectorUbAddr, INPUT_T(2.f), 1,1,1,8,8);
        pipe_barrier(PIPE_V);
        // FP16 4100 + 2 rounds to 4104. A retained gap of 4 overflows
        // a 4096-column half sum. In that binade every larger score is
        // already > old+2 in real arithmetic, so use old as the cutoff.
        auto gap = hp(V15::UB::gap);
        vsub(gap,subMaxValueResultVectorUbAddr,lastMaxJVectorUbAddr,1,1,1,1,8,8,8);
        pipe_barrier(PIPE_V);
        vcmp_gt(gap,hp(V15::UB::gapLimit),1,1,1,1,8,8,8);
        pipe_barrier(PIPE_V);
        vsel(subMaxValueResultVectorUbAddr,lastMaxJVectorUbAddr,
             subMaxValueResultVectorUbAddr,1,1,1,1,8,8,8);
        pipe_barrier(PIPE_V);
        vcmp_gt(maxJVectorUbAddr,subMaxValueResultVectorUbAddr,1,1,1,1,8,8,8);
        pipe_barrier(PIPE_V);
        vsel(maxJVectorUbAddr,maxJVectorUbAddr,lastMaxJVectorUbAddr,1,1,1,1,8,8,8);
#else
        vmax(maxJVectorUbAddr,
            maxJVectorUbAddr,
            lastMaxJVectorUbAddr,
            1,                  // repeat
            1,
            1,
            1,
            BLOCK_SIZE_64 / BLOCK_SIZE_8,   // dstRepeatStride
            BLOCK_SIZE_64 / BLOCK_SIZE_8,   // src0RepeatStride
            BLOCK_SIZE_64 / BLOCK_SIZE_8);  // src1RepeatStride)
        #endif
        pipe_barrier(PIPE_V);
#if !V15_BATCH_ALPHA
        vsub(subMaxValueResultVectorUbAddr,  // dm =  m_j-1 - m_j
            lastMaxJVectorUbAddr,            // mj-1
            maxJVectorUbAddr,                // mj
            1,                               // repeat
            1,                              //
            1,
            1,
            8,
            8,
            8);
        pipe_barrier(PIPE_V);

        vexp(subMaxValueResultVectorUbAddr,  // e^(m_j-1 - m_j)
            subMaxValueResultVectorUbAddr,
            1,
            1,
            1,
            8,
            8);
        pipe_barrier(PIPE_V);


        vadds(subMaxValueResultVectorUbAddr,
             subMaxValueResultVectorUbAddr,
             FP16_SMALL_NUM,
             1,
             1,
             1,
             8,
             8);
        pipe_barrier(PIPE_V);
#endif
        set_vector_mask((uint64_t)-1, (uint64_t)-1);
    }
#if T13_COND_RESCALE
    else {
        // An all -inf first section must produce zero P, never -inf - -inf.
        __set_mask(4);
        vector_dup(subMaxValueResultVectorUbAddr, INPUT_T(-65504.f),1,1,1,8,1);
        pipe_barrier(PIPE_V);
        vmax(maxJVectorUbAddr,maxJVectorUbAddr,subMaxValueResultVectorUbAddr,1,1,1,1,8,8,8);
        pipe_barrier(PIPE_V);
        __set_mask(128);
    }
#endif

#if F2_DIRECT_BROADCAST
    // Direct 16-bit Brcb replaces vconv_f162f32 + 2x uint32 vbrcb + vconv_f322f16 (~5.14M ops/L).
    // Orthogonal to T9_SKIPO, T9_L2HEAD, and T9_SNAKE; preserves exact 16-half rowmax broadcast.
    {
        constexpr uint8_t brcbReps = static_cast<uint8_t>((rowPerTime + 7) / 8);
        const int32_t maxByteOff = V15::UB::peak + (lines / rowPerTime) * 32;
        constexpr int32_t brcDstOff = V15::UB::broadcast;
        AscendC::LocalTensor<INPUT_T> brcSrc(AscendC::TPosition::VECCALC, maxByteOff, brcbReps * 8);
        AscendC::LocalTensor<INPUT_T> brcDst(AscendC::TPosition::VECCALC, brcDstOff, brcbReps * 128);
        AscendC::BrcbRepeatParams brcParams;
        brcParams.dstBlkStride = 1;
        brcParams.dstRepStride = 8;
        AscendC::Brcb(brcDst, brcSrc, brcbReps, brcParams);
        set_vector_mask((uint64_t)-1, (uint64_t)-1);
        pipe_barrier(PIPE_V);
    }
#else
    __set_mask(rowPerTime);
    vconv_f162f32(cur_buf_for_record_rowmax, maxJVectorUbAddr, 1, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);

    // Each eight-row group writes sixteen 32-byte blocks, even and odd
    // blocks in two calls. Stride 16 keeps the second group independent.
    constexpr int vbrcbRepeatTimes = (rowPerTime + 7) / 8;
    constexpr int rowGroupStride = rowPerTime == 16 ? 16 : 8;
    __set_mask(rowPerTime);
    // Tag：注意vector指令的src 地址都需要32位对齐！      不然 会报错
    vbrcb((__ubuf__ uint32_t *)cur_buf_for_vbrcb_rowmax_fp32, (__ubuf__ uint32_t *)cur_buf_for_record_rowmax,
        2, rowGroupStride, vbrcbRepeatTimes);
    pipe_barrier(PIPE_V);

    vbrcb((__ubuf__ uint32_t *)cur_buf_for_vbrcb_rowmax_fp32 + 8, (__ubuf__ uint32_t *)cur_buf_for_record_rowmax,
        2, rowGroupStride, vbrcbRepeatTimes);
    pipe_barrier(PIPE_V);

    set_vector_mask((uint64_t)-1, (uint64_t)-1);

    vconv_f322f16(cur_buf_for_vbrcb_rowmax_fp16, cur_buf_for_vbrcb_rowmax_fp32,
                   rowPerTime / 4, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
#endif
}


template <typename INPUT_T, bool IF_BF16, typename WORKSPACE_T> __aicore__ __inline__ void VectorForward<INPUT_T,
    IF_BF16, WORKSPACE_T>::process_line_phase_one_for_short_seq_exp_and_rowsum(int32_t qk_triangle,
    PARAM_SHORT_SEQ_MAX param, int32_t ping_pong_flag, __gm__ WORKSPACE_T * attn_score_gm,
    __gm__ INPUT_T * attn_mask_gm, UB_FOR_SHORT_LEN_ATTN_SCORE ub_attn, int32_t offset, int32_t lines, bool sparse_flag)
{
    auto event_id = score_event(ping_pong_flag);

    __ubuf__ INPUT_T * cur_buf_for_attn_score_fp16 = ub_attn.pp_buf_for_attn_score_fp16[ping_pong_flag];

    __ubuf__ INPUT_T *  cur_buf_for_vbrcb_rowmax_fp16 = ub_attn.buf_for_vbrcb_rowmax_fp16;

#if T13_NZ
    // Brcb produces [4,16]. Duplicate it once for two strips/repeat.
    __set_mask(64);
    vadds(cur_buf_for_vbrcb_rowmax_fp16+64,cur_buf_for_vbrcb_rowmax_fp16,
          INPUT_T(0),1,1,1,8,8);
    pipe_barrier(PIPE_V);
    __set_mask(128);
    vsub(cur_buf_for_attn_score_fp16,cur_buf_for_attn_score_fp16,
         cur_buf_for_vbrcb_rowmax_fp16,param.section_block_num*4,1,1,1,8,8,0);
#else
    for (int i = 0; i < rowPerTime; ++i) {
        auto row = cur_buf_for_attn_score_fp16 + i * 128;
        vsub(row, row, cur_buf_for_vbrcb_rowmax_fp16 + i * 16, param.section_block_num,
             1, 1, 0, rowPerTime * 8, rowPerTime * 8, 0);
    }
#endif
    pipe_barrier(PIPE_V);
    vexp(cur_buf_for_attn_score_fp16, cur_buf_for_attn_score_fp16, param.section_block_num * rowPerTime *
        BASE_BLOCK_SIDE_LEN / BLOCK_NUM_8 / data_num_per_blk,   // 5 * 128 * 8   / 64    5 * 2 * 8
        1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    set_flag(PIPE_V, PIPE_MTE3, event_id);
    wait_flag(PIPE_V, PIPE_MTE3, event_id);

    //  一开始total_offset_fp32=0;
    int32_t total_offset_fp16 = param.section_start_line_offset;
#if T13_NZ
    copy_ubuf_to_gm(attn_score_gm+total_offset_fp16,cur_buf_for_attn_score_fp16,
                    0,param.section_block_num*8,rowPerTime,0,128-rowPerTime);
#else
    const int gmGap32 = V15::useKMajor(q_seq_len)
        ? (V15::kmRecordBytes / 32 - rowPerTime * 8)
        : (((BASE_BLOCK_DATA_NUM - rowPerTime * BASE_BLOCK_SIDE_LEN) + 0) / 16);
    copy_ubuf_to_gm(((__gm__ half *)(attn_score_gm + total_offset_fp16)),   // 高精度
                (__ubuf__ half *)cur_buf_for_attn_score_fp16,
                0,
                param.section_block_num,
                BASE_BLOCK_SIDE_LEN * rowPerTime / 16,
                0,
                gmGap32);
#endif
    process_calc_sum(qk_triangle,
                        param,
                        ping_pong_flag,
                        lines == 0,
                        attn_score_gm,
                        attn_mask_gm,
                        ub_attn,
                        sparse_flag,
                        lines);
}
template<typename INPUT_T, bool IF_BF16, typename WORKSPACE_T
 > __aicore__ __inline__ void VectorForward<INPUT_T, IF_BF16, WORKSPACE_T
 >::add_max_wrap(__ubuf__ INPUT_T * dest_addr, __ubuf__ INPUT_T * src_addr, __ubuf__ INPUT_T * src_addr2, int32_t rpt,
    int32_t dst_stride, int32_t src_stride, int32_t src_stride2, int32_t dst_rpt_stride, int32_t src_rpt_stride,
    int32_t src_rpt_stride2, int32_t optcode) {
        if (optcode==2) {
            vmax(dest_addr, src_addr, src_addr2, rpt, dst_stride, src_stride, src_stride2, dst_rpt_stride,
                src_rpt_stride, src_rpt_stride2);
        }else if (optcode==1) {
            vadd(dest_addr, src_addr, src_addr2, rpt, dst_stride, src_stride, src_stride2, dst_rpt_stride,
                src_rpt_stride, src_rpt_stride2);
        }
    }
template <typename INPUT_T, bool IF_BF16, typename WORKSPACE_T> __aicore__ __inline__ void VectorForward<INPUT_T,
    IF_BF16, WORKSPACE_T>
::cacl_wrap(__ubuf__ INPUT_T * buf_for_cacl, int32_t _block_num, int32_t optcode)
{
    auto cur_block_num = _block_num;
    auto repeat_factor = BASE_BLOCK_SIDE_LEN / (256 / SIZE_FP16);
    while (cur_block_num > 1)
    {
        add_max_wrap(buf_for_cacl, buf_for_cacl, buf_for_cacl + BASE_BLOCK_SIDE_LEN * cur_block_num * rowPerTime,
            cur_block_num * repeat_factor * rowPerTime, 1, 1, 1, 8, 8, 8, optcode);  // ~~ fp32
        pipe_barrier(PIPE_V);

        cur_block_num = cur_block_num / 2;
    }

    add_max_wrap(buf_for_cacl, buf_for_cacl, buf_for_cacl + BASE_BLOCK_SIDE_LEN * rowPerTime,
        repeat_factor * rowPerTime, 1, 1, 1, 8, 8, 8, optcode);  // ~~ fp32
    pipe_barrier(PIPE_V);
}
template <typename INPUT_T, bool IF_BF16, typename WORKSPACE_T> __aicore__ __inline__ void VectorForward<INPUT_T,
    IF_BF16, WORKSPACE_T>
::process_cacl_wrap(int32_t basic_block_num, int32_t padding_block_num, bool pp_first_section,
                    __ubuf__ INPUT_T * cur_buf_for_attn_score, __ubuf__ INPUT_T * cur_buf_for_rowmax,
                    __ubuf__ INPUT_T * buf_for_cacl_final_rowmax_fp16, int32_t optcode)
{
    int32_t all_block_num = basic_block_num + padding_block_num;
    int32_t tail_block_num = all_block_num % 16;
    int32_t done_block_num = all_block_num / 16 * 16;
    bool from_buf_for_attn_score = false;
    int32_t threshold = 64;
    int32_t sumrep = 0;
    int32_t rowfactor = all_block_num<48 ? rowPerTime : 1;
    if (all_block_num>=16) {
        while (threshold>all_block_num) {
            threshold/=2;
        }
        threshold /= 2;
        sumrep = BASE_BLOCK_SIDE_LEN * threshold / (256 / SIZE_FP16);
        add_max_wrap(cur_buf_for_rowmax, cur_buf_for_attn_score, cur_buf_for_attn_score + BASE_BLOCK_SIDE_LEN *
            threshold * rowfactor, sumrep * rowfactor,
            1, 1, 1, 8, 8, 8, optcode);
        pipe_barrier(PIPE_V);
        if (all_block_num>=48&&all_block_num<64) {
            add_max_wrap(cur_buf_for_rowmax, cur_buf_for_rowmax, cur_buf_for_attn_score + BASE_BLOCK_SIDE_LEN * 32,
            sumrep, 1, 1, 1, 8, 8, 8, optcode);
            pipe_barrier(PIPE_V);
            threshold = 8;
            add_max_wrap(cur_buf_for_rowmax, cur_buf_for_rowmax, cur_buf_for_rowmax + BASE_BLOCK_SIDE_LEN * threshold,
            16, 1, 1, 1, 8, 8, 8, optcode);
            pipe_barrier(PIPE_V);
        }
        cacl_wrap(cur_buf_for_rowmax, threshold/2, optcode);
    }

    rowfactor=rowPerTime;
    if (tail_block_num>0) {
        int32_t tail_threshold = 8;
        while (tail_threshold>=2) {
            if (tail_threshold==tail_block_num) {
                break;
            }
            tail_threshold /=2;
        }
        if (tail_threshold==1) {
            return;
        }
        tail_threshold /= 2;
        sumrep = BASE_BLOCK_SIDE_LEN * tail_threshold / (256 / SIZE_FP16);
        auto bufstart = cur_buf_for_rowmax + BASE_BLOCK_SIDE_LEN * (int32_t)(all_block_num>=16) * rowfactor;
        auto tailstart = cur_buf_for_attn_score + BASE_BLOCK_SIDE_LEN * done_block_num * rowfactor;
        add_max_wrap(bufstart, tailstart, tailstart + BASE_BLOCK_SIDE_LEN * tail_threshold * rowfactor,
            sumrep * rowfactor, 1, 1, 1, 8, 8, 8, optcode);
        pipe_barrier(PIPE_V);
        tail_threshold /= 2;
        if (tail_threshold>=1) {
            cacl_wrap(bufstart, tail_threshold, optcode);
        }
#if !F4_CLEAN_BARRIERS
        pipe_barrier(PIPE_V);
#endif
        if (all_block_num>=16) {
            add_max_wrap(cur_buf_for_rowmax, cur_buf_for_rowmax, bufstart,
                         rowfactor, 1, 1, 1, 8, 8, 8, optcode);
            pipe_barrier(PIPE_V);
        }
    }

#if !V4_DIRECT_REDUCE
    auto src_buf = from_buf_for_attn_score ? cur_buf_for_attn_score : cur_buf_for_rowmax;

    copy_ubuf_to_ubuf(buf_for_cacl_final_rowmax_fp16,
                    src_buf,
                    0,   // sid
                    rowfactor,   // nBurst
                    128/16,   // lenBurst
                    0,   // srcStride
                    0);  // dstStride
    pipe_barrier(PIPE_V);
#endif
}
template <typename INPUT_T, bool IF_BF16, typename WORKSPACE_T> __aicore__ __inline__ void VectorForward<INPUT_T,
    IF_BF16, WORKSPACE_T>::updateRowsum(__ubuf__ float* ljVectorUbAddr,
                __ubuf__ float* lastLjVectorUbAddr,
                __ubuf__ float* subMaxValueResultVectorUbAddr,
                __ubuf__ float* tempUbAddr)
{
        vmul((__ubuf__ float *)tempUbAddr,  // l_j
                subMaxValueResultVectorUbAddr,
                lastLjVectorUbAddr,  // l_j-1
                1,                   // repeat
                1,
                1,
                1,
                8,
                8,
                8);
        pipe_barrier(PIPE_V);

        vadd(ljVectorUbAddr,
                ljVectorUbAddr,  // row_sum
                tempUbAddr,
                1,  // repeat
                1,
                1,
                1,
                8,
                8,
                8);
        pipe_barrier(PIPE_V);
}
template <typename INPUT_T, bool IF_BF16, typename WORKSPACE_T> __aicore__ __inline__ void VectorForward<INPUT_T,
    IF_BF16, WORKSPACE_T>::backupMaxandSum(__ubuf__ float* ljVectorUbAddr,
                    __ubuf__ float* lastLjVectorUbAddr,
                    __ubuf__ INPUT_T* maxJVectorUbAddr,
                    __ubuf__ INPUT_T* lastMaxJVectorUbAddr)
{
    copy_ubuf_to_ubuf(lastLjVectorUbAddr,
                      ljVectorUbAddr,
                      0,   // sid
                      1,   // nBurst
                      64/8,   // lenBurst
                      0,   // srcStride
                      0);  // dstStride
#if !F4_CLEAN_BARRIERS
    pipe_barrier(PIPE_V);
#endif

    copy_ubuf_to_ubuf(lastMaxJVectorUbAddr,
                      maxJVectorUbAddr,
                      0,   // sid
                      1,   // nBurst
                      V15::UB::record/32, //8nums;
                      0,   // srcStride
                      0);  // dstStride
    pipe_barrier(PIPE_V);
}
/**
* 短序列一次拷贝
*/
template <typename INPUT_T, bool IF_BF16, typename WORKSPACE_T> __aicore__ __inline__ void VectorForward<INPUT_T,
    IF_BF16, WORKSPACE_T>::attention_score_short_double_line_one(int32_t sectionLoop, int32_t sectionNum,
    int32_t qk_triangle,       // 是否倒三角
    int32_t section_block_nums,
    int32_t tri_matrix_mask_offset,   // 128*128的三角阵中取第n行
    int32_t each_vector_proc_line_num,
    int32_t local_section_start_line_offset,
    bool is_head_section,
    bool is_tail_section,
    bool mask_tail,
    int32_t diag_offset,
    __gm__ WORKSPACE_T * __restrict__ attn_score_gm,
    __gm__ INPUT_T * __restrict__ attn_mask_gm,
    UB_FOR_SHORT_LEN_ATTN_SCORE ub_attn, bool sparse_flag, bool early_ack, uint64_t ack_flag_id,
    bool cont_init_flags, bool cont_drain_flags, int32_t cont_next_slot_offset,
    int32_t cont_start_bank, bool cont_first_prefetched)
{

    PARAM_SHORT_SEQ_MAX param_ping_pong[V15::banks] = {};
    int padding = 0;
    get_padding_info_for_row_max(section_block_nums, &padding);
    int ping_pong_flag = cont_start_bank;
    int rowsPerDiag = 16;
    int rowmax_build_step = 0;

    __ubuf__ float* lastLjVectorUbAddr = ub_attn.lastLjVectorUbAddr + (sectionLoop % V15::height) * 64;
    __ubuf__ INPUT_T* ljVectorUbAddr = ub_attn.ljVectorUbAddr;
    __ubuf__ float* ljVectorUbAddr_fp32 = ub_attn.ljVectorUbAddr_fp32;
    __ubuf__ INPUT_T* subMaxValueResultVectorUbAddr = ub_attn.subMaxValueResultVectorUbAddr;
    __ubuf__ float* tempUbAddr = ub_attn.buf_for_record_rowmax_fp32;
    __ubuf__ INPUT_T* maxJVectorUbAddr = ub_attn.maxJVectorUbAddr;
    __ubuf__ INPUT_T* lastMaxJVectorUbAddr = ub_attn.lastMaxJVectorUbAddr + (sectionLoop % V15::height) * (V15::UB::record/2);
    auto subMaxValueResultVectorUbAddr_fp32 =
        fp(ALPHA) + diag_offset;

#if !T14_INIT_ONCE
    // UB清零 每次256/4=64数；
    vector_dup(maxJVectorUbAddr, 0, V15::UB::record/256, 1, 1, 8, 1);
#if !V80_INIT_PAIR
    pipe_barrier(PIPE_V);
#endif
    vector_dup(ljVectorUbAddr, 0, 1, 1, 1, 8, 1);
    pipe_barrier(PIPE_V);
#endif

    bool ran_r8 = false;
    bool ran_v73 = false;
    bool v80_tail_done = false;
    bool v80_diff_issued = false;
#if V25_R8_DMA > 0
    if (section_block_nums == 32 && padding == 0 && (!mask_tail || windowLen == 0) &&
        SCALE == 1.0f && V15::useKMajor(q_seq_len) && each_vector_proc_line_num == 64) {
        run_r8_dma_r4_state(
            local_section_start_line_offset,
            is_head_section,
            attn_score_gm,
            maxJVectorUbAddr,
            lastMaxJVectorUbAddr,
            ljVectorUbAddr,
            early_ack,
            ack_flag_id
        );
        ran_r8 = true;
    }
#endif

#if V73_DUAL_TREE > 0
    const bool v90_v73_rows_ok =
        (V73_DUAL_TREE == 2)
            ? (each_vector_proc_line_num >= 8 && each_vector_proc_line_num <= 64 && (each_vector_proc_line_num & 7) == 0)
            : (each_vector_proc_line_num == 64);
    if (!ran_r8 &&
        !T13_NZ &&
        !V15::useKMajor(q_seq_len) &&
        section_block_nums == 32 &&
        padding == 0 &&
        (!mask_tail || windowLen == 0) &&
        (SCALE == 1.0f) &&
        rowPerTime == 4 &&
        v90_v73_rows_ok &&
        cont_init_flags &&
        cont_drain_flags &&
        !cont_first_prefetched &&
        cont_next_slot_offset < 0)
    {
        ran_v73 = true;
#if V73_HIT_PROBE
        v73_local_hits += 1;
#endif
#ifdef V73_DEBUG_COUNTERS
        v73_debug_on_dual_tree();
#endif
        constexpr int32_t kStep = BASE_BLOCK_SIDE_LEN * 4;       // 512 halfs
        constexpr int32_t kGroupStride = BASE_BLOCK_SIDE_LEN * 4; // 512 halfs
        constexpr int32_t kGmGap32 = (BASE_BLOCK_DATA_NUM - 4 * BASE_BLOCK_SIDE_LEN) / 16; // 992

        bool v79_ack_sent = false;
        for (int bank = 0; bank < 2; ++bank) {
            param_ping_pong[bank].section_start_line_offset = local_section_start_line_offset + bank * kGroupStride;
            param_ping_pong[bank].section_block_num = 32;
            param_ping_pong[bank].section_padding_block_num = 0;
            auto ev = score_event(bank);
            set_flag(PIPE_MTE3, PIPE_MTE2, ev);
            set_flag(PIPE_V, PIPE_MTE2, ev);
        }

#if V73_DUAL_TREE == 1
        // Control arm DB_ONLY: 2-bank DMA + original single-tree fold (isolates 2-bank vs 3-bank DMA cost).
        issue_score(attn_score_gm, param_ping_pong[0], 0, ub_attn);
        for (int32_t g = 0; g < 16; ++g) {
            const int cur = g & 1;
            const int nxt = 1 - cur;
            const auto ev = score_event(cur);
            const int32_t lines = g * 4;
            const int32_t linesRound = g * 16;
            if (g + 1 < 16) {
                issue_score(attn_score_gm, param_ping_pong[nxt], nxt, ub_attn);
            }
            process_line_phase_one_for_short_seq_max(
                is_head_section, false, qk_triangle, param_ping_pong[cur], cur, g == 0,
                attn_score_gm, attn_mask_gm, ub_attn, sparse_flag, lines,
                maxJVectorUbAddr + linesRound, lastMaxJVectorUbAddr + linesRound,
                subMaxValueResultVectorUbAddr + linesRound, rowsPerDiag, rowmax_build_step);
            process_line_phase_one_for_short_seq_exp_and_rowsum(
                qk_triangle, param_ping_pong[cur], cur, attn_score_gm, attn_mask_gm,
                ub_attn, lines * 128, lines, sparse_flag);
            set_flag(PIPE_MTE3, PIPE_MTE2, ev);
            set_flag(PIPE_V, PIPE_MTE2, ev);
            param_ping_pong[cur].section_start_line_offset += 2 * kGroupStride;
        }
#elif V73_DUAL_TREE == 2
        __ubuf__ INPUT_T *maxScratch = ub_attn.buf_for_cacl_rowmax_fp16;
        __ubuf__ INPUT_T *sumScratch = ub_attn.pp_buf_for_attn_score_fp16[2];
        __ubuf__ INPUT_T *brcBuf = ub_attn.buf_for_vbrcb_rowmax_fp16;

#if V81_DUAL_PAIR > 0
        static_assert(V15::UB::broadcast + 512 <= V15::UB::ones,
                      "V81_DUAL_PAIR requires 512B dual broadcast slot inside [broadcast, ones)");
#ifdef V81_DEBUG_COUNTERS
        v81_debug_on_dual_pair();
#endif
        __ubuf__ INPUT_T *buf0 = ub_attn.pp_buf_for_attn_score_fp16[0];
        __ubuf__ INPUT_T *buf1 = ub_attn.pp_buf_for_attn_score_fp16[1];
        __ubuf__ INPUT_T *brcBuf1 = brcBuf + 128;

        issue_score(attn_score_gm, param_ping_pong[0], 0, ub_attn);
        issue_score(attn_score_gm, param_ping_pong[1], 1, ub_attn);

#if V81_DUAL_PAIR == 1
        // Weapon #81-A1: Safe Dual-4-Row Pair-Interleaved Softmax (166 -> 128 PIPE_V barriers/section).
        // Exact 2x4-row DMA, ND layout, dual 128-repeat vexp, staggered MTE3 behind vexp(1), 0 extra UB!
        const int32_t n_pairs = each_vector_proc_line_num >> 3;
        for (int32_t p = 0; p < n_pairs; ++p) {
            const int32_t g0 = p * 2;
            const int32_t g1 = g0 + 1;

            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            vmax(maxScratch, buf0, buf0 + 16 * kStep, 64, 1, 1, 1, 8, 8, 8);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
            vmax(sumScratch, buf1, buf1 + 16 * kStep, 64, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            vmax(maxScratch, maxScratch, maxScratch + 8 * kStep, 32, 1, 1, 1, 8, 8, 8);
            vmax(sumScratch, sumScratch, sumScratch + 8 * kStep, 32, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            vmax(maxScratch, maxScratch, maxScratch + 4 * kStep, 16, 1, 1, 1, 8, 8, 8);
            vmax(sumScratch, sumScratch, sumScratch + 4 * kStep, 16, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            vmax(maxScratch, maxScratch, maxScratch + 2 * kStep, 8, 1, 1, 1, 8, 8, 8);
            vmax(sumScratch, sumScratch, sumScratch + 2 * kStep, 8, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            vmax(maxScratch, maxScratch, maxScratch + 1 * kStep, 4, 1, 1, 1, 8, 8, 8);
            vmax(sumScratch, sumScratch, sumScratch + 1 * kStep, 4, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            vcmax(maxJVectorUbAddr + g0 * 16, maxScratch, 4, 1, 1, 8, (Order_t)0b10);
            vcmax(maxJVectorUbAddr + g1 * 16, sumScratch, 4, 1, 1, 8, (Order_t)0b10);
            pipe_barrier(PIPE_V);

            if (!is_head_section) {
                set_vector_mask(0ULL, 0x000F000FULL);
                vmax(maxJVectorUbAddr + g0 * 16, maxJVectorUbAddr + g0 * 16,
                     lastMaxJVectorUbAddr + g0 * 16, 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
            }
            {
                const int32_t maxByteOff0 = V15::UB::peak + g0 * 32;
                const int32_t maxByteOff1 = V15::UB::peak + g1 * 32;
                AscendC::LocalTensor<INPUT_T> brcSrc0(AscendC::TPosition::VECCALC, maxByteOff0, 8);
                AscendC::LocalTensor<INPUT_T> brcDst0(AscendC::TPosition::VECCALC, V15::UB::broadcast, 128);
                AscendC::LocalTensor<INPUT_T> brcSrc1(AscendC::TPosition::VECCALC, maxByteOff1, 8);
                AscendC::LocalTensor<INPUT_T> brcDst1(AscendC::TPosition::VECCALC, V15::UB::broadcast + 256, 128);
                AscendC::BrcbRepeatParams brcParams;
                brcParams.dstBlkStride = 1;
                brcParams.dstRepStride = 8;
                AscendC::Brcb(brcDst0, brcSrc0, 1, brcParams);
                AscendC::Brcb(brcDst1, brcSrc1, 1, brcParams);
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
                pipe_barrier(PIPE_V);
            }
            for (int i = 0; i < 4; ++i) {
                auto row0 = buf0 + i * 128;
                auto row1 = buf1 + i * 128;
                vsub(row0, row0, brcBuf + i * 16, 32, 1, 1, 0, 32, 32, 0);
                vsub(row1, row1, brcBuf1 + i * 16, 32, 1, 1, 0, 32, 32, 0);
            }
            pipe_barrier(PIPE_V);

            vexp(buf0, buf0, 128, 1, 1, 8, 8);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            copy_ubuf_to_gm(((__gm__ half *)(attn_score_gm + param_ping_pong[0].section_start_line_offset)),
                            (__ubuf__ half *)buf0, 0, 32, 32, 0, kGmGap32);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            param_ping_pong[0].section_start_line_offset += 2 * kGroupStride;

            vexp(buf1, buf1, 128, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            copy_ubuf_to_gm(((__gm__ half *)(attn_score_gm + param_ping_pong[1].section_start_line_offset)),
                            (__ubuf__ half *)buf1, 0, 32, 32, 0, kGmGap32);
#if V79_ACK_AFTER_P15 && F4_EARLY_ACK
            if (p == n_pairs - 1 && early_ack) {
                const uint64_t ack_early = 1ULL | (2ULL << 4) | (ack_flag_id << 8);
                ffts_cross_core_sync(PIPE_MTE3, ack_early);
                v79_ack_sent = true;
            }
#endif
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
            param_ping_pong[1].section_start_line_offset += 2 * kGroupStride;

#if V89_EARLY_BANK0
#ifdef V89_DEBUG_COUNTERS
            v89_debug_on_early_bank0();
#endif
            vadd(sumScratch, buf0, buf0 + 16 * kStep, 64, 1, 1, 1, 8, 8, 8);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            if (p + 1 < n_pairs) {
                issue_score(attn_score_gm, param_ping_pong[0], 0, ub_attn);
            }
            vadd(maxScratch, buf1, buf1 + 16 * kStep, 64, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            if (p + 1 < n_pairs) {
                issue_score(attn_score_gm, param_ping_pong[1], 1, ub_attn);
            }
#else
            vadd(sumScratch, buf0, buf0 + 16 * kStep, 64, 1, 1, 1, 8, 8, 8);
            vadd(maxScratch, buf1, buf1 + 16 * kStep, 64, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            if (p + 1 < n_pairs) {
                issue_score(attn_score_gm, param_ping_pong[0], 0, ub_attn);
                issue_score(attn_score_gm, param_ping_pong[1], 1, ub_attn);
            }
#endif

            vadd(sumScratch, sumScratch, sumScratch + 8 * kStep, 32, 1, 1, 1, 8, 8, 8);
            vadd(maxScratch, maxScratch, maxScratch + 8 * kStep, 32, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            vadd(sumScratch, sumScratch, sumScratch + 4 * kStep, 16, 1, 1, 1, 8, 8, 8);
            vadd(maxScratch, maxScratch, maxScratch + 4 * kStep, 16, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            vadd(sumScratch, sumScratch, sumScratch + 2 * kStep, 8, 1, 1, 1, 8, 8, 8);
            vadd(maxScratch, maxScratch, maxScratch + 2 * kStep, 8, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            vadd(sumScratch, sumScratch, sumScratch + 1 * kStep, 4, 1, 1, 1, 8, 8, 8);
            vadd(maxScratch, maxScratch, maxScratch + 1 * kStep, 4, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            vcadd(ljVectorUbAddr + g0 * 4, sumScratch, 4, 1, 1, 8, false);
            vcadd(ljVectorUbAddr + g1 * 4, maxScratch, 4, 1, 1, 8, false);
            pipe_barrier(PIPE_V);
        }
#else
        // Weapon #81-A2: Deep Cross-Pair Interleaved Softmax (166 -> 100 PIPE_V barriers/section, -39.8%!).
        // Uses 8 KiB hole map inside sumScratch (raw[2]):
        //   [0..8K): SUM-A | [8..16K): MAX-A lo (re-contiguous at L1) | [16..24K): SUM-B | [24..32K): MAX-A hi
        //   maxScratch (fold[0..16K)): MAX-B
        // Bit-identical 5-level binary FP16 tree order, 0 extra UB, staggered MTE3 during vexp(1)!
        const int32_t n_pairs = each_vector_proc_line_num >> 3;
        {
            // --- Prologue pair p = 0 (g0=0, g1=1): MAX(0)||MAX(1) -> Brcb -> vsub -> vexp -> MTE3(0,1) ---
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            vmax(maxScratch, buf0, buf0 + 16 * kStep, 64, 1, 1, 1, 8, 8, 8);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
            vmax(sumScratch, buf1, buf1 + 16 * kStep, 64, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            vmax(maxScratch, maxScratch, maxScratch + 8 * kStep, 32, 1, 1, 1, 8, 8, 8);
            vmax(sumScratch, sumScratch, sumScratch + 8 * kStep, 32, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            vmax(maxScratch, maxScratch, maxScratch + 4 * kStep, 16, 1, 1, 1, 8, 8, 8);
            vmax(sumScratch, sumScratch, sumScratch + 4 * kStep, 16, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            vmax(maxScratch, maxScratch, maxScratch + 2 * kStep, 8, 1, 1, 1, 8, 8, 8);
            vmax(sumScratch, sumScratch, sumScratch + 2 * kStep, 8, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            vmax(maxScratch, maxScratch, maxScratch + 1 * kStep, 4, 1, 1, 1, 8, 8, 8);
            vmax(sumScratch, sumScratch, sumScratch + 1 * kStep, 4, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            vcmax(maxJVectorUbAddr,      maxScratch, 4, 1, 1, 8, (Order_t)0b10);
            vcmax(maxJVectorUbAddr + 16, sumScratch, 4, 1, 1, 8, (Order_t)0b10);
            pipe_barrier(PIPE_V);

            if (!is_head_section) {
                set_vector_mask(0ULL, 0x000F000FULL);
                vmax(maxJVectorUbAddr, maxJVectorUbAddr, lastMaxJVectorUbAddr, 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
            }
            {
                AscendC::LocalTensor<INPUT_T> brcSrc0(AscendC::TPosition::VECCALC, V15::UB::peak, 8);
                AscendC::LocalTensor<INPUT_T> brcDst0(AscendC::TPosition::VECCALC, V15::UB::broadcast, 128);
                AscendC::LocalTensor<INPUT_T> brcSrc1(AscendC::TPosition::VECCALC, V15::UB::peak + 32, 8);
                AscendC::LocalTensor<INPUT_T> brcDst1(AscendC::TPosition::VECCALC, V15::UB::broadcast + 256, 128);
                AscendC::BrcbRepeatParams brcParams;
                brcParams.dstBlkStride = 1;
                brcParams.dstRepStride = 8;
                AscendC::Brcb(brcDst0, brcSrc0, 1, brcParams);
                AscendC::Brcb(brcDst1, brcSrc1, 1, brcParams);
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
                pipe_barrier(PIPE_V);
            }
            for (int i = 0; i < 4; ++i) {
                auto row0 = buf0 + i * 128;
                auto row1 = buf1 + i * 128;
                vsub(row0, row0, brcBuf + i * 16, 32, 1, 1, 0, 32, 32, 0);
                vsub(row1, row1, brcBuf1 + i * 16, 32, 1, 1, 0, 32, 32, 0);
            }
            pipe_barrier(PIPE_V);

            vexp(buf0, buf0, 128, 1, 1, 8, 8);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            copy_ubuf_to_gm(((__gm__ half *)(attn_score_gm + param_ping_pong[0].section_start_line_offset)),
                            (__ubuf__ half *)buf0, 0, 32, 32, 0, kGmGap32);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            param_ping_pong[0].section_start_line_offset += 2 * kGroupStride;

            vexp(buf1, buf1, 128, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            copy_ubuf_to_gm(((__gm__ half *)(attn_score_gm + param_ping_pong[1].section_start_line_offset)),
                            (__ubuf__ half *)buf1, 0, 32, 32, 0, kGmGap32);
#if V79_ACK_AFTER_P15 && F4_EARLY_ACK
            if (n_pairs == 1 && early_ack) {
                const uint64_t ack_early = 1ULL | (2ULL << 4) | (ack_flag_id << 8);
                ffts_cross_core_sync(PIPE_MTE3, ack_early);
                v79_ack_sent = true;
            }
#endif
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
            param_ping_pong[1].section_start_line_offset += 2 * kGroupStride;
        }

        // --- Cross-Pair Main Loop p = 1..n_pairs-1: SUM(2p-2, 2p-1) || MAX(2p, 2p+1) (12 barriers/iter!) ---
        for (int32_t p = 1; p < n_pairs; ++p) {
            const int32_t g0p = (p - 1) * 2;
            const int32_t g1p = g0p + 1;
            const int32_t g0 = p * 2;
            const int32_t g1 = g0 + 1;

            // Stage 0: SUM L0 for prev pair -> sumScratch[0..16K) & [16..32K), then release V->MTE2 & issue cur pair DMA!
#if V89_EARLY_BANK0
#ifdef V89_DEBUG_COUNTERS
            v89_debug_on_early_bank0();
#endif
            // Weapon #89-B: SUM-A L0 consumes the final PIPE_V read of bank 0 (`buf0`).
            // Release V->MTE2(0) & enqueue bank 0 MTE2 IMMEDIATELY before SUM-B L0 & shared pipe_barrier(PIPE_V)!
            vadd(sumScratch,              buf0, buf0 + 16 * kStep, 64, 1, 1, 1, 8, 8, 8);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            issue_score(attn_score_gm, param_ping_pong[0], 0, ub_attn);

            vadd(sumScratch + 16 * kStep, buf1, buf1 + 16 * kStep, 64, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            issue_score(attn_score_gm, param_ping_pong[1], 1, ub_attn);
#else
            vadd(sumScratch,              buf0, buf0 + 16 * kStep, 64, 1, 1, 1, 8, 8, 8);
            vadd(sumScratch + 16 * kStep, buf1, buf1 + 16 * kStep, 64, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            issue_score(attn_score_gm, param_ping_pong[0], 0, ub_attn);
            issue_score(attn_score_gm, param_ping_pong[1], 1, ub_attn);
#endif

            // Stage 1: SUM L1 runs under DMA flight, freeing [8..16K) and [24..32K) holes!
            vadd(sumScratch,              sumScratch,              sumScratch + 8 * kStep,  32, 1, 1, 1, 8, 8, 8);
            vadd(sumScratch + 16 * kStep, sumScratch + 16 * kStep, sumScratch + 24 * kStep, 32, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            // Stage 2: SUM L2 || MAX-A L0 (into [8..16K) & [24..32K) holes) || MAX-B L0 (into fold[0..16K))
            vadd(sumScratch,              sumScratch,              sumScratch + 4 * kStep,  16, 1, 1, 1, 8, 8, 8);
            vadd(sumScratch + 16 * kStep, sumScratch + 16 * kStep, sumScratch + 20 * kStep, 16, 1, 1, 1, 8, 8, 8);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            vmax(sumScratch + 8 * kStep,  buf0,           buf0 + 16 * kStep, 32, 1, 1, 1, 8, 8, 8);
            vmax(sumScratch + 24 * kStep, buf0 + 8 * kStep, buf0 + 24 * kStep, 32, 1, 1, 1, 8, 8, 8);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
            vmax(maxScratch,              buf1,           buf1 + 16 * kStep, 64, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            // Stage 3: SUM L3 || MAX-A L1 (folds [8..16K) & [24..32K) back contiguous in [8..16K)!) || MAX-B L1
            vadd(sumScratch,              sumScratch,              sumScratch + 2 * kStep,  8,  1, 1, 1, 8, 8, 8);
            vadd(sumScratch + 16 * kStep, sumScratch + 16 * kStep, sumScratch + 18 * kStep, 8,  1, 1, 1, 8, 8, 8);
            vmax(sumScratch + 8 * kStep,  sumScratch + 8 * kStep,  sumScratch + 24 * kStep, 32, 1, 1, 1, 8, 8, 8);
            vmax(maxScratch,              maxScratch,              maxScratch + 8 * kStep,  32, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            // Stage 4: SUM L4 || MAX-A L2 || MAX-B L2
            vadd(sumScratch,              sumScratch,              sumScratch + 1 * kStep,  4,  1, 1, 1, 8, 8, 8);
            vadd(sumScratch + 16 * kStep, sumScratch + 16 * kStep, sumScratch + 17 * kStep, 4,  1, 1, 1, 8, 8, 8);
            vmax(sumScratch + 8 * kStep,  sumScratch + 8 * kStep,  sumScratch + 12 * kStep, 16, 1, 1, 1, 8, 8, 8);
            vmax(maxScratch,              maxScratch,              maxScratch + 4 * kStep,  16, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            // Stage 5: SUM vcadd || MAX-A L3 || MAX-B L3
            vcadd(ljVectorUbAddr + g0p * 4, sumScratch,              4, 1, 1, 8, false);
            vcadd(ljVectorUbAddr + g1p * 4, sumScratch + 16 * kStep, 4, 1, 1, 8, false);
            vmax(sumScratch + 8 * kStep,    sumScratch + 8 * kStep,  sumScratch + 10 * kStep, 8, 1, 1, 1, 8, 8, 8);
            vmax(maxScratch,                maxScratch,              maxScratch + 2 * kStep,  8, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            // Stage 6: MAX-A L4 || MAX-B L4
            vmax(sumScratch + 8 * kStep, sumScratch + 8 * kStep, sumScratch + 9 * kStep, 4, 1, 1, 1, 8, 8, 8);
            vmax(maxScratch,             maxScratch,             maxScratch + 1 * kStep, 4, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            // Stage 7: MAX vcmax (g0, g1)
            vcmax(maxJVectorUbAddr + g0 * 16, sumScratch + 8 * kStep, 4, 1, 1, 8, (Order_t)0b10);
            vcmax(maxJVectorUbAddr + g1 * 16, maxScratch,             4, 1, 1, 8, (Order_t)0b10);
            pipe_barrier(PIPE_V);

            if (!is_head_section) {
                set_vector_mask(0ULL, 0x000F000FULL);
                vmax(maxJVectorUbAddr + g0 * 16, maxJVectorUbAddr + g0 * 16,
                     lastMaxJVectorUbAddr + g0 * 16, 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
            }
            {
                const int32_t maxByteOff0 = V15::UB::peak + g0 * 32;
                const int32_t maxByteOff1 = V15::UB::peak + g1 * 32;
                AscendC::LocalTensor<INPUT_T> brcSrc0(AscendC::TPosition::VECCALC, maxByteOff0, 8);
                AscendC::LocalTensor<INPUT_T> brcDst0(AscendC::TPosition::VECCALC, V15::UB::broadcast, 128);
                AscendC::LocalTensor<INPUT_T> brcSrc1(AscendC::TPosition::VECCALC, maxByteOff1, 8);
                AscendC::LocalTensor<INPUT_T> brcDst1(AscendC::TPosition::VECCALC, V15::UB::broadcast + 256, 128);
                AscendC::BrcbRepeatParams brcParams;
                brcParams.dstBlkStride = 1;
                brcParams.dstRepStride = 8;
                AscendC::Brcb(brcDst0, brcSrc0, 1, brcParams);
                AscendC::Brcb(brcDst1, brcSrc1, 1, brcParams);
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
                pipe_barrier(PIPE_V);
            }
            for (int i = 0; i < 4; ++i) {
                auto row0 = buf0 + i * 128;
                auto row1 = buf1 + i * 128;
                vsub(row0, row0, brcBuf + i * 16, 32, 1, 1, 0, 32, 32, 0);
                vsub(row1, row1, brcBuf1 + i * 16, 32, 1, 1, 0, 32, 32, 0);
            }
            pipe_barrier(PIPE_V);

            vexp(buf0, buf0, 128, 1, 1, 8, 8);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            copy_ubuf_to_gm(((__gm__ half *)(attn_score_gm + param_ping_pong[0].section_start_line_offset)),
                            (__ubuf__ half *)buf0, 0, 32, 32, 0, kGmGap32);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            param_ping_pong[0].section_start_line_offset += 2 * kGroupStride;

            vexp(buf1, buf1, 128, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            copy_ubuf_to_gm(((__gm__ half *)(attn_score_gm + param_ping_pong[1].section_start_line_offset)),
                            (__ubuf__ half *)buf1, 0, 32, 32, 0, kGmGap32);
#if V79_ACK_AFTER_P15 && F4_EARLY_ACK
            if (p == n_pairs - 1 && early_ack) {
                const uint64_t ack_early = 1ULL | (2ULL << 4) | (ack_flag_id << 8);
                ffts_cross_core_sync(PIPE_MTE3, ack_early);
                v79_ack_sent = true;
            }
#endif
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
            param_ping_pong[1].section_start_line_offset += 2 * kGroupStride;
        }

        // --- Epilogue: SUM(2*n_pairs-2) || SUM(2*n_pairs-1) in parallel (6 barriers!) ---
        {
            vadd(sumScratch, buf0, buf0 + 16 * kStep, 64, 1, 1, 1, 8, 8, 8);
            vadd(maxScratch, buf1, buf1 + 16 * kStep, 64, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);

            vadd(sumScratch, sumScratch, sumScratch + 8 * kStep, 32, 1, 1, 1, 8, 8, 8);
            vadd(maxScratch, maxScratch, maxScratch + 8 * kStep, 32, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            vadd(sumScratch, sumScratch, sumScratch + 4 * kStep, 16, 1, 1, 1, 8, 8, 8);
            vadd(maxScratch, maxScratch, maxScratch + 4 * kStep, 16, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            vadd(sumScratch, sumScratch, sumScratch + 2 * kStep, 8, 1, 1, 1, 8, 8, 8);
            vadd(maxScratch, maxScratch, maxScratch + 2 * kStep, 8, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            vadd(sumScratch, sumScratch, sumScratch + 1 * kStep, 4, 1, 1, 1, 8, 8, 8);
            vadd(maxScratch, maxScratch, maxScratch + 1 * kStep, 4, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            vcadd(ljVectorUbAddr + (n_pairs * 2 - 2) * 4, sumScratch, 4, 1, 1, 8, false);
            vcadd(ljVectorUbAddr + (n_pairs * 2 - 1) * 4, maxScratch, 4, 1, 1, 8, false);
            pipe_barrier(PIPE_V);
        }
#endif
#else
        // Weapon #73 DB_DUAL: 2-bank DMA (banks 0,1) + bank 2 as sumScratch (0 extra UB!).
        // Interleaves SUM(g-1) || MAX(g) across all 5 binary-tree levels + vcadd/vcmax (6 merged PIPE_V barriers/group),
        // preserving 100% bit-identical FP16 reduction order and zero hazard via early V->MTE2 release after Level 0!
        issue_score(attn_score_gm, param_ping_pong[0], 0, ub_attn);
        issue_score(attn_score_gm, param_ping_pong[1], 1, ub_attn);

        // --- Prologue g = 0 (bank 0): MAX(0) -> Brcb -> vsub -> vexp -> MTE3(P0) ---
        {
            __ubuf__ INPUT_T *cur_buf = ub_attn.pp_buf_for_attn_score_fp16[0];
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            vmax(maxScratch, cur_buf, cur_buf + 16 * kStep, 64, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmax(maxScratch, maxScratch, maxScratch + 8 * kStep, 32, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmax(maxScratch, maxScratch, maxScratch + 4 * kStep, 16, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmax(maxScratch, maxScratch, maxScratch + 2 * kStep, 8, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmax(maxScratch, maxScratch, maxScratch + 1 * kStep, 4, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vcmax(maxJVectorUbAddr, maxScratch, 4, 1, 1, 8, (Order_t)0b10);
            pipe_barrier(PIPE_V);
            if (!is_head_section) {
                __set_mask(4);
                vmax(maxJVectorUbAddr, maxJVectorUbAddr, lastMaxJVectorUbAddr, 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
            }
            {
                AscendC::LocalTensor<INPUT_T> brcSrc(AscendC::TPosition::VECCALC, V15::UB::peak, 8);
                AscendC::LocalTensor<INPUT_T> brcDst(AscendC::TPosition::VECCALC, V15::UB::broadcast, 128);
                AscendC::BrcbRepeatParams brcParams;
                brcParams.dstBlkStride = 1;
                brcParams.dstRepStride = 8;
                AscendC::Brcb(brcDst, brcSrc, 1, brcParams);
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
                pipe_barrier(PIPE_V);
            }
            for (int i = 0; i < 4; ++i) {
                auto row = cur_buf + i * 128;
                vsub(row, row, brcBuf + i * 16, 32, 1, 1, 0, 32, 32, 0);
            }
            pipe_barrier(PIPE_V);
            vexp(cur_buf, cur_buf, 128, 1, 1, 8, 8);
#if !V127_PHASE_SHIFT_SUM
            pipe_barrier(PIPE_V);
#endif
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            copy_ubuf_to_gm(((__gm__ half *)(attn_score_gm + param_ping_pong[0].section_start_line_offset)),
                            (__ubuf__ half *)cur_buf, 0, 32, 32, 0, kGmGap32);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            param_ping_pong[0].section_start_line_offset += 2 * kGroupStride;
        }

        const int32_t n_groups_db = each_vector_proc_line_num >> 2; // even in [2..16]
#if V127_PHASE_SHIFT_SUM
        // Weapon #127 Phase-Shifted Softmax Loop (-15 PIPE_V barriers/section in main loop, 0 extra UB, 0-diff!):
        //   - vexp(prv) flows directly into vmax L0(cur) with ZERO barrier (disjoint banks 0/1).
        //   - SUM(g-1) shifts +1 stage so vcadd hides inside 128-rep vsub (non-head) or vexp (head)!
        for (int32_t g = 1; g < n_groups_db; ++g) {
            const int cur = g & 1;
            const int prv = 1 - cur;
            const auto cur_ev = score_event(cur);
            const auto prv_ev = score_event(prv);
            __ubuf__ INPUT_T *cur_buf = ub_attn.pp_buf_for_attn_score_fp16[cur];
            __ubuf__ INPUT_T *prv_buf = ub_attn.pp_buf_for_attn_score_fp16[prv];
            auto *ftmp = reinterpret_cast<__ubuf__ float *>(sumScratch + kV102FtmpHalfOff);
            auto *last = ftmp + 512;
            auto *dst_rec32 = reinterpret_cast<__ubuf__ float *>(sumScratch + kV102SumRecsHalfOff) + (g - 1) * 8;

            // Stage 0: MAX L0(cur) pipelines directly behind vexp(prv) -> 1 shared barrier drains both!
            wait_flag(PIPE_MTE2, PIPE_V, cur_ev);
            vmax(maxScratch, cur_buf, cur_buf + 16 * kStep, 64, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            // Stage 1: SUM L0(prv) (releases prv_ev & launches g+1 DMA immediately!) || MAX L1(cur)
            vadd(sumScratch, prv_buf, prv_buf + 16 * kStep, 64, 1, 1, 1, 8, 8, 8);
            set_flag(PIPE_V, PIPE_MTE2, prv_ev);
            if (g + 1 < n_groups_db) {
                issue_score(attn_score_gm, param_ping_pong[prv], prv, ub_attn);
            }
            vmax(maxScratch, maxScratch, maxScratch + 8 * kStep, 32, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            // Stage 2..4: SUM L1..L3 || MAX L2..L4
            vadd(sumScratch, sumScratch, sumScratch + 8 * kStep, 32, 1, 1, 1, 8, 8, 8);
            vmax(maxScratch, maxScratch, maxScratch + 4 * kStep, 16, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            vadd(sumScratch, sumScratch, sumScratch + 4 * kStep, 16, 1, 1, 1, 8, 8, 8);
            vmax(maxScratch, maxScratch, maxScratch + 2 * kStep, 8, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            vadd(sumScratch, sumScratch, sumScratch + 2 * kStep, 8, 1, 1, 1, 8, 8, 8);
            vmax(maxScratch, maxScratch, maxScratch + 1 * kStep, 4, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            // Stage 5: SUM L4 || MAX vcmax
            vadd(sumScratch, sumScratch, sumScratch + 1 * kStep, 4, 1, 1, 1, 8, 8, 8);
            vcmax(maxJVectorUbAddr + g * 16, maxScratch, 4, 1, 1, 8, (Order_t)0b10);
            pipe_barrier(PIPE_V);

            const int32_t maxByteOff = V15::UB::peak + g * 32;
            AscendC::LocalTensor<INPUT_T> brcSrc(AscendC::TPosition::VECCALC, maxByteOff, 8);
            AscendC::LocalTensor<INPUT_T> brcDst(AscendC::TPosition::VECCALC, V15::UB::broadcast, 128);
            AscendC::BrcbRepeatParams brcParams;
            brcParams.dstBlkStride = 1;
            brcParams.dstRepStride = 8;

            if (!is_head_section) {
                // Stage 6: FP32 leaf vconv || maxJ vmax
                __set_mask(64);
                vconv_f162f32(ftmp, sumScratch, 8, 1, 1, 8, 4);
                __set_mask(4);
                vmax(maxJVectorUbAddr + g * 16, maxJVectorUbAddr + g * 16,
                     lastMaxJVectorUbAddr + g * 16, 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);

                // Stage 7: FP32 leaf vadd || Brcb
                __set_mask(64);
                vadd(last, ftmp, ftmp + 64, 4, 1, 1, 1, 8, 16, 16);
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
                AscendC::Brcb(brcDst, brcSrc, 1, brcParams);
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
                pipe_barrier(PIPE_V);

                // Stage 8: FP32 leaf vcadd hidden inside 128-rep vsub!
                __set_mask(64);
                vcadd(dst_rec32, last, 4, 1, 1, 8, false);
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
                for (int i = 0; i < 4; ++i) {
                    auto row = cur_buf + i * 128;
                    vsub(row, row, brcBuf + i * 16, 32, 1, 1, 0, 32, 32, 0);
                }
                pipe_barrier(PIPE_V);

                // Stage 9: vexp -> MTE3 (ZERO trailing PIPE_V barrier!)
                vexp(cur_buf, cur_buf, 128, 1, 1, 8, 8);
            } else {
                // Stage 6 (head): FP32 leaf vconv || Brcb
                __set_mask(64);
                vconv_f162f32(ftmp, sumScratch, 8, 1, 1, 8, 4);
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
                AscendC::Brcb(brcDst, brcSrc, 1, brcParams);
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
                pipe_barrier(PIPE_V);

                // Stage 7 (head): FP32 leaf vadd || 128-rep vsub
                __set_mask(64);
                vadd(last, ftmp, ftmp + 64, 4, 1, 1, 1, 8, 16, 16);
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
                for (int i = 0; i < 4; ++i) {
                    auto row = cur_buf + i * 128;
                    vsub(row, row, brcBuf + i * 16, 32, 1, 1, 0, 32, 32, 0);
                }
                pipe_barrier(PIPE_V);

                // Stage 8 (head): FP32 leaf vcadd (bank 2) || 128-rep vexp (cur_buf) -> MTE3 (ZERO trailing barrier!)
                __set_mask(64);
                vcadd(dst_rec32, last, 4, 1, 1, 8, false);
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
                vexp(cur_buf, cur_buf, 128, 1, 1, 8, 8);
            }
            set_flag(PIPE_V, PIPE_MTE3, cur_ev);
            wait_flag(PIPE_V, PIPE_MTE3, cur_ev);
            copy_ubuf_to_gm(((__gm__ half *)(attn_score_gm + param_ping_pong[cur].section_start_line_offset)),
                            (__ubuf__ half *)cur_buf, 0, 32, 32, 0, kGmGap32);
            set_flag(PIPE_MTE3, PIPE_MTE2, cur_ev);
            param_ping_pong[cur].section_start_line_offset += 2 * kGroupStride;
        }
#else
        // --- Interleaved Main Loop g = 1..n_groups-1: SUM(g-1) || MAX(g) sharing 6 merged PIPE_V barriers! ---
        for (int32_t g = 1; g < n_groups_db; ++g) {
            const int cur = g & 1;
            const int prv = 1 - cur;
            const auto cur_ev = score_event(cur);
            const auto prv_ev = score_event(prv);
            __ubuf__ INPUT_T *cur_buf = ub_attn.pp_buf_for_attn_score_fp16[cur];
            __ubuf__ INPUT_T *prv_buf = ub_attn.pp_buf_for_attn_score_fp16[prv];

#if V79_SUM0_AHEAD
            // Weapon #79-A: SUM0(g-1) reads ONLY P(g-1) in prv_buf (already ready on PIPE_V!).
            // Issue BEFORE waiting Score(g) DMA so SUM0 hides MTE2 latency AND releases prv_ev / launches Score(g+1) earlier!
            vadd(sumScratch, prv_buf, prv_buf + 16 * kStep, 64, 1, 1, 1, 8, 8, 8);
            set_flag(PIPE_V, PIPE_MTE2, prv_ev);
            if (g + 1 < n_groups_db) {
                issue_score(attn_score_gm, param_ping_pong[prv], prv, ub_attn);
            }
            wait_flag(PIPE_MTE2, PIPE_V, cur_ev);
            vmax(maxScratch, cur_buf, cur_buf + 16 * kStep, 64, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
#else
            wait_flag(PIPE_MTE2, PIPE_V, cur_ev);

            // Level 0 (32 -> 16): reads P(g-1) from prv_buf and S(g) from cur_buf into disjoint scratches
            vadd(sumScratch, prv_buf, prv_buf + 16 * kStep, 64, 1, 1, 1, 8, 8, 8);
            vmax(maxScratch, cur_buf, cur_buf + 16 * kStep, 64, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            // prv_buf is now completely consumed by PIPE_V; release V->MTE2 and issue DMA for g+1!
            set_flag(PIPE_V, PIPE_MTE2, prv_ev);
            if (g + 1 < n_groups_db) {
                issue_score(attn_score_gm, param_ping_pong[prv], prv, ub_attn);
            }
#endif

            // Levels 1..4 (16 -> 8 -> 4 -> 2 -> 1) in disjoint sumScratch / maxScratch
            vadd(sumScratch, sumScratch, sumScratch + 8 * kStep, 32, 1, 1, 1, 8, 8, 8);
            vmax(maxScratch, maxScratch, maxScratch + 8 * kStep, 32, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            vadd(sumScratch, sumScratch, sumScratch + 4 * kStep, 16, 1, 1, 1, 8, 8, 8);
            vmax(maxScratch, maxScratch, maxScratch + 4 * kStep, 16, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            vadd(sumScratch, sumScratch, sumScratch + 2 * kStep, 8, 1, 1, 1, 8, 8, 8);
            vmax(maxScratch, maxScratch, maxScratch + 2 * kStep, 8, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            vadd(sumScratch, sumScratch, sumScratch + 1 * kStep, 4, 1, 1, 1, 8, 8, 8);
            vmax(maxScratch, maxScratch, maxScratch + 1 * kStep, 4, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            // Leaf reductions: vcadd(g-1) -> ljVectorUbAddr + (g-1)*4, vcmax(g) -> maxJ + g*16 (disjoint UB!)
#if V102_FP32_SUM
#if V121_INTERLEAVE_LEAF
            {
                // Weapon #121: Interleave FP32 leaf sum (bank 2) with maxJ vmax + Brcb (peak/broadcast):
                // cuts 5 -> 3 PIPE_V barriers (non-head) and 4 -> 2 PIPE_V barriers (head) with 0.000000 RAW-BIT DIFF!
                auto *ftmp = reinterpret_cast<__ubuf__ float *>(sumScratch + kV102FtmpHalfOff);
                auto *last = ftmp + 512;
                auto *dst_rec32 = reinterpret_cast<__ubuf__ float *>(sumScratch + kV102SumRecsHalfOff) + (g - 1) * 8;
                vcmax(maxJVectorUbAddr + g * 16, maxScratch, 4, 1, 1, 8, (Order_t)0b10);
                __set_mask(64);
                vconv_f162f32(ftmp, sumScratch, 8, 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
                if (!is_head_section) {
                    vadd(last, ftmp, ftmp + 64, 4, 1, 1, 1, 8, 16, 16);
                    __set_mask(4);
                    vmax(maxJVectorUbAddr + g * 16, maxJVectorUbAddr + g * 16,
                         lastMaxJVectorUbAddr + g * 16, 1, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    __set_mask(64);
                    vcadd(dst_rec32, last, 4, 1, 1, 8, false);
                    set_vector_mask((uint64_t)-1, (uint64_t)-1);
                    const int32_t maxByteOff = V15::UB::peak + g * 32;
                    AscendC::LocalTensor<INPUT_T> brcSrc(AscendC::TPosition::VECCALC, maxByteOff, 8);
                    AscendC::LocalTensor<INPUT_T> brcDst(AscendC::TPosition::VECCALC, V15::UB::broadcast, 128);
                    AscendC::BrcbRepeatParams brcParams;
                    brcParams.dstBlkStride = 1;
                    brcParams.dstRepStride = 8;
                    AscendC::Brcb(brcDst, brcSrc, 1, brcParams);
                    set_vector_mask((uint64_t)-1, (uint64_t)-1);
                    pipe_barrier(PIPE_V);
                    for (int i = 0; i < 4; ++i) {
                        auto row = cur_buf + i * 128;
                        vsub(row, row, brcBuf + i * 16, 32, 1, 1, 0, 32, 32, 0);
                    }
                } else {
                    vadd(last, ftmp, ftmp + 64, 4, 1, 1, 1, 8, 16, 16);
                    set_vector_mask((uint64_t)-1, (uint64_t)-1);
                    const int32_t maxByteOff = V15::UB::peak + g * 32;
                    AscendC::LocalTensor<INPUT_T> brcSrc(AscendC::TPosition::VECCALC, maxByteOff, 8);
                    AscendC::LocalTensor<INPUT_T> brcDst(AscendC::TPosition::VECCALC, V15::UB::broadcast, 128);
                    AscendC::BrcbRepeatParams brcParams;
                    brcParams.dstBlkStride = 1;
                    brcParams.dstRepStride = 8;
                    AscendC::Brcb(brcDst, brcSrc, 1, brcParams);
                    pipe_barrier(PIPE_V);
                    __set_mask(64);
                    vcadd(dst_rec32, last, 4, 1, 1, 8, false);
                    set_vector_mask((uint64_t)-1, (uint64_t)-1);
                    for (int i = 0; i < 4; ++i) {
                        auto row = cur_buf + i * 128;
                        vsub(row, row, brcBuf + i * 16, 32, 1, 1, 0, 32, 32, 0);
                    }
                }
            }
#else
            vcmax(maxJVectorUbAddr + g * 16, maxScratch, 4, 1, 1, 8, (Order_t)0b10);
            fp32_leaf_sum_to_rec(
                reinterpret_cast<__ubuf__ float *>(sumScratch + kV102SumRecsHalfOff) + (g - 1) * 8,
                sumScratch,
                reinterpret_cast<__ubuf__ float *>(sumScratch + kV102FtmpHalfOff));
            pipe_barrier(PIPE_V);
            if (!is_head_section) {
                __set_mask(4);
                vmax(maxJVectorUbAddr + g * 16, maxJVectorUbAddr + g * 16,
                     lastMaxJVectorUbAddr + g * 16, 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
            }
            {
                const int32_t maxByteOff = V15::UB::peak + g * 32;
                AscendC::LocalTensor<INPUT_T> brcSrc(AscendC::TPosition::VECCALC, maxByteOff, 8);
                AscendC::LocalTensor<INPUT_T> brcDst(AscendC::TPosition::VECCALC, V15::UB::broadcast, 128);
                AscendC::BrcbRepeatParams brcParams;
                brcParams.dstBlkStride = 1;
                brcParams.dstRepStride = 8;
                AscendC::Brcb(brcDst, brcSrc, 1, brcParams);
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
                pipe_barrier(PIPE_V);
            }
            for (int i = 0; i < 4; ++i) {
                auto row = cur_buf + i * 128;
                vsub(row, row, brcBuf + i * 16, 32, 1, 1, 0, 32, 32, 0);
            }
#endif
#else
            vcadd(ljVectorUbAddr + (g - 1) * 4, sumScratch, 4, 1, 1, 8, false);
            vcmax(maxJVectorUbAddr + g * 16, maxScratch, 4, 1, 1, 8, (Order_t)0b10);
            pipe_barrier(PIPE_V);
            if (!is_head_section) {
                __set_mask(4);
                vmax(maxJVectorUbAddr + g * 16, maxJVectorUbAddr + g * 16,
                     lastMaxJVectorUbAddr + g * 16, 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
            }
            {
                const int32_t maxByteOff = V15::UB::peak + g * 32;
                AscendC::LocalTensor<INPUT_T> brcSrc(AscendC::TPosition::VECCALC, maxByteOff, 8);
                AscendC::LocalTensor<INPUT_T> brcDst(AscendC::TPosition::VECCALC, V15::UB::broadcast, 128);
                AscendC::BrcbRepeatParams brcParams;
                brcParams.dstBlkStride = 1;
                brcParams.dstRepStride = 8;
                AscendC::Brcb(brcDst, brcSrc, 1, brcParams);
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
                pipe_barrier(PIPE_V);
            }
            for (int i = 0; i < 4; ++i) {
                auto row = cur_buf + i * 128;
                vsub(row, row, brcBuf + i * 16, 32, 1, 1, 0, 32, 32, 0);
            }
#endif
            pipe_barrier(PIPE_V);
            vexp(cur_buf, cur_buf, 128, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            set_flag(PIPE_V, PIPE_MTE3, cur_ev);
            wait_flag(PIPE_V, PIPE_MTE3, cur_ev);
            copy_ubuf_to_gm(((__gm__ half *)(attn_score_gm + param_ping_pong[cur].section_start_line_offset)),
                            (__ubuf__ half *)cur_buf, 0, 32, 32, 0, kGmGap32);
#if V79_ACK_AFTER_P15 && F4_EARLY_ACK
            // Weapon #79-B: Final group is the last GM write of this section; release Cube PROB_READY immediately on PIPE_MTE3!
            if (g == n_groups_db - 1 && early_ack) {
                const uint64_t ack_early = 1ULL | (2ULL << 4) | (ack_flag_id << 8);
                ffts_cross_core_sync(PIPE_MTE3, ack_early);
                v79_ack_sent = true;
            }
#endif
            set_flag(PIPE_MTE3, PIPE_MTE2, cur_ev);
            param_ping_pong[cur].section_start_line_offset += 2 * kGroupStride;
        }
#endif

        // --- Epilogue: SUM(15) on bank 1 ---
        {
            __ubuf__ INPUT_T *last_buf = ub_attn.pp_buf_for_attn_score_fp16[1];
#if V80_EPILOGUE_SUB_OVERLAP
            if (!is_head_section) {
                // Weapon #80-FA: Overlap vsub(DIFF, lastMaxJ, maxJ) + copy(lastMaxJ, maxJ) + PIPE_S alphaRows
                // compaction inside the 6-level SUM(15) epilogue, and write vadd directly to lastLj on non-tail!
                constexpr int alphaRepeats = V15::UB::record / 256;
                vadd(sumScratch, last_buf, last_buf + 16 * kStep, 64, 1, 1, 1, 8, 8, 8);
                vsub(subMaxValueResultVectorUbAddr, lastMaxJVectorUbAddr,
                     maxJVectorUbAddr, alphaRepeats, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                set_flag(PIPE_V, PIPE_S, EVENT_ID4);
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
                if (!is_tail_section) {
                    copy_ubuf_to_ubuf(lastMaxJVectorUbAddr, maxJVectorUbAddr,
                                      0, 1, V15::UB::record / 32, 0, 0);
                }
                vadd(sumScratch, sumScratch, sumScratch + 8 * kStep, 32, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vadd(sumScratch, sumScratch, sumScratch + 4 * kStep, 16, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vadd(sumScratch, sumScratch, sumScratch + 2 * kStep, 8, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vadd(sumScratch, sumScratch, sumScratch + 1 * kStep, 4, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vcadd(ljVectorUbAddr + 15 * 4, sumScratch, 4, 1, 1, 8, false);
                pipe_barrier(PIPE_V);
                __set_mask(64);
                vconv_f162f32(ljVectorUbAddr_fp32, ljVectorUbAddr, 1, 1, 1, 8, 4);
#if F4_EARLY_ACK
                if (early_ack && !v79_ack_sent) {
                    const uint64_t ack_early = 1ULL | (2ULL << 4) | (ack_flag_id << 8);
                    ffts_cross_core_sync(PIPE_MTE3, ack_early);
                    v79_ack_sent = true;
                }
#endif
                wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
                uint64_t live = 0;
                auto words = reinterpret_cast<__ubuf__ uint64_t *>(subMaxValueResultVectorUbAddr);
                for (int g = 0; g < 8; ++g) {
                    const uint64_t a = words[8 * g];
                    const uint64_t b = words[8 * g + 4];
                    if ((a | b) & 0x7fff7fff7fff7fffULL) {
                        words[2 * g] = a;
                        words[2 * g + 1] = b;
                        live |= 0xffULL << (8 * g);
                    }
                }
                alphaRows[diag_offset / 64] = live;
                if (live) {
                    set_flag(PIPE_S, PIPE_V, EVENT_ID4);
                    wait_flag(PIPE_S, PIPE_V, EVENT_ID4);
                    set_vector_mask(0, live);
                    vexp(subMaxValueResultVectorUbAddr, subMaxValueResultVectorUbAddr, 1, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    vadds(subMaxValueResultVectorUbAddr, subMaxValueResultVectorUbAddr, FP16_SMALL_NUM, 1, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    vconv_f162f32(subMaxValueResultVectorUbAddr_fp32, subMaxValueResultVectorUbAddr, 1, 1, 1, 8, 4);
                    pipe_barrier(PIPE_V);
                    vmul(lastLjVectorUbAddr, lastLjVectorUbAddr, subMaxValueResultVectorUbAddr_fp32, 1, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                } else {
                    pipe_barrier(PIPE_V);
                }
                __set_mask(64);
                vadd(is_tail_section ? ljVectorUbAddr_fp32 : lastLjVectorUbAddr,
                     ljVectorUbAddr_fp32, lastLjVectorUbAddr, 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                set_vector_mask(~uint64_t(0), ~uint64_t(0));
            } else {
                vadd(sumScratch, last_buf, last_buf + 16 * kStep, 64, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
                if (!is_tail_section) {
                    copy_ubuf_to_ubuf(lastMaxJVectorUbAddr, maxJVectorUbAddr,
                                      0, 1, V15::UB::record / 32, 0, 0);
                }
                vadd(sumScratch, sumScratch, sumScratch + 8 * kStep, 32, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vadd(sumScratch, sumScratch, sumScratch + 4 * kStep, 16, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vadd(sumScratch, sumScratch, sumScratch + 2 * kStep, 8, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vadd(sumScratch, sumScratch, sumScratch + 1 * kStep, 4, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vcadd(ljVectorUbAddr + 15 * 4, sumScratch, 4, 1, 1, 8, false);
                pipe_barrier(PIPE_V);
                __set_mask(64);
                vconv_f162f32(is_tail_section ? ljVectorUbAddr_fp32 : lastLjVectorUbAddr,
                              ljVectorUbAddr, 1, 1, 1, 8, 4);
                set_vector_mask(~uint64_t(0), ~uint64_t(0));
                pipe_barrier(PIPE_V);
            }
            v80_tail_done = true;
#elif V123_FP32_EPILOGUE_OVERLAP
            {
                // Weapon #123: 100% Race-Free FP32 Epilogue Overlap (-7 PIPE_V barriers/section, 0.000000 RAW-BIT DIFF!).
                auto *ftmp = reinterpret_cast<__ubuf__ float *>(sumScratch + kV102FtmpHalfOff);
                auto *last = ftmp + 512;
                auto *dst_rec32 = reinterpret_cast<__ubuf__ float *>(sumScratch + kV102SumRecsHalfOff) + (n_groups_db - 1) * 8;
                auto srec = reinterpret_cast<__ubuf__ uint64_t *>(sumScratch + kV102SumRecsHalfOff);
                const int n_g4 = n_groups_db;
                if (!is_head_section) {
                    constexpr int alphaRepeats = V15::UB::record / 256;
#if V127_PHASE_SHIFT_SUM
                    // vsub(DIFF) is 100% disjoint from last_buf: pipelines behind vexp(g=15) -> 1 barrier drains BOTH!
                    vsub(subMaxValueResultVectorUbAddr, lastMaxJVectorUbAddr,
                         maxJVectorUbAddr, alphaRepeats, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    set_flag(PIPE_V, PIPE_S, EVENT_ID4);
                    if (!is_tail_section) {
                        copy_ubuf_to_ubuf(lastMaxJVectorUbAddr, maxJVectorUbAddr, 0, 1, V15::UB::record / 32, 0, 0);
                    }
                    vadd(sumScratch, last_buf, last_buf + 16 * kStep, 64, 1, 1, 1, 8, 8, 8);
                    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
                    pipe_barrier(PIPE_V);
#else
                    vadd(sumScratch, last_buf, last_buf + 16 * kStep, 64, 1, 1, 1, 8, 8, 8);
                    vsub(subMaxValueResultVectorUbAddr, lastMaxJVectorUbAddr,
                         maxJVectorUbAddr, alphaRepeats, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    set_flag(PIPE_V, PIPE_S, EVENT_ID4);
                    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
                    if (!is_tail_section) {
                        copy_ubuf_to_ubuf(lastMaxJVectorUbAddr, maxJVectorUbAddr, 0, 1, V15::UB::record / 32, 0, 0);
                    }
#endif
                    vadd(sumScratch, sumScratch, sumScratch + 8 * kStep, 32, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    vadd(sumScratch, sumScratch, sumScratch + 4 * kStep, 16, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    vadd(sumScratch, sumScratch, sumScratch + 2 * kStep, 8, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
#if F4_EARLY_ACK
                    if (early_ack && !v79_ack_sent) {
                        const uint64_t ack_early = 1ULL | (2ULL << 4) | (ack_flag_id << 8);
                        ffts_cross_core_sync(PIPE_MTE3, ack_early);
                        v79_ack_sent = true;
                    }
#endif
                    wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
                    uint64_t live = 0;
                    auto words = reinterpret_cast<__ubuf__ uint64_t *>(subMaxValueResultVectorUbAddr);
                    const int n_g8 = each_vector_proc_line_num >> 3;
                    for (int g = 0; g < n_g8; ++g) {
                        const uint64_t a = words[8 * g];
                        const uint64_t b = words[8 * g + 4];
                        words[2 * g] = a;
                        words[2 * g + 1] = b;
                        if ((a | b) & 0x7fff7fff7fff7fffULL) {
                            live |= 0xffULL << (8 * g);
                        }
                    }
                    alphaRows[diag_offset / 64] = live;
                    auto slj = reinterpret_cast<__ubuf__ uint64_t *>(ljVectorUbAddr_fp32);
                    for (int g = 0; g < n_g4 - 1; ++g) {
                        slj[2 * g]     = srec[4 * g];
                        slj[2 * g + 1] = srec[4 * g + 1];
                    }
                    set_flag(PIPE_S, PIPE_V, EVENT_ID4);
                    wait_flag(PIPE_S, PIPE_V, EVENT_ID4);

                    // Interleave SUM(15) L4 + FP32 leaf (4 stages) with all 4 alpha ops (disjoint UB)!
                    set_vector_mask(~uint64_t(0), ~uint64_t(0));
                    vadd(sumScratch, sumScratch, sumScratch + 1 * kStep, 4, 1, 1, 1, 8, 8, 8);
                    if (live) {
                        set_vector_mask(0, live);
                        vexp(subMaxValueResultVectorUbAddr, subMaxValueResultVectorUbAddr, 1, 1, 1, 8, 8);
                    }
                    pipe_barrier(PIPE_V);

                    __set_mask(64);
                    vconv_f162f32(ftmp, sumScratch, 8, 1, 1, 8, 4);
                    if (live) {
                        set_vector_mask(0, live);
                        vadds(subMaxValueResultVectorUbAddr, subMaxValueResultVectorUbAddr, FP16_SMALL_NUM, 1, 1, 1, 8, 8);
                    }
                    pipe_barrier(PIPE_V);

                    __set_mask(64);
                    vadd(last, ftmp, ftmp + 64, 4, 1, 1, 1, 8, 16, 16);
                    if (live) {
                        set_vector_mask(0, live);
                        vconv_f162f32(subMaxValueResultVectorUbAddr_fp32, subMaxValueResultVectorUbAddr, 1, 1, 1, 8, 4);
                    }
                    pipe_barrier(PIPE_V);

                    __set_mask(64);
                    vcadd(dst_rec32, last, 4, 1, 1, 8, false);
                    if (live) {
                        set_vector_mask(0, live);
                        vmul(lastLjVectorUbAddr, lastLjVectorUbAddr, subMaxValueResultVectorUbAddr_fp32, 1, 1, 1, 1, 8, 8, 8);
                    }
                    pipe_barrier(PIPE_V);
                    set_flag(PIPE_V, PIPE_S, EVENT_ID5);
                    wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
                    slj[2 * (n_g4 - 1)]     = srec[4 * (n_g4 - 1)];
                    slj[2 * (n_g4 - 1) + 1] = srec[4 * (n_g4 - 1) + 1];
                    set_flag(PIPE_S, PIPE_V, EVENT_ID5);
                    wait_flag(PIPE_S, PIPE_V, EVENT_ID5);
                    __set_mask(each_vector_proc_line_num);
                    vadd(is_tail_section ? ljVectorUbAddr_fp32 : lastLjVectorUbAddr,
                         ljVectorUbAddr_fp32, lastLjVectorUbAddr, 1, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    set_vector_mask(~uint64_t(0), ~uint64_t(0));
                } else {
#if V127_PHASE_SHIFT_SUM
                    // Head section: copy(lastMaxJ) pipelines behind vexp(g=15)||vcadd(g=14) -> 1 barrier drains all!
                    if (!is_tail_section) {
                        copy_ubuf_to_ubuf(lastMaxJVectorUbAddr, maxJVectorUbAddr, 0, 1, V15::UB::record / 32, 0, 0);
                    }
                    pipe_barrier(PIPE_V);
                    set_flag(PIPE_V, PIPE_S, EVENT_ID4);
                    vadd(sumScratch, last_buf, last_buf + 16 * kStep, 64, 1, 1, 1, 8, 8, 8);
                    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
                    pipe_barrier(PIPE_V);
#else
                    vadd(sumScratch, last_buf, last_buf + 16 * kStep, 64, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    set_flag(PIPE_V, PIPE_S, EVENT_ID4);
                    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
                    if (!is_tail_section) {
                        copy_ubuf_to_ubuf(lastMaxJVectorUbAddr, maxJVectorUbAddr, 0, 1, V15::UB::record / 32, 0, 0);
                    }
#endif
                    vadd(sumScratch, sumScratch, sumScratch + 8 * kStep, 32, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    vadd(sumScratch, sumScratch, sumScratch + 4 * kStep, 16, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    vadd(sumScratch, sumScratch, sumScratch + 2 * kStep, 8, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    vadd(sumScratch, sumScratch, sumScratch + 1 * kStep, 4, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    fp32_leaf_sum_to_rec(dst_rec32, sumScratch, ftmp);
                    pipe_barrier(PIPE_V);
                    set_flag(PIPE_V, PIPE_S, EVENT_ID5);
#if F4_EARLY_ACK
                    if (early_ack && !v79_ack_sent) {
                        const uint64_t ack_early = 1ULL | (2ULL << 4) | (ack_flag_id << 8);
                        ffts_cross_core_sync(PIPE_MTE3, ack_early);
                        v79_ack_sent = true;
                    }
#endif
                    auto slj_dst = reinterpret_cast<__ubuf__ uint64_t *>(is_tail_section ? ljVectorUbAddr_fp32 : lastLjVectorUbAddr);
                    wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
                    for (int g = 0; g < n_g4 - 1; ++g) {
                        slj_dst[2 * g]     = srec[4 * g];
                        slj_dst[2 * g + 1] = srec[4 * g + 1];
                    }
                    wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
                    slj_dst[2 * (n_g4 - 1)]     = srec[4 * (n_g4 - 1)];
                    slj_dst[2 * (n_g4 - 1) + 1] = srec[4 * (n_g4 - 1) + 1];
                    set_flag(PIPE_S, PIPE_V, EVENT_ID5);
                    wait_flag(PIPE_S, PIPE_V, EVENT_ID5);
                    set_vector_mask(~uint64_t(0), ~uint64_t(0));
                }
                v80_tail_done = true;
            }
#else
#if V80_EARLY_DIFF_ONLY
            if (!is_head_section) {
                constexpr int alphaRepeats = V15::UB::record / 256;
                __set_mask(rowPerTime == 16 ? 64 : 128);
                vsub(subMaxValueResultVectorUbAddr, lastMaxJVectorUbAddr,
                     maxJVectorUbAddr, alphaRepeats, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                set_flag(PIPE_V, PIPE_S, EVENT_ID4);
                set_vector_mask(~uint64_t(0), ~uint64_t(0));
                v80_diff_issued = true;
            }
#endif
#if V127_PHASE_SHIFT_SUM
            // Drain unbarriered vexp(g=15) [+ head vcadd(g=14)] before SUM(15) L0 reads last_buf!
            pipe_barrier(PIPE_V);
#endif
            vadd(sumScratch, last_buf, last_buf + 16 * kStep, 64, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            vadd(sumScratch, sumScratch, sumScratch + 8 * kStep, 32, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(sumScratch, sumScratch, sumScratch + 4 * kStep, 16, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(sumScratch, sumScratch, sumScratch + 2 * kStep, 8, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(sumScratch, sumScratch, sumScratch + 1 * kStep, 4, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
#if V102_FP32_SUM
            fp32_leaf_sum_to_rec(
                reinterpret_cast<__ubuf__ float *>(sumScratch + kV102SumRecsHalfOff) + (n_groups_db - 1) * 8,
                sumScratch,
                reinterpret_cast<__ubuf__ float *>(sumScratch + kV102FtmpHalfOff));
            pipe_barrier(PIPE_V);
#if V80_EARLY_DIFF_ONLY
            if (v80_diff_issued) {
                set_flag(PIPE_V, PIPE_S, EVENT_ID5);
            }
#endif
#else
            vcadd(ljVectorUbAddr + (n_groups_db - 1) * 4, sumScratch, 4, 1, 1, 8, false);
            pipe_barrier(PIPE_V);
#endif
#endif
        }
#endif
#endif

#if F4_EARLY_ACK
        if (early_ack && !v79_ack_sent) {
            const uint64_t ack_early = 1ULL | (2ULL << 4) | (ack_flag_id << 8);
            ffts_cross_core_sync(PIPE_MTE3, ack_early);
        }
#else
        (void)early_ack;
        (void)ack_flag_id;
        (void)v79_ack_sent;
#endif
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    }
#endif

#if V90_SHORT_DB_DUAL > 0
    // Weapon #90-S: Pure 1-Group-at-a-Time #73 DB_DUAL for ALL Short & Tail-Masked Sections (ZERO dual4!).
    // Interleaves SUM(g-1) || MAX(g) across exact First-16 + Tail-(2/4/8) FP16 tree for all even B in [2..32]
    // and all lane_rows in {8, 16, 24, 32, 40, 48, 56, 64}, preserving 100% 0.000000 RAW-BIT EQUALITY!
    if (!ran_r8 && !ran_v73 &&
        !T13_NZ &&
        !V15::useKMajor(q_seq_len) &&
        section_block_nums >= 2 &&
        section_block_nums <= 32 &&
        ((section_block_nums & 1) == 0) &&
        (!mask_tail || windowLen == 0 || (windowLen > 0 && windowLen < 256)) &&
        (SCALE == 1.0f) &&
        rowPerTime == 4 &&
        each_vector_proc_line_num >= 8 &&
        each_vector_proc_line_num <= 64 &&
        ((each_vector_proc_line_num & 7) == 0) &&
        cont_init_flags &&
        cont_drain_flags &&
        !cont_first_prefetched &&
        cont_next_slot_offset < 0)
    {
        ran_v73 = true;
#if V73_HIT_PROBE
        v90_short_hits += 1;
#endif
#ifdef V90_DEBUG_COUNTERS
        v90_debug_on_short_db();
#endif
        constexpr int32_t kStep = BASE_BLOCK_SIDE_LEN * 4;
        constexpr int32_t kGroupStride = BASE_BLOCK_SIDE_LEN * 4;
        constexpr int32_t kGmGap32 = (BASE_BLOCK_DATA_NUM - 4 * BASE_BLOCK_SIDE_LEN) / 16;
        const int32_t B = section_block_nums;
        const int32_t all_blks = B + padding;
        const bool do_tail_mask = mask_tail && (windowLen != 0);
        const int32_t tailLen = do_tail_mask ? ((256 - windowLen) % BASE_BLOCK_SIDE_LEN) : 0;
        const int32_t pad_block_num = (do_tail_mask && windowLen >= 128) ? 2 : 1;
        const half kMaskVal = half(-60000);
        const int32_t n_groups_s = each_vector_proc_line_num >> 2; // even in [2..16]

        bool v79_ack_sent = false;
        for (int bank = 0; bank < 2; ++bank) {
            param_ping_pong[bank].section_start_line_offset = local_section_start_line_offset + bank * kGroupStride;
            param_ping_pong[bank].section_block_num = B;
            param_ping_pong[bank].section_padding_block_num = padding;
            auto ev = score_event(bank);
            set_flag(PIPE_MTE3, PIPE_MTE2, ev);
            set_flag(PIPE_V, PIPE_MTE2, ev);
        }

        __ubuf__ INPUT_T *maxScratch = ub_attn.buf_for_cacl_rowmax_fp16;
        __ubuf__ INPUT_T *sumScratch = ub_attn.pp_buf_for_attn_score_fp16[2];
        __ubuf__ INPUT_T *brcBuf = ub_attn.buf_for_vbrcb_rowmax_fp16;

        issue_score(attn_score_gm, param_ping_pong[0], 0, ub_attn);
        issue_score(attn_score_gm, param_ping_pong[1], 1, ub_attn);

        // --- Prologue g = 0 (bank 0): mask/pad -> MAX(0) -> Brcb -> vsub -> vexp -> MTE3(0) -> zero-pad ---
        {
            __ubuf__ INPUT_T *cur_buf = ub_attn.pp_buf_for_attn_score_fp16[0];
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            if (do_tail_mask && windowLen >= 128) {
                vector_dup(cur_buf + (B - 1) * kStep, (INPUT_T)kMaskVal, 4, 1, 1, 8, 1);
            }
            if (padding > 0) {
                vector_dup(cur_buf + B * kStep, INPUT_T(PADDING_FOR_MAX2), padding * 4, 1, 1, 8, 8);
            }
            if (padding > 0 || (do_tail_mask && windowLen >= 128)) {
                pipe_barrier(PIPE_V);
            }
            if (do_tail_mask && tailLen != 0) {
                __set_reverse_mask(tailLen);
                vector_dup(cur_buf + (B - pad_block_num) * kStep, (INPUT_T)kMaskVal, 4, 1, 1, 8, 1);
                pipe_barrier(PIPE_V);
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
            }

            db_dual_short_reduce<false, true>(
                sumScratch, cur_buf, maxScratch, cur_buf, all_blks,
                0, EVENT_ID0, false, attn_score_gm, param_ping_pong, ub_attn);

            vcmax(maxJVectorUbAddr, maxScratch, 4, 1, 1, 8, (Order_t)0b10);
            pipe_barrier(PIPE_V);
            if (!is_head_section) {
                __set_mask(4);
                vmax(maxJVectorUbAddr, maxJVectorUbAddr, lastMaxJVectorUbAddr, 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
            }
            {
                AscendC::LocalTensor<INPUT_T> brcSrc(AscendC::TPosition::VECCALC, V15::UB::peak, 8);
                AscendC::LocalTensor<INPUT_T> brcDst(AscendC::TPosition::VECCALC, V15::UB::broadcast, 128);
                AscendC::BrcbRepeatParams brcParams;
                brcParams.dstBlkStride = 1;
                brcParams.dstRepStride = 8;
                AscendC::Brcb(brcDst, brcSrc, 1, brcParams);
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
                pipe_barrier(PIPE_V);
            }
            for (int i = 0; i < 4; ++i) {
                auto row = cur_buf + i * 128;
                vsub(row, row, brcBuf + i * 16, B, 1, 1, 0, 32, 32, 0);
            }
            pipe_barrier(PIPE_V);
            vexp(cur_buf, cur_buf, B * 4, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            copy_ubuf_to_gm(((__gm__ half *)(attn_score_gm + param_ping_pong[0].section_start_line_offset)),
                            (__ubuf__ half *)cur_buf, 0, B, 32, 0, kGmGap32);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            param_ping_pong[0].section_start_line_offset += 2 * kGroupStride;
            if (padding > 0) {
                vector_dup(cur_buf + B * kStep, INPUT_T(0), padding * 4, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
            }
        }

        // --- Interleaved Main Loop g = 1..n_groups_s-1: SUM(g-1) || MAX(g) sharing every PIPE_V barrier! ---
        for (int32_t g = 1; g < n_groups_s; ++g) {
            const int cur = g & 1;
            const int prv = 1 - cur;
            const auto cur_ev = score_event(cur);
            const auto prv_ev = score_event(prv);
            __ubuf__ INPUT_T *cur_buf = ub_attn.pp_buf_for_attn_score_fp16[cur];
            __ubuf__ INPUT_T *prv_buf = ub_attn.pp_buf_for_attn_score_fp16[prv];

            wait_flag(PIPE_MTE2, PIPE_V, cur_ev);
            if (do_tail_mask && windowLen >= 128) {
                vector_dup(cur_buf + (B - 1) * kStep, (INPUT_T)kMaskVal, 4, 1, 1, 8, 1);
            }
            if (padding > 0) {
                vector_dup(cur_buf + B * kStep, INPUT_T(PADDING_FOR_MAX2), padding * 4, 1, 1, 8, 8);
            }
            if (padding > 0 || (do_tail_mask && windowLen >= 128)) {
                pipe_barrier(PIPE_V);
            }
            if (do_tail_mask && tailLen != 0) {
                __set_reverse_mask(tailLen);
                vector_dup(cur_buf + (B - pad_block_num) * kStep, (INPUT_T)kMaskVal, 4, 1, 1, 8, 1);
                pipe_barrier(PIPE_V);
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
            }

            db_dual_short_reduce<true, true>(
                sumScratch, prv_buf, maxScratch, cur_buf, all_blks,
                prv, prv_ev, (g + 1 < n_groups_s), attn_score_gm, param_ping_pong, ub_attn);

#if V102_FP32_SUM
#if V121_INTERLEAVE_LEAF
            {
                // Weapon #121: Interleave FP32 leaf sum (bank 2) with maxJ vmax + Brcb (peak/broadcast):
                // cuts 5 -> 3 PIPE_V barriers (non-head) and 4 -> 2 PIPE_V barriers (head) with 0.000000 RAW-BIT DIFF!
                auto *ftmp = reinterpret_cast<__ubuf__ float *>(sumScratch + kV102FtmpHalfOff);
                auto *last = ftmp + 512;
                auto *dst_rec32 = reinterpret_cast<__ubuf__ float *>(sumScratch + kV102SumRecsHalfOff) + (g - 1) * 8;
                vcmax(maxJVectorUbAddr + g * 16, maxScratch, 4, 1, 1, 8, (Order_t)0b10);
                __set_mask(64);
                vconv_f162f32(ftmp, sumScratch, 8, 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
                if (!is_head_section) {
                    vadd(last, ftmp, ftmp + 64, 4, 1, 1, 1, 8, 16, 16);
                    __set_mask(4);
                    vmax(maxJVectorUbAddr + g * 16, maxJVectorUbAddr + g * 16,
                         lastMaxJVectorUbAddr + g * 16, 1, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    __set_mask(64);
                    vcadd(dst_rec32, last, 4, 1, 1, 8, false);
                    set_vector_mask((uint64_t)-1, (uint64_t)-1);
                    const int32_t maxByteOff = V15::UB::peak + g * 32;
                    AscendC::LocalTensor<INPUT_T> brcSrc(AscendC::TPosition::VECCALC, maxByteOff, 8);
                    AscendC::LocalTensor<INPUT_T> brcDst(AscendC::TPosition::VECCALC, V15::UB::broadcast, 128);
                    AscendC::BrcbRepeatParams brcParams;
                    brcParams.dstBlkStride = 1;
                    brcParams.dstRepStride = 8;
                    AscendC::Brcb(brcDst, brcSrc, 1, brcParams);
                    set_vector_mask((uint64_t)-1, (uint64_t)-1);
                    pipe_barrier(PIPE_V);
                    for (int i = 0; i < 4; ++i) {
                        auto row = cur_buf + i * 128;
                        vsub(row, row, brcBuf + i * 16, B, 1, 1, 0, 32, 32, 0);
                    }
                } else {
                    vadd(last, ftmp, ftmp + 64, 4, 1, 1, 1, 8, 16, 16);
                    set_vector_mask((uint64_t)-1, (uint64_t)-1);
                    const int32_t maxByteOff = V15::UB::peak + g * 32;
                    AscendC::LocalTensor<INPUT_T> brcSrc(AscendC::TPosition::VECCALC, maxByteOff, 8);
                    AscendC::LocalTensor<INPUT_T> brcDst(AscendC::TPosition::VECCALC, V15::UB::broadcast, 128);
                    AscendC::BrcbRepeatParams brcParams;
                    brcParams.dstBlkStride = 1;
                    brcParams.dstRepStride = 8;
                    AscendC::Brcb(brcDst, brcSrc, 1, brcParams);
                    pipe_barrier(PIPE_V);
                    __set_mask(64);
                    vcadd(dst_rec32, last, 4, 1, 1, 8, false);
                    set_vector_mask((uint64_t)-1, (uint64_t)-1);
                    for (int i = 0; i < 4; ++i) {
                        auto row = cur_buf + i * 128;
                        vsub(row, row, brcBuf + i * 16, B, 1, 1, 0, 32, 32, 0);
                    }
                }
            }
#else
            vcmax(maxJVectorUbAddr + g * 16, maxScratch, 4, 1, 1, 8, (Order_t)0b10);
            fp32_leaf_sum_to_rec(
                reinterpret_cast<__ubuf__ float *>(sumScratch + kV102SumRecsHalfOff) + (g - 1) * 8,
                sumScratch,
                reinterpret_cast<__ubuf__ float *>(sumScratch + kV102FtmpHalfOff));
            pipe_barrier(PIPE_V);
            if (!is_head_section) {
                __set_mask(4);
                vmax(maxJVectorUbAddr + g * 16, maxJVectorUbAddr + g * 16,
                     lastMaxJVectorUbAddr + g * 16, 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
            }
            {
                const int32_t maxByteOff = V15::UB::peak + g * 32;
                AscendC::LocalTensor<INPUT_T> brcSrc(AscendC::TPosition::VECCALC, maxByteOff, 8);
                AscendC::LocalTensor<INPUT_T> brcDst(AscendC::TPosition::VECCALC, V15::UB::broadcast, 128);
                AscendC::BrcbRepeatParams brcParams;
                brcParams.dstBlkStride = 1;
                brcParams.dstRepStride = 8;
                AscendC::Brcb(brcDst, brcSrc, 1, brcParams);
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
                pipe_barrier(PIPE_V);
            }
            for (int i = 0; i < 4; ++i) {
                auto row = cur_buf + i * 128;
                vsub(row, row, brcBuf + i * 16, B, 1, 1, 0, 32, 32, 0);
            }
#endif
#else
            vcadd(ljVectorUbAddr + (g - 1) * 4, sumScratch, 4, 1, 1, 8, false);
            vcmax(maxJVectorUbAddr + g * 16, maxScratch, 4, 1, 1, 8, (Order_t)0b10);
            pipe_barrier(PIPE_V);
            if (!is_head_section) {
                __set_mask(4);
                vmax(maxJVectorUbAddr + g * 16, maxJVectorUbAddr + g * 16,
                     lastMaxJVectorUbAddr + g * 16, 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
            }
            {
                const int32_t maxByteOff = V15::UB::peak + g * 32;
                AscendC::LocalTensor<INPUT_T> brcSrc(AscendC::TPosition::VECCALC, maxByteOff, 8);
                AscendC::LocalTensor<INPUT_T> brcDst(AscendC::TPosition::VECCALC, V15::UB::broadcast, 128);
                AscendC::BrcbRepeatParams brcParams;
                brcParams.dstBlkStride = 1;
                brcParams.dstRepStride = 8;
                AscendC::Brcb(brcDst, brcSrc, 1, brcParams);
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
                pipe_barrier(PIPE_V);
            }
            for (int i = 0; i < 4; ++i) {
                auto row = cur_buf + i * 128;
                vsub(row, row, brcBuf + i * 16, B, 1, 1, 0, 32, 32, 0);
            }
#endif
            pipe_barrier(PIPE_V);
            vexp(cur_buf, cur_buf, B * 4, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            set_flag(PIPE_V, PIPE_MTE3, cur_ev);
            wait_flag(PIPE_V, PIPE_MTE3, cur_ev);
            copy_ubuf_to_gm(((__gm__ half *)(attn_score_gm + param_ping_pong[cur].section_start_line_offset)),
                            (__ubuf__ half *)cur_buf, 0, B, 32, 0, kGmGap32);
#if V79_ACK_AFTER_P15 && F4_EARLY_ACK
            if (g == n_groups_s - 1 && early_ack) {
                const uint64_t ack_early = 1ULL | (2ULL << 4) | (ack_flag_id << 8);
                ffts_cross_core_sync(PIPE_MTE3, ack_early);
                v79_ack_sent = true;
            }
#endif
            set_flag(PIPE_MTE3, PIPE_MTE2, cur_ev);
            param_ping_pong[cur].section_start_line_offset += 2 * kGroupStride;
            if (padding > 0) {
                vector_dup(cur_buf + B * kStep, INPUT_T(0), padding * 4, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
            }
        }

        // --- Epilogue: SUM(n_groups_s - 1) on bank 1 ---
        {
            __ubuf__ INPUT_T *last_buf = ub_attn.pp_buf_for_attn_score_fp16[1];
#if V123_FP32_EPILOGUE_OVERLAP
            {
                auto *ftmp = reinterpret_cast<__ubuf__ float *>(sumScratch + kV102FtmpHalfOff);
                auto *last = ftmp + 512;
                auto *dst_rec32 = reinterpret_cast<__ubuf__ float *>(sumScratch + kV102SumRecsHalfOff) + (n_groups_s - 1) * 8;
                auto srec = reinterpret_cast<__ubuf__ uint64_t *>(sumScratch + kV102SumRecsHalfOff);
                const int n_g4 = n_groups_s;
                if (!is_head_section) {
                    constexpr int alphaRepeats = V15::UB::record / 256;
                    vsub(subMaxValueResultVectorUbAddr, lastMaxJVectorUbAddr,
                         maxJVectorUbAddr, alphaRepeats, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    set_flag(PIPE_V, PIPE_S, EVENT_ID4);
                    if (!is_tail_section) {
                        copy_ubuf_to_ubuf(lastMaxJVectorUbAddr, maxJVectorUbAddr, 0, 1, V15::UB::record / 32, 0, 0);
                    }
                    db_dual_short_reduce<true, false>(
                        sumScratch, last_buf, maxScratch, last_buf, all_blks,
                        1, EVENT_ID1, false, attn_score_gm, param_ping_pong, ub_attn);
#if F4_EARLY_ACK
                    if (early_ack && !v79_ack_sent) {
                        const uint64_t ack_early = 1ULL | (2ULL << 4) | (ack_flag_id << 8);
                        ffts_cross_core_sync(PIPE_MTE3, ack_early);
                        v79_ack_sent = true;
                    }
#endif
                    wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
                    uint64_t live = 0;
                    auto words = reinterpret_cast<__ubuf__ uint64_t *>(subMaxValueResultVectorUbAddr);
                    const int n_g8 = each_vector_proc_line_num >> 3;
                    for (int g = 0; g < n_g8; ++g) {
                        const uint64_t a = words[8 * g];
                        const uint64_t b = words[8 * g + 4];
                        words[2 * g] = a;
                        words[2 * g + 1] = b;
                        if ((a | b) & 0x7fff7fff7fff7fffULL) {
                            live |= 0xffULL << (8 * g);
                        }
                    }
                    alphaRows[diag_offset / 64] = live;
                    auto slj = reinterpret_cast<__ubuf__ uint64_t *>(ljVectorUbAddr_fp32);
                    for (int g = 0; g < n_g4 - 1; ++g) {
                        slj[2 * g]     = srec[4 * g];
                        slj[2 * g + 1] = srec[4 * g + 1];
                    }
                    set_flag(PIPE_S, PIPE_V, EVENT_ID4);
                    wait_flag(PIPE_S, PIPE_V, EVENT_ID4);

                    __set_mask(64);
                    vconv_f162f32(ftmp, sumScratch, 8, 1, 1, 8, 4);
                    if (live) {
                        set_vector_mask(0, live);
                        vexp(subMaxValueResultVectorUbAddr, subMaxValueResultVectorUbAddr, 1, 1, 1, 8, 8);
                    }
                    pipe_barrier(PIPE_V);

                    __set_mask(64);
                    vadd(last, ftmp, ftmp + 64, 4, 1, 1, 1, 8, 16, 16);
                    if (live) {
                        set_vector_mask(0, live);
                        vadds(subMaxValueResultVectorUbAddr, subMaxValueResultVectorUbAddr, FP16_SMALL_NUM, 1, 1, 1, 8, 8);
                    }
                    pipe_barrier(PIPE_V);

                    __set_mask(64);
                    vcadd(dst_rec32, last, 4, 1, 1, 8, false);
                    if (live) {
                        set_vector_mask(0, live);
                        vconv_f162f32(subMaxValueResultVectorUbAddr_fp32, subMaxValueResultVectorUbAddr, 1, 1, 1, 8, 4);
                    }
                    pipe_barrier(PIPE_V);
                    set_flag(PIPE_V, PIPE_S, EVENT_ID5);
                    if (live) {
                        set_vector_mask(0, live);
                        vmul(lastLjVectorUbAddr, lastLjVectorUbAddr, subMaxValueResultVectorUbAddr_fp32, 1, 1, 1, 1, 8, 8, 8);
                        pipe_barrier(PIPE_V);
                    }
                    wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
                    slj[2 * (n_g4 - 1)]     = srec[4 * (n_g4 - 1)];
                    slj[2 * (n_g4 - 1) + 1] = srec[4 * (n_g4 - 1) + 1];
                    set_flag(PIPE_S, PIPE_V, EVENT_ID5);
                    wait_flag(PIPE_S, PIPE_V, EVENT_ID5);
                    __set_mask(each_vector_proc_line_num);
                    vadd(is_tail_section ? ljVectorUbAddr_fp32 : lastLjVectorUbAddr,
                         ljVectorUbAddr_fp32, lastLjVectorUbAddr, 1, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    set_vector_mask(~uint64_t(0), ~uint64_t(0));
                } else {
                    set_flag(PIPE_V, PIPE_S, EVENT_ID4);
                    if (!is_tail_section) {
                        copy_ubuf_to_ubuf(lastMaxJVectorUbAddr, maxJVectorUbAddr, 0, 1, V15::UB::record / 32, 0, 0);
                    }
                    db_dual_short_reduce<true, false>(
                        sumScratch, last_buf, maxScratch, last_buf, all_blks,
                        1, EVENT_ID1, false, attn_score_gm, param_ping_pong, ub_attn);
                    fp32_leaf_sum_to_rec(dst_rec32, sumScratch, ftmp);
                    pipe_barrier(PIPE_V);
                    set_flag(PIPE_V, PIPE_S, EVENT_ID5);
#if F4_EARLY_ACK
                    if (early_ack && !v79_ack_sent) {
                        const uint64_t ack_early = 1ULL | (2ULL << 4) | (ack_flag_id << 8);
                        ffts_cross_core_sync(PIPE_MTE3, ack_early);
                        v79_ack_sent = true;
                    }
#endif
                    auto slj_dst = reinterpret_cast<__ubuf__ uint64_t *>(is_tail_section ? ljVectorUbAddr_fp32 : lastLjVectorUbAddr);
                    wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
                    for (int g = 0; g < n_g4 - 1; ++g) {
                        slj_dst[2 * g]     = srec[4 * g];
                        slj_dst[2 * g + 1] = srec[4 * g + 1];
                    }
                    wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
                    slj_dst[2 * (n_g4 - 1)]     = srec[4 * (n_g4 - 1)];
                    slj_dst[2 * (n_g4 - 1) + 1] = srec[4 * (n_g4 - 1) + 1];
                    set_flag(PIPE_S, PIPE_V, EVENT_ID5);
                    wait_flag(PIPE_S, PIPE_V, EVENT_ID5);
                    set_vector_mask(~uint64_t(0), ~uint64_t(0));
                }
                v80_tail_done = true;
            }
#else
#if V80_EARLY_DIFF_ONLY
            if (!is_head_section) {
                constexpr int alphaRepeats = V15::UB::record / 256;
                __set_mask(rowPerTime == 16 ? 64 : 128);
                vsub(subMaxValueResultVectorUbAddr, lastMaxJVectorUbAddr,
                     maxJVectorUbAddr, alphaRepeats, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                set_flag(PIPE_V, PIPE_S, EVENT_ID4);
                set_vector_mask(~uint64_t(0), ~uint64_t(0));
                v80_diff_issued = true;
            }
#endif
            db_dual_short_reduce<true, false>(
                sumScratch, last_buf, maxScratch, last_buf, all_blks,
                1, EVENT_ID1, false, attn_score_gm, param_ping_pong, ub_attn);
#if V102_FP32_SUM
            fp32_leaf_sum_to_rec(
                reinterpret_cast<__ubuf__ float *>(sumScratch + kV102SumRecsHalfOff) + (n_groups_s - 1) * 8,
                sumScratch,
                reinterpret_cast<__ubuf__ float *>(sumScratch + kV102FtmpHalfOff));
            pipe_barrier(PIPE_V);
#if V80_EARLY_DIFF_ONLY
            if (v80_diff_issued) {
                set_flag(PIPE_V, PIPE_S, EVENT_ID5);
            }
#endif
#else
            vcadd(ljVectorUbAddr + (n_groups_s - 1) * 4, sumScratch, 4, 1, 1, 8, false);
            pipe_barrier(PIPE_V);
#endif
#endif
        }

#if F4_EARLY_ACK
        if (early_ack && !v79_ack_sent) {
            const uint64_t ack_early = 1ULL | (2ULL << 4) | (ack_flag_id << 8);
            ffts_cross_core_sync(PIPE_MTE3, ack_early);
        }
#else
        (void)early_ack;
        (void)ack_flag_id;
        (void)v79_ack_sent;
#endif
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    }
#endif

#if V89_SHORT_DUAL4 > 0
    // Weapon #89-A: Bit-Exact Dual-4 Pair-Interleaved Softmax for ALL Short & Tail-Masked Sections
    // (section_block_nums in even [2..32], covering 100% of the 8.2% K-column slow path = ~1.46 s/vid!).
    // Preserves EXACT original MAX (-65504 pad), SUM (0 pad), First-16 + Tail-(2/4/8) reduction tree order,
    // physical tail masking (-60000), and real-B DMA bounds -> 0.000000 RAW-INT16 BIT-EXACT!
    if (!ran_r8 && !ran_v73 &&
        !T13_NZ &&
        !V15::useKMajor(q_seq_len) &&
        section_block_nums >= 2 &&
        section_block_nums <= 32 &&
        ((section_block_nums & 1) == 0) &&
        (!mask_tail || windowLen == 0 || (windowLen > 0 && windowLen < 256)) &&
        (SCALE == 1.0f) &&
        rowPerTime == 4 &&
        each_vector_proc_line_num >= 8 &&
        each_vector_proc_line_num <= 64 &&
        ((each_vector_proc_line_num & 7) == 0) &&
        cont_init_flags &&
        cont_drain_flags &&
        !cont_first_prefetched &&
        cont_next_slot_offset < 0)
    {
        ran_v73 = true;
#ifdef V89_DEBUG_COUNTERS
        v89_debug_on_short_dual4();
#endif
        constexpr int32_t kStep = BASE_BLOCK_SIDE_LEN * 4;        // 512 halfs
        constexpr int32_t kGroupStride = BASE_BLOCK_SIDE_LEN * 4; // 512 halfs
        constexpr int32_t kGmGap32 = (BASE_BLOCK_DATA_NUM - 4 * BASE_BLOCK_SIDE_LEN) / 16; // 992
        const int32_t B = section_block_nums;
        const int32_t all_blks = B + padding;
        const bool do_tail_mask = mask_tail && (windowLen != 0);
        const int32_t tailLen = do_tail_mask ? ((256 - windowLen) % BASE_BLOCK_SIDE_LEN) : 0;
        const int32_t pad_block_num = (do_tail_mask && windowLen >= 128) ? 2 : 1;
        const half kMaskVal = half(-60000);

        bool v79_ack_sent = false;
        for (int bank = 0; bank < 2; ++bank) {
            param_ping_pong[bank].section_start_line_offset = local_section_start_line_offset + bank * kGroupStride;
            param_ping_pong[bank].section_block_num = B;
            param_ping_pong[bank].section_padding_block_num = padding;
            auto ev = score_event(bank);
            set_flag(PIPE_MTE3, PIPE_MTE2, ev);
            set_flag(PIPE_V, PIPE_MTE2, ev);
        }

        __ubuf__ INPUT_T *maxScratch = ub_attn.buf_for_cacl_rowmax_fp16;
        __ubuf__ INPUT_T *sumScratch = ub_attn.pp_buf_for_attn_score_fp16[2];
        __ubuf__ INPUT_T *brcBuf = ub_attn.buf_for_vbrcb_rowmax_fp16;
        __ubuf__ INPUT_T *brcBuf1 = brcBuf + 128;
        __ubuf__ INPUT_T *buf0 = ub_attn.pp_buf_for_attn_score_fp16[0];
        __ubuf__ INPUT_T *buf1 = ub_attn.pp_buf_for_attn_score_fp16[1];

        issue_score(attn_score_gm, param_ping_pong[0], 0, ub_attn);
        issue_score(attn_score_gm, param_ping_pong[1], 1, ub_attn);

        const int32_t n_pairs = each_vector_proc_line_num >> 3;
        for (int32_t p = 0; p < n_pairs; ++p) {
            const int32_t g0 = p * 2;
            const int32_t g1 = g0 + 1;

            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            if (do_tail_mask && windowLen >= 128) {
                vector_dup(buf0 + (B - 1) * kStep, (INPUT_T)kMaskVal, 4, 1, 1, 8, 1);
            }
            if (padding > 0) {
                vector_dup(buf0 + B * kStep, INPUT_T(PADDING_FOR_MAX2), padding * 4, 1, 1, 8, 8);
            }
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
            if (do_tail_mask && windowLen >= 128) {
                vector_dup(buf1 + (B - 1) * kStep, (INPUT_T)kMaskVal, 4, 1, 1, 8, 1);
            }
            if (padding > 0) {
                vector_dup(buf1 + B * kStep, INPUT_T(PADDING_FOR_MAX2), padding * 4, 1, 1, 8, 8);
            }
            if (padding > 0 || (do_tail_mask && windowLen >= 128)) {
                pipe_barrier(PIPE_V);
            }
            if (do_tail_mask && tailLen != 0) {
                __set_reverse_mask(tailLen);
                vector_dup(buf0 + (B - pad_block_num) * kStep, (INPUT_T)kMaskVal, 4, 1, 1, 8, 1);
                vector_dup(buf1 + (B - pad_block_num) * kStep, (INPUT_T)kMaskVal, 4, 1, 1, 8, 1);
                pipe_barrier(PIPE_V);
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
            }

            dual4_short_reduce_pair<2, false>(
                maxScratch, buf0, sumScratch, buf1, all_blks, false, attn_score_gm, param_ping_pong, ub_attn);

            vcmax(maxJVectorUbAddr + g0 * 16, maxScratch, 4, 1, 1, 8, (Order_t)0b10);
            vcmax(maxJVectorUbAddr + g1 * 16, sumScratch, 4, 1, 1, 8, (Order_t)0b10);
            pipe_barrier(PIPE_V);

            if (!is_head_section) {
                set_vector_mask(0ULL, 0x000F000FULL);
                vmax(maxJVectorUbAddr + g0 * 16, maxJVectorUbAddr + g0 * 16,
                     lastMaxJVectorUbAddr + g0 * 16, 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
            }
            {
                const int32_t maxByteOff0 = V15::UB::peak + g0 * 32;
                const int32_t maxByteOff1 = V15::UB::peak + g1 * 32;
                AscendC::LocalTensor<INPUT_T> brcSrc0(AscendC::TPosition::VECCALC, maxByteOff0, 8);
                AscendC::LocalTensor<INPUT_T> brcDst0(AscendC::TPosition::VECCALC, V15::UB::broadcast, 128);
                AscendC::LocalTensor<INPUT_T> brcSrc1(AscendC::TPosition::VECCALC, maxByteOff1, 8);
                AscendC::LocalTensor<INPUT_T> brcDst1(AscendC::TPosition::VECCALC, V15::UB::broadcast + 256, 128);
                AscendC::BrcbRepeatParams brcParams;
                brcParams.dstBlkStride = 1;
                brcParams.dstRepStride = 8;
                AscendC::Brcb(brcDst0, brcSrc0, 1, brcParams);
                AscendC::Brcb(brcDst1, brcSrc1, 1, brcParams);
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
                pipe_barrier(PIPE_V);
            }
            for (int i = 0; i < 4; ++i) {
                auto row0 = buf0 + i * 128;
                auto row1 = buf1 + i * 128;
                vsub(row0, row0, brcBuf + i * 16, B, 1, 1, 0, 32, 32, 0);
                vsub(row1, row1, brcBuf1 + i * 16, B, 1, 1, 0, 32, 32, 0);
            }
            pipe_barrier(PIPE_V);

            vexp(buf0, buf0, B * 4, 1, 1, 8, 8);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            copy_ubuf_to_gm(((__gm__ half *)(attn_score_gm + param_ping_pong[0].section_start_line_offset)),
                            (__ubuf__ half *)buf0, 0, B, 32, 0, kGmGap32);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            param_ping_pong[0].section_start_line_offset += 2 * kGroupStride;

            vexp(buf1, buf1, B * 4, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            copy_ubuf_to_gm(((__gm__ half *)(attn_score_gm + param_ping_pong[1].section_start_line_offset)),
                            (__ubuf__ half *)buf1, 0, B, 32, 0, kGmGap32);
#if V79_ACK_AFTER_P15 && F4_EARLY_ACK
            if (p == n_pairs - 1 && early_ack) {
                const uint64_t ack_early = 1ULL | (2ULL << 4) | (ack_flag_id << 8);
                ffts_cross_core_sync(PIPE_MTE3, ack_early);
                v79_ack_sent = true;
            }
#endif
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
            param_ping_pong[1].section_start_line_offset += 2 * kGroupStride;

            if (padding > 0) {
                // Disjoint [B..B+padding) tail -> zero-pad for SUM without touching [0..B) read by MTE3!
                vector_dup(buf0 + B * kStep, INPUT_T(0), padding * 4, 1, 1, 8, 8);
                vector_dup(buf1 + B * kStep, INPUT_T(0), padding * 4, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
            }

            dual4_short_reduce_pair<1, (V89_EARLY_BANK0 != 0)>(
                sumScratch, buf0, maxScratch, buf1, all_blks, (p + 1 < n_pairs), attn_score_gm, param_ping_pong, ub_attn);

            vcadd(ljVectorUbAddr + g0 * 4, sumScratch, 4, 1, 1, 8, false);
            vcadd(ljVectorUbAddr + g1 * 4, maxScratch, 4, 1, 1, 8, false);
            pipe_barrier(PIPE_V);
        }

#if F4_EARLY_ACK
        if (early_ack && !v79_ack_sent) {
            const uint64_t ack_early = 1ULL | (2ULL << 4) | (ack_flag_id << 8);
            ffts_cross_core_sync(PIPE_MTE3, ack_early);
        }
#else
        (void)early_ack;
        (void)ack_flag_id;
        (void)v79_ack_sent;
#endif
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    }
#endif

    if (!ran_r8 && !ran_v73) {
#if V73_HIT_PROBE
    fallback_hits += 1;
#endif
    const bool v61_rot_active =
        (V61_ROTATE_GROUPS != 0) &&
        !T13_NZ &&
        section_block_nums == 32 &&
        each_vector_proc_line_num == 64 &&
        rowPerTime == 4 &&
        !mask_tail &&
        !is_tail_section &&
        padding == 0;
    const int32_t v61_rot = v61_rot_active ? ((3 * static_cast<int>(get_block_idx())) & 15) : 0;
    const int32_t v61_group_stride = (T13_NZ ? 16 : 128) * rowPerTime;
#ifdef V61_DEBUG_COUNTERS
    if (v61_rot_active) {
        v61_debug_on_rot_slot();
    }
#endif
    for (int step = 0; step < V15::banks; ++step) {
        const int bank = (cont_start_bank + step) % V15::banks;
        auto &param = param_ping_pong[bank];
        const int init_grp = v61_rot_active ? ((v61_rot + step) & 15) : step;
        param.section_start_line_offset = local_section_start_line_offset + init_grp * v61_group_stride;
        param.section_block_num = section_block_nums;
        param.section_padding_block_num = padding;
        if (cont_init_flags) {
            auto event = score_event(bank);
            set_flag(PIPE_MTE3, PIPE_MTE2, event);
            set_flag(PIPE_V, PIPE_MTE2, event);
        }
    }
#if V15_VEC_PREFETCH
    if (!cont_first_prefetched) {
        issue_score(attn_score_gm, param_ping_pong[cont_start_bank], cont_start_bank, ub_attn);
    }
#endif

    const int32_t n_groups = each_vector_proc_line_num / rowPerTime;
    for (int32_t grp_iter = 0; grp_iter < n_groups; ++grp_iter)
    {
        auto event_id = score_event(ping_pong_flag);
        const int32_t log_grp = v61_rot_active ? ((grp_iter + v61_rot) & 15) : grp_iter;
        const int32_t lines = log_grp * rowPerTime;
        const int linesRound = log_grp * 16;
        const int next = ping_pong_flag + 1 == V15::banks ? 0 : ping_pong_flag + 1;
#if V15_VEC_PREFETCH
        if (grp_iter + 1 < n_groups) {
            issue_score(attn_score_gm, param_ping_pong[next], next, ub_attn);
        } else if (cont_next_slot_offset >= 0) {
            // V55_CONT_SLOT: overlap slot 1 group 0 MTE2 DMA behind slot 0 final group + alpha/rowsum/backup!
            PARAM_SHORT_SEQ_MAX next_slot_param = param_ping_pong[next];
            next_slot_param.section_start_line_offset = cont_next_slot_offset;
            issue_score(attn_score_gm, next_slot_param, next, ub_attn);
        }
#else
        issue_score(attn_score_gm, param_ping_pong[ping_pong_flag], ping_pong_flag, ub_attn);
#endif
        process_line_phase_one_for_short_seq_max(is_head_section, mask_tail, qk_triangle,
                                                param_ping_pong[ping_pong_flag],
                                                ping_pong_flag,
                                                grp_iter == 0,
                                                attn_score_gm,
                                                attn_mask_gm,
                                                ub_attn,
                                                sparse_flag,
                                                lines,
                                                maxJVectorUbAddr + linesRound,               // 后期维护偏移
                                                lastMaxJVectorUbAddr + linesRound,
                                                subMaxValueResultVectorUbAddr + linesRound,
                                                rowsPerDiag,
                                                rowmax_build_step);

        int32_t offset = lines * 128;
        // //Step3:算P值and Rowsum
        process_line_phase_one_for_short_seq_exp_and_rowsum(qk_triangle,
                                                param_ping_pong[ping_pong_flag],
                                                ping_pong_flag,
                                                attn_score_gm,
                                                attn_mask_gm,
                                                ub_attn,
                                                offset, lines, sparse_flag
                                                );

        set_flag(PIPE_MTE3, PIPE_MTE2, event_id);
        set_flag(PIPE_V, PIPE_MTE2, event_id);
        if (v61_rot_active) {
            const int32_t next_grp = (grp_iter + V15::banks + v61_rot) & 15;
            param_ping_pong[ping_pong_flag].section_start_line_offset =
                local_section_start_line_offset + next_grp * v61_group_stride;
        } else {
            param_ping_pong[ping_pong_flag].section_start_line_offset += V15::banks * v61_group_stride;
        }
        ping_pong_flag = next;
    }

#if F4_EARLY_ACK
    if (early_ack) {
        const uint64_t ack_early =
            1ULL
            | (2ULL << 4)
            | (ack_flag_id << 8);
        ffts_cross_core_sync(PIPE_MTE3, ack_early);
    }
#else
    (void)early_ack;
    (void)ack_flag_id;
#endif

    if (cont_drain_flags) {
        for (int bank = 0; bank < V15::banks; ++bank) {
            wait_flag(PIPE_V, PIPE_MTE2, score_event(bank));
        }
    }
    }
    if (!v80_tail_done) {
    if (!is_head_section) {

#if V15_BATCH_ALPHA
        // 64 rows, 16 halfs per UB record, 128 halfs per vector repeat.
#if V80_EARLY_DIFF_ONLY
        if (!v80_diff_issued) {
            constexpr int alphaRepeats = V15::UB::record/256;
            __set_mask(rowPerTime == 16 ? 64 : 128);
            vsub(subMaxValueResultVectorUbAddr, lastMaxJVectorUbAddr,
                 maxJVectorUbAddr, alphaRepeats, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            set_flag(PIPE_V, PIPE_S, EVENT_ID4);
        }
#else
        constexpr int alphaRepeats = V15::UB::record/256;
        __set_mask(rowPerTime == 16 ? 64 : 128);
        vsub(subMaxValueResultVectorUbAddr, lastMaxJVectorUbAddr,
             maxJVectorUbAddr, alphaRepeats, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
#if T9_SKIPO
        // Compact the first ROWS half values of each 32-byte record.
        set_flag(PIPE_V, PIPE_S, EVENT_ID4);
#endif
#endif
#if T9_SKIPO
#if V55_OVERLAP_LJ_CONV
        // Enqueue lj f16->f32 (or #130 FP32 srec Gather) on PIPE_V while PIPE_S runs alphaRows compact!
#if V130_GATHER_SREC
        if (V102_FP32_SUM && ran_v73 && each_vector_proc_line_num == 64) {
            constexpr int kSrecByteOff = V15::UB::raw + 2 * V15::UB::bankStride + kV102SumRecsHalfOff * 2;
            static_assert((kSrecByteOff & 31) == 0 && (V15::UB::sum32 & 31) == 0, "srec/sum32 32B align");
            AscendC::LocalTensor<float> gDst(AscendC::TPosition::VECCALC, V15::UB::sum32, 64);
            AscendC::LocalTensor<float> gSrc(AscendC::TPosition::VECCALC, kSrecByteOff, 128);
            AscendC::LocalTensor<uint32_t> gOff(AscendC::TPosition::VECCALC, ALPHA_GATHER_OFF, 64);
            AscendC::Gather(gDst, gSrc, gOff, static_cast<uint32_t>(0), static_cast<uint32_t>(64));
        } else
#endif
        if (!(V102_FP32_SUM && ran_v73)) {
            __set_mask(each_vector_proc_line_num);
            vconv_f162f32(ljVectorUbAddr_fp32, ljVectorUbAddr, 1, 1, 1, 8, 4);
#ifdef V55_DEBUG_COUNTERS
            v55_debug_on_overlap_lj();
#endif
        }
#if V131_GATHER_ALPHA
        const bool use_v131_ga = (each_vector_proc_line_num == 64);
        if (use_v131_ga) {
            AscendC::LocalTensor<INPUT_T> aDst(AscendC::TPosition::VECCALC, ALPHA_GATHER_TMP, 64);
            AscendC::LocalTensor<INPUT_T> aSrc(AscendC::TPosition::VECCALC, V15::UB::diff, 256);
            AscendC::LocalTensor<uint32_t> aOff(AscendC::TPosition::VECCALC, V131_ALPHA_GATHER_OFF, 64);
            AscendC::Gather(aDst, aSrc, aOff, static_cast<uint32_t>(0), static_cast<uint32_t>(64));
        }
#endif
#endif
        wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
        uint64_t live = 0;
        auto words = reinterpret_cast<__ubuf__ uint64_t *>(subMaxValueResultVectorUbAddr);
#if V23_SKIPO_1ROW
        for (int g = 0; g < 8; ++g) {
            uint64_t a = words[8*g];
            uint64_t b = words[8*g+4];
            uint64_t ma = a & 0x7fff7fff7fff7fffULL;
            uint64_t mb = b & 0x7fff7fff7fff7fffULL;
            if (ma | mb) {
                words[2*g] = a;
                words[2*g+1] = b;
                if (ma) {
                    if (ma & 0x0000000000007fffULL) live |= 1ULL << (8*g + 0);
                    if (ma & 0x000000007fff0000ULL) live |= 1ULL << (8*g + 1);
                    if (ma & 0x00007fff00000000ULL) live |= 1ULL << (8*g + 2);
                    if (ma & 0x7fff000000000000ULL) live |= 1ULL << (8*g + 3);
                }
                if (mb) {
                    if (mb & 0x0000000000007fffULL) live |= 1ULL << (8*g + 4);
                    if (mb & 0x000000007fff0000ULL) live |= 1ULL << (8*g + 5);
                    if (mb & 0x00007fff00000000ULL) live |= 1ULL << (8*g + 6);
                    if (mb & 0x7fff000000000000ULL) live |= 1ULL << (8*g + 7);
                }
            }
        }
        alphaRows[diag_offset/64] = live;
        set_flag(PIPE_S, PIPE_V, EVENT_ID4);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID4);
        if (live) {
            set_vector_mask(0, live);
            vexp(subMaxValueResultVectorUbAddr, subMaxValueResultVectorUbAddr, 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vadds(subMaxValueResultVectorUbAddr, subMaxValueResultVectorUbAddr, FP16_SMALL_NUM, 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vconv_f162f32(subMaxValueResultVectorUbAddr_fp32, subMaxValueResultVectorUbAddr, 1, 1, 1, 8, 4);
        }
#elif V24_SKIPO_HYBRID > 0
        uint64_t live1 = 0;
        uint64_t live8 = 0;
        for (int g = 0; g < 8; ++g) {
            uint64_t a = words[8*g];
            uint64_t b = words[8*g+4];
            words[2*g] = a;
            words[2*g+1] = b;
            uint64_t ma = a & 0x7fff7fff7fff7fffULL;
            uint64_t mb = b & 0x7fff7fff7fff7fffULL;
            if (ma | mb) {
                live8 |= 0xffULL << (8*g);
                if (ma) {
                    if (ma & 0x0000000000007fffULL) live1 |= 1ULL << (8*g + 0);
                    if (ma & 0x000000007fff0000ULL) live1 |= 1ULL << (8*g + 1);
                    if (ma & 0x00007fff00000000ULL) live1 |= 1ULL << (8*g + 2);
                    if (ma & 0x7fff000000000000ULL) live1 |= 1ULL << (8*g + 3);
                }
                if (mb) {
                    if (mb & 0x0000000000007fffULL) live1 |= 1ULL << (8*g + 4);
                    if (mb & 0x000000007fff0000ULL) live1 |= 1ULL << (8*g + 5);
                    if (mb & 0x00007fff00000000ULL) live1 |= 1ULL << (8*g + 6);
                    if (mb & 0x7fff000000000000ULL) live1 |= 1ULL << (8*g + 7);
                }
            }
        }
        const uint64_t runs = static_cast<uint64_t>(__builtin_popcountll(live1 & ~(live1 << 1)));
        live = (runs <= static_cast<uint64_t>(V24_SKIPO_HYBRID)) ? live1 : live8;
        alphaRows[diag_offset/64] = live;
        set_flag(PIPE_S, PIPE_V, EVENT_ID4);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID4);
        if (live) {
            set_vector_mask(0, live);
            vexp(subMaxValueResultVectorUbAddr, subMaxValueResultVectorUbAddr, 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vadds(subMaxValueResultVectorUbAddr, subMaxValueResultVectorUbAddr, FP16_SMALL_NUM, 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vconv_f162f32(subMaxValueResultVectorUbAddr_fp32, subMaxValueResultVectorUbAddr, 1, 1, 1, 8, 4);
        }
#else
#if V131_GATHER_ALPHA
        if (use_v131_ga) {
            // Read-only PIPE_S scan: ZERO scalar UB writes, ZERO PIPE_S->PIPE_V sync!
            // `live` data-depends on every words[...] load, guaranteeing all scalar UB reads retire before PIPE_V issue.
            for (int g = 0; g < 8; ++g) {
                const uint64_t a = words[8 * g];
                const uint64_t b = words[8 * g + 4];
                if ((a | b) & 0x7fff7fff7fff7fffULL) live |= 0xffULL << (8 * g);
            }
            alphaRows[diag_offset / 64] = live;
            if (live) {
                pipe_barrier(PIPE_V);
                set_vector_mask(0, live);
                vexp(hp(ALPHA_GATHER_TMP), hp(ALPHA_GATHER_TMP), 1, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vadds(hp(ALPHA_GATHER_TMP), hp(ALPHA_GATHER_TMP), FP16_SMALL_NUM, 1, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vconv_f162f32(subMaxValueResultVectorUbAddr_fp32, hp(ALPHA_GATHER_TMP), 1, 1, 1, 8, 4);
            }
        } else
#endif
        {
            const int n_g8_sk = each_vector_proc_line_num >> 3;
            for (int g = 0; g < n_g8_sk; ++g) {
                uint64_t a = words[8*g];
                uint64_t b = words[8*g+4];
                words[2*g] = a;
                words[2*g+1] = b;
                if ((a | b) & 0x7fff7fff7fff7fffULL) live |= 0xffULL << (8*g);
            }
            alphaRows[diag_offset/64] = live;
#if V102_FP32_SUM && V55_OVERLAP_LJ_CONV
            if (ran_v73 && (!V130_GATHER_SREC || each_vector_proc_line_num != 64)) {
                const int n_g4_sk = each_vector_proc_line_num >> 2;
                auto srec = reinterpret_cast<__ubuf__ uint64_t *>(ub_attn.pp_buf_for_attn_score_fp16[2] + kV102SumRecsHalfOff);
                auto slj = reinterpret_cast<__ubuf__ uint64_t *>(ljVectorUbAddr_fp32);
                for (int g = 0; g < n_g4_sk - 1; ++g) {
                    slj[2 * g]     = srec[4 * g];
                    slj[2 * g + 1] = srec[4 * g + 1];
                }
#if V80_EARLY_DIFF_ONLY
                if (v80_diff_issued) {
                    wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
                }
#endif
                slj[2 * (n_g4_sk - 1)]     = srec[4 * (n_g4_sk - 1)];
                slj[2 * (n_g4_sk - 1) + 1] = srec[4 * (n_g4_sk - 1) + 1];
            }
#endif
            set_flag(PIPE_S, PIPE_V, EVENT_ID4);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID4);
            if (live) {
                set_vector_mask(0,live);
                vexp(subMaxValueResultVectorUbAddr,subMaxValueResultVectorUbAddr,1,1,1,8,8);
                pipe_barrier(PIPE_V);
                vadds(subMaxValueResultVectorUbAddr,subMaxValueResultVectorUbAddr,FP16_SMALL_NUM,1,1,1,8,8);
                pipe_barrier(PIPE_V);
                vconv_f162f32(subMaxValueResultVectorUbAddr_fp32,subMaxValueResultVectorUbAddr,1,1,1,8,4);
            }
        }
#endif
#else
        vexp(subMaxValueResultVectorUbAddr, subMaxValueResultVectorUbAddr,
             alphaRepeats, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(subMaxValueResultVectorUbAddr, subMaxValueResultVectorUbAddr,
              FP16_SMALL_NUM, alphaRepeats, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
#endif
#endif
#if !T9_SKIPO
#if V15_ROWS == 16
        // Four fully occupied 16-half records form the contiguous 64 lanes.
        __set_mask(64);
        vconv_f162f32(subMaxValueResultVectorUbAddr_fp32,
                       subMaxValueResultVectorUbAddr, 1, 1, 1, 8, 4);
#elif V15_ROWS == 8
        // Each source record is 32B aligned. Each destination is eight floats.
        __set_mask(8);
        for (int g = 0; g < 8; ++g) {
            vconv_f162f32(subMaxValueResultVectorUbAddr_fp32 + g * 8,
                           subMaxValueResultVectorUbAddr + g * 16, 1, 1, 1, 8, 4);
        }
#else
#if F2_ALPHA_GATHER
        // Vectorized Gather (active only when T9_SKIPO=0) eliminates 4.45M scalar copies + 74k V->S->V stalls/L.
        // gOff [0,256), gDst [256,384), gSrc [119808,120320) are strictly disjoint and 32B-aligned.
        {
            AscendC::LocalTensor<INPUT_T> gDst(AscendC::TPosition::VECCALC, ALPHA_GATHER_TMP, 64);
            AscendC::LocalTensor<INPUT_T> gSrc(AscendC::TPosition::VECCALC, 119808, 256);
            AscendC::LocalTensor<uint32_t> gOff(AscendC::TPosition::VECCALC, ALPHA_GATHER_OFF, 64);
            AscendC::Gather(gDst, gSrc, gOff, static_cast<uint32_t>(0), static_cast<uint32_t>(64));
            pipe_barrier(PIPE_V);
        }
        __set_mask(64);
        vconv_f162f32(subMaxValueResultVectorUbAddr_fp32,
                       hp(ALPHA_GATHER_TMP), 1, 1, 1, 8, 4);
#else
        // Compact once per section. Forward order cannot overwrite an unread
        // record. A 4-float offset would be misaligned for vconv.
        set_flag(PIPE_V, PIPE_S, EVENT_ID4);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
        for (int g = 1; g < 16; ++g) {
            for (int lane = 0; lane < 4; ++lane) {
                subMaxValueResultVectorUbAddr[g * 4 + lane] =
                    subMaxValueResultVectorUbAddr[g * 16 + lane];
            }
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID4);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID4);
        __set_mask(64);
        vconv_f162f32(subMaxValueResultVectorUbAddr_fp32,
                       subMaxValueResultVectorUbAddr, 1, 1, 1, 8, 4);
#endif
#endif
#endif
#if !F4_CLEAN_BARRIERS && !V132_LOCAL_BARRIER
        pipe_barrier(PIPE_V);
#endif
    }
#if V55_OVERLAP_LJ_CONV && V15_BATCH_ALPHA && T9_SKIPO
    if (is_head_section) {
#if V102_FP32_SUM
        if (ran_v73) {
#if V130_GATHER_SREC
            if (each_vector_proc_line_num == 64) {
                constexpr int kSrecByteOff = V15::UB::raw + 2 * V15::UB::bankStride + kV102SumRecsHalfOff * 2;
                AscendC::LocalTensor<float> gDst(AscendC::TPosition::VECCALC, V15::UB::sum32, 64);
                AscendC::LocalTensor<float> gSrc(AscendC::TPosition::VECCALC, kSrecByteOff, 128);
                AscendC::LocalTensor<uint32_t> gOff(AscendC::TPosition::VECCALC, ALPHA_GATHER_OFF, 64);
                AscendC::Gather(gDst, gSrc, gOff, static_cast<uint32_t>(0), static_cast<uint32_t>(64));
            } else
#endif
            {
                set_flag(PIPE_V, PIPE_S, EVENT_ID4);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
                const int n_g4_hd = each_vector_proc_line_num >> 2;
                auto srec = reinterpret_cast<__ubuf__ uint64_t *>(ub_attn.pp_buf_for_attn_score_fp16[2] + kV102SumRecsHalfOff);
                auto slj = reinterpret_cast<__ubuf__ uint64_t *>(ljVectorUbAddr_fp32);
                for (int g = 0; g < n_g4_hd; ++g) {
                    slj[2 * g]     = srec[4 * g];
                    slj[2 * g + 1] = srec[4 * g + 1];
                }
                set_flag(PIPE_S, PIPE_V, EVENT_ID4);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID4);
            }
        } else {
            __set_mask(each_vector_proc_line_num);
            vconv_f162f32(ljVectorUbAddr_fp32, ljVectorUbAddr, 1, 1, 1, 8, 4);
        }
#else
        __set_mask(each_vector_proc_line_num);
        vconv_f162f32(ljVectorUbAddr_fp32, ljVectorUbAddr, 1, 1, 1, 8, 4);
#endif
    }
    set_vector_mask((uint64_t)-1, (uint64_t)-1);
    pipe_barrier(PIPE_V);
#else
#if V102_FP32_SUM
    if (ran_v73) {
        set_flag(PIPE_V, PIPE_S, EVENT_ID4);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
        const int n_g4_all = each_vector_proc_line_num >> 2;
        auto srec = reinterpret_cast<__ubuf__ uint64_t *>(ub_attn.pp_buf_for_attn_score_fp16[2] + kV102SumRecsHalfOff);
        auto slj = reinterpret_cast<__ubuf__ uint64_t *>(ljVectorUbAddr_fp32);
        for (int g = 0; g < n_g4_all; ++g) {
            slj[2 * g]     = srec[4 * g];
            slj[2 * g + 1] = srec[4 * g + 1];
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID4);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID4);
    } else {
        __set_mask(each_vector_proc_line_num);
        vconv_f162f32(ljVectorUbAddr_fp32, ljVectorUbAddr, 1, 1, 1, 8, 4);
    }
#else
    __set_mask(each_vector_proc_line_num);
    vconv_f162f32(ljVectorUbAddr_fp32, ljVectorUbAddr, 1, 1, 1, 8, 4);
#endif
    set_vector_mask((uint64_t)-1, (uint64_t)-1);
    pipe_barrier(PIPE_V);
#endif

    if (!is_head_section)
    {
#if T9_SKIPO
        uint64_t active = alphaRows[diag_offset/64];
        if (active) {
            set_vector_mask(0,active);
            vmul(lastLjVectorUbAddr,lastLjVectorUbAddr,subMaxValueResultVectorUbAddr_fp32,1,1,1,1,8,8,8);
            pipe_barrier(PIPE_V);
        }
        __set_mask(each_vector_proc_line_num);
        vadd(ljVectorUbAddr_fp32,ljVectorUbAddr_fp32,lastLjVectorUbAddr,1,1,1,1,8,8,8);
        pipe_barrier(PIPE_V);
        set_vector_mask(~uint64_t(0),~uint64_t(0));
#else
        updateRowsum(ljVectorUbAddr_fp32, lastLjVectorUbAddr, subMaxValueResultVectorUbAddr_fp32, tempUbAddr);
#endif
    }

    // Step6:备份(此时是完整64数；max, sum)

    if (!is_tail_section) {
        backupMaxandSum(ljVectorUbAddr_fp32, lastLjVectorUbAddr, maxJVectorUbAddr, lastMaxJVectorUbAddr);
    }
    }

    if (!ran_r8 && !ran_v73 && cont_drain_flags) {
        for (int bank = 0; bank < V15::banks; ++bank) {
            wait_flag(PIPE_MTE3, PIPE_MTE2, score_event(bank));
        }
    } else if (ran_v73) {
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    }
}

template <typename INPUT_T, bool IF_BF16, typename WORKSPACE_T> __aicore__ __inline__ void VectorForward<INPUT_T,
    IF_BF16, WORKSPACE_T>::get_uni_rowmax_seq_info_per_proc(int32_t block_num_per_full_line,
    int32_t sub_seq_length_per_proc,       // 一次处理处理的长度
    int32_t *ping_block_offset_num,         // ping起始块
    int32_t *pong_block_offset_num,         // pong起始块
    int32_t *tail_block_offset_num,         // tail起始块
    int32_t *tail_block_num,                // tail的块数
    int32_t *ping_pong_times                // pingpang的循环次数
    )
{
    *tail_block_num = block_num_per_full_line % 2;                              // 完整行块的剩余尾块：pingpong需要偶数
    *tail_block_offset_num = block_num_per_full_line - *tail_block_num;        // (4)    --  如果y_num_cube_per_line = 3

    *ping_block_offset_num = 0;                                             // (0)
    *pong_block_offset_num = (*tail_block_offset_num) / 2;                  // 一定可以整除 (2)

    auto _total_size = *pong_block_offset_num * BASE_BLOCK_SIDE_LEN;

    *ping_pong_times = _total_size / sub_seq_length_per_proc * 2;  // ping和pong各算一次循环 （2）

    // 分2个Section处理时，不是2的幂，未必能整除
    if (_total_size % sub_seq_length_per_proc > 0)
    {
        *ping_pong_times += 2;   // 并非是尾块  (尾块只有一个block )
    }
}


#endif

#endif // __VECTORFORWARD_H__
