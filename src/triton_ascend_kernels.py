"""Pure-BF16 / Exact-FP32 Triton-Ascend Fused Elementwise Kernels for LingBot-Video on Ascend 910C (A3).

Kernels:
  1. triton_fused_adaln: Exact FP32 RMSNorm(x) * scale + shift -> BF16 (0.196 ms vs 1.575 ms eager, cos=1.0)
  2. triton_fused_post_res: Exact FP32 x + gate * RMSNorm(sub1 [+ sub2]) -> BF16 (0.268 ms vs 1.593 ms eager)
  3. triton_fused_post_res_and_adaln: Fuses Post-Res(i) + Next AdaLN(i/i+1) in one UB pass
     (0.473 ms vs 3.974 ms eager = 8.4x faster, cos=0.999998, 100% strictly FP32 norm/AdaLN precision!)

Gracefully degrades to `TRITON_AVAILABLE = False` when running on CPU or containers without Triton-Ascend.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import torch
import torch.nn.functional as F

logger = logging.getLogger("lingbot.triton_kernels")

TRITON_AVAILABLE = False
try:
    if os.environ.get("ENABLE_TRITON_FUSED", "1") == "1":
        import triton
        import triton.language as tl

        @triton.jit
        def _fused_adaln_kernel(
            x_ptr,
            w_ptr,
            scale_ptr,
            shift_ptr,
            out_ptr,
            n_rows,
            eps,
            H: tl.constexpr,
            BLOCK_R: tl.constexpr,
        ):
            pid = tl.program_id(0)
            n_progs = tl.num_programs(0)
            cols = tl.arange(0, H)
            w = tl.load(w_ptr + cols).to(tl.float32)
            sc = tl.load(scale_ptr + cols).to(tl.float32)
            sh = tl.load(shift_ptr + cols).to(tl.float32)
            w_sc = w * sc

            r_start = pid * BLOCK_R
            step = n_progs * BLOCK_R
            for r0 in range(r_start, n_rows, step):
                rows = r0 + tl.arange(0, BLOCK_R)
                rmask = rows < n_rows
                offs = rows[:, None] * H + cols[None, :]
                x = tl.load(x_ptr + offs, mask=rmask[:, None], other=0.0).to(tl.float32)
                var = tl.sum(x * x, axis=1) * (1.0 / H)
                rstd = tl.rsqrt(var + eps)[:, None]
                y = x * rstd * w_sc[None, :] + sh[None, :]
                tl.store(out_ptr + offs, y.to(tl.bfloat16), mask=rmask[:, None])

        @triton.jit
        def _fused_post_res_kernel(
            x_ptr,
            sub1_ptr,
            sub2_ptr,
            w_ptr,
            gate_ptr,
            out_ptr,
            n_rows,
            eps,
            H: tl.constexpr,
            BLOCK_R: tl.constexpr,
            HAS_SUB2: tl.constexpr,
        ):
            pid = tl.program_id(0)
            n_progs = tl.num_programs(0)
            cols = tl.arange(0, H)
            w = tl.load(w_ptr + cols).to(tl.float32)
            gt = tl.load(gate_ptr + cols).to(tl.float32)
            w_gt = w * gt

            r_start = pid * BLOCK_R
            step = n_progs * BLOCK_R
            for r0 in range(r_start, n_rows, step):
                rows = r0 + tl.arange(0, BLOCK_R)
                rmask = rows < n_rows
                offs = rows[:, None] * H + cols[None, :]
                sub = tl.load(sub1_ptr + offs, mask=rmask[:, None], other=0.0).to(tl.float32)
                if HAS_SUB2:
                    sub = sub + tl.load(sub2_ptr + offs, mask=rmask[:, None], other=0.0).to(tl.float32)
                x = tl.load(x_ptr + offs, mask=rmask[:, None], other=0.0).to(tl.float32)
                var = tl.sum(sub * sub, axis=1) * (1.0 / H)
                rstd = tl.rsqrt(var + eps)[:, None]
                y = x + (sub * rstd * w_gt[None, :])
                tl.store(out_ptr + offs, y.to(tl.bfloat16), mask=rmask[:, None])

        @triton.jit
        def _fused_post_res_and_adaln_kernel(
            x_ptr,
            sub1_ptr,
            sub2_ptr,
            w_post_ptr,
            gate_ptr,
            w_next_ptr,
            scale_ptr,
            shift_ptr,
            x_out_ptr,
            next_in_ptr,
            router_f32_ptr,
            n_rows,
            eps,
            H: tl.constexpr,
            BLOCK_R: tl.constexpr,
            HAS_SUB2: tl.constexpr,
            WRITE_ROUTER_F32: tl.constexpr,
        ):
            pid = tl.program_id(0)
            n_progs = tl.num_programs(0)
            cols = tl.arange(0, H)
            w_post = tl.load(w_post_ptr + cols).to(tl.float32)
            gt = tl.load(gate_ptr + cols).to(tl.float32)
            w_gt = w_post * gt
            w_next = tl.load(w_next_ptr + cols).to(tl.float32)
            sc = tl.load(scale_ptr + cols).to(tl.float32)
            sh = tl.load(shift_ptr + cols).to(tl.float32)
            w_sc = w_next * sc

            r_start = pid * BLOCK_R
            step = n_progs * BLOCK_R
            for r0 in range(r_start, n_rows, step):
                rows = r0 + tl.arange(0, BLOCK_R)
                rmask = rows < n_rows
                offs = rows[:, None] * H + cols[None, :]
                sub = tl.load(sub1_ptr + offs, mask=rmask[:, None], other=0.0).to(tl.float32)
                if HAS_SUB2:
                    sub = sub + tl.load(sub2_ptr + offs, mask=rmask[:, None], other=0.0).to(tl.float32)
                x = tl.load(x_ptr + offs, mask=rmask[:, None], other=0.0).to(tl.float32)
                var1 = tl.sum(sub * sub, axis=1) * (1.0 / H)
                rstd1 = tl.rsqrt(var1 + eps)[:, None]
                x1_bf16 = (x + (sub * rstd1 * w_gt[None, :])).to(tl.bfloat16)
                tl.store(x_out_ptr + offs, x1_bf16, mask=rmask[:, None])
                x1f = x1_bf16.to(tl.float32)
                var2 = tl.sum(x1f * x1f, axis=1) * (1.0 / H)
                rstd2 = tl.rsqrt(var2 + eps)[:, None]
                nxt_bf = (x1f * rstd2 * w_sc[None, :] + sh[None, :]).to(tl.bfloat16)
                tl.store(next_in_ptr + offs, nxt_bf, mask=rmask[:, None])
                if WRITE_ROUTER_F32:
                    tl.store(router_f32_ptr + offs, nxt_bf.to(tl.float32), mask=rmask[:, None])

        @triton.jit
        def _fused_qkv_bnsd_qknorm_fp32_kernel(
            qkv_ptr,
            wq_ptr,
            wk_ptr,
            q_out_ptr,
            k_out_ptr,
            v_out_ptr,
            S,
            eps,
            N: tl.constexpr,
            D: tl.constexpr,
            BLOCK_S: tl.constexpr,
        ):
            pid = tl.program_id(0)
            n_progs = tl.num_programs(0)
            n_s_tiles = (S + BLOCK_S - 1) // BLOCK_S
            total_tiles = N * n_s_tiles

            cols = tl.arange(0, D)
            wq = tl.load(wq_ptr + cols).to(tl.float32)
            wk = tl.load(wk_ptr + cols).to(tl.float32)

            stride_s_qkv = 3 * N * D
            k_base = N * D
            v_base = 2 * N * D

            for tile_id in range(pid, total_tiles, n_progs):
                h = tile_id // n_s_tiles
                st = tile_id % n_s_tiles
                s_idx = st * BLOCK_S + tl.arange(0, BLOCK_S)
                smask = s_idx < S

                in_base = s_idx[:, None] * stride_s_qkv + h * D + cols[None, :]
                out_offs = (h * S + s_idx[:, None]) * D + cols[None, :]

                q = tl.load(qkv_ptr + in_base, mask=smask[:, None], other=0.0).to(tl.float32)
                q_var = tl.sum(q * q, axis=1) * (1.0 / D)
                q_y = q * tl.rsqrt(q_var + eps)[:, None] * wq[None, :]
                tl.store(q_out_ptr + out_offs, q_y.to(tl.bfloat16), mask=smask[:, None])

                k = tl.load(qkv_ptr + in_base + k_base, mask=smask[:, None], other=0.0).to(tl.float32)
                k_var = tl.sum(k * k, axis=1) * (1.0 / D)
                k_y = k * tl.rsqrt(k_var + eps)[:, None] * wk[None, :]
                tl.store(k_out_ptr + out_offs, k_y.to(tl.bfloat16), mask=smask[:, None])

                v = tl.load(qkv_ptr + in_base + v_base, mask=smask[:, None], other=0.0)
                tl.store(v_out_ptr + out_offs, v, mask=smask[:, None])

        @triton.jit
        def _fused_qkv_bnsd_qknorm_packed_offset_kernel(
            qkv_ptr,
            wq_ptr,
            wk_ptr,
            qk_out_ptr,
            v_out_ptr,
            S_part,
            S_total,
            s_offset,
            eps,
            N: tl.constexpr,
            D: tl.constexpr,
            BLOCK_S: tl.constexpr,
        ):
            pid = tl.program_id(0)
            n_progs = tl.num_programs(0)
            n_s_tiles = (S_part + BLOCK_S - 1) // BLOCK_S
            total_tiles = N * n_s_tiles

            cols = tl.arange(0, D)
            wq = tl.load(wq_ptr + cols).to(tl.float32)
            wk = tl.load(wk_ptr + cols).to(tl.float32)

            stride_s_qkv = 3 * N * D
            k_base = N * D
            v_base = 2 * N * D

            for tile_id in range(pid, total_tiles, n_progs):
                h = tile_id // n_s_tiles
                st = tile_id % n_s_tiles
                s_loc = st * BLOCK_S + tl.arange(0, BLOCK_S)
                smask = s_loc < S_part
                s_glob = s_loc + s_offset

                in_base = s_loc[:, None] * stride_s_qkv + h * D + cols[None, :]
                q_out_offs = (h * S_total + s_glob[:, None]) * D + cols[None, :]
                k_out_offs = ((h + N) * S_total + s_glob[:, None]) * D + cols[None, :]

                q = tl.load(qkv_ptr + in_base, mask=smask[:, None], other=0.0).to(tl.float32)
                q_var = tl.sum(q * q, axis=1) * (1.0 / D)
                q_y = q * tl.rsqrt(q_var + eps)[:, None] * wq[None, :]
                tl.store(qk_out_ptr + q_out_offs, q_y.to(tl.bfloat16), mask=smask[:, None])

                k = tl.load(qkv_ptr + in_base + k_base, mask=smask[:, None], other=0.0).to(tl.float32)
                k_var = tl.sum(k * k, axis=1) * (1.0 / D)
                k_y = k * tl.rsqrt(k_var + eps)[:, None] * wk[None, :]
                tl.store(qk_out_ptr + k_out_offs, k_y.to(tl.bfloat16), mask=smask[:, None])

                v = tl.load(qkv_ptr + in_base + v_base, mask=smask[:, None], other=0.0)
                tl.store(v_out_ptr + q_out_offs, v, mask=smask[:, None])

        @triton.jit
        def _fused_qkv_bnsd_qknorm_packed_offset_pad_kernel(
            qkv_ptr,
            wq_ptr,
            wk_ptr,
            qk_out_ptr,
            v_out_ptr,
            S_part,
            S_total,
            s_offset,
            zero_tail_end,
            eps,
            inv_scale,
            v_shift,
            N: tl.constexpr,
            D: tl.constexpr,
            BLOCK_S: tl.constexpr,
            V_FP16: tl.constexpr,
            QK_FP16: tl.constexpr = False,
        ):
            """Single-pass QKV->packed BNSD [1, 2*N, S_total, D] + V [1, N, S_total, D] with FP32 QK-Norm, optional exact scale & tail zeroing."""
            pid = tl.program_id(0)
            n_progs = tl.num_programs(0)
            work_end = zero_tail_end if zero_tail_end > (s_offset + S_part) else (s_offset + S_part)
            work_len = work_end - s_offset
            n_s_tiles = (work_len + BLOCK_S - 1) // BLOCK_S
            total_tiles = N * n_s_tiles

            cols = tl.arange(0, D)
            wq = tl.load(wq_ptr + cols).to(tl.float32) * inv_scale
            wk = tl.load(wk_ptr + cols).to(tl.float32) * inv_scale

            stride_s_qkv = 3 * N * D
            k_base = N * D
            v_base = 2 * N * D

            for tile_id in range(pid, total_tiles, n_progs):
                h = tile_id // n_s_tiles
                st = tile_id % n_s_tiles
                s_loc = st * BLOCK_S + tl.arange(0, BLOCK_S)
                s_glob = s_loc + s_offset
                smask_real = s_loc < S_part
                smask_out = s_glob < work_end

                in_base = s_loc[:, None] * stride_s_qkv + h * D + cols[None, :]
                q_out_offs = (h * S_total + s_glob[:, None]) * D + cols[None, :]
                k_out_offs = ((h + N) * S_total + s_glob[:, None]) * D + cols[None, :]

                q = tl.load(qkv_ptr + in_base, mask=smask_real[:, None], other=0.0).to(tl.float32)
                q_var = tl.sum(q * q, axis=1) * (1.0 / D)
                q_y = tl.where(smask_real[:, None], q * tl.rsqrt(q_var + eps)[:, None] * wq[None, :], 0.0)
                if QK_FP16:
                    tl.store(qk_out_ptr + q_out_offs, q_y.to(tl.float16), mask=smask_out[:, None])
                else:
                    tl.store(qk_out_ptr + q_out_offs, q_y.to(tl.bfloat16), mask=smask_out[:, None])

                k = tl.load(qkv_ptr + in_base + k_base, mask=smask_real[:, None], other=0.0).to(tl.float32)
                k_var = tl.sum(k * k, axis=1) * (1.0 / D)
                k_y = tl.where(smask_real[:, None], k * tl.rsqrt(k_var + eps)[:, None] * wk[None, :], 0.0)
                if QK_FP16:
                    tl.store(qk_out_ptr + k_out_offs, k_y.to(tl.float16), mask=smask_out[:, None])
                else:
                    tl.store(qk_out_ptr + k_out_offs, k_y.to(tl.bfloat16), mask=smask_out[:, None])

                if V_FP16:
                    v_raw = tl.load(qkv_ptr + in_base + v_base, mask=smask_real[:, None], other=0.0).to(tl.float32)
                    v = tl.where(smask_real[:, None], v_raw * inv_scale + v_shift, 0.0)
                    tl.store(v_out_ptr + q_out_offs, v.to(tl.float16), mask=smask_out[:, None])
                else:
                    v = tl.load(qkv_ptr + in_base + v_base, mask=smask_real[:, None], other=0.0)
                    tl.store(v_out_ptr + q_out_offs, v, mask=smask_out[:, None])

        @triton.jit
        def _fused_qkv_qknorm_halfrope_offset_pad_kernel(
            qkv_ptr,
            wq_ptr,
            wk_ptr,
            cos_ptr,
            sin_ptr,
            q_out_ptr,
            k_out_ptr,
            v_out_ptr,
            S_part,
            S_total,
            s_offset,
            zero_tail_end,
            eps,
            inv_scale,
            qk_factor,
            v_shift,
            N: tl.constexpr,
            D: tl.constexpr,
            HALF_D: tl.constexpr,
            BLOCK_S: tl.constexpr,
            V_FP16: tl.constexpr,
            QK_FP16: tl.constexpr = False,
        ):
            """Wave 14 S-outer/H-inner single-pass QKV -> BNSD Q/K (FP32 QK-Norm + Half-Split RoPE + scale + tail 0) + V.

            Loads cos/sin ONCE per S-tile and reuses across all N heads with contiguous QKV row reads.
            """
            pid = tl.program_id(0)
            n_progs = tl.num_programs(0)
            work_end = zero_tail_end if zero_tail_end > (s_offset + S_part) else (s_offset + S_part)
            work_len = work_end - s_offset
            n_s_tiles = (work_len + BLOCK_S - 1) // BLOCK_S

            c_lo = tl.arange(0, HALF_D)
            c_hi = HALF_D + c_lo
            wq_lo = tl.load(wq_ptr + c_lo).to(tl.float32) * qk_factor
            wq_hi = tl.load(wq_ptr + c_hi).to(tl.float32) * qk_factor
            wk_lo = tl.load(wk_ptr + c_lo).to(tl.float32) * qk_factor
            wk_hi = tl.load(wk_ptr + c_hi).to(tl.float32) * qk_factor

            stride_s_qkv = 3 * N * D
            k_base = N * D
            v_base = 2 * N * D
            cols = tl.arange(0, D)

            for st in range(pid, n_s_tiles, n_progs):
                s_loc = st * BLOCK_S + tl.arange(0, BLOCK_S)
                s_glob = s_loc + s_offset
                smask_real = s_loc < S_part
                smask_out = s_glob < work_end

                cs_offs = s_glob[:, None] * HALF_D + c_lo[None, :]
                cos_v = tl.load(cos_ptr + cs_offs, mask=smask_real[:, None], other=1.0).to(tl.float32)
                sin_v = tl.load(sin_ptr + cs_offs, mask=smask_real[:, None], other=0.0).to(tl.float32)

                row_in = s_loc[:, None] * stride_s_qkv
                for h in range(N):
                    in_lo = row_in + h * D + c_lo[None, :]
                    in_hi = in_lo + HALF_D
                    out_lo = (h * S_total + s_glob[:, None]) * D + c_lo[None, :]
                    out_hi = out_lo + HALF_D

                    q0 = tl.load(qkv_ptr + in_lo, mask=smask_real[:, None], other=0.0).to(tl.float32)
                    q1 = tl.load(qkv_ptr + in_hi, mask=smask_real[:, None], other=0.0).to(tl.float32)
                    q_rstd = tl.rsqrt((tl.sum(q0 * q0, axis=1) + tl.sum(q1 * q1, axis=1)) * (1.0 / D) + eps)[:, None]
                    qn0 = q0 * q_rstd * wq_lo[None, :]
                    qn1 = q1 * q_rstd * wq_hi[None, :]
                    qr0 = tl.where(smask_real[:, None], qn0 * cos_v - qn1 * sin_v, 0.0)
                    qr1 = tl.where(smask_real[:, None], qn1 * cos_v + qn0 * sin_v, 0.0)
                    if QK_FP16:
                        tl.store(q_out_ptr + out_lo, qr0.to(tl.float16), mask=smask_out[:, None])
                        tl.store(q_out_ptr + out_hi, qr1.to(tl.float16), mask=smask_out[:, None])
                    else:
                        tl.store(q_out_ptr + out_lo, qr0.to(tl.bfloat16), mask=smask_out[:, None])
                        tl.store(q_out_ptr + out_hi, qr1.to(tl.bfloat16), mask=smask_out[:, None])

                    k0 = tl.load(qkv_ptr + in_lo + k_base, mask=smask_real[:, None], other=0.0).to(tl.float32)
                    k1 = tl.load(qkv_ptr + in_hi + k_base, mask=smask_real[:, None], other=0.0).to(tl.float32)
                    k_rstd = tl.rsqrt((tl.sum(k0 * k0, axis=1) + tl.sum(k1 * k1, axis=1)) * (1.0 / D) + eps)[:, None]
                    kn0 = k0 * k_rstd * wk_lo[None, :]
                    kn1 = k1 * k_rstd * wk_hi[None, :]
                    kr0 = tl.where(smask_real[:, None], kn0 * cos_v - kn1 * sin_v, 0.0)
                    kr1 = tl.where(smask_real[:, None], kn1 * cos_v + kn0 * sin_v, 0.0)
                    if QK_FP16:
                        tl.store(k_out_ptr + out_lo, kr0.to(tl.float16), mask=smask_out[:, None])
                        tl.store(k_out_ptr + out_hi, kr1.to(tl.float16), mask=smask_out[:, None])
                    else:
                        tl.store(k_out_ptr + out_lo, kr0.to(tl.bfloat16), mask=smask_out[:, None])
                        tl.store(k_out_ptr + out_hi, kr1.to(tl.bfloat16), mask=smask_out[:, None])

                    v_in = row_in + v_base + h * D + cols[None, :]
                    v_out = (h * S_total + s_glob[:, None]) * D + cols[None, :]
                    if V_FP16:
                        v_raw = tl.load(qkv_ptr + v_in, mask=smask_real[:, None], other=0.0).to(tl.float32)
                        v = tl.where(smask_real[:, None], v_raw * inv_scale + v_shift, 0.0)
                        tl.store(v_out_ptr + v_out, v.to(tl.float16), mask=smask_out[:, None])
                    else:
                        v = tl.load(qkv_ptr + v_in, mask=smask_real[:, None], other=0.0)
                        tl.store(v_out_ptr + v_out, v, mask=smask_out[:, None])

        @triton.jit
        def _bnsd_scale_slice_to_2d_kernel(
            o_ptr,
            out2d_ptr,
            s_start,
            s_len,
            S_real,
            S_fa,
            out_scale,
            N: tl.constexpr,
            D: tl.constexpr,
            BLOCK_S: tl.constexpr,
        ):
            """Wave 14 sliced S-tiled BNSD [1, N, S_fa, D] -> BF16 2D [s_len, N*D] for split P2P OutProj overlap."""
            pid = tl.program_id(0)
            n_progs = tl.num_programs(0)
            n_s_tiles = (s_len + BLOCK_S - 1) // BLOCK_S
            cols = tl.arange(0, D)

            for st in range(pid, n_s_tiles, n_progs):
                s_loc = st * BLOCK_S + tl.arange(0, BLOCK_S)
                smask_out = s_loc < s_len
                s_glob = s_start + s_loc
                smask_real = smask_out & (s_glob < S_real)
                for h in range(N):
                    in_offs = (h * S_fa + s_glob[:, None]) * D + cols[None, :]
                    out_offs = s_loc[:, None] * (N * D) + h * D + cols[None, :]
                    o = tl.load(o_ptr + in_offs, mask=smask_real[:, None], other=0.0).to(tl.float32) * out_scale
                    o = tl.where(smask_real[:, None], o, 0.0)
                    tl.store(out2d_ptr + out_offs, o.to(tl.bfloat16), mask=smask_out[:, None])

        @triton.jit
        def _bnsd_scale_to_2d_sppad_kernel(
            o_ptr,
            out2d_ptr,
            S_real,
            S_fa,
            S_out,
            out_scale,
            N: tl.constexpr,
            D: tl.constexpr,
            BLOCK_S: tl.constexpr,
        ):
            """Single-pass S-tiled FP16/BF16 BNSD [1, N, S_fa, D] -> BF16 2D [S_out, N*D] slice, exact rescale & SP pad zero."""
            pid = tl.program_id(0)
            n_progs = tl.num_programs(0)
            n_s_tiles = (S_out + BLOCK_S - 1) // BLOCK_S
            cols = tl.arange(0, D)

            for st in range(pid, n_s_tiles, n_progs):
                s_idx = st * BLOCK_S + tl.arange(0, BLOCK_S)
                smask_real = s_idx < S_real
                smask_out = s_idx < S_out
                for h in range(N):
                    in_offs = (h * S_fa + s_idx[:, None]) * D + cols[None, :]
                    out_offs = s_idx[:, None] * (N * D) + h * D + cols[None, :]
                    o = tl.load(o_ptr + in_offs, mask=smask_real[:, None], other=0.0).to(tl.float32) * out_scale
                    o = tl.where(smask_real[:, None], o, 0.0)
                    tl.store(out2d_ptr + out_offs, o.to(tl.bfloat16), mask=smask_out[:, None])

        @triton.jit
        def _bnsd_depad_to_2d_sppad_kernel(
            o_ptr,
            m_ptr,
            u_ptr,
            out2d_ptr,
            S_real,
            S_fa,
            S_out,
            r_pad,
            N: tl.constexpr,
            D: tl.constexpr,
            BLOCK_S: tl.constexpr,
        ):
            """Single-pass BNSD->2D transpose + exact algebraic LSE de-padding + optional 1-token SP zero row."""
            pid = tl.program_id(0)
            n_progs = tl.num_programs(0)
            n_s_tiles = (S_out + BLOCK_S - 1) // BLOCK_S
            total_tiles = N * n_s_tiles
            cols = tl.arange(0, D)

            for tile_id in range(pid, total_tiles, n_progs):
                h = tile_id // n_s_tiles
                st = tile_id % n_s_tiles
                s_idx = st * BLOCK_S + tl.arange(0, BLOCK_S)
                smask_real = s_idx < S_real
                smask_out = s_idx < S_out

                in_offs = (h * S_fa + s_idx[:, None]) * D + cols[None, :]
                mu_offs = (h * S_fa + s_idx) * 8
                out_offs = s_idx[:, None] * (N * D) + h * D + cols[None, :]

                o = tl.load(o_ptr + in_offs, mask=smask_real[:, None], other=0.0).to(tl.float32)
                if r_pad > 0.0:
                    m_val = tl.load(m_ptr + mu_offs, mask=smask_real, other=0.0).to(tl.float32)
                    u_val = tl.load(u_ptr + mu_offs, mask=smask_real, other=1.0).to(tl.float32)
                    corr = u_val / tl.maximum(u_val - r_pad * tl.exp(-m_val), 1e-12)
                    o = o * corr[:, None]
                o = tl.where(smask_real[:, None], o, 0.0)
                tl.store(out2d_ptr + out_offs, o.to(tl.bfloat16), mask=smask_out[:, None])

        @triton.jit
        def _fused_post_res3_kernel(
            x_ptr,
            sub1_ptr,
            sub2_ptr,
            sub3_ptr,
            w_ptr,
            gate_ptr,
            out_ptr,
            n_rows,
            eps,
            H: tl.constexpr,
            BLOCK_R: tl.constexpr,
            HAS_SUB3: tl.constexpr,
        ):
            pid = tl.program_id(0)
            n_progs = tl.num_programs(0)
            cols = tl.arange(0, H)
            w_gt = tl.load(w_ptr + cols).to(tl.float32) * tl.load(gate_ptr + cols).to(tl.float32)

            step = n_progs * BLOCK_R
            for r0 in range(pid * BLOCK_R, n_rows, step):
                rows = r0 + tl.arange(0, BLOCK_R)
                rmask = rows < n_rows
                offs = rows[:, None] * H + cols[None, :]
                sub = (
                    tl.load(sub1_ptr + offs, mask=rmask[:, None], other=0.0).to(tl.float32)
                    + tl.load(sub2_ptr + offs, mask=rmask[:, None], other=0.0).to(tl.float32)
                )
                if HAS_SUB3:
                    sub = sub + tl.load(sub3_ptr + offs, mask=rmask[:, None], other=0.0).to(tl.float32)
                x = tl.load(x_ptr + offs, mask=rmask[:, None], other=0.0).to(tl.float32)
                var = tl.sum(sub * sub, axis=1) * (1.0 / H)
                rstd = tl.rsqrt(var + eps)[:, None]
                y = x + (sub * rstd * w_gt[None, :])
                tl.store(out_ptr + offs, y.to(tl.bfloat16), mask=rmask[:, None])

        @triton.jit
        def _fused_post_res3_and_adaln_kernel(
            x_ptr,
            sub1_ptr,
            sub2_ptr,
            sub3_ptr,
            w_post_ptr,
            gate_ptr,
            w_next_ptr,
            scale_ptr,
            shift_ptr,
            x_out_ptr,
            next_in_ptr,
            n_rows,
            eps,
            H: tl.constexpr,
            BLOCK_R: tl.constexpr,
            HAS_SUB3: tl.constexpr,
        ):
            pid = tl.program_id(0)
            n_progs = tl.num_programs(0)
            cols = tl.arange(0, H)
            w_gt = tl.load(w_post_ptr + cols).to(tl.float32) * tl.load(gate_ptr + cols).to(tl.float32)
            w_sc = tl.load(w_next_ptr + cols).to(tl.float32) * tl.load(scale_ptr + cols).to(tl.float32)
            sh = tl.load(shift_ptr + cols).to(tl.float32)

            step = n_progs * BLOCK_R
            for r0 in range(pid * BLOCK_R, n_rows, step):
                rows = r0 + tl.arange(0, BLOCK_R)
                rmask = rows < n_rows
                offs = rows[:, None] * H + cols[None, :]
                sub = (
                    tl.load(sub1_ptr + offs, mask=rmask[:, None], other=0.0).to(tl.float32)
                    + tl.load(sub2_ptr + offs, mask=rmask[:, None], other=0.0).to(tl.float32)
                )
                if HAS_SUB3:
                    sub = sub + tl.load(sub3_ptr + offs, mask=rmask[:, None], other=0.0).to(tl.float32)
                x = tl.load(x_ptr + offs, mask=rmask[:, None], other=0.0).to(tl.float32)
                var1 = tl.sum(sub * sub, axis=1) * (1.0 / H)
                rstd1 = tl.rsqrt(var1 + eps)[:, None]
                x1_bf16 = (x + (sub * rstd1 * w_gt[None, :])).to(tl.bfloat16)
                tl.store(x_out_ptr + offs, x1_bf16, mask=rmask[:, None])
                x1f = x1_bf16.to(tl.float32)
                var2 = tl.sum(x1f * x1f, axis=1) * (1.0 / H)
                rstd2 = tl.rsqrt(var2 + eps)[:, None]
                nxt = x1f * rstd2 * w_sc[None, :] + sh[None, :]
                tl.store(next_in_ptr + offs, nxt.to(tl.bfloat16), mask=rmask[:, None])

        @triton.jit
        def _wan_rmsnorm_ncdhw_c96_kernel(
            x_ptr,
            g_ptr,
            out_ptr,
            P_in,
            P_out,
            out_p_offset,
            scale,
            BLOCK_P: tl.constexpr,
            DO_SILU: tl.constexpr,
        ):
            """Single-pass HBM kernel for C=96 (3 x 32 tiles resident in UB registers) with optional zero-copy causal T-pad."""
            pid = tl.program_id(0)
            n_progs = tl.num_programs(0)
            c_idx = tl.arange(0, 32)
            g0 = tl.load(g_ptr + c_idx).to(tl.float32) * scale
            g1 = tl.load(g_ptr + 32 + c_idx).to(tl.float32) * scale
            g2 = tl.load(g_ptr + 64 + c_idx).to(tl.float32) * scale

            step = n_progs * BLOCK_P
            for p0 in range(pid * BLOCK_P, P_in, step):
                p = p0 + tl.arange(0, BLOCK_P)
                pmask = p < P_in
                offs0 = c_idx[:, None] * P_in + p[None, :]
                offs1 = (32 + c_idx[:, None]) * P_in + p[None, :]
                offs2 = (64 + c_idx[:, None]) * P_in + p[None, :]

                x0 = tl.load(x_ptr + offs0, mask=pmask[None, :], other=0.0).to(tl.float32)
                x1 = tl.load(x_ptr + offs1, mask=pmask[None, :], other=0.0).to(tl.float32)
                x2 = tl.load(x_ptr + offs2, mask=pmask[None, :], other=0.0).to(tl.float32)

                ss = tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)
                inv = 1.0 / tl.maximum(tl.sqrt(ss), 1e-12)

                y0 = x0 * inv[None, :] * g0[:, None]
                y1 = x1 * inv[None, :] * g1[:, None]
                y2 = x2 * inv[None, :] * g2[:, None]
                if DO_SILU:
                    y0 = y0 * tl.sigmoid(y0)
                    y1 = y1 * tl.sigmoid(y1)
                    y2 = y2 * tl.sigmoid(y2)
                p_out = p + out_p_offset
                tl.store(out_ptr + c_idx[:, None] * P_out + p_out[None, :], y0.to(tl.bfloat16), mask=pmask[None, :])
                tl.store(out_ptr + (32 + c_idx[:, None]) * P_out + p_out[None, :], y1.to(tl.bfloat16), mask=pmask[None, :])
                tl.store(out_ptr + (64 + c_idx[:, None]) * P_out + p_out[None, :], y2.to(tl.bfloat16), mask=pmask[None, :])

        @triton.jit
        def _wan_rmsnorm_ncdhw_c192_kernel(
            x_ptr,
            g_ptr,
            out_ptr,
            P_in,
            P_out,
            out_p_offset,
            scale,
            BLOCK_P: tl.constexpr,
            DO_SILU: tl.constexpr,
        ):
            """Single-pass HBM kernel for C=192 (6 x 32 tiles resident in UB) with optional zero-copy causal T-pad."""
            pid = tl.program_id(0)
            n_progs = tl.num_programs(0)
            c_idx = tl.arange(0, 32)
            g0 = tl.load(g_ptr + c_idx).to(tl.float32) * scale
            g1 = tl.load(g_ptr + 32 + c_idx).to(tl.float32) * scale
            g2 = tl.load(g_ptr + 64 + c_idx).to(tl.float32) * scale
            g3 = tl.load(g_ptr + 96 + c_idx).to(tl.float32) * scale
            g4 = tl.load(g_ptr + 128 + c_idx).to(tl.float32) * scale
            g5 = tl.load(g_ptr + 160 + c_idx).to(tl.float32) * scale

            step = n_progs * BLOCK_P
            for p0 in range(pid * BLOCK_P, P_in, step):
                p = p0 + tl.arange(0, BLOCK_P)
                pmask = p < P_in
                x0 = tl.load(x_ptr + c_idx[:, None] * P_in + p[None, :], mask=pmask[None, :], other=0.0).to(tl.float32)
                x1 = tl.load(x_ptr + (32 + c_idx[:, None]) * P_in + p[None, :], mask=pmask[None, :], other=0.0).to(tl.float32)
                x2 = tl.load(x_ptr + (64 + c_idx[:, None]) * P_in + p[None, :], mask=pmask[None, :], other=0.0).to(tl.float32)
                x3 = tl.load(x_ptr + (96 + c_idx[:, None]) * P_in + p[None, :], mask=pmask[None, :], other=0.0).to(tl.float32)
                x4 = tl.load(x_ptr + (128 + c_idx[:, None]) * P_in + p[None, :], mask=pmask[None, :], other=0.0).to(tl.float32)
                x5 = tl.load(x_ptr + (160 + c_idx[:, None]) * P_in + p[None, :], mask=pmask[None, :], other=0.0).to(tl.float32)

                ss = (
                    tl.sum(x0 * x0, axis=0)
                    + tl.sum(x1 * x1, axis=0)
                    + tl.sum(x2 * x2, axis=0)
                    + tl.sum(x3 * x3, axis=0)
                    + tl.sum(x4 * x4, axis=0)
                    + tl.sum(x5 * x5, axis=0)
                )
                inv = 1.0 / tl.maximum(tl.sqrt(ss), 1e-12)
                p_out = p + out_p_offset

                y0 = x0 * inv[None, :] * g0[:, None]
                y1 = x1 * inv[None, :] * g1[:, None]
                y2 = x2 * inv[None, :] * g2[:, None]
                y3 = x3 * inv[None, :] * g3[:, None]
                y4 = x4 * inv[None, :] * g4[:, None]
                y5 = x5 * inv[None, :] * g5[:, None]
                if DO_SILU:
                    y0 = y0 * tl.sigmoid(y0)
                    y1 = y1 * tl.sigmoid(y1)
                    y2 = y2 * tl.sigmoid(y2)
                    y3 = y3 * tl.sigmoid(y3)
                    y4 = y4 * tl.sigmoid(y4)
                    y5 = y5 * tl.sigmoid(y5)
                tl.store(out_ptr + c_idx[:, None] * P_out + p_out[None, :], y0.to(tl.bfloat16), mask=pmask[None, :])
                tl.store(out_ptr + (32 + c_idx[:, None]) * P_out + p_out[None, :], y1.to(tl.bfloat16), mask=pmask[None, :])
                tl.store(out_ptr + (64 + c_idx[:, None]) * P_out + p_out[None, :], y2.to(tl.bfloat16), mask=pmask[None, :])
                tl.store(out_ptr + (96 + c_idx[:, None]) * P_out + p_out[None, :], y3.to(tl.bfloat16), mask=pmask[None, :])
                tl.store(out_ptr + (128 + c_idx[:, None]) * P_out + p_out[None, :], y4.to(tl.bfloat16), mask=pmask[None, :])
                tl.store(out_ptr + (160 + c_idx[:, None]) * P_out + p_out[None, :], y5.to(tl.bfloat16), mask=pmask[None, :])

        @triton.jit
        def _wan_rmsnorm_ncdhw_gen_kernel(
            x_ptr,
            g_ptr,
            out_ptr,
            P_in,
            P_out,
            out_p_offset,
            scale,
            C: tl.constexpr,
            C_STEP: tl.constexpr,
            BLOCK_P: tl.constexpr,
            DO_SILU: tl.constexpr,
        ):
            """General L2-cached 2-pass kernel for C = 192, 384, 512 with optional zero-copy causal T-pad."""
            pid = tl.program_id(0)
            n_progs = tl.num_programs(0)
            c_idx = tl.arange(0, C_STEP)
            step = n_progs * BLOCK_P
            for p0 in range(pid * BLOCK_P, P_in, step):
                p = p0 + tl.arange(0, BLOCK_P)
                pmask = p < P_in
                ss = tl.zeros((BLOCK_P,), dtype=tl.float32)
                for c0 in range(0, C, C_STEP):
                    offs = (c0 + c_idx[:, None]) * P_in + p[None, :]
                    xb = tl.load(x_ptr + offs, mask=pmask[None, :], other=0.0).to(tl.float32)
                    ss += tl.sum(xb * xb, axis=0)
                inv = scale / tl.maximum(tl.sqrt(ss), 1e-12)
                p_out = p + out_p_offset
                for c0 in range(0, C, C_STEP):
                    offs = (c0 + c_idx[:, None]) * P_in + p[None, :]
                    xb = tl.load(x_ptr + offs, mask=pmask[None, :], other=0.0).to(tl.float32)
                    gb = tl.load(g_ptr + c0 + c_idx).to(tl.float32)
                    yb = xb * inv[None, :] * gb[:, None]
                    if DO_SILU:
                        yb = yb * tl.sigmoid(yb)
                    out_offs = (c0 + c_idx[:, None]) * P_out + p_out[None, :]
                    tl.store(out_ptr + out_offs, yb.to(tl.bfloat16), mask=pmask[None, :])

        @triton.jit
        def _ep2_dyn_swiglu_kernel(
            gu_ptr,
            etok_ptr,
            out_ptr,
            E_cnt: tl.constexpr,
            BLOCK_R: tl.constexpr,
        ):
            """Wave 13 zero-D2H-sync dynamic SwiGLU for EP=2 I=768 (3x256 tiles): sums etok on-device and skips empty tail."""
            pid = tl.program_id(0)
            n_progs = tl.num_programs(0)
            nv = tl.sum(tl.load(etok_ptr + tl.arange(0, E_cnt)).to(tl.int32))
            per_p = (nv + n_progs - 1) // n_progs
            r_start = pid * per_p
            r_end = tl.minimum(r_start + per_p, nv)
            c0 = tl.arange(0, 256)
            for r0 in range(r_start, r_end, BLOCK_R):
                rows = r0 + tl.arange(0, BLOCK_R)
                rmask = rows < r_end
                for t in tl.static_range(3):
                    cols = t * 256 + c0
                    g_offs = rows[:, None] * 1536 + cols[None, :]
                    u_offs = g_offs + 768
                    o_offs = rows[:, None] * 768 + cols[None, :]
                    g = tl.load(gu_ptr + g_offs, mask=rmask[:, None], other=0.0).to(tl.float32)
                    u = tl.load(gu_ptr + u_offs, mask=rmask[:, None], other=0.0).to(tl.float32)
                    y = (g * tl.sigmoid(g)) * u
                    tl.store(out_ptr + o_offs, y.to(tl.bfloat16), mask=rmask[:, None])

        @triton.jit
        def _ep2_router_prep_kernel(
            idx_in_ptr,
            sc_in_ptr,
            idx_out_ptr,
            sc_out_ptr,
            idx_i16_out_ptr,
            N_elems,
            HALF_E: tl.constexpr,
            BLOCK_N: tl.constexpr,
            WRITE_I16: tl.constexpr,
        ):
            """Wave 18/20 fused EP=2 router prep: remap expert IDs + cast FP32->BF16 (+ optional int16 packed copy)."""
            pid = tl.program_id(0)
            n_progs = tl.num_programs(0)
            step = n_progs * BLOCK_N
            for i0 in range(pid * BLOCK_N, N_elems, step):
                offs = i0 + tl.arange(0, BLOCK_N)
                mask = offs < N_elems
                e = tl.load(idx_in_ptr + offs, mask=mask, other=0).to(tl.int32)
                e_ep2 = (e & 1) * HALF_E + (e >> 1)
                tl.store(idx_out_ptr + offs, e_ep2, mask=mask)
                if WRITE_I16:
                    tl.store(idx_i16_out_ptr + offs, e_ep2.to(tl.int16), mask=mask)
                sc = tl.load(sc_in_ptr + offs, mask=mask, other=0.0).to(tl.bfloat16)
                tl.store(sc_out_ptr + offs, sc, mask=mask)

        @triton.jit
        def _ep2_ridx_probs_mask_kernel(
            ridx_in_ptr,
            idx_ep2_ptr,
            probs_in_ptr,
            ridx_out_ptr,
            probs_out_ptr,
            N_elems,
            E_LO: tl.constexpr,
            E_HI: tl.constexpr,
            BLOCK_N: tl.constexpr,
        ):
            """Wave 18 fused EP=2 unpermute prep: clamp(ridx, 0) + mask peer-rank expert probs to 0 in 1 pass."""
            pid = tl.program_id(0)
            n_progs = tl.num_programs(0)
            step = n_progs * BLOCK_N
            for i0 in range(pid * BLOCK_N, N_elems, step):
                offs = i0 + tl.arange(0, BLOCK_N)
                mask = offs < N_elems
                r = tl.load(ridx_in_ptr + offs, mask=mask, other=0)
                tl.store(ridx_out_ptr + offs, tl.maximum(r, 0), mask=mask)
                e = tl.load(idx_ep2_ptr + offs, mask=mask, other=0)
                p = tl.load(probs_in_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                in_ep = (e >= E_LO) & (e < E_HI)
                p_m = tl.where(in_ep, p, 0.0).to(tl.bfloat16)
                tl.store(probs_out_ptr + offs, p_m, mask=mask)

        @triton.jit
        def _ep2_local_unpermute_postres3_adaln_kernel(
            x_ptr,
            dn_ptr,
            rc_ptr,
            pm_ptr,
            peer_ptr,
            shared_ptr,
            post_ptr,
            gate_ptr,
            next_ptr,
            scale_ptr,
            shift_ptr,
            x_out_ptr,
            in_out_ptr,
            debug_ptr,
            n_rows,
            capacity,
            eps,
            H: tl.constexpr,
            BLOCK_R: tl.constexpr,
            K_MAJOR: tl.constexpr,
            DEBUG_LOCAL: tl.constexpr,
        ):
            """Wave B1: Fuse EP=2 local Top-8 unpermute + Post-FFN Residual + Next-Layer Pre-Attn AdaLN."""
            pid = tl.program_id(0)
            n_progs = tl.num_programs(0)
            cols = tl.arange(0, H)
            w_gt = tl.load(post_ptr + cols).to(tl.float32) * tl.load(gate_ptr + cols).to(tl.float32)
            w_sc = tl.load(next_ptr + cols).to(tl.float32) * tl.load(scale_ptr + cols).to(tl.float32)
            shift = tl.load(shift_ptr + cols).to(tl.float32)

            for start in range(pid * BLOCK_R, n_rows, n_progs * BLOCK_R):
                rows = start + tl.arange(0, BLOCK_R)
                valid = rows < n_rows
                offs = rows[:, None] * H + cols[None, :]
                acc = tl.zeros((BLOCK_R, H), dtype=tl.float32)
                for slot in tl.static_range(8):
                    prob_pos = rows * 8 + slot
                    if K_MAJOR:
                        idx_pos = slot * n_rows + rows
                    else:
                        idx_pos = prob_pos
                    prob = tl.load(pm_ptr + prob_pos, mask=valid, other=0.0).to(tl.float32)
                    idx = tl.load(rc_ptr + idx_pos, mask=valid, other=0).to(tl.int32)
                    use = valid & (prob != 0.0) & (idx >= 0) & (idx < capacity)
                    safe = tl.where(use, idx, 0)
                    val = tl.load(
                        dn_ptr + (safe[:, None] * H + cols[None, :]),
                        mask=use[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    acc += val * prob[:, None]
                local_bf = acc.to(tl.bfloat16)
                if DEBUG_LOCAL:
                    tl.store(debug_ptr + offs, local_bf, mask=valid[:, None])
                sub = (
                    local_bf.to(tl.float32)
                    + tl.load(peer_ptr + offs, mask=valid[:, None], other=0.0).to(tl.float32)
                )
                sub = sub + tl.load(shared_ptr + offs, mask=valid[:, None], other=0.0).to(tl.float32)
                x = tl.load(x_ptr + offs, mask=valid[:, None], other=0.0).to(tl.float32)
                var1 = tl.sum(sub * sub, axis=1) * (1.0 / H)
                rstd1 = tl.rsqrt(var1 + eps)[:, None]
                x1_bf16 = (x + sub * rstd1 * w_gt[None, :]).to(tl.bfloat16)
                tl.store(x_out_ptr + offs, x1_bf16, mask=valid[:, None])
                x1f = x1_bf16.to(tl.float32)
                var2 = tl.sum(x1f * x1f, axis=1) * (1.0 / H)
                rstd2 = tl.rsqrt(var2 + eps)[:, None]
                nxt = x1f * rstd2 * w_sc[None, :] + shift[None, :]
                tl.store(in_out_ptr + offs, nxt.to(tl.bfloat16), mask=valid[:, None])

        TRITON_AVAILABLE = True
except Exception as _exc:
    logger.info("Triton-Ascend kernels unavailable (%s); using eager fallback.", _exc)
    TRITON_AVAILABLE = False

_NUM_PROGS: Optional[int] = None
_BLOCK_R = int(os.environ.get("TRITON_BLOCK_R", "4"))
_CACHED_VEC_CORES: Optional[int] = None


def _get_num_progs() -> int:
    if _NUM_PROGS is not None:
        return int(_NUM_PROGS)
    return _get_env_progs("TRITON_NUM_PROGS", 2 * get_ascend_vec_cores())


def get_ascend_vec_cores() -> int:
    """Lazily detect hardware AIV core count (40 on 20-AIC A3, 48 on 24-AIC A3) for exact wave alignment."""
    global _CACHED_VEC_CORES
    if _CACHED_VEC_CORES is not None:
        return _CACHED_VEC_CORES
    env_v = os.environ.get("TRITON_VEC_CORES", "").strip()
    if env_v:
        _CACHED_VEC_CORES = max(1, int(env_v))
        return _CACHED_VEC_CORES
    vc = 40
    try:
        import torch_npu  # type: ignore

        if hasattr(torch, "npu") and torch.npu.is_available():
            props = torch_npu.npu.get_device_properties(0)
            det = int(getattr(props, "vector_core_num", 0) or 0)
            if det > 0:
                vc = det
    except Exception:
        pass
    _CACHED_VEC_CORES = vc
    return vc


def _get_env_progs(env_name: str, default_progs: Optional[int] = None) -> int:
    raw = os.environ.get(env_name, "").strip()
    if raw:
        return max(1, int(raw))
    return int(default_progs) if default_progs is not None else get_ascend_vec_cores()


def can_use_triton_fused(x: torch.Tensor) -> bool:
    return (
        TRITON_AVAILABLE
        and x.device.type == "npu"
        and x.dtype == torch.bfloat16
        and x.shape[-1] == 2048
        and x.is_contiguous()
    )


def triton_fused_adaln(
    x: torch.Tensor,
    w_f32: torch.Tensor,
    scale_f32: torch.Tensor,
    shift_f32: torch.Tensor,
    eps: float = 1e-6,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    n_rows, H = x.shape[0], x.shape[1]
    if out is None:
        out = torch.empty_like(x)
    _fused_adaln_kernel[(_get_num_progs(),)](
        x, w_f32, scale_f32, shift_f32, out, n_rows, eps, H=H, BLOCK_R=_BLOCK_R
    )
    return out


def triton_fused_post_res(
    x: torch.Tensor,
    sub1: torch.Tensor,
    w_f32: torch.Tensor,
    gate_f32: torch.Tensor,
    eps: float = 1e-6,
    sub2: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    n_rows, H = x.shape[0], x.shape[1]
    if out is None:
        out = torch.empty_like(x)
    has_sub2 = sub2 is not None
    _fused_post_res_kernel[(_get_num_progs(),)](
        x, sub1, sub2 if has_sub2 else sub1, w_f32, gate_f32, out, n_rows, eps,
        H=H, BLOCK_R=_BLOCK_R, HAS_SUB2=has_sub2,
    )
    return out


def triton_fused_post_res_and_adaln(
    x: torch.Tensor,
    sub1: torch.Tensor,
    w_post_f32: torch.Tensor,
    gate_f32: torch.Tensor,
    w_next_f32: torch.Tensor,
    scale_f32: torch.Tensor,
    shift_f32: torch.Tensor,
    eps: float = 1e-6,
    sub2: Optional[torch.Tensor] = None,
    x_out: Optional[torch.Tensor] = None,
    next_in: Optional[torch.Tensor] = None,
    router_f32: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_rows, H = x.shape[0], x.shape[1]
    if x_out is None:
        x_out = torch.empty_like(x)
    if next_in is None:
        next_in = torch.empty_like(x)
    has_sub2 = sub2 is not None
    write_router_f32 = router_f32 is not None
    _fused_post_res_and_adaln_kernel[(_get_num_progs(),)](
        x,
        sub1,
        sub2 if has_sub2 else sub1,
        w_post_f32,
        gate_f32,
        w_next_f32,
        scale_f32,
        shift_f32,
        x_out,
        next_in,
        router_f32 if write_router_f32 else next_in,
        n_rows,
        eps,
        H=H,
        BLOCK_R=_BLOCK_R,
        HAS_SUB2=has_sub2,
        WRITE_ROUTER_F32=write_router_f32,
    )
    return x_out, next_in


def triton_fused_qkv_bnsd_qknorm_fp32(
    qkv: torch.Tensor,
    wq_f32: torch.Tensor,
    wk_f32: torch.Tensor,
    num_heads: int,
    head_dim: int,
    eps: float = 1e-6,
    q_out: Optional[torch.Tensor] = None,
    k_out: Optional[torch.Tensor] = None,
    v_out: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused QKV [1, S, 3*N*D] -> BNSD Q/K (Exact-FP32 QK-Norm) + BNSD V [1, N, S, D]."""
    B, S, _ = qkv.shape
    if q_out is None:
        q_out = torch.empty((B, num_heads, S, head_dim), device=qkv.device, dtype=qkv.dtype)
    if k_out is None:
        k_out = torch.empty((B, num_heads, S, head_dim), device=qkv.device, dtype=qkv.dtype)
    if v_out is None:
        v_out = torch.empty((B, num_heads, S, head_dim), device=qkv.device, dtype=qkv.dtype)
    _fused_qkv_bnsd_qknorm_fp32_kernel[(_get_num_progs(),)](
        qkv,
        wq_f32,
        wk_f32,
        q_out,
        k_out,
        v_out,
        S,
        eps,
        N=num_heads,
        D=head_dim,
        BLOCK_S=32,
    )
    return q_out, k_out, v_out


def triton_fused_qkv_bnsd_qknorm_packed_fp32(
    qkv: torch.Tensor,
    wq_f32: torch.Tensor,
    wk_f32: torch.Tensor,
    qk_out: torch.Tensor,
    v_out: torch.Tensor,
    num_heads: int,
    head_dim: int,
    s_offset: int = 0,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused QKV [1, S_part, 3*N*D] -> packed QK [1, 2*N, S_total, D] (Exact-FP32 QK-Norm) + V [1, N, S_total, D] at s_offset."""
    S_part = qkv.shape[1]
    S_total = qk_out.shape[2]
    _fused_qkv_bnsd_qknorm_packed_offset_kernel[(_get_num_progs(),)](
        qkv,
        wq_f32,
        wk_f32,
        qk_out,
        v_out,
        S_part,
        S_total,
        s_offset,
        eps,
        N=num_heads,
        D=head_dim,
        BLOCK_S=32,
    )
    return qk_out, v_out


def triton_fused_qkv_bnsd_qknorm_packed_offset_pad_fp32(
    qkv: torch.Tensor,
    wq_f32: torch.Tensor,
    wk_f32: torch.Tensor,
    qk_out: torch.Tensor,
    v_out: torch.Tensor,
    num_heads: int,
    head_dim: int,
    s_offset: int = 0,
    zero_tail_end: int = 0,
    eps: float = 1e-6,
    inv_scale: float = 1.0,
    v_shift: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused QKV [1, S_part, 3*N*D] -> packed QK [1, 2*N, S_total, D] (FP32 QK-Norm) + V [1, N, S_total, D] with optional exact scale, FP16 V & tail zeroing."""
    S_part = qkv.shape[1]
    S_total = qk_out.shape[2]
    v_is_fp16 = v_out.dtype == torch.float16
    qk_is_fp16 = qk_out.dtype == torch.float16
    _fused_qkv_bnsd_qknorm_packed_offset_pad_kernel[(_get_num_progs(),)](
        qkv,
        wq_f32,
        wk_f32,
        qk_out,
        v_out,
        S_part,
        S_total,
        s_offset,
        zero_tail_end,
        eps,
        float(inv_scale),
        float(v_shift),
        N=num_heads,
        D=head_dim,
        BLOCK_S=32,
        V_FP16=v_is_fp16,
        QK_FP16=qk_is_fp16,
    )
    return qk_out, v_out


def triton_fused_qkv_qknorm_halfrope_offset_pad_fp32(
    qkv: torch.Tensor,
    wq_f32: torch.Tensor,
    wk_f32: torch.Tensor,
    cos_half: torch.Tensor,
    sin_half: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    num_heads: int,
    head_dim: int,
    s_offset: int = 0,
    zero_tail_end: int = 0,
    eps: float = 1e-6,
    inv_scale: float = 1.0,
    qk_factor: Optional[float] = None,
    v_shift: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Wave 10 single-pass QKV -> BNSD Q/K (FP32 QK-Norm + Half-Split RoPE + exact scale + tail 0) + V."""
    S_part = qkv.shape[1]
    S_total = q_out.shape[2]
    block_s = int(os.environ.get("TRITON_HALFROPE_BLOCK_S", "64"))
    if block_s not in (32, 64):
        raise ValueError("TRITON_HALFROPE_BLOCK_S must be 32 or 64")
    v_is_fp16 = v_out.dtype == torch.float16
    qk_is_fp16 = q_out.dtype == torch.float16
    _fused_qkv_qknorm_halfrope_offset_pad_kernel[(_get_env_progs("TRITON_HALFROPE_PROGS"),)](
        qkv,
        wq_f32,
        wk_f32,
        cos_half,
        sin_half,
        q_out,
        k_out,
        v_out,
        S_part,
        S_total,
        s_offset,
        zero_tail_end,
        eps,
        float(inv_scale),
        float(inv_scale if qk_factor is None else qk_factor),
        float(v_shift),
        N=num_heads,
        D=head_dim,
        HALF_D=head_dim // 2,
        BLOCK_S=block_s,
        V_FP16=v_is_fp16,
        QK_FP16=qk_is_fp16,
    )
    return q_out, k_out, v_out


def triton_bnsd_scale_to_2d(
    o_bnsd: torch.Tensor,
    out2d: torch.Tensor,
    s_real: int,
    s_fa: int,
    s_out: int,
    out_scale: float,
    num_heads: int,
    head_dim: int = 128,
) -> torch.Tensor:
    """Single-pass S-tiled FP16/BF16 BNSD [1, N, S_fa, D] -> BF16 2D [S_out, N*D] slice, exact rescale & SP pad zero."""
    _bnsd_scale_to_2d_sppad_kernel[(_get_env_progs("TRITON_SCALE2D_PROGS", 2 * get_ascend_vec_cores()),)](
        o_bnsd,
        out2d,
        s_real,
        s_fa,
        s_out,
        float(out_scale),
        N=num_heads,
        D=head_dim,
        BLOCK_S=64,
    )
    return out2d


def triton_bnsd_scale_slice_to_2d(
    o_bnsd: torch.Tensor,
    out2d_slice: torch.Tensor,
    s_start: int,
    s_len: int,
    s_real: int,
    s_fa: int,
    out_scale: float,
    num_heads: int,
    head_dim: int = 128,
) -> torch.Tensor:
    """Wave 14 sliced S-tiled BNSD [1, N, S_fa, D] -> BF16 2D [s_len, N*D] for split P2P OutProj overlap."""
    progs = _get_env_progs("TRITON_SCALE2D_PROGS", 2 * get_ascend_vec_cores())
    _bnsd_scale_slice_to_2d_kernel[(progs,)](
        o_bnsd,
        out2d_slice,
        s_start,
        s_len,
        s_real,
        s_fa,
        float(out_scale),
        N=num_heads,
        D=head_dim,
        BLOCK_S=64,
    )
    return out2d_slice


def triton_bnsd_depad_to_2d(
    o_bnsd: torch.Tensor,
    softmax_max: torch.Tensor,
    softmax_sum: torch.Tensor,
    out2d: torch.Tensor,
    s_real: int,
    s_fa: int,
    s_out: int,
    r_pad: int,
    num_heads: int,
    head_dim: int = 128,
) -> torch.Tensor:
    """Single-pass BNSD->2D transpose + exact algebraic LSE de-padding O_exact = O * U / (U - r * exp(-M))."""
    _bnsd_depad_to_2d_sppad_kernel[(_get_num_progs(),)](
        o_bnsd,
        softmax_max,
        softmax_sum,
        out2d,
        s_real,
        s_fa,
        s_out,
        float(r_pad),
        N=num_heads,
        D=head_dim,
        BLOCK_S=32,
    )
    return out2d


def triton_fused_post_res3(
    x: torch.Tensor,
    sub1: torch.Tensor,
    sub2: torch.Tensor,
    w_f32: torch.Tensor,
    gate_f32: torch.Tensor,
    eps: float = 1e-6,
    sub3: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    n_rows, H = x.shape[0], x.shape[1]
    if out is None:
        out = torch.empty_like(x)
    has_sub3 = sub3 is not None
    _fused_post_res3_kernel[(_get_num_progs(),)](
        x,
        sub1,
        sub2,
        sub3 if has_sub3 else sub2,
        w_f32,
        gate_f32,
        out,
        n_rows,
        eps,
        H=H,
        BLOCK_R=_BLOCK_R,
        HAS_SUB3=has_sub3,
    )
    return out


def triton_fused_post_res3_and_adaln(
    x: torch.Tensor,
    sub1: torch.Tensor,
    sub2: torch.Tensor,
    w_post_f32: torch.Tensor,
    gate_f32: torch.Tensor,
    w_next_f32: torch.Tensor,
    scale_f32: torch.Tensor,
    shift_f32: torch.Tensor,
    eps: float = 1e-6,
    sub3: Optional[torch.Tensor] = None,
    x_out: Optional[torch.Tensor] = None,
    next_in: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_rows, H = x.shape[0], x.shape[1]
    if x_out is None:
        x_out = torch.empty_like(x)
    if next_in is None:
        next_in = torch.empty_like(x)
    has_sub3 = sub3 is not None
    _fused_post_res3_and_adaln_kernel[(_get_num_progs(),)](
        x,
        sub1,
        sub2,
        sub3 if has_sub3 else sub2,
        w_post_f32,
        gate_f32,
        w_next_f32,
        scale_f32,
        shift_f32,
        x_out,
        next_in,
        n_rows,
        eps,
        H=H,
        BLOCK_R=_BLOCK_R,
        HAS_SUB3=has_sub3,
    )
    return x_out, next_in


def triton_wan_rmsnorm_ncdhw(
    x: torch.Tensor,
    gamma_1d: torch.Tensor,
    scale: float,
    do_silu: bool = False,
    pad_t_left: int = 0,
    cache_x: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused FP32-norm (+ optional SiLU & zero-copy causal T-padding) for 5D NCDHW BF16 Wan VAE [1, C, T, H, W]."""
    C = x.shape[1]
    P_in = x.numel() // C
    if pad_t_left > 0 and x.ndim == 5:
        B, _, T, H, W = x.shape
        out = torch.empty((B, C, T + pad_t_left, H, W), device=x.device, dtype=x.dtype)
        c_len = int(cache_x.shape[2]) if (cache_x is not None and cache_x.shape[2] > 0) else 0
        if c_len > pad_t_left:
            cache_use = cache_x[:, :, -pad_t_left:, :, :]
            c_len = pad_t_left
        else:
            cache_use = cache_x
        zero_len = pad_t_left - c_len
        if zero_len > 0:
            out[:, :, :zero_len, :, :].zero_()
        if c_len > 0 and cache_use is not None:
            out[:, :, zero_len:pad_t_left, :, :].copy_(cache_use if cache_use.device == x.device else cache_use.to(x.device))
        P_out = (T + pad_t_left) * H * W
        out_p_offset = pad_t_left * H * W
    else:
        out = torch.empty_like(x)
        P_out = P_in
        out_p_offset = 0
    wan_progs = _get_env_progs("TRITON_WAN_RMS_PROGS")
    if C == 96:
        c96_bp = int(os.environ.get("TRITON_WAN_C96_BP", "256"))
        _wan_rmsnorm_ncdhw_c96_kernel[(wan_progs,)](
            x, gamma_1d, out, P_in, P_out, out_p_offset, float(scale), BLOCK_P=c96_bp, DO_SILU=do_silu
        )
    elif C == 192 and os.environ.get("ENABLE_VAE_C192_SINGLEPASS", "1") == "1":
        c192_bp = int(os.environ.get("TRITON_WAN_C192_BP", "64"))
        _wan_rmsnorm_ncdhw_c192_kernel[(wan_progs,)](
            x, gamma_1d, out, P_in, P_out, out_p_offset, float(scale), BLOCK_P=c192_bp, DO_SILU=do_silu
        )
    else:
        _wan_rmsnorm_ncdhw_gen_kernel[(wan_progs,)](
            x, gamma_1d, out, P_in, P_out, out_p_offset, float(scale), C=C, C_STEP=32, BLOCK_P=128, DO_SILU=do_silu
        )
    return out


def triton_ep2_local_unpermute_postres3_adaln(
    x: torch.Tensor,
    dn: torch.Tensor,
    rc: torch.Tensor,
    pm: torch.Tensor,
    peer: torch.Tensor,
    shared: torch.Tensor,
    post: torch.Tensor,
    gate: torch.Tensor,
    nxt: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float,
    x_out: Optional[torch.Tensor] = None,
    next_in: Optional[torch.Tensor] = None,
    k_major: bool = False,
    debug: Optional[torch.Tensor] = None,
    block: int = 1,
    progs: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Wave B1: Fused EP=2 local Top-8 unpermute + Post-FFN Residual + Next-Layer AdaLN."""
    rows, width = int(x.shape[0]), int(x.shape[1])
    if x_out is None:
        x_out = torch.empty_like(x)
    if next_in is None:
        next_in = torch.empty_like(x)
    if progs is None:
        progs = _get_env_progs("TRITON_B1_PROGS", get_ascend_vec_cores())
    _ep2_local_unpermute_postres3_adaln_kernel[(progs,)](
        x,
        dn,
        rc,
        pm,
        peer,
        shared,
        post,
        gate,
        nxt,
        scale,
        shift,
        x_out,
        next_in,
        x_out if debug is None else debug,
        rows,
        int(dn.shape[0]),
        float(eps),
        H=width,
        BLOCK_R=int(block),
        K_MAJOR=bool(k_major),
        DEBUG_LOCAL=debug is not None,
    )
    return x_out, next_in


def triton_ep2_dyn_swiglu(
    gu: torch.Tensor,
    etok: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Wave 13/18 zero-D2H-sync device-dynamic SwiGLU for EP=2 (E_cnt in {32, 64}, I=768, exact FP32 SiLU*gate)."""
    if out is None:
        out = torch.empty((gu.shape[0], gu.shape[1] // 2), device=gu.device, dtype=gu.dtype)
    e_cnt = int(etok.numel())
    if (
        not TRITON_AVAILABLE
        or gu.device.type != "npu"
        or gu.shape[1] != 1536
        or e_cnt not in (32, 64)
    ):
        g, u = gu.chunk(2, dim=-1)
        out.copy_((F.silu(g.float()) * u.float()).to(out.dtype))
        return out
    default_br = "16" if e_cnt == 32 else "8"
    br_sw = int(os.environ.get("TRITON_EP2_SWIGLU_BR", default_br))
    if br_sw not in (8, 16, 32):
        br_sw = int(default_br)
    _ep2_dyn_swiglu_kernel[(_get_env_progs("TRITON_EP2_SWIGLU_PROGS"),)](
        gu,
        etok,
        out,
        E_cnt=e_cnt,
        BLOCK_R=br_sw,
    )
    return out


def triton_ep2_router_prep(
    idx_raw: torch.Tensor,
    scores_f32: torch.Tensor,
    half_e: int = 64,
    idx_out: Optional[torch.Tensor] = None,
    sc_out: Optional[torch.Tensor] = None,
    idx_i16_out: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused EP=2 index interleaving + FP32->BF16 score cast (+ optional int16 packed output) in 1 Triton pass."""
    if idx_out is None:
        idx_out = torch.empty(idx_raw.shape, device=idx_raw.device, dtype=torch.int32)
    if sc_out is None:
        sc_out = torch.empty(scores_f32.shape, device=scores_f32.device, dtype=torch.bfloat16)
    write_i16 = idx_i16_out is not None
    if not TRITON_AVAILABLE or idx_raw.device.type != "npu":
        idx_i = idx_raw.to(torch.int32)
        idx_out.copy_((idx_i & 1) * half_e + (idx_i >> 1))
        if write_i16 and idx_i16_out is not None:
            idx_i16_out.copy_(idx_out.to(torch.int16))
        sc_out.copy_(scores_f32.to(torch.bfloat16))
        return idx_out, sc_out
    n_elems = int(idx_raw.numel())
    _ep2_router_prep_kernel[(get_ascend_vec_cores(),)](
        idx_raw,
        scores_f32,
        idx_out,
        sc_out,
        idx_i16_out if write_i16 else sc_out,
        n_elems,
        HALF_E=half_e,
        BLOCK_N=1024,
        WRITE_I16=write_i16,
    )
    return idx_out, sc_out


def triton_ep2_ridx_probs_mask(
    exp_row_idx: torch.Tensor,
    idx_ep2: torch.Tensor,
    probs_bf16: torch.Tensor,
    e_lo: int,
    e_hi: int,
    ridx_out: Optional[torch.Tensor] = None,
    probs_out: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused EP=2 clamp(exp_row_idx, 0) + zero out peer-rank probs in 1 Triton pass."""
    if ridx_out is None:
        ridx_out = torch.empty_like(exp_row_idx)
    if probs_out is None:
        probs_out = torch.empty_like(probs_bf16)
    if not TRITON_AVAILABLE or exp_row_idx.device.type != "npu":
        torch.clamp(exp_row_idx, min=0, out=ridx_out)
        in_ep = (idx_ep2 >= e_lo) & (idx_ep2 < e_hi)
        probs_out.copy_(torch.where(in_ep, probs_bf16, torch.zeros((), device=probs_bf16.device, dtype=probs_bf16.dtype)))
        return ridx_out, probs_out
    n_elems = int(exp_row_idx.numel())
    _ep2_ridx_probs_mask_kernel[(get_ascend_vec_cores(),)](
        exp_row_idx,
        idx_ep2,
        probs_bf16,
        ridx_out,
        probs_out,
        n_elems,
        E_LO=e_lo,
        E_HI=e_hi,
        BLOCK_N=1024,
    )
    return ridx_out, probs_out
