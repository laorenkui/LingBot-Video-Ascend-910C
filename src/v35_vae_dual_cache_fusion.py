"""Weapon #35 (`v35_vae_dual_cache_fusion`): Fused Dual-Side Causal Cache Prefill + Register-Direct Cache Write
for Wan 3D VAE RMSNorm+SiLU Triton Kernels on Ascend 910C A3.

Eliminates BOTH per-layer eager strided 5D HBM copies across all 29 causal Conv3d layers of Wan 3D VAE:
  1. Cache-IN prefill (`out[:, :, :pad_t_left].zero_()/copy_(prev_cache)` -> `aclnnInplaceZero`/`aclnnInplaceCopy`)
     is fused directly into the Triton kernel grid (coalesced `BLOCK_P` vector loads/stores; handles `ct=0,1,2,>2`).
  2. Cache-OUT write (`feat_cache[idx] = x_pad[:, :, -2:].clone()` -> strided 5D `aclnnCopy`, ~78 MB/layer in up3)
     is fused directly into the main RMSNorm+SiLU write loop via a scalar-guarded branch (`p0 + BLOCK_P > nc_start`),
     writing the exact BF16 UB output registers directly to contiguous `next_cache` with ZERO HBM re-read!
  3. Chunk-0 Conv2d fast path (`T=1, prev is None`) stores `feat_cache[idx] = act` without redundant `.clone()`
     (read-only `_run_chunk0_conv2d` followed immediately by `del act`).

Strictly 100% compliant (pure BF16 activations, FP32 norm reduction, ZERO weight edits, 0.0 RAW-INT16 bit-exact),
dynamic 40/48 AIV (`20/24 AIC`), auto `BLOCK_P` step-down + TP2 `all_reduce(MIN)` capability sync, and stacks
cleanly ON TOP of `vae_turbo + v2 + v3 + Weapon #22 (424 crop + fused x+h2 upsample) + Weapon #29 R3`!
"""
from __future__ import annotations

import inspect
import os
import types
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

_V35_C96_OK: bool = True
_V35_C96_BP: int = 256
_V35_C96_ADD_OK: bool = True
_V35_C96_ADD_BP: int = 256
_V35_C192_ADD_OK: bool = True
_V35_C192_ADD_BP: int = 256
_V35_GEN_OK: bool = True
_V35_GEN_BP: int = 128


def _detect_vec_cores() -> int:
    env = os.environ.get("TRITON_WAN_RMS_PROGS", "")
    if env.isdigit() and int(env) > 0:
        return int(env)
    try:
        props = torch.npu.get_device_properties(torch.npu.current_device())
        for attr in ("vector_core_num", "vec_core_num"):
            v = getattr(props, attr, 0)
            if isinstance(v, int) and v >= 32:
                return v
        for attr in ("cube_core_num", "ai_core_num"):
            v = getattr(props, attr, 0)
            if isinstance(v, int) and v >= 16:
                return v * 2
    except Exception:
        pass
    return 40


def _prep_prev_cache_params(
    pad_t_left: int,
    cache_x: Optional[torch.Tensor],
    H: int,
    W: int,
    device: torch.device,
) -> tuple[bool, Optional[torch.Tensor], int, int, int]:
    """Compute `(has_prev, prev_contig, P_prev, prev_p_off, zero_end)` for fused cache-in prefill."""
    if pad_t_left <= 0:
        return False, None, 0, 0, 0
    hw = H * W
    if cache_x is None or int(cache_x.shape[2]) <= 0:
        return False, None, 0, 0, pad_t_left * hw
    prev = cache_x if cache_x.device == device else cache_x.to(device)
    if not prev.is_contiguous():
        prev = prev.contiguous()
    ct = int(prev.shape[2])
    ct_used = min(ct, pad_t_left)
    zero_end = (pad_t_left - ct_used) * hw
    prev_p_off = (ct - ct_used) * hw
    P_prev = ct * hw
    return True, prev, P_prev, prev_p_off, zero_end


def _fill_pad_eager(out: torch.Tensor, pad_t_left: int, cache_x: Optional[torch.Tensor]) -> None:
    if pad_t_left <= 0:
        return
    if cache_x is not None and int(cache_x.shape[2]) > 0:
        ct = int(cache_x.shape[2])
        if ct < pad_t_left:
            out[:, :, : pad_t_left - ct, :, :].zero_()
            out[:, :, pad_t_left - ct : pad_t_left, :, :].copy_(cache_x.to(out.device))
        else:
            out[:, :, :pad_t_left, :, :].copy_(cache_x[:, :, -pad_t_left:, :, :].to(out.device))
    else:
        out[:, :, :pad_t_left, :, :].zero_()


if _HAS_TRITON:

    @triton.jit
    def _wan_rmsnorm_c96_v35_kernel(
        x_ptr,
        g_ptr,
        out_ptr,
        prev_ptr,
        nc_ptr,
        P_in,
        P_out,
        out_p_offset,
        P_prev,
        prev_p_off,
        zero_end,
        P_nc,
        nc_start,
        scale,
        BLOCK_P: tl.constexpr,
        DO_SILU: tl.constexpr,
        HAS_PAD: tl.constexpr,
        HAS_PREV: tl.constexpr,
        WRITE_CACHE: tl.constexpr,
    ):
        """Fused C=96 single-pass RMSNorm + SiLU + prev_cache prefill + register-direct next_cache write."""
        pid = tl.program_id(0)
        n_progs = tl.num_programs(0)
        c_idx = tl.arange(0, 32)
        step = n_progs * BLOCK_P

        if HAS_PAD:
            for p0 in range(pid * BLOCK_P, out_p_offset, step):
                p = p0 + tl.arange(0, BLOCK_P)
                pmask = p < out_p_offset
                if HAS_PREV:
                    valid_prev = pmask & (p >= zero_end)
                    p_src = tl.where(valid_prev, prev_p_off + (p - zero_end), 0)
                    v0 = tl.load(prev_ptr + c_idx[:, None] * P_prev + p_src[None, :], mask=valid_prev[None, :], other=0.0)
                    v1 = tl.load(prev_ptr + (32 + c_idx[:, None]) * P_prev + p_src[None, :], mask=valid_prev[None, :], other=0.0)
                    v2 = tl.load(prev_ptr + (64 + c_idx[:, None]) * P_prev + p_src[None, :], mask=valid_prev[None, :], other=0.0)
                else:
                    v0 = tl.zeros((32, BLOCK_P), dtype=tl.bfloat16)
                    v1 = v0
                    v2 = v0
                tl.store(out_ptr + c_idx[:, None] * P_out + p[None, :], v0, mask=pmask[None, :])
                tl.store(out_ptr + (32 + c_idx[:, None]) * P_out + p[None, :], v1, mask=pmask[None, :])
                tl.store(out_ptr + (64 + c_idx[:, None]) * P_out + p[None, :], v2, mask=pmask[None, :])

        g0 = tl.load(g_ptr + c_idx).to(tl.float32) * scale
        g1 = tl.load(g_ptr + 32 + c_idx).to(tl.float32) * scale
        g2 = tl.load(g_ptr + 64 + c_idx).to(tl.float32) * scale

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
            yb0 = y0.to(tl.bfloat16)
            yb1 = y1.to(tl.bfloat16)
            yb2 = y2.to(tl.bfloat16)

            p_out = p + out_p_offset
            tl.store(out_ptr + c_idx[:, None] * P_out + p_out[None, :], yb0, mask=pmask[None, :])
            tl.store(out_ptr + (32 + c_idx[:, None]) * P_out + p_out[None, :], yb1, mask=pmask[None, :])
            tl.store(out_ptr + (64 + c_idx[:, None]) * P_out + p_out[None, :], yb2, mask=pmask[None, :])

            if WRITE_CACHE:
                if p0 + BLOCK_P > nc_start:
                    nc_mask = pmask & (p >= nc_start)
                    p_nc = tl.where(nc_mask, p - nc_start, 0)
                    tl.store(nc_ptr + c_idx[:, None] * P_nc + p_nc[None, :], yb0, mask=nc_mask[None, :])
                    tl.store(nc_ptr + (32 + c_idx[:, None]) * P_nc + p_nc[None, :], yb1, mask=nc_mask[None, :])
                    tl.store(nc_ptr + (64 + c_idx[:, None]) * P_nc + p_nc[None, :], yb2, mask=nc_mask[None, :])

    @triton.jit
    def _wan_rmsnorm_c96_add_v35_kernel(
        x_ptr,
        h_ptr,
        g_ptr,
        out_ptr,
        sum_ptr,
        prev_ptr,
        nc_ptr,
        P_in,
        P_out,
        out_p_offset,
        P_prev,
        prev_p_off,
        zero_end,
        P_nc,
        nc_start,
        scale,
        BLOCK_P: tl.constexpr,
        DO_SILU: tl.constexpr,
        WRITE_SUM: tl.constexpr,
        HAS_PAD: tl.constexpr,
        HAS_PREV: tl.constexpr,
        WRITE_CACHE: tl.constexpr,
    ):
        """Fused C=96 (x+h) + RMSNorm + SiLU + prev_cache prefill + register-direct next_cache write."""
        pid = tl.program_id(0)
        n_progs = tl.num_programs(0)
        c_idx = tl.arange(0, 32)
        step = n_progs * BLOCK_P

        if HAS_PAD:
            for p0 in range(pid * BLOCK_P, out_p_offset, step):
                p = p0 + tl.arange(0, BLOCK_P)
                pmask = p < out_p_offset
                if HAS_PREV:
                    valid_prev = pmask & (p >= zero_end)
                    p_src = tl.where(valid_prev, prev_p_off + (p - zero_end), 0)
                    v0 = tl.load(prev_ptr + c_idx[:, None] * P_prev + p_src[None, :], mask=valid_prev[None, :], other=0.0)
                    v1 = tl.load(prev_ptr + (32 + c_idx[:, None]) * P_prev + p_src[None, :], mask=valid_prev[None, :], other=0.0)
                    v2 = tl.load(prev_ptr + (64 + c_idx[:, None]) * P_prev + p_src[None, :], mask=valid_prev[None, :], other=0.0)
                else:
                    v0 = tl.zeros((32, BLOCK_P), dtype=tl.bfloat16)
                    v1 = v0
                    v2 = v0
                tl.store(out_ptr + c_idx[:, None] * P_out + p[None, :], v0, mask=pmask[None, :])
                tl.store(out_ptr + (32 + c_idx[:, None]) * P_out + p[None, :], v1, mask=pmask[None, :])
                tl.store(out_ptr + (64 + c_idx[:, None]) * P_out + p[None, :], v2, mask=pmask[None, :])

        g0 = tl.load(g_ptr + c_idx).to(tl.float32) * scale
        g1 = tl.load(g_ptr + 32 + c_idx).to(tl.float32) * scale
        g2 = tl.load(g_ptr + 64 + c_idx).to(tl.float32) * scale

        for p0 in range(pid * BLOCK_P, P_in, step):
            p = p0 + tl.arange(0, BLOCK_P)
            pmask = p < P_in
            o0 = c_idx[:, None] * P_in + p[None, :]
            o1 = (32 + c_idx[:, None]) * P_in + p[None, :]
            o2 = (64 + c_idx[:, None]) * P_in + p[None, :]

            x0 = (
                tl.load(x_ptr + o0, mask=pmask[None, :], other=0.0).to(tl.float32)
                + tl.load(h_ptr + o0, mask=pmask[None, :], other=0.0).to(tl.float32)
            ).to(tl.bfloat16)
            x1 = (
                tl.load(x_ptr + o1, mask=pmask[None, :], other=0.0).to(tl.float32)
                + tl.load(h_ptr + o1, mask=pmask[None, :], other=0.0).to(tl.float32)
            ).to(tl.bfloat16)
            x2 = (
                tl.load(x_ptr + o2, mask=pmask[None, :], other=0.0).to(tl.float32)
                + tl.load(h_ptr + o2, mask=pmask[None, :], other=0.0).to(tl.float32)
            ).to(tl.bfloat16)
            if WRITE_SUM:
                tl.store(sum_ptr + o0, x0, mask=pmask[None, :])
                tl.store(sum_ptr + o1, x1, mask=pmask[None, :])
                tl.store(sum_ptr + o2, x2, mask=pmask[None, :])

            f0 = x0.to(tl.float32)
            f1 = x1.to(tl.float32)
            f2 = x2.to(tl.float32)
            ss = tl.sum(f0 * f0, axis=0) + tl.sum(f1 * f1, axis=0) + tl.sum(f2 * f2, axis=0)
            inv = 1.0 / tl.maximum(tl.sqrt(ss), 1e-12)
            y0 = f0 * inv[None, :] * g0[:, None]
            y1 = f1 * inv[None, :] * g1[:, None]
            y2 = f2 * inv[None, :] * g2[:, None]
            if DO_SILU:
                y0 = y0 * tl.sigmoid(y0)
                y1 = y1 * tl.sigmoid(y1)
                y2 = y2 * tl.sigmoid(y2)
            yb0 = y0.to(tl.bfloat16)
            yb1 = y1.to(tl.bfloat16)
            yb2 = y2.to(tl.bfloat16)

            p_out = p + out_p_offset
            tl.store(out_ptr + c_idx[:, None] * P_out + p_out[None, :], yb0, mask=pmask[None, :])
            tl.store(out_ptr + (32 + c_idx[:, None]) * P_out + p_out[None, :], yb1, mask=pmask[None, :])
            tl.store(out_ptr + (64 + c_idx[:, None]) * P_out + p_out[None, :], yb2, mask=pmask[None, :])

            if WRITE_CACHE:
                if p0 + BLOCK_P > nc_start:
                    nc_mask = pmask & (p >= nc_start)
                    p_nc = tl.where(nc_mask, p - nc_start, 0)
                    tl.store(nc_ptr + c_idx[:, None] * P_nc + p_nc[None, :], yb0, mask=nc_mask[None, :])
                    tl.store(nc_ptr + (32 + c_idx[:, None]) * P_nc + p_nc[None, :], yb1, mask=nc_mask[None, :])
                    tl.store(nc_ptr + (64 + c_idx[:, None]) * P_nc + p_nc[None, :], yb2, mask=nc_mask[None, :])

    @triton.jit
    def _wan_rmsnorm_c192_add_v35_kernel(
        x_ptr,
        h_ptr,
        g_ptr,
        out_ptr,
        sum_ptr,
        prev_ptr,
        nc_ptr,
        P_in,
        P_out,
        out_p_offset,
        P_prev,
        prev_p_off,
        zero_end,
        P_nc,
        nc_start,
        scale,
        BLOCK_P: tl.constexpr,
        DO_SILU: tl.constexpr,
        WRITE_SUM: tl.constexpr,
        HAS_PAD: tl.constexpr,
        HAS_PREV: tl.constexpr,
        WRITE_CACHE: tl.constexpr,
    ):
        """Fused 2-pass L2-hot C=192 (x+h) + RMSNorm + SiLU + prev_cache prefill + next_cache write."""
        pid = tl.program_id(0)
        n_progs = tl.num_programs(0)
        c = tl.arange(0, 32)
        step = n_progs * BLOCK_P

        if HAS_PAD:
            for p0 in range(pid * BLOCK_P, out_p_offset, step):
                p = p0 + tl.arange(0, BLOCK_P)
                pmask = p < out_p_offset
                if HAS_PREV:
                    valid_prev = pmask & (p >= zero_end)
                    p_src = tl.where(valid_prev, prev_p_off + (p - zero_end), 0)
                    for c0 in tl.static_range(0, 192, 32):
                        v = tl.load(prev_ptr + (c0 + c[:, None]) * P_prev + p_src[None, :], mask=valid_prev[None, :], other=0.0)
                        tl.store(out_ptr + (c0 + c[:, None]) * P_out + p[None, :], v, mask=pmask[None, :])
                else:
                    vz = tl.zeros((32, BLOCK_P), dtype=tl.bfloat16)
                    for c0 in tl.static_range(0, 192, 32):
                        tl.store(out_ptr + (c0 + c[:, None]) * P_out + p[None, :], vz, mask=pmask[None, :])

        for p0 in range(pid * BLOCK_P, P_in, step):
            p = p0 + tl.arange(0, BLOCK_P)
            pmask = p < P_in
            ss = tl.zeros((BLOCK_P,), dtype=tl.float32)

            for c0 in tl.static_range(0, 192, 32):
                offs = (c0 + c[:, None]) * P_in + p[None, :]
                sb = (
                    tl.load(x_ptr + offs, mask=pmask[None, :], other=0.0).to(tl.float32)
                    + tl.load(h_ptr + offs, mask=pmask[None, :], other=0.0).to(tl.float32)
                ).to(tl.bfloat16)
                if WRITE_SUM:
                    tl.store(sum_ptr + offs, sb, mask=pmask[None, :])
                f = sb.to(tl.float32)
                ss += tl.sum(f * f, axis=0)

            inv = 1.0 / tl.maximum(tl.sqrt(ss), 1e-12)
            p_out = p + out_p_offset

            for c0 in tl.static_range(0, 192, 32):
                offs = (c0 + c[:, None]) * P_in + p[None, :]
                if WRITE_SUM:
                    f = tl.load(sum_ptr + offs, mask=pmask[None, :], other=0.0).to(tl.float32)
                else:
                    f = (
                        tl.load(x_ptr + offs, mask=pmask[None, :], other=0.0).to(tl.float32)
                        + tl.load(h_ptr + offs, mask=pmask[None, :], other=0.0).to(tl.float32)
                    ).to(tl.bfloat16).to(tl.float32)
                g = tl.load(g_ptr + c0 + c).to(tl.float32) * scale
                y = f * inv[None, :] * g[:, None]
                if DO_SILU:
                    y = y * tl.sigmoid(y)
                yb = y.to(tl.bfloat16)
                tl.store(out_ptr + (c0 + c[:, None]) * P_out + p_out[None, :], yb, mask=pmask[None, :])
                if WRITE_CACHE:
                    if p0 + BLOCK_P > nc_start:
                        nc_mask = pmask & (p >= nc_start)
                        p_nc = tl.where(nc_mask, p - nc_start, 0)
                        tl.store(nc_ptr + (c0 + c[:, None]) * P_nc + p_nc[None, :], yb, mask=nc_mask[None, :])

    @triton.jit
    def _wan_rmsnorm_gen_v35_kernel(
        x_ptr,
        g_ptr,
        out_ptr,
        prev_ptr,
        nc_ptr,
        P_in,
        P_out,
        out_p_offset,
        P_prev,
        prev_p_off,
        zero_end,
        P_nc,
        nc_start,
        scale,
        C: tl.constexpr,
        C_STEP: tl.constexpr,
        BLOCK_P: tl.constexpr,
        DO_SILU: tl.constexpr,
        HAS_PAD: tl.constexpr,
        HAS_PREV: tl.constexpr,
        WRITE_CACHE: tl.constexpr,
    ):
        """Fused 2-pass L2-hot general C (192/384/512) RMSNorm + SiLU + prev_cache prefill + next_cache write."""
        pid = tl.program_id(0)
        n_progs = tl.num_programs(0)
        c_idx = tl.arange(0, C_STEP)
        step = n_progs * BLOCK_P

        if HAS_PAD:
            for p0 in range(pid * BLOCK_P, out_p_offset, step):
                p = p0 + tl.arange(0, BLOCK_P)
                pmask = p < out_p_offset
                if HAS_PREV:
                    valid_prev = pmask & (p >= zero_end)
                    p_src = tl.where(valid_prev, prev_p_off + (p - zero_end), 0)
                    for c0 in range(0, C, C_STEP):
                        v = tl.load(prev_ptr + (c0 + c_idx[:, None]) * P_prev + p_src[None, :], mask=valid_prev[None, :], other=0.0)
                        tl.store(out_ptr + (c0 + c_idx[:, None]) * P_out + p[None, :], v, mask=pmask[None, :])
                else:
                    vz = tl.zeros((C_STEP, BLOCK_P), dtype=tl.bfloat16)
                    for c0 in range(0, C, C_STEP):
                        tl.store(out_ptr + (c0 + c_idx[:, None]) * P_out + p[None, :], vz, mask=pmask[None, :])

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
                yb_f = xb * inv[None, :] * gb[:, None]
                if DO_SILU:
                    yb_f = yb_f * tl.sigmoid(yb_f)
                yb = yb_f.to(tl.bfloat16)
                tl.store(out_ptr + (c0 + c_idx[:, None]) * P_out + p_out[None, :], yb, mask=pmask[None, :])
                if WRITE_CACHE:
                    if p0 + BLOCK_P > nc_start:
                        nc_mask = pmask & (p >= nc_start)
                        p_nc = tl.where(nc_mask, p - nc_start, 0)
                        tl.store(nc_ptr + (c0 + c_idx[:, None]) * P_nc + p_nc[None, :], yb, mask=nc_mask[None, :])


def _compute_next_cache_plan(
    T: int,
    pad_t_left: int,
    has_prev: bool,
    want_next_cache: bool,
) -> tuple[bool, int, bool]:
    """Return `(can_fuse_nc, nc_t, need_tail_clone_fallback)` matching `vae_turbo_v3` bit-for-bit."""
    if not want_next_cache:
        return False, 0, False
    if T >= 2:
        return True, 2, False
    # T == 1:
    if not has_prev:
        # Chunk 0: next_cache is simply y[:, :, 0:1] (length 1)
        return (pad_t_left > 0), 1, False
    # Rare edge case: T == 1 AND prev is not None -> needs [prev[:, :, -1:], y[:, :, 0:1]] = x_pad[:, :, -2:]
    return False, 2, True


def triton_wan_rmsnorm_v35(
    x: torch.Tensor,
    gamma_1d: torch.Tensor,
    scale: float,
    *,
    do_silu: bool = True,
    pad_t_left: int = 0,
    cache_x: Optional[torch.Tensor] = None,
    want_next_cache: bool = False,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Fused WanRMSNorm + SiLU + prev_cache prefill + register-direct next_cache write -> `(x_pad, next_cache)`."""
    B, C, T, H, W = x.shape
    xc = x if x.is_contiguous() else x.contiguous()
    T_out = T + pad_t_left
    has_prev, prev_t, P_prev, prev_p_off, zero_end = _prep_prev_cache_params(pad_t_left, cache_x, H, W, xc.device)
    can_fuse_nc, nc_t, need_fb_clone = _compute_next_cache_plan(T, pad_t_left, has_prev, want_next_cache)

    use_triton = (
        _HAS_TRITON
        and xc.device.type == "npu"
        and xc.dtype == torch.bfloat16
        and B == 1
        and ((C == 96 and _V35_C96_OK) or (C != 96 and (C % 32 == 0) and _V35_GEN_OK))
    )
    if not use_triton:
        out = torch.empty((B, C, T_out, H, W), device=xc.device, dtype=xc.dtype)
        _fill_pad_eager(out, pad_t_left, cache_x)
        f = xc.float()
        ss = (f * f).sum(dim=1, keepdim=True).sqrt().clamp_min(1e-12)
        y = f / ss * (gamma_1d.float().view(1, C, 1, 1, 1) * float(scale))
        if do_silu:
            y = F.silu(y)
        yb = y.to(xc.dtype)
        if pad_t_left > 0:
            out[:, :, pad_t_left:, :, :].copy_(yb)
        else:
            out.copy_(yb)
        if not want_next_cache:
            return out, None
        if need_fb_clone:
            return out, out[:, :, -2:, :, :].clone()
        if pad_t_left == 0 and T == 1 and not has_prev:
            # Chunk-0 Conv2d fast path: zero-copy reuse (read-only conv2d + immediate del)
            return out, out
        return out, yb[:, :, -nc_t:, :, :].contiguous()

    out = torch.empty((1, C, T_out, H, W), device=xc.device, dtype=xc.dtype)
    next_cache = (
        torch.empty((1, C, nc_t, H, W), device=xc.device, dtype=xc.dtype) if can_fuse_nc else None
    )
    P_in = T * H * W
    P_out = T_out * H * W
    out_p_off = pad_t_left * H * W
    P_nc = nc_t * H * W if can_fuse_nc else 1
    nc_start = (T - nc_t) * H * W if can_fuse_nc else P_in
    progs = _detect_vec_cores()

    if C == 96:
        bp = int(os.environ.get("TRITON_WAN_V35_C96_BP", str(_V35_C96_BP)))
        _wan_rmsnorm_c96_v35_kernel[(progs,)](
            xc, gamma_1d, out,
            (prev_t if has_prev else xc),
            (next_cache if can_fuse_nc else out),
            P_in, P_out, out_p_off,
            P_prev, prev_p_off, zero_end,
            P_nc, nc_start,
            float(scale),
            BLOCK_P=bp,
            DO_SILU=bool(do_silu),
            HAS_PAD=(pad_t_left > 0),
            HAS_PREV=bool(has_prev),
            WRITE_CACHE=bool(can_fuse_nc),
        )
    else:
        bp = int(os.environ.get("TRITON_WAN_V35_GEN_BP", str(_V35_GEN_BP)))
        _wan_rmsnorm_gen_v35_kernel[(progs,)](
            xc, gamma_1d, out,
            (prev_t if has_prev else xc),
            (next_cache if can_fuse_nc else out),
            P_in, P_out, out_p_off,
            P_prev, prev_p_off, zero_end,
            P_nc, nc_start,
            float(scale),
            C=C,
            C_STEP=32,
            BLOCK_P=bp,
            DO_SILU=bool(do_silu),
            HAS_PAD=(pad_t_left > 0),
            HAS_PREV=bool(has_prev),
            WRITE_CACHE=bool(can_fuse_nc),
        )

    if not want_next_cache:
        return out, None
    if can_fuse_nc:
        return out, next_cache
    if need_fb_clone:
        return out, out[:, :, -2:, :, :].clone()
    return out, out


def triton_wan_rmsnorm_c96_add_v35(
    x: torch.Tensor,
    h: torch.Tensor,
    gamma_1d: torch.Tensor,
    scale: float,
    *,
    do_silu: bool = True,
    pad_t_left: int = 0,
    cache_x: Optional[torch.Tensor] = None,
    write_sum_in_place: bool = True,
    want_next_cache: bool = False,
) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Fused C=96 (x+h) + RMSNorm + SiLU + prev_cache prefill + next_cache write -> `(x_pad, h_next, next_cache)`."""
    B, C, T, H, W = x.shape
    assert C == 96, f"Expected C=96, got {C}"
    xc = x if x.is_contiguous() else x.contiguous()
    hc = h if h.is_contiguous() else h.contiguous()
    T_out = T + pad_t_left
    has_prev, prev_t, P_prev, prev_p_off, zero_end = _prep_prev_cache_params(pad_t_left, cache_x, H, W, xc.device)
    can_fuse_nc, nc_t, need_fb_clone = _compute_next_cache_plan(T, pad_t_left, has_prev, want_next_cache)

    if not (_HAS_TRITON and _V35_C96_ADD_OK and xc.device.type == "npu" and xc.dtype == torch.bfloat16 and B == 1):
        out = torch.empty((B, C, T_out, H, W), device=xc.device, dtype=xc.dtype)
        _fill_pad_eager(out, pad_t_left, cache_x)
        s_t = (xc.float() + hc.float()).to(xc.dtype)
        if write_sum_in_place:
            xc.copy_(s_t)
        f = s_t.float()
        ss = (f * f).sum(dim=1, keepdim=True).sqrt().clamp_min(1e-12)
        y = f / ss * (gamma_1d.float().view(1, C, 1, 1, 1) * float(scale))
        if do_silu:
            y = F.silu(y)
        yb = y.to(xc.dtype)
        if pad_t_left > 0:
            out[:, :, pad_t_left:, :, :].copy_(yb)
        else:
            out.copy_(yb)
        h_ret = xc if write_sum_in_place else None
        if not want_next_cache:
            return out, h_ret, None
        if need_fb_clone:
            return out, h_ret, out[:, :, -2:, :, :].clone()
        if pad_t_left == 0 and T == 1 and not has_prev:
            return out, h_ret, out
        return out, h_ret, yb[:, :, -nc_t:, :, :].contiguous()

    out = torch.empty((1, C, T_out, H, W), device=xc.device, dtype=xc.dtype)
    next_cache = (
        torch.empty((1, C, nc_t, H, W), device=xc.device, dtype=xc.dtype) if can_fuse_nc else None
    )
    P_in = T * H * W
    P_out = T_out * H * W
    out_p_off = pad_t_left * H * W
    P_nc = nc_t * H * W if can_fuse_nc else 1
    nc_start = (T - nc_t) * H * W if can_fuse_nc else P_in
    bp = int(os.environ.get("TRITON_WAN_V35_C96_ADD_BP", str(_V35_C96_ADD_BP)))
    _wan_rmsnorm_c96_add_v35_kernel[(_detect_vec_cores(),)](
        xc, hc, gamma_1d, out, xc,
        (prev_t if has_prev else xc),
        (next_cache if can_fuse_nc else out),
        P_in, P_out, out_p_off,
        P_prev, prev_p_off, zero_end,
        P_nc, nc_start,
        float(scale),
        BLOCK_P=bp,
        DO_SILU=bool(do_silu),
        WRITE_SUM=bool(write_sum_in_place),
        HAS_PAD=(pad_t_left > 0),
        HAS_PREV=bool(has_prev),
        WRITE_CACHE=bool(can_fuse_nc),
    )
    h_ret = xc if write_sum_in_place else None
    if not want_next_cache:
        return out, h_ret, None
    if can_fuse_nc:
        return out, h_ret, next_cache
    if need_fb_clone:
        return out, h_ret, out[:, :, -2:, :, :].clone()
    return out, h_ret, out


def triton_wan_rmsnorm_c192_add_v35(
    x: torch.Tensor,
    h: torch.Tensor,
    gamma_1d: torch.Tensor,
    scale: float,
    *,
    do_silu: bool = True,
    pad_t_left: int = 0,
    cache_x: Optional[torch.Tensor] = None,
    write_sum_in_place: bool = True,
    want_next_cache: bool = False,
) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Fused 2-pass L2-hot C=192 (x+h) + RMSNorm + SiLU + prev_cache prefill + next_cache write."""
    B, C, T, H, W = x.shape
    assert C == 192, f"Expected C=192, got {C}"
    xc = x if x.is_contiguous() else x.contiguous()
    hc = h if h.is_contiguous() else h.contiguous()
    T_out = T + pad_t_left
    has_prev, prev_t, P_prev, prev_p_off, zero_end = _prep_prev_cache_params(pad_t_left, cache_x, H, W, xc.device)
    can_fuse_nc, nc_t, need_fb_clone = _compute_next_cache_plan(T, pad_t_left, has_prev, want_next_cache)

    if not (_HAS_TRITON and _V35_C192_ADD_OK and xc.device.type == "npu" and xc.dtype == torch.bfloat16 and B == 1):
        out = torch.empty((B, C, T_out, H, W), device=xc.device, dtype=xc.dtype)
        _fill_pad_eager(out, pad_t_left, cache_x)
        s_t = (xc.float() + hc.float()).to(xc.dtype)
        if write_sum_in_place:
            xc.copy_(s_t)
        f = s_t.float()
        ss = (f * f).sum(dim=1, keepdim=True).sqrt().clamp_min(1e-12)
        y = f / ss * (gamma_1d.float().view(1, C, 1, 1, 1) * float(scale))
        if do_silu:
            y = F.silu(y)
        yb = y.to(xc.dtype)
        if pad_t_left > 0:
            out[:, :, pad_t_left:, :, :].copy_(yb)
        else:
            out.copy_(yb)
        h_ret = xc if write_sum_in_place else None
        if not want_next_cache:
            return out, h_ret, None
        if need_fb_clone:
            return out, h_ret, out[:, :, -2:, :, :].clone()
        if pad_t_left == 0 and T == 1 and not has_prev:
            return out, h_ret, out
        return out, h_ret, yb[:, :, -nc_t:, :, :].contiguous()

    out = torch.empty((1, C, T_out, H, W), device=xc.device, dtype=xc.dtype)
    next_cache = (
        torch.empty((1, C, nc_t, H, W), device=xc.device, dtype=xc.dtype) if can_fuse_nc else None
    )
    P_in = T * H * W
    P_out = T_out * H * W
    out_p_off = pad_t_left * H * W
    P_nc = nc_t * H * W if can_fuse_nc else 1
    nc_start = (T - nc_t) * H * W if can_fuse_nc else P_in
    bp = int(os.environ.get("TRITON_WAN_V35_C192_ADD_BP", str(_V35_C192_ADD_BP)))
    _wan_rmsnorm_c192_add_v35_kernel[(_detect_vec_cores(),)](
        xc, hc, gamma_1d, out, xc,
        (prev_t if has_prev else xc),
        (next_cache if can_fuse_nc else out),
        P_in, P_out, out_p_off,
        P_prev, prev_p_off, zero_end,
        P_nc, nc_start,
        float(scale),
        BLOCK_P=bp,
        DO_SILU=bool(do_silu),
        WRITE_SUM=bool(write_sum_in_place),
        HAS_PAD=(pad_t_left > 0),
        HAS_PREV=bool(has_prev),
        WRITE_CACHE=bool(can_fuse_nc),
    )
    h_ret = xc if write_sum_in_place else None
    if not want_next_cache:
        return out, h_ret, None
    if can_fuse_nc:
        return out, h_ret, next_cache
    if need_fb_clone:
        return out, h_ret, out[:, :, -2:, :, :].clone()
    return out, h_ret, out


def _ref_rmsnorm_check(
    x: torch.Tensor,
    h: Optional[torch.Tensor],
    gamma_1d: torch.Tensor,
    scale: float,
    pad_t_left: int,
    cache_x: Optional[torch.Tensor],
    want_nc: bool,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    B, C, T, H, W = x.shape
    out = torch.empty((B, C, T + pad_t_left, H, W), device=x.device, dtype=x.dtype)
    _fill_pad_eager(out, pad_t_left, cache_x)
    s = (x.float() + h.float()).to(x.dtype) if h is not None else x
    f = s.float()
    ss = (f * f).sum(dim=1, keepdim=True).sqrt().clamp_min(1e-12)
    y = F.silu(f / ss * (gamma_1d.float().view(1, C, 1, 1, 1) * float(scale))).to(x.dtype)
    if pad_t_left > 0:
        out[:, :, pad_t_left:, :, :].copy_(y)
    else:
        out.copy_(y)
    if not want_nc:
        return out, None
    nc = out[:, :, pad_t_left:, :, :].clone() if (cache_x is None and T < 2) else out[:, :, -2:, :, :].clone()
    return out, nc


def _raw_eq_bf16(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        a.shape == b.shape
        and a.dtype == b.dtype
        and torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16))
    )


def warmup_v35_vae_dual_cache_fusion(device: torch.device) -> dict[str, object]:
    """Warm up all 4 V35 Triton kernels with auto BLOCK_P step-down + strict RAW-INT16 parity self-check."""
    global _V35_C96_OK, _V35_C96_BP, _V35_C96_ADD_OK, _V35_C96_ADD_BP
    global _V35_C192_ADD_OK, _V35_C192_ADD_BP, _V35_GEN_OK, _V35_GEN_BP
    if not (_HAS_TRITON and device.type == "npu"):
        _V35_C96_OK = _V35_C96_ADD_OK = _V35_C192_ADD_OK = _V35_GEN_OK = False
        return {
            "c96": False, "c96_bp": 0,
            "c96_add": False, "c96_add_bp": 0,
            "c192_add": False, "c192_add_bp": 0,
            "gen": False, "gen_bp": 0,
        }

    # 1. C=96 non-add
    _V35_C96_OK = False
    for bp in (256, 128, 64):
        _V35_C96_BP = bp
        _V35_C96_OK = True
        try:
            g96 = torch.ones((96,), device=device, dtype=torch.bfloat16)
            for T, pt, ct, wnc in ((1, 0, 0, True), (4, 2, 0, True), (4, 2, 1, True), (4, 2, 2, True), (4, 2, 2, False)):
                x = torch.randn((1, 96, T, 16, 16), device=device, dtype=torch.bfloat16)
                prev = torch.randn((1, 96, ct, 16, 16), device=device, dtype=torch.bfloat16) if ct > 0 else None
                out, nc = triton_wan_rmsnorm_v35(x, g96, 96.0 ** 0.5, do_silu=True, pad_t_left=pt, cache_x=prev, want_next_cache=wnc)
                ref_o, ref_nc = _ref_rmsnorm_check(x, None, g96, 96.0 ** 0.5, pt, prev, wnc)
                if not _raw_eq_bf16(out, ref_o) or (wnc and (nc is None or not _raw_eq_bf16(nc, ref_nc))):
                    raise RuntimeError("V35 c96 parity mismatch")
            torch.npu.synchronize(device)
            break
        except Exception as exc:
            _V35_C96_OK = False
            print(f"[V35_VAE] c96 BP={bp} skipped ({type(exc).__name__}: {exc})", flush=True)

    # 2. C=96 fused add
    _V35_C96_ADD_OK = False
    for bp in (256, 128, 64):
        _V35_C96_ADD_BP = bp
        _V35_C96_ADD_OK = True
        try:
            g96 = torch.ones((96,), device=device, dtype=torch.bfloat16)
            for T, pt, ct, ws, wnc in ((1, 0, 0, True, True), (4, 2, 1, True, True), (4, 2, 2, False, False)):
                x = torch.randn((1, 96, T, 16, 16), device=device, dtype=torch.bfloat16)
                h = torch.randn_like(x)
                prev = torch.randn((1, 96, ct, 16, 16), device=device, dtype=torch.bfloat16) if ct > 0 else None
                out, _, nc = triton_wan_rmsnorm_c96_add_v35(x.clone(), h, g96, 96.0 ** 0.5, do_silu=True, pad_t_left=pt, cache_x=prev, write_sum_in_place=ws, want_next_cache=wnc)
                ref_o, ref_nc = _ref_rmsnorm_check(x, h, g96, 96.0 ** 0.5, pt, prev, wnc)
                if not _raw_eq_bf16(out, ref_o) or (wnc and (nc is None or not _raw_eq_bf16(nc, ref_nc))):
                    raise RuntimeError("V35 c96_add parity mismatch")
            torch.npu.synchronize(device)
            break
        except Exception as exc:
            _V35_C96_ADD_OK = False
            print(f"[V35_VAE] c96_add BP={bp} skipped ({type(exc).__name__}: {exc})", flush=True)

    # 3. C=192 fused add (2-pass L2-hot)
    _V35_C192_ADD_OK = False
    for bp in (256, 128, 64):
        _V35_C192_ADD_BP = bp
        _V35_C192_ADD_OK = True
        try:
            g192 = torch.ones((192,), device=device, dtype=torch.bfloat16)
            for T, pt, ct, wnc in ((1, 0, 0, True), (4, 2, 1, True), (4, 2, 2, False)):
                x = torch.randn((1, 192, T, 16, 16), device=device, dtype=torch.bfloat16)
                h = torch.randn_like(x)
                prev = torch.randn((1, 192, ct, 16, 16), device=device, dtype=torch.bfloat16) if ct > 0 else None
                out, _, nc = triton_wan_rmsnorm_c192_add_v35(x.clone(), h, g192, 192.0 ** 0.5, do_silu=True, pad_t_left=pt, cache_x=prev, write_sum_in_place=True, want_next_cache=wnc)
                ref_o, ref_nc = _ref_rmsnorm_check(x, h, g192, 192.0 ** 0.5, pt, prev, wnc)
                if not _raw_eq_bf16(out, ref_o) or (wnc and (nc is None or not _raw_eq_bf16(nc, ref_nc))):
                    raise RuntimeError("V35 c192_add parity mismatch")
            torch.npu.synchronize(device)
            break
        except Exception as exc:
            _V35_C192_ADD_OK = False
            print(f"[V35_VAE] c192_add BP={bp} skipped ({type(exc).__name__}: {exc})", flush=True)

    # 4. Generic C=192/384
    _V35_GEN_OK = False
    for bp in (128, 64):
        _V35_GEN_BP = bp
        _V35_GEN_OK = True
        try:
            for C in (192, 384):
                g = torch.ones((C,), device=device, dtype=torch.bfloat16)
                for T, pt, ct, wnc in ((1, 0, 0, True), (4, 2, 1, True), (4, 2, 2, False)):
                    x = torch.randn((1, C, T, 16, 16), device=device, dtype=torch.bfloat16)
                    prev = torch.randn((1, C, ct, 16, 16), device=device, dtype=torch.bfloat16) if ct > 0 else None
                    out, nc = triton_wan_rmsnorm_v35(x, g, C ** 0.5, do_silu=True, pad_t_left=pt, cache_x=prev, want_next_cache=wnc)
                    ref_o, ref_nc = _ref_rmsnorm_check(x, None, g, C ** 0.5, pt, prev, wnc)
                    if not _raw_eq_bf16(out, ref_o) or (wnc and (nc is None or not _raw_eq_bf16(nc, ref_nc))):
                        raise RuntimeError(f"V35 gen C={C} parity mismatch")
            torch.npu.synchronize(device)
            break
        except Exception as exc:
            _V35_GEN_OK = False
            print(f"[V35_VAE] gen BP={bp} skipped ({type(exc).__name__}: {exc})", flush=True)

    info = {
        "c96": _V35_C96_OK, "c96_bp": _V35_C96_BP if _V35_C96_OK else 0,
        "c96_add": _V35_C96_ADD_OK, "c96_add_bp": _V35_C96_ADD_BP if _V35_C96_ADD_OK else 0,
        "c192_add": _V35_C192_ADD_OK, "c192_add_bp": _V35_C192_ADD_BP if _V35_C192_ADD_OK else 0,
        "gen": _V35_GEN_OK, "gen_bp": _V35_GEN_BP if _V35_GEN_OK else 0,
    }
    print(f"[V35_VAE_CACHE_FUSION WARMUP] {info}", flush=True)
    return info


def sync_v35_vae_capabilities(
    info: dict[str, object],
    device: torch.device,
    *,
    dist_group=None,
) -> dict[str, object]:
    """Synchronize V35 warmup capabilities across TP2 ranks via all_reduce(MIN) so both dies run identical kernels."""
    global _V35_C96_OK, _V35_C96_BP, _V35_C96_ADD_OK, _V35_C96_ADD_BP
    global _V35_C192_ADD_OK, _V35_C192_ADD_BP, _V35_GEN_OK, _V35_GEN_BP
    import torch.distributed as _dist

    vec = [
        int(bool(info.get("c96", False))), int(info.get("c96_bp", 0) or 0),
        int(bool(info.get("c96_add", False))), int(info.get("c96_add_bp", 0) or 0),
        int(bool(info.get("c192_add", False))), int(info.get("c192_add_bp", 0) or 0),
        int(bool(info.get("gen", False))), int(info.get("gen_bp", 0) or 0),
    ]
    if _dist.is_available() and _dist.is_initialized():
        t = torch.tensor(vec, dtype=torch.int32, device=device)
        if dist_group is not None:
            _dist.all_reduce(t, op=_dist.ReduceOp.MIN, group=dist_group)
        else:
            _dist.all_reduce(t, op=_dist.ReduceOp.MIN)
        vec = [int(x) for x in t.cpu().tolist()]

    _V35_C96_OK = bool(vec[0] and vec[1] > 0)
    _V35_C96_BP = vec[1] if _V35_C96_OK else 0
    _V35_C96_ADD_OK = bool(vec[2] and vec[3] > 0)
    _V35_C96_ADD_BP = vec[3] if _V35_C96_ADD_OK else 0
    _V35_C192_ADD_OK = bool(vec[4] and vec[5] > 0)
    _V35_C192_ADD_BP = vec[5] if _V35_C192_ADD_OK else 0
    _V35_GEN_OK = bool(vec[6] and vec[7] > 0)
    _V35_GEN_BP = vec[7] if _V35_GEN_OK else 0
    return {
        "c96": _V35_C96_OK, "c96_bp": _V35_C96_BP,
        "c96_add": _V35_C96_ADD_OK, "c96_add_bp": _V35_C96_ADD_BP,
        "c192_add": _V35_C192_ADD_OK, "c192_add_bp": _V35_C192_ADD_BP,
        "gen": _V35_GEN_OK, "gen_bp": _V35_GEN_BP,
    }


def patch_v35_vae_dual_cache_fusion(
    vae: nn.Module,
    vae_turbo_v3_mod,
    *,
    enable_chunk0_conv2d: bool = True,
    enable_last_chunk_cache_skip: bool = True,
) -> dict[str, int]:
    """Layer V35 Dual-Side Cache Fusion cleanly ON TOP of `vae_turbo + v2 + v3 + Weapon #22`!

    Preserves 100% of Weapon #22 (`up2` fused `h_add=h2` + 424 zero-copy crop) AND Weapon #29 R3 forward hooks!
    """
    counts = {"resblocks_v35": 0, "up2_v35": 0, "decoder_v35": 0}
    decoder = getattr(vae, "decoder", None)
    if decoder is None or vae_turbo_v3_mod is None:
        return counts

    _is_last = vae_turbo_v3_mod._IS_LAST_CHUNK
    _can_c0 = vae_turbo_v3_mod._can_chunk0_conv2d
    _run_c0 = vae_turbo_v3_mod._run_chunk0_conv2d

    def _run_norm_conv_v35(conv, norm, x_in, feat_cache, feat_idx, skip_cache):
        c_pt = conv._w6_pt_l
        c_hw = conv._w6_hw_pad
        idx = feat_idx[0]
        prev = feat_cache[idx]
        if enable_chunk0_conv2d and _can_c0(conv, x_in, prev):
            act, nc = triton_wan_rmsnorm_v35(
                x_in, norm._gamma_1d, norm._scale_f,
                do_silu=True, pad_t_left=0, cache_x=None, want_next_cache=(not skip_cache),
            )
            if not skip_cache:
                feat_cache[idx] = nc
            out = _run_c0(conv, act)
            del act
            feat_idx[0] += 1
            return out
        x_pad, nc = triton_wan_rmsnorm_v35(
            x_in, norm._gamma_1d, norm._scale_f,
            do_silu=True, pad_t_left=c_pt, cache_x=prev, want_next_cache=(not skip_cache),
        )
        if not skip_cache:
            feat_cache[idx] = nc
        out = F.conv3d(x_pad, conv.weight, conv.bias, conv.stride, c_hw, conv.dilation, conv.groups)
        del x_pad
        feat_idx[0] += 1
        return out

    def _patch_resblock_v35(rb: nn.Module) -> bool:
        if not (
            hasattr(rb, "norm1") and hasattr(rb, "norm2")
            and hasattr(rb.norm1, "_gamma_1d") and hasattr(rb.norm2, "_gamma_1d")
            and hasattr(rb, "conv1") and hasattr(rb, "conv2")
        ):
            return False
        orig_rb_fwd = rb.forward

        def _rb_v35_fwd(self_b, x, feat_cache=None, feat_idx=[0]):
            if feat_cache is None or x.dtype != torch.bfloat16 or x.shape[0] != 1 or (x.shape[1] % 32) != 0:
                return orig_rb_fwd(x, feat_cache=feat_cache, feat_idx=feat_idx)
            c1_pt = getattr(self_b.conv1, "_w6_pt_l", 0)
            c2_pt = getattr(self_b.conv2, "_w6_pt_l", 0)
            if c1_pt <= 0 or c2_pt <= 0 or getattr(self_b.conv1, "_w6_hw_pad", None) is None or getattr(self_b.conv2, "_w6_hw_pad", None) is None:
                return orig_rb_fwd(x, feat_cache=feat_cache, feat_idx=feat_idx)
            skip_cache = enable_last_chunk_cache_skip and bool(_is_last.get())
            h = self_b.conv_shortcut(x)
            x = _run_norm_conv_v35(self_b.conv1, self_b.norm1, x, feat_cache, feat_idx, skip_cache)
            x = _run_norm_conv_v35(self_b.conv2, self_b.norm2, x, feat_cache, feat_idx, skip_cache)
            return x.add_(h)

        rb.forward = types.MethodType(_rb_v35_fwd, rb)
        return True

    if hasattr(decoder, "mid_block") and hasattr(decoder.mid_block, "resnets"):
        for rb in decoder.mid_block.resnets:
            if _patch_resblock_v35(rb):
                counts["resblocks_v35"] += 1

    up_blocks = getattr(decoder, "up_blocks", None)
    if up_blocks is not None and len(up_blocks) == 4:
        for ub_i in (0, 1, 2):
            for rb in getattr(up_blocks[ub_i], "resnets", []):
                if _patch_resblock_v35(rb):
                    counts["resblocks_v35"] += 1

        # Patch up_blocks[2] (C=192) preserving Weapon #22's fused `h_add=h2` upsampler when active!
        up2 = up_blocks[2]
        if (
            hasattr(up2, "resnets") and len(up2.resnets) == 3
            and isinstance(up2.resnets[1].conv_shortcut, nn.Identity)
            and isinstance(up2.resnets[2].conv_shortcut, nn.Identity)
            and all(
                hasattr(r.norm1, "_gamma_1d") and hasattr(r.norm2, "_gamma_1d")
                and getattr(r.conv1, "_w6_pt_l", 0) > 0 and getattr(r.conv2, "_w6_pt_l", 0) > 0
                for r in up2.resnets
            )
        ):
            orig_up2_fwd = up2.forward
            _up2_ups = list(getattr(up2, "upsamplers", None) or [])
            _up2_takes_fc = ["first_chunk" in inspect.signature(u.forward).parameters for u in _up2_ups]
            _up2_takes_hadd = [
                len(_up2_ups) == 1
                and getattr(u, "mode", "") != "upsample3d"
                and "h_add" in inspect.signature(u.forward).parameters
                for u in _up2_ups
            ]

            def _run_c192_add_v35(res, x_c2, h_prev, feat_cache, feat_idx, skip_cache):
                c1_pt = res.conv1._w6_pt_l
                c1_hw = res.conv1._w6_hw_pad
                idx = feat_idx[0]
                prev = feat_cache[idx]
                if enable_chunk0_conv2d and _can_c0(res.conv1, x_c2, prev):
                    x_pad, h_next, nc = triton_wan_rmsnorm_c192_add_v35(
                        x_c2, h_prev, res.norm1._gamma_1d, res.norm1._scale_f,
                        do_silu=True, pad_t_left=0, cache_x=None, write_sum_in_place=True,
                        want_next_cache=(not skip_cache),
                    )
                    if not skip_cache:
                        feat_cache[idx] = nc
                    x1 = _run_c0(res.conv1, x_pad)
                    del x_pad
                    feat_idx[0] += 1
                    return x1, h_next
                x_pad, h_next, nc = triton_wan_rmsnorm_c192_add_v35(
                    x_c2, h_prev, res.norm1._gamma_1d, res.norm1._scale_f,
                    do_silu=True, pad_t_left=c1_pt, cache_x=prev, write_sum_in_place=True,
                    want_next_cache=(not skip_cache),
                )
                if not skip_cache:
                    feat_cache[idx] = nc
                x1 = F.conv3d(x_pad, res.conv1.weight, res.conv1.bias, res.conv1.stride, c1_hw, res.conv1.dilation, res.conv1.groups)
                del x_pad
                feat_idx[0] += 1
                return x1, h_next

            def _up2_v35_fwd(self_u, x, feat_cache=None, feat_idx=[0], first_chunk=False):
                if feat_cache is None or x.dtype != torch.bfloat16 or x.shape[0] != 1 or x.shape[1] not in (192, 384):
                    return orig_up2_fwd(x, feat_cache=feat_cache, feat_idx=feat_idx, first_chunk=first_chunk)
                skip_cache = enable_last_chunk_cache_skip and bool(_is_last.get())
                r0, r1, r2 = self_u.resnets
                h0 = r0.conv_shortcut(x)
                x = _run_norm_conv_v35(r0.conv1, r0.norm1, x, feat_cache, feat_idx, skip_cache)
                x = _run_norm_conv_v35(r0.conv2, r0.norm2, x, feat_cache, feat_idx, skip_cache)
                if x.shape[1] == 192 and h0.shape[1] == 192:
                    x, h1 = _run_c192_add_v35(r1, x, h0, feat_cache, feat_idx, skip_cache)
                    del h0
                    x = _run_norm_conv_v35(r1.conv2, r1.norm2, x, feat_cache, feat_idx, skip_cache)
                    x, h2 = _run_c192_add_v35(r2, x, h1, feat_cache, feat_idx, skip_cache)
                    del h1
                    x = _run_norm_conv_v35(r2.conv2, r2.norm2, x, feat_cache, feat_idx, skip_cache)
                    if _up2_ups and _up2_takes_hadd[0]:
                        u0 = _up2_ups[0]
                        if _up2_takes_fc[0]:
                            x = u0(x, feat_cache=feat_cache, feat_idx=feat_idx, first_chunk=first_chunk, h_add=h2)
                        else:
                            x = u0(x, feat_cache=feat_cache, feat_idx=feat_idx, h_add=h2)
                        del h2
                        return x
                    x = x.add_(h2)
                    del h2
                else:
                    x = x.add_(h0)
                    del h0
                    x = r1(x, feat_cache=feat_cache, feat_idx=feat_idx)
                    x = r2(x, feat_cache=feat_cache, feat_idx=feat_idx)
                for u, tfc in zip(_up2_ups, _up2_takes_fc):
                    x = u(x, feat_cache=feat_cache, feat_idx=feat_idx, first_chunk=first_chunk) if tfc else u(x, feat_cache=feat_cache, feat_idx=feat_idx)
                return x

            up2.forward = types.MethodType(_up2_v35_fwd, up2)
            counts["up2_v35"] = 1

        # Patch decoder.forward (up_blocks[3] C=96 + conv_out) — keeps ALL #29 R3 hook call sites intact!
        up3 = up_blocks[3]
        if (
            hasattr(up3, "resnets") and len(up3.resnets) == 3
            and isinstance(up3.resnets[1].conv_shortcut, nn.Identity)
            and isinstance(up3.resnets[2].conv_shortcut, nn.Identity)
            and getattr(up3, "upsamplers", None) is None
            and hasattr(decoder, "norm_out") and hasattr(decoder.norm_out, "_gamma_1d")
            and getattr(decoder.conv_out, "_w6_pt_l", 0) > 0
            and all(
                hasattr(r.norm1, "_gamma_1d") and hasattr(r.norm2, "_gamma_1d")
                and getattr(r.conv1, "_w6_pt_l", 0) > 0 and getattr(r.conv2, "_w6_pt_l", 0) > 0
                for r in up3.resnets
            )
        ):
            orig_dec_fwd = decoder.forward

            def _run_c96_add_v35(res, x_c2, h_prev, feat_cache, feat_idx, skip_cache):
                c1_pt = res.conv1._w6_pt_l
                c1_hw = res.conv1._w6_hw_pad
                idx = feat_idx[0]
                prev = feat_cache[idx]
                if enable_chunk0_conv2d and _can_c0(res.conv1, x_c2, prev):
                    x_pad, h_next, nc = triton_wan_rmsnorm_c96_add_v35(
                        x_c2, h_prev, res.norm1._gamma_1d, res.norm1._scale_f,
                        do_silu=True, pad_t_left=0, cache_x=None, write_sum_in_place=True,
                        want_next_cache=(not skip_cache),
                    )
                    if not skip_cache:
                        feat_cache[idx] = nc
                    x1 = _run_c0(res.conv1, x_pad)
                    del x_pad
                    feat_idx[0] += 1
                    return x1, h_next
                x_pad, h_next, nc = triton_wan_rmsnorm_c96_add_v35(
                    x_c2, h_prev, res.norm1._gamma_1d, res.norm1._scale_f,
                    do_silu=True, pad_t_left=c1_pt, cache_x=prev, write_sum_in_place=True,
                    want_next_cache=(not skip_cache),
                )
                if not skip_cache:
                    feat_cache[idx] = nc
                x1 = F.conv3d(x_pad, res.conv1.weight, res.conv1.bias, res.conv1.stride, c1_hw, res.conv1.dilation, res.conv1.groups)
                del x_pad
                feat_idx[0] += 1
                return x1, h_next

            def _decoder_v35_fwd(self_d, x, feat_cache=None, feat_idx=[0], first_chunk=False):
                if feat_cache is None or x.dtype != torch.bfloat16 or x.shape[0] != 1:
                    return orig_dec_fwd(x, feat_cache=feat_cache, feat_idx=feat_idx, first_chunk=first_chunk)
                skip_cache = enable_last_chunk_cache_skip and bool(_is_last.get())

                idx = feat_idx[0]
                prev_in = feat_cache[idx]
                if not skip_cache:
                    cache_x = x[:, :, -2:, :, :].clone()
                    if cache_x.shape[2] < 2 and prev_in is not None:
                        cache_x = torch.cat([prev_in[:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2)
                else:
                    cache_x = None
                if enable_chunk0_conv2d and _can_c0(self_d.conv_in, x, prev_in):
                    x = _run_c0(self_d.conv_in, x)
                else:
                    x = self_d.conv_in(x, prev_in)
                if not skip_cache:
                    feat_cache[idx] = cache_x
                feat_idx[0] += 1

                x = self_d.mid_block(x, feat_cache=feat_cache, feat_idx=feat_idx)
                for ub in self_d.up_blocks[:3]:
                    x = ub(x, feat_cache=feat_cache, feat_idx=feat_idx, first_chunk=first_chunk)

                r0, r1, r2 = self_d.up_blocks[3].resnets
                h0 = r0.conv_shortcut(x)
                x = _run_norm_conv_v35(r0.conv1, r0.norm1, x, feat_cache, feat_idx, skip_cache)
                x = _run_norm_conv_v35(r0.conv2, r0.norm2, x, feat_cache, feat_idx, skip_cache)

                x, h1 = _run_c96_add_v35(r1, x, h0, feat_cache, feat_idx, skip_cache)
                del h0
                x = _run_norm_conv_v35(r1.conv2, r1.norm2, x, feat_cache, feat_idx, skip_cache)

                x, h2 = _run_c96_add_v35(r2, x, h1, feat_cache, feat_idx, skip_cache)
                del h1
                x = _run_norm_conv_v35(r2.conv2, r2.norm2, x, feat_cache, feat_idx, skip_cache)

                co_pt = self_d.conv_out._w6_pt_l
                co_hw = self_d.conv_out._w6_hw_pad
                idx_h = feat_idx[0]
                prev_h = feat_cache[idx_h]
                if enable_chunk0_conv2d and _can_c0(self_d.conv_out, x, prev_h):
                    x_pad_h, _, nc_h = triton_wan_rmsnorm_c96_add_v35(
                        x, h2, self_d.norm_out._gamma_1d, self_d.norm_out._scale_f,
                        do_silu=True, pad_t_left=0, cache_x=None, write_sum_in_place=False,
                        want_next_cache=(not skip_cache),
                    )
                    del x, h2
                    if not skip_cache:
                        feat_cache[idx_h] = nc_h
                    out = _run_c0(self_d.conv_out, x_pad_h)
                    del x_pad_h
                    feat_idx[0] += 1
                    return out

                x_pad_h, _, nc_h = triton_wan_rmsnorm_c96_add_v35(
                    x, h2, self_d.norm_out._gamma_1d, self_d.norm_out._scale_f,
                    do_silu=True, pad_t_left=co_pt, cache_x=prev_h, write_sum_in_place=False,
                    want_next_cache=(not skip_cache),
                )
                del x, h2
                if not skip_cache:
                    feat_cache[idx_h] = nc_h
                out = F.conv3d(
                    x_pad_h, self_d.conv_out.weight, self_d.conv_out.bias,
                    self_d.conv_out.stride, co_hw, self_d.conv_out.dilation, self_d.conv_out.groups,
                )
                del x_pad_h
                feat_idx[0] += 1
                return out

            decoder.forward = types.MethodType(_decoder_v35_fwd, decoder)
            counts["decoder_v35"] = 1

    return counts
