"""VAE Turbo v2: CANNLab-verified pure-BF16 Triton speedups for AutoencoderKLWan on Ascend 910C A3.

Verified on CANNLab A3:
  1. triton_upsample_nearest2x: bit-exact (err=0.0) nearest-2x replacement for WanUpsample (-11.1 ms).
  2. Fused res_add + WanRMS_norm(C=96) + SiLU + causal T-pad in up_blocks.3 & decoder.norm_out:
     - up_blocks.3.resnets.0 -> resnets.1 (wsum=True, bp=256, p=40): -0.85 ms/chunk
     - up_blocks.3.resnets.1 -> resnets.2 (wsum=True, bp=256, p=40): -0.85 ms/chunk
     - up_blocks.3.resnets.2 -> norm_out  (wsum=False, bp=256, p=40): -1.33 ms/chunk
     Total verified: ~-18.2 ms (max_err <= 1 BF16 ULP, zero weight edit).
  3. Default TRITON_WAN_RMS_PROGS=40 (-3.7 ms vs 80 on Ascend910_9362; scales dynamically to 48 on 24-AIC).
"""

from __future__ import annotations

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


if _HAS_TRITON:

    @triton.jit
    def _upsample_nearest2x_rows_kernel(
        x_ptr,
        y_ptr,
        n_rows,
        W,
        BLOCK_R: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        pid = tl.program_id(0)
        n_progs = tl.num_programs(0)
        w_idx = tl.arange(0, BLOCK_W)
        w_mask = w_idx < W
        w2_idx = tl.arange(0, BLOCK_W * 2)
        w2_mask = w2_idx < (W * 2)
        W2 = W * 2
        for r0 in range(pid * BLOCK_R, n_rows, n_progs * BLOCK_R):
            r = r0 + tl.arange(0, BLOCK_R)
            rmask = r < n_rows
            val = tl.load(
                x_ptr + r[:, None] * W + w_idx[None, :],
                mask=rmask[:, None] & w_mask[None, :],
                other=0.0,
            )
            val2 = tl.reshape(
                tl.broadcast_to(val[:, :, None], (BLOCK_R, BLOCK_W, 2)),
                (BLOCK_R, BLOCK_W * 2),
            )
            out_mask = rmask[:, None] & w2_mask[None, :]
            tl.store(y_ptr + (2 * r)[:, None] * W2 + w2_idx[None, :], val2, mask=out_mask)
            tl.store(y_ptr + (2 * r + 1)[:, None] * W2 + w2_idx[None, :], val2, mask=out_mask)

    @triton.jit
    def _wan_rmsnorm_c96_add_kernel(
        x_ptr,
        h_ptr,
        g_ptr,
        out_ptr,
        sum_ptr,
        P_in,
        P_out,
        out_p_offset,
        scale,
        BLOCK_P: tl.constexpr,
        DO_SILU: tl.constexpr,
        WRITE_SUM: tl.constexpr,
    ):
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
            o0 = c_idx[:, None] * P_in + p[None, :]
            o1 = (32 + c_idx[:, None]) * P_in + p[None, :]
            o2 = (64 + c_idx[:, None]) * P_in + p[None, :]

            x0 = tl.load(x_ptr + o0, mask=pmask[None, :], other=0.0) + tl.load(
                h_ptr + o0, mask=pmask[None, :], other=0.0
            )
            x1 = tl.load(x_ptr + o1, mask=pmask[None, :], other=0.0) + tl.load(
                h_ptr + o1, mask=pmask[None, :], other=0.0
            )
            x2 = tl.load(x_ptr + o2, mask=pmask[None, :], other=0.0) + tl.load(
                h_ptr + o2, mask=pmask[None, :], other=0.0
            )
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
            p_out = p + out_p_offset
            tl.store(out_ptr + c_idx[:, None] * P_out + p_out[None, :], y0.to(tl.bfloat16), mask=pmask[None, :])
            tl.store(out_ptr + (32 + c_idx[:, None]) * P_out + p_out[None, :], y1.to(tl.bfloat16), mask=pmask[None, :])
            tl.store(out_ptr + (64 + c_idx[:, None]) * P_out + p_out[None, :], y2.to(tl.bfloat16), mask=pmask[None, :])


def triton_upsample_nearest2x(x: torch.Tensor) -> torch.Tensor:
    if not (_HAS_TRITON and x.device.type == "npu" and x.ndim == 4 and x.dtype == torch.bfloat16):
        return F.interpolate(x, scale_factor=2.0, mode="nearest")
    xc = x if x.is_contiguous() else x.contiguous()
    B, C, H, W = xc.shape
    if W > 256:
        return F.interpolate(xc, scale_factor=2.0, mode="nearest")
    y = torch.empty((B, C, H * 2, W * 2), device=xc.device, dtype=xc.dtype)
    bw = 64 if W <= 64 else (128 if W <= 128 else 256)
    br = 32 if bw <= 64 else 16
    progs = _detect_vec_cores()
    _upsample_nearest2x_rows_kernel[(progs,)](xc, y, B * C * H, W, BLOCK_R=br, BLOCK_W=bw)
    return y


def triton_wan_rmsnorm_c96_add_ncdhw(
    x: torch.Tensor,
    h: torch.Tensor,
    gamma_1d: torch.Tensor,
    scale: float,
    *,
    do_silu: bool = True,
    pad_t_left: int = 0,
    cache_x: Optional[torch.Tensor] = None,
    write_sum_in_place: bool = True,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Fused (x + h) + WanRMSNorm(C=96) + SiLU + causal T-pad.

    When write_sum_in_place=True, overwrites `x` with `x + h` in-place (saving 825 MB read)
    and returns `(x_pad, x)`. When write_sum_in_place=False (decoder head), skips writing
    `x + h` completely (saving 1.65 GB HBM) and returns `(x_pad, None)`.
    """
    _, C, T, H, W = x.shape
    assert C == 96, f"Expected C=96, got {C}"
    xc = x if x.is_contiguous() else x.contiguous()
    hc = h if h.is_contiguous() else h.contiguous()
    T_out = T + pad_t_left
    out = torch.empty((1, C, T_out, H, W), device=xc.device, dtype=xc.dtype)
    if pad_t_left > 0:
        if cache_x is not None:
            ct = int(cache_x.shape[2])
            if ct < pad_t_left:
                out[:, :, : pad_t_left - ct, :, :].zero_()
                out[:, :, pad_t_left - ct : pad_t_left, :, :].copy_(cache_x.to(xc.device))
            else:
                out[:, :, :pad_t_left, :, :].copy_(cache_x[:, :, -pad_t_left:, :, :].to(xc.device))
        else:
            out[:, :, :pad_t_left, :, :].zero_()

    if not (_HAS_TRITON and xc.device.type == "npu" and xc.dtype == torch.bfloat16):
        s_t = (xc + hc)
        if write_sum_in_place:
            xc.copy_(s_t)
        f = s_t.float()
        ss = (f * f).sum(dim=1, keepdim=True).sqrt().clamp_min(1e-12)
        y = f / ss * (gamma_1d.float().view(1, C, 1, 1, 1) * float(scale))
        if do_silu:
            y = F.silu(y)
        out[:, :, pad_t_left:, :, :].copy_(y.to(xc.dtype))
        return out, (xc if write_sum_in_place else None)

    P_in = T * H * W
    P_out = T_out * H * W
    out_p_off = pad_t_left * H * W
    progs = _detect_vec_cores()
    _wan_rmsnorm_c96_add_kernel[(progs,)](
        xc,
        hc,
        gamma_1d,
        out,
        xc,
        P_in,
        P_out,
        out_p_off,
        float(scale),
        BLOCK_P=256,
        DO_SILU=bool(do_silu),
        WRITE_SUM=bool(write_sum_in_place),
    )
    return out, (xc if write_sum_in_place else None)


def warmup_vae_turbo_v2(device: torch.device) -> bool:
    if not (_HAS_TRITON and device.type == "npu"):
        return False
    try:
        for W in (56, 112, 224):
            _ = triton_upsample_nearest2x(torch.randn((2, 32, 8, W), device=device, dtype=torch.bfloat16))
        x = torch.randn((1, 96, 2, 16, 16), device=device, dtype=torch.bfloat16)
        h = torch.randn_like(x)
        g = torch.ones((96,), device=device, dtype=torch.bfloat16)
        _ = triton_wan_rmsnorm_c96_add_ncdhw(x, h, g, 96.0 ** 0.5, do_silu=True, pad_t_left=2, write_sum_in_place=True)
        _ = triton_wan_rmsnorm_c96_add_ncdhw(x, h, g, 96.0 ** 0.5, do_silu=True, pad_t_left=2, write_sum_in_place=False)
        torch.npu.synchronize(device)
        return True
    except Exception:
        return False


def patch_wan_vae_turbo_v2(vae: nn.Module, triton_wan_rmsnorm_ncdhw_fn) -> dict[str, int]:
    """Layer VAE Turbo v2 (bit-exact Triton upsample2x + fused up3 C=96 add+norm) atop patch_wan_vae_turbo."""
    counts = {"upsample_triton": 0, "up3_add_norm_fused": 0}
    decoder = getattr(vae, "decoder", None)
    if decoder is None:
        return counts

    # 1. Replace WanUpsample 2x nearest with bit-exact Triton kernel
    for _, m in decoder.named_modules():
        if type(m).__name__ == "WanUpsample":
            if m.scale_factor in (2.0, (2.0, 2.0)) and m.mode in ("nearest", "nearest-exact") and m.size is None:
                def _up_triton_fwd(self_u, x):
                    return triton_upsample_nearest2x(x)
                m.forward = types.MethodType(_up_triton_fwd, m)
                counts["upsample_triton"] += 1

    # 2. Fuse up_blocks.3 residual additions directly into the next resnet's norm1 (and decoder norm_out!)
    up3 = decoder.up_blocks[3] if hasattr(decoder, "up_blocks") and len(decoder.up_blocks) == 4 else None
    if (
        up3 is not None
        and hasattr(up3, "resnets")
        and len(up3.resnets) == 3
        and all(
            hasattr(r.norm1, "_gamma_1d")
            and hasattr(r.norm2, "_gamma_1d")
            and getattr(r.conv1, "_w6_pt_l", 0) > 0
            and getattr(r.conv2, "_w6_pt_l", 0) > 0
            for r in up3.resnets
        )
        and isinstance(up3.resnets[1].conv_shortcut, nn.Identity)
        and isinstance(up3.resnets[2].conv_shortcut, nn.Identity)
        and getattr(up3, "upsamplers", None) is None
        and hasattr(decoder, "norm_out")
        and hasattr(decoder.norm_out, "_gamma_1d")
        and getattr(decoder.conv_out, "_w6_pt_l", 0) > 0
    ):
        def _run_conv2_body(res, x_conv1, feat_cache, feat_idx):
            c2_pt = res.conv2._w6_pt_l
            c2_hw = res.conv2._w6_hw_pad
            idx = feat_idx[0]
            prev = feat_cache[idx]
            t_in = int(x_conv1.shape[2])
            xc = x_conv1 if x_conv1.is_contiguous() else x_conv1.contiguous()
            x_pad = triton_wan_rmsnorm_ncdhw_fn(
                xc, res.norm2._gamma_1d, res.norm2._scale_f, do_silu=True, pad_t_left=c2_pt, cache_x=prev
            )
            feat_cache[idx] = (
                x_pad[:, :, c2_pt:, :, :].clone()
                if (prev is None and t_in < 2)
                else x_pad[:, :, -2:, :, :].clone()
            )
            out = F.conv3d(
                x_pad, res.conv2.weight, res.conv2.bias,
                res.conv2.stride, c2_hw, res.conv2.dilation, res.conv2.groups,
            )
            del x_pad
            feat_idx[0] += 1
            return out

        def _run_c96_add_conv1(res, x_conv2, h_prev, feat_cache, feat_idx):
            c1_pt = res.conv1._w6_pt_l
            c1_hw = res.conv1._w6_hw_pad
            idx = feat_idx[0]
            prev = feat_cache[idx]
            t_in = int(x_conv2.shape[2])
            x_pad, h_next = triton_wan_rmsnorm_c96_add_ncdhw(
                x_conv2, h_prev, res.norm1._gamma_1d, res.norm1._scale_f,
                do_silu=True, pad_t_left=c1_pt, cache_x=prev, write_sum_in_place=True,
            )
            feat_cache[idx] = (
                x_pad[:, :, c1_pt:, :, :].clone()
                if (prev is None and t_in < 2)
                else x_pad[:, :, -2:, :, :].clone()
            )
            x1 = F.conv3d(
                x_pad, res.conv1.weight, res.conv1.bias,
                res.conv1.stride, c1_hw, res.conv1.dilation, res.conv1.groups,
            )
            del x_pad
            feat_idx[0] += 1
            return x1, h_next

        def _decoder_v2_fwd(self_d, x, feat_cache=None, feat_idx=[0], first_chunk=False):
            # Fallback to original if not streaming BF16 C=96 NPU path
            if feat_cache is None or x.dtype != torch.bfloat16 or x.shape[0] != 1:
                return _orig_dec_fwd(x, feat_cache=feat_cache, feat_idx=feat_idx, first_chunk=first_chunk)

            idx = feat_idx[0]
            cache_x = x[:, :, -2:, :, :].clone()
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                cache_x = torch.cat(
                    [feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2
                )
            x = self_d.conv_in(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1

            x = self_d.mid_block(x, feat_cache=feat_cache, feat_idx=feat_idx)
            for ub in self_d.up_blocks[:3]:
                x = ub(x, feat_cache=feat_cache, feat_idx=feat_idx, first_chunk=first_chunk)

            # up_blocks[3]: 3 resnets (C=96) with all 3 residual adds fused into next norm1 / norm_out!
            r0, r1, r2 = self_d.up_blocks[3].resnets
            # resnet 0 (conv_shortcut may be 192->96 or Identity)
            h0 = r0.conv_shortcut(x)
            c1_pt = r0.conv1._w6_pt_l
            c1_hw = r0.conv1._w6_hw_pad
            idx0 = feat_idx[0]
            prev0 = feat_cache[idx0]
            t_in = int(x.shape[2])
            xc = x if x.is_contiguous() else x.contiguous()
            x_pad0 = triton_wan_rmsnorm_ncdhw_fn(
                xc, r0.norm1._gamma_1d, r0.norm1._scale_f, do_silu=True, pad_t_left=c1_pt, cache_x=prev0
            )
            feat_cache[idx0] = (
                x_pad0[:, :, c1_pt:, :, :].clone()
                if (prev0 is None and t_in < 2)
                else x_pad0[:, :, -2:, :, :].clone()
            )
            x = F.conv3d(
                x_pad0, r0.conv1.weight, r0.conv1.bias,
                r0.conv1.stride, c1_hw, r0.conv1.dilation, r0.conv1.groups,
            )
            del x_pad0
            feat_idx[0] += 1
            x = _run_conv2_body(r0, x, feat_cache, feat_idx)

            # resnet 0->1 fused (x + h0) + norm1 + SiLU + pad!
            x, h1 = _run_c96_add_conv1(r1, x, h0, feat_cache, feat_idx)
            del h0
            x = _run_conv2_body(r1, x, feat_cache, feat_idx)

            # resnet 1->2 fused (x + h1) + norm1 + SiLU + pad!
            x, h2 = _run_c96_add_conv1(r2, x, h1, feat_cache, feat_idx)
            del h1
            x = _run_conv2_body(r2, x, feat_cache, feat_idx)

            # resnet 2 -> decoder head fused (x + h2) + norm_out + SiLU + pad (WRITE_SUM=False saves 1.65 GB!)
            co_pt = self_d.conv_out._w6_pt_l
            co_hw = self_d.conv_out._w6_hw_pad
            idx_h = feat_idx[0]
            prev_h = feat_cache[idx_h]
            x_pad_h, _ = triton_wan_rmsnorm_c96_add_ncdhw(
                x, h2, self_d.norm_out._gamma_1d, self_d.norm_out._scale_f,
                do_silu=True, pad_t_left=co_pt, cache_x=prev_h, write_sum_in_place=False,
            )
            del x, h2
            feat_cache[idx_h] = (
                x_pad_h[:, :, co_pt:, :, :].clone()
                if (prev_h is None and t_in < 2)
                else x_pad_h[:, :, -2:, :, :].clone()
            )
            out = F.conv3d(
                x_pad_h, self_d.conv_out.weight, self_d.conv_out.bias,
                self_d.conv_out.stride, co_hw, self_d.conv_out.dilation, self_d.conv_out.groups,
            )
            del x_pad_h
            feat_idx[0] += 1
            return out

        _orig_dec_fwd = decoder.forward
        decoder.forward = types.MethodType(_decoder_v2_fwd, decoder)
        counts["up3_add_norm_fused"] = 1

    return counts
