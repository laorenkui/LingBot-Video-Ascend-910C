"""VAE Turbo v3: Pure-BF16 / Zero-Weight-Edit Acceleration Atop VAE Turbo v2 for AutoencoderKLWan on Ascend 910C A3.

Strictly orthogonal to VAE_CHUNK_T, VAE_HALO, FRACTAL_Z_3D, and VAE Turbo v2 (stacks cleanly on top!):
  1. V3-A (Chunk-0 Conv2d exact fast path, 0.0 math error):
     On Chunk 0 (T_in=1, prev_cache is None), 3x3x3 causal Conv3d on [0, 0, x_0] is mathematically
     identical to 3x3 Conv2d with weight[:, :, -1, :, :]. Skips 5D T+2 zero-padding allocation and
     cuts 2/3 of Chunk-0 Conv3d FLOPs across all WanCausalConv3d layers.
  2. V3-B (Skip final-chunk feat_cache.clone(), 0.0 math error):
     Inside `vae_chunk_context(is_last_chunk=True)`, skips writing dead 2-frame causal caches on
     the last temporal chunk, eliminating ~28 large 5D HBM .clone() copies (~1.2 GB HBM traffic).
  3. V3-C (up_blocks[2] C=192 fused res_add + WanRMS_norm(C=192) + SiLU + causal T-pad):
     Extends VAE Turbo v2's silicon-proven up_blocks[3] (C=96, -18.2 ms) fused residual-add+norm
     to up_blocks[2] (C=192, 3 resnets @ 240x212x20) in a single-pass HBM Triton kernel (~76 KB UB).
  4. V3-D (Single-pass contiguous Triton dec_c -> uint8 trim+quantize with exact IEEE round-to-even):
     Replaces the 6-op eager BF16 postprocess chain (slice + clamp + add_ + mul_ + round_ + uint8)
     with ONE contiguous Triton pass directly reading dec_c[:, :, :, trim_l:trim_r] and writing uint8.
"""

from __future__ import annotations

import contextlib
import contextvars
import inspect
import os
import types
from typing import Iterator, Optional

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

_IS_LAST_CHUNK: contextvars.ContextVar[bool] = contextvars.ContextVar("wan_vae_v3_last_chunk", default=False)
_V3_C192_OK: bool = True
_V3_U8_OK: bool = True


@contextlib.contextmanager
def vae_chunk_context(*, is_last_chunk: bool = False) -> Iterator[None]:
    """Mark whether the current streaming VAE chunk is the final temporal chunk."""
    tok = _IS_LAST_CHUNK.set(bool(is_last_chunk))
    try:
        yield
    finally:
        _IS_LAST_CHUNK.reset(tok)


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
    def _wan_rmsnorm_c192_add_kernel(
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
        """Single-pass HBM fused (x + h) + WanRMSNorm(C=192) + SiLU + causal T-pad (compact UB at BLOCK_P=32)."""
        pid = tl.program_id(0)
        n_progs = tl.num_programs(0)
        c = tl.arange(0, 32)
        g0 = tl.load(g_ptr + c).to(tl.float32) * scale
        g1 = tl.load(g_ptr + 32 + c).to(tl.float32) * scale
        g2 = tl.load(g_ptr + 64 + c).to(tl.float32) * scale
        g3 = tl.load(g_ptr + 96 + c).to(tl.float32) * scale
        g4 = tl.load(g_ptr + 128 + c).to(tl.float32) * scale
        g5 = tl.load(g_ptr + 160 + c).to(tl.float32) * scale

        step = n_progs * BLOCK_P
        for p0 in range(pid * BLOCK_P, P_in, step):
            p = p0 + tl.arange(0, BLOCK_P)
            pmask = p < P_in

            s0 = (
                tl.load(x_ptr + c[:, None] * P_in + p[None, :], mask=pmask[None, :], other=0.0).to(tl.float32)
                + tl.load(h_ptr + c[:, None] * P_in + p[None, :], mask=pmask[None, :], other=0.0).to(tl.float32)
            ).to(tl.bfloat16)
            if WRITE_SUM:
                tl.store(sum_ptr + c[:, None] * P_in + p[None, :], s0, mask=pmask[None, :])
            f0 = s0.to(tl.float32)

            s1 = (
                tl.load(x_ptr + (32 + c[:, None]) * P_in + p[None, :], mask=pmask[None, :], other=0.0).to(tl.float32)
                + tl.load(h_ptr + (32 + c[:, None]) * P_in + p[None, :], mask=pmask[None, :], other=0.0).to(tl.float32)
            ).to(tl.bfloat16)
            if WRITE_SUM:
                tl.store(sum_ptr + (32 + c[:, None]) * P_in + p[None, :], s1, mask=pmask[None, :])
            f1 = s1.to(tl.float32)

            s2 = (
                tl.load(x_ptr + (64 + c[:, None]) * P_in + p[None, :], mask=pmask[None, :], other=0.0).to(tl.float32)
                + tl.load(h_ptr + (64 + c[:, None]) * P_in + p[None, :], mask=pmask[None, :], other=0.0).to(tl.float32)
            ).to(tl.bfloat16)
            if WRITE_SUM:
                tl.store(sum_ptr + (64 + c[:, None]) * P_in + p[None, :], s2, mask=pmask[None, :])
            f2 = s2.to(tl.float32)

            s3 = (
                tl.load(x_ptr + (96 + c[:, None]) * P_in + p[None, :], mask=pmask[None, :], other=0.0).to(tl.float32)
                + tl.load(h_ptr + (96 + c[:, None]) * P_in + p[None, :], mask=pmask[None, :], other=0.0).to(tl.float32)
            ).to(tl.bfloat16)
            if WRITE_SUM:
                tl.store(sum_ptr + (96 + c[:, None]) * P_in + p[None, :], s3, mask=pmask[None, :])
            f3 = s3.to(tl.float32)

            s4 = (
                tl.load(x_ptr + (128 + c[:, None]) * P_in + p[None, :], mask=pmask[None, :], other=0.0).to(tl.float32)
                + tl.load(h_ptr + (128 + c[:, None]) * P_in + p[None, :], mask=pmask[None, :], other=0.0).to(tl.float32)
            ).to(tl.bfloat16)
            if WRITE_SUM:
                tl.store(sum_ptr + (128 + c[:, None]) * P_in + p[None, :], s4, mask=pmask[None, :])
            f4 = s4.to(tl.float32)

            s5 = (
                tl.load(x_ptr + (160 + c[:, None]) * P_in + p[None, :], mask=pmask[None, :], other=0.0).to(tl.float32)
                + tl.load(h_ptr + (160 + c[:, None]) * P_in + p[None, :], mask=pmask[None, :], other=0.0).to(tl.float32)
            ).to(tl.bfloat16)
            if WRITE_SUM:
                tl.store(sum_ptr + (160 + c[:, None]) * P_in + p[None, :], s5, mask=pmask[None, :])
            f5 = s5.to(tl.float32)

            ss = (
                tl.sum(f0 * f0, axis=0)
                + tl.sum(f1 * f1, axis=0)
                + tl.sum(f2 * f2, axis=0)
                + tl.sum(f3 * f3, axis=0)
                + tl.sum(f4 * f4, axis=0)
                + tl.sum(f5 * f5, axis=0)
            )
            inv = 1.0 / tl.maximum(tl.sqrt(ss), 1e-12)
            p_out = p + out_p_offset

            y0 = f0 * inv[None, :] * g0[:, None]
            if DO_SILU:
                y0 = y0 * tl.sigmoid(y0)
            tl.store(out_ptr + c[:, None] * P_out + p_out[None, :], y0.to(tl.bfloat16), mask=pmask[None, :])

            y1 = f1 * inv[None, :] * g1[:, None]
            if DO_SILU:
                y1 = y1 * tl.sigmoid(y1)
            tl.store(out_ptr + (32 + c[:, None]) * P_out + p_out[None, :], y1.to(tl.bfloat16), mask=pmask[None, :])

            y2 = f2 * inv[None, :] * g2[:, None]
            if DO_SILU:
                y2 = y2 * tl.sigmoid(y2)
            tl.store(out_ptr + (64 + c[:, None]) * P_out + p_out[None, :], y2.to(tl.bfloat16), mask=pmask[None, :])

            y3 = f3 * inv[None, :] * g3[:, None]
            if DO_SILU:
                y3 = y3 * tl.sigmoid(y3)
            tl.store(out_ptr + (96 + c[:, None]) * P_out + p_out[None, :], y3.to(tl.bfloat16), mask=pmask[None, :])

            y4 = f4 * inv[None, :] * g4[:, None]
            if DO_SILU:
                y4 = y4 * tl.sigmoid(y4)
            tl.store(out_ptr + (128 + c[:, None]) * P_out + p_out[None, :], y4.to(tl.bfloat16), mask=pmask[None, :])

            y5 = f5 * inv[None, :] * g5[:, None]
            if DO_SILU:
                y5 = y5 * tl.sigmoid(y5)
            tl.store(out_ptr + (160 + c[:, None]) * P_out + p_out[None, :], y5.to(tl.bfloat16), mask=pmask[None, :])

    @triton.jit
    def _vae_trim_quant_u8_chw_kernel(
        src_ptr,
        dst_ptr,
        n_rows,
        W_in,
        W_out,
        trim_l,
        BLOCK_R: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        """Single-pass contiguous (3*T*H, W_in) BF16 -> (3*T*H, W_out) uint8 with exact IEEE round-to-even.

        Tiles along W in BLOCK_W=256 (with BLOCK_R=2 -> 512 elems/tile) so BiShengIR's
        i32->u8 vcast temporary stays ~32 KiB (total UB < 64 KiB << 192 KiB) for any W_out.
        """
        pid = tl.program_id(0)
        n_progs = tl.num_programs(0)
        n_w_tiles = (W_out + BLOCK_W - 1) // BLOCK_W
        n_r_tiles = (n_rows + BLOCK_R - 1) // BLOCK_R
        total_tiles = n_r_tiles * n_w_tiles
        for tid in range(pid, total_tiles, n_progs):
            rt = tid // n_w_tiles
            wt = tid % n_w_tiles
            r = rt * BLOCK_R + tl.arange(0, BLOCK_R)
            w = wt * BLOCK_W + tl.arange(0, BLOCK_W)
            m = (r[:, None] < n_rows) & (w[None, :] < W_out)
            v = tl.load(src_ptr + r[:, None] * W_in + (trim_l + w[None, :]), mask=m, other=0.0).to(tl.float32)
            v = tl.minimum(tl.maximum(v, -1.0), 1.0)
            v = (v + 1.0) * 127.5
            fl_i = v.to(tl.int32)
            frac = v - fl_i.to(tl.float32)
            is_odd = (fl_i & 1) != 0
            rounded_f = tl.where((frac > 0.5) | ((frac == 0.5) & is_odd), fl_i.to(tl.float32) + 1.0, fl_i.to(tl.float32))
            tl.store(dst_ptr + r[:, None] * W_out + w[None, :], rounded_f.to(tl.float16).to(tl.uint8), mask=m)


def triton_vae_dec_to_uint8_nhwc(
    dec_4d: torch.Tensor,
    trim_l: int = 0,
    trim_r: Optional[int] = None,
) -> torch.Tensor:
    """Convert contiguous (3, T, H, W_full) BF16 decoder output to contiguous (T, H, W_trim, 3) uint8.

    Replaces the 6-op eager BF16 chain (slice + clamp + add_ + mul_ + round_ + to(uint8) + permute)
    with a single contiguous Triton pass into uint8 (halving permute HBM traffic too).
    """
    C, T, H, W_in = dec_4d.shape
    w_end = W_in if trim_r is None else int(trim_r)
    w_beg = int(trim_l)
    W_out = w_end - w_beg
    if not (
        _HAS_TRITON
        and _V3_U8_OK
        and dec_4d.device.type == "npu"
        and dec_4d.dtype == torch.bfloat16
        and dec_4d.is_contiguous()
    ):
        sl = dec_4d[:, :, :, w_beg:w_end]
        return (
            sl.clamp(-1.0, 1.0)
            .add(1.0)
            .mul_(127.5)
            .round_()
            .to(torch.uint8)
            .permute(1, 2, 3, 0)
            .contiguous()
        )
    u8_chw = torch.empty((C, T, H, W_out), device=dec_4d.device, dtype=torch.uint8)
    _vae_trim_quant_u8_chw_kernel[(_detect_vec_cores(),)](
        dec_4d,
        u8_chw,
        C * T * H,
        W_in,
        W_out,
        w_beg,
        BLOCK_R=2,
        BLOCK_W=256,
    )
    return u8_chw.permute(1, 2, 3, 0).contiguous()


def triton_wan_rmsnorm_c192_add_ncdhw(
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
    """Fused (x + h) + WanRMSNorm(C=192) + SiLU + causal T-pad."""
    _, C, T, H, W = x.shape
    assert C == 192, f"Expected C=192, got {C}"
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

    if not (_HAS_TRITON and _V3_C192_OK and xc.device.type == "npu" and xc.dtype == torch.bfloat16):
        s_t = xc + hc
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
    bp = int(os.environ.get("TRITON_WAN_C192_ADD_BP", "32"))
    _wan_rmsnorm_c192_add_kernel[(_detect_vec_cores(),)](
        xc,
        hc,
        gamma_1d,
        out,
        xc,
        P_in,
        P_out,
        out_p_off,
        float(scale),
        BLOCK_P=bp,
        DO_SILU=bool(do_silu),
        WRITE_SUM=bool(write_sum_in_place),
    )
    return out, (xc if write_sum_in_place else None)


def _can_chunk0_conv2d(conv: nn.Module, x: torch.Tensor, prev: Optional[torch.Tensor]) -> bool:
    return bool(
        prev is None
        and x.shape[2] == 1
        and isinstance(conv, nn.Conv3d)
        and getattr(conv, "_w6_pt_l", 0) == 2
        and getattr(conv, "_w6_hw_pad", None) is not None
        and conv.kernel_size[0] == 3
        and conv.stride[0] == 1
        and conv.dilation[0] == 1
    )


def _run_chunk0_conv2d(conv: nn.Conv3d, x: torch.Tensor) -> torch.Tensor:
    _, ph, pw = conv._w6_hw_pad
    y2d = F.conv2d(
        x.squeeze(2),
        conv.weight[:, :, -1, :, :],
        conv.bias,
        stride=(conv.stride[1], conv.stride[2]),
        padding=(ph, pw),
        dilation=(conv.dilation[1], conv.dilation[2]),
        groups=conv.groups,
    )
    return y2d.unsqueeze(2)


def warmup_vae_turbo_v3(device: torch.device) -> bool:
    """Independently warm up Triton V3-C (C=192 add+norm) & V3-D (uint8 quant).

    Always returns True because pure-PyTorch V3-A (Chunk-0 Conv2d) and V3-B (last-chunk
    cache skip) remain 100% active even if either optional Triton kernel falls back.
    """
    global _V3_C192_OK, _V3_U8_OK
    if not (_HAS_TRITON and device.type == "npu"):
        _V3_C192_OK = False
        _V3_U8_OK = False
        return True

    _V3_C192_OK = True
    c192_err = ""
    try:
        x192 = torch.randn((1, 192, 2, 16, 16), device=device, dtype=torch.bfloat16)
        h192 = torch.randn_like(x192)
        g192 = torch.ones((192,), device=device, dtype=torch.bfloat16)
        _ = triton_wan_rmsnorm_c192_add_ncdhw(x192, h192, g192, 192.0 ** 0.5, do_silu=True, pad_t_left=2, write_sum_in_place=True)
        torch.npu.synchronize(device)
    except Exception as exc:
        _V3_C192_OK = False
        c192_err = f"{type(exc).__name__}: {exc}"

    _V3_U8_OK = True
    u8_err = ""
    try:
        for W in (416, 448):
            dec = torch.randn((3, 2, 16, W), device=device, dtype=torch.bfloat16)
            _ = triton_vae_dec_to_uint8_nhwc(dec, 0, min(W, 416))
        torch.npu.synchronize(device)
    except Exception as exc:
        _V3_U8_OK = False
        u8_err = f"{type(exc).__name__}: {exc}"

    print(
        f"[VAE_V3 WARMUP] v3_ab=True | v3_c192={_V3_C192_OK}"
        + (f" ({c192_err})" if c192_err else "")
        + f" | v3_u8={_V3_U8_OK}"
        + (f" ({u8_err})" if u8_err else ""),
        flush=True,
    )
    return True


def patch_wan_vae_turbo_v3(
    vae: nn.Module,
    triton_wan_rmsnorm_ncdhw_fn,
    *,
    triton_wan_rmsnorm_c96_add_fn=None,
    enable_chunk0_conv2d: bool = True,
    enable_last_chunk_cache_skip: bool = True,
    enable_up2_c192_fusion: bool = True,
) -> dict[str, int]:
    """Layer VAE Turbo v3 optimizations cleanly atop patch_wan_vae_turbo + patch_wan_vae_turbo_v2."""
    counts = {
        "resblocks_v3": 0,
        "up2_c192_fused": 0,
        "decoder_v3": 0,
        "conv_in_v3": 0,
    }
    decoder = getattr(vae, "decoder", None)
    if decoder is None:
        return counts

    # 1. Patch generic WanResidualBlocks (mid_block, up0, up1) with V3-A (Chunk-0 Conv2d) + V3-B (last-chunk cache skip)
    def _patch_resblock_v3(rb: nn.Module) -> bool:
        if not (
            hasattr(rb, "norm1")
            and hasattr(rb, "norm2")
            and hasattr(rb.norm1, "_gamma_1d")
            and hasattr(rb.norm2, "_gamma_1d")
            and hasattr(rb, "conv1")
            and hasattr(rb, "conv2")
        ):
            return False

        def _rb_v3_fwd(self_b, x, feat_cache=None, feat_idx=[0]):
            h = self_b.conv_shortcut(x)
            skip_cache = enable_last_chunk_cache_skip and _IS_LAST_CHUNK.get()
            can_triton = (
                x.device.type == "npu"
                and x.dtype == torch.bfloat16
                and x.shape[0] == 1
                and x.shape[1] % 32 == 0
            )
            # --- conv1 ---
            c1_pt = getattr(self_b.conv1, "_w6_pt_l", 0)
            c1_hw = getattr(self_b.conv1, "_w6_hw_pad", None)
            if feat_cache is not None and c1_pt > 0 and c1_hw is not None:
                idx = feat_idx[0]
                prev = feat_cache[idx]
                if enable_chunk0_conv2d and _can_chunk0_conv2d(self_b.conv1, x, prev):
                    if can_triton:
                        xc = x if x.is_contiguous() else x.contiguous()
                        x1_in = triton_wan_rmsnorm_ncdhw_fn(xc, self_b.norm1._gamma_1d, self_b.norm1._scale_f, do_silu=True)
                    else:
                        x1_in = self_b.nonlinearity(self_b.norm1(x))
                    if not skip_cache:
                        feat_cache[idx] = x1_in.clone()
                    x = _run_chunk0_conv2d(self_b.conv1, x1_in)
                    del x1_in
                    feat_idx[0] += 1
                elif can_triton:
                    t_in = int(x.shape[2])
                    xc = x if x.is_contiguous() else x.contiguous()
                    x_pad = triton_wan_rmsnorm_ncdhw_fn(
                        xc, self_b.norm1._gamma_1d, self_b.norm1._scale_f,
                        do_silu=True, pad_t_left=c1_pt, cache_x=prev,
                    )
                    if not skip_cache:
                        feat_cache[idx] = (
                            x_pad[:, :, c1_pt:, :, :].clone()
                            if (prev is None and t_in < 2)
                            else x_pad[:, :, -2:, :, :].clone()
                        )
                    x = F.conv3d(
                        x_pad, self_b.conv1.weight, self_b.conv1.bias,
                        self_b.conv1.stride, c1_hw, self_b.conv1.dilation, self_b.conv1.groups,
                    )
                    del x_pad
                    feat_idx[0] += 1
                else:
                    x = self_b.nonlinearity(self_b.norm1(x))
                    if not skip_cache:
                        cache_x = x[:, :, -2:, :, :].clone()
                        if cache_x.shape[2] < 2 and prev is not None:
                            cache_x = torch.cat([prev[:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2)
                        feat_cache[idx] = cache_x
                    x = self_b.conv1(x, prev)
                    feat_idx[0] += 1
            else:
                x = triton_wan_rmsnorm_ncdhw_fn(x.contiguous(), self_b.norm1._gamma_1d, self_b.norm1._scale_f, do_silu=True) if can_triton else self_b.nonlinearity(self_b.norm1(x))
                x = self_b.conv1(x)

            # --- conv2 ---
            can_triton2 = (
                (not self_b.training)
                and x.device.type == "npu"
                and x.dtype == torch.bfloat16
                and x.shape[0] == 1
                and x.shape[1] % 32 == 0
            )
            c2_pt = getattr(self_b.conv2, "_w6_pt_l", 0)
            c2_hw = getattr(self_b.conv2, "_w6_hw_pad", None)
            if feat_cache is not None and c2_pt > 0 and c2_hw is not None:
                idx = feat_idx[0]
                prev = feat_cache[idx]
                if enable_chunk0_conv2d and _can_chunk0_conv2d(self_b.conv2, x, prev):
                    if can_triton2:
                        xc = x if x.is_contiguous() else x.contiguous()
                        x2_in = triton_wan_rmsnorm_ncdhw_fn(xc, self_b.norm2._gamma_1d, self_b.norm2._scale_f, do_silu=True)
                    else:
                        x2_in = self_b.nonlinearity(self_b.norm2(x))
                    if not skip_cache:
                        feat_cache[idx] = x2_in.clone()
                    x = _run_chunk0_conv2d(self_b.conv2, x2_in)
                    del x2_in
                    feat_idx[0] += 1
                elif can_triton2:
                    t_in = int(x.shape[2])
                    xc = x if x.is_contiguous() else x.contiguous()
                    x_pad = triton_wan_rmsnorm_ncdhw_fn(
                        xc, self_b.norm2._gamma_1d, self_b.norm2._scale_f,
                        do_silu=True, pad_t_left=c2_pt, cache_x=prev,
                    )
                    if not skip_cache:
                        feat_cache[idx] = (
                            x_pad[:, :, c2_pt:, :, :].clone()
                            if (prev is None and t_in < 2)
                            else x_pad[:, :, -2:, :, :].clone()
                        )
                    x = F.conv3d(
                        x_pad, self_b.conv2.weight, self_b.conv2.bias,
                        self_b.conv2.stride, c2_hw, self_b.conv2.dilation, self_b.conv2.groups,
                    )
                    del x_pad
                    feat_idx[0] += 1
                else:
                    x = self_b.nonlinearity(self_b.norm2(x))
                    x = self_b.dropout(x)
                    if not skip_cache:
                        cache_x = x[:, :, -2:, :, :].clone()
                        if cache_x.shape[2] < 2 and prev is not None:
                            cache_x = torch.cat([prev[:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2)
                        feat_cache[idx] = cache_x
                    x = self_b.conv2(x, prev)
                    feat_idx[0] += 1
            else:
                x = triton_wan_rmsnorm_ncdhw_fn(x.contiguous(), self_b.norm2._gamma_1d, self_b.norm2._scale_f, do_silu=True) if can_triton2 else self_b.nonlinearity(self_b.norm2(x))
                x = self_b.conv2(x)
            return x.add_(h)

        rb.forward = types.MethodType(_rb_v3_fwd, rb)
        return True

    # Patch mid_block + up_blocks[0..2] resnets
    if hasattr(decoder, "mid_block") and hasattr(decoder.mid_block, "resnets"):
        for rb in decoder.mid_block.resnets:
            if _patch_resblock_v3(rb):
                counts["resblocks_v3"] += 1

    up_blocks = getattr(decoder, "up_blocks", None)
    if up_blocks is not None and len(up_blocks) == 4:
        for ub_i in (0, 1, 2):
            for rb in getattr(up_blocks[ub_i], "resnets", []):
                if _patch_resblock_v3(rb):
                    counts["resblocks_v3"] += 1

        # 2. V3-C: Fuse up_blocks[2] (C=192) resnets[0]->resnets[1]->resnets[2] add + WanRMS_norm(C=192) + SiLU + pad!
        up2 = up_blocks[2]
        _use_c192_fuse = enable_up2_c192_fusion and _V3_C192_OK
        if (
            _use_c192_fuse
            and hasattr(up2, "resnets")
            and len(up2.resnets) == 3
            and all(
                hasattr(r.norm1, "_gamma_1d")
                and hasattr(r.norm2, "_gamma_1d")
                and getattr(r.conv1, "_w6_pt_l", 0) > 0
                and getattr(r.conv2, "_w6_pt_l", 0) > 0
                for r in up2.resnets
            )
            and isinstance(up2.resnets[1].conv_shortcut, nn.Identity)
            and isinstance(up2.resnets[2].conv_shortcut, nn.Identity)
        ):
            orig_up2_fwd = up2.forward

            def _run_conv_body(res, x_in, is_conv2, feat_cache, feat_idx, skip_cache):
                conv = res.conv2 if is_conv2 else res.conv1
                norm = res.norm2 if is_conv2 else res.norm1
                c_pt = conv._w6_pt_l
                c_hw = conv._w6_hw_pad
                idx = feat_idx[0]
                prev = feat_cache[idx]
                if enable_chunk0_conv2d and _can_chunk0_conv2d(conv, x_in, prev):
                    xc = x_in if x_in.is_contiguous() else x_in.contiguous()
                    act = triton_wan_rmsnorm_ncdhw_fn(xc, norm._gamma_1d, norm._scale_f, do_silu=True)
                    if not skip_cache:
                        feat_cache[idx] = act.clone()
                    out = _run_chunk0_conv2d(conv, act)
                    del act
                    feat_idx[0] += 1
                    return out
                t_in = int(x_in.shape[2])
                xc = x_in if x_in.is_contiguous() else x_in.contiguous()
                x_pad = triton_wan_rmsnorm_ncdhw_fn(
                    xc, norm._gamma_1d, norm._scale_f, do_silu=True, pad_t_left=c_pt, cache_x=prev
                )
                if not skip_cache:
                    feat_cache[idx] = (
                        x_pad[:, :, c_pt:, :, :].clone()
                        if (prev is None and t_in < 2)
                        else x_pad[:, :, -2:, :, :].clone()
                    )
                out = F.conv3d(
                    x_pad, conv.weight, conv.bias, conv.stride, c_hw, conv.dilation, conv.groups
                )
                del x_pad
                feat_idx[0] += 1
                return out

            def _run_c192_add_conv1(res, x_c2, h_prev, feat_cache, feat_idx, skip_cache):
                c1_pt = res.conv1._w6_pt_l
                c1_hw = res.conv1._w6_hw_pad
                idx = feat_idx[0]
                prev = feat_cache[idx]
                if enable_chunk0_conv2d and _can_chunk0_conv2d(res.conv1, x_c2, prev):
                    x_pad, h_next = triton_wan_rmsnorm_c192_add_ncdhw(
                        x_c2, h_prev, res.norm1._gamma_1d, res.norm1._scale_f,
                        do_silu=True, pad_t_left=0, cache_x=None, write_sum_in_place=True,
                    )
                    if not skip_cache:
                        feat_cache[idx] = x_pad.clone()
                    x1 = _run_chunk0_conv2d(res.conv1, x_pad)
                    del x_pad
                    feat_idx[0] += 1
                    return x1, h_next
                t_in = int(x_c2.shape[2])
                x_pad, h_next = triton_wan_rmsnorm_c192_add_ncdhw(
                    x_c2, h_prev, res.norm1._gamma_1d, res.norm1._scale_f,
                    do_silu=True, pad_t_left=c1_pt, cache_x=prev, write_sum_in_place=True,
                )
                if not skip_cache:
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

            _up2_upsamplers = list(getattr(up2, "upsamplers", None) or [])
            _up2_up_takes_fc = [
                "first_chunk" in inspect.signature(u.forward).parameters for u in _up2_upsamplers
            ]

            def _up2_v3_fwd(self_u, x, feat_cache=None, feat_idx=[0], first_chunk=False):
                if (
                    feat_cache is None
                    or x.dtype != torch.bfloat16
                    or x.shape[0] != 1
                    or x.shape[1] not in (192, 384)
                ):
                    return orig_up2_fwd(x, feat_cache=feat_cache, feat_idx=feat_idx, first_chunk=first_chunk)
                skip_cache = enable_last_chunk_cache_skip and _IS_LAST_CHUNK.get()
                r0, r1, r2 = self_u.resnets
                h0 = r0.conv_shortcut(x)
                x = _run_conv_body(r0, x, False, feat_cache, feat_idx, skip_cache)
                x = _run_conv_body(r0, x, True, feat_cache, feat_idx, skip_cache)
                # Ensure C=192 before fused C=192 add+norm
                if x.shape[1] == 192 and h0.shape[1] == 192:
                    x, h1 = _run_c192_add_conv1(r1, x, h0, feat_cache, feat_idx, skip_cache)
                    del h0
                    x = _run_conv_body(r1, x, True, feat_cache, feat_idx, skip_cache)
                    x, h2 = _run_c192_add_conv1(r2, x, h1, feat_cache, feat_idx, skip_cache)
                    del h1
                    x = _run_conv_body(r2, x, True, feat_cache, feat_idx, skip_cache)
                    x = x.add_(h2)
                    del h2
                else:
                    x = x.add_(h0)
                    del h0
                    x = r1(x, feat_cache=feat_cache, feat_idx=feat_idx)
                    x = r2(x, feat_cache=feat_cache, feat_idx=feat_idx)
                for up, takes_fc in zip(_up2_upsamplers, _up2_up_takes_fc):
                    if takes_fc:
                        x = up(x, feat_cache=feat_cache, feat_idx=feat_idx, first_chunk=first_chunk)
                    else:
                        x = up(x, feat_cache=feat_cache, feat_idx=feat_idx)
                return x

            up2.forward = types.MethodType(_up2_v3_fwd, up2)
            counts["up2_c192_fused"] = 1

        # 3. Upgrade decoder.forward (conv_in + up_blocks[3] C=96 + conv_out) with V3-A Chunk-0 Conv2d & V3-B last-chunk cache skip!
        up3 = up_blocks[3]
        if (
            triton_wan_rmsnorm_c96_add_fn is not None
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
            orig_dec_fwd = decoder.forward

            def _run_c96_conv2(res, x_conv1, feat_cache, feat_idx, skip_cache):
                c2_pt = res.conv2._w6_pt_l
                c2_hw = res.conv2._w6_hw_pad
                idx = feat_idx[0]
                prev = feat_cache[idx]
                if enable_chunk0_conv2d and _can_chunk0_conv2d(res.conv2, x_conv1, prev):
                    xc = x_conv1 if x_conv1.is_contiguous() else x_conv1.contiguous()
                    act = triton_wan_rmsnorm_ncdhw_fn(xc, res.norm2._gamma_1d, res.norm2._scale_f, do_silu=True)
                    if not skip_cache:
                        feat_cache[idx] = act.clone()
                    out = _run_chunk0_conv2d(res.conv2, act)
                    del act
                    feat_idx[0] += 1
                    return out
                t_in = int(x_conv1.shape[2])
                xc = x_conv1 if x_conv1.is_contiguous() else x_conv1.contiguous()
                x_pad = triton_wan_rmsnorm_ncdhw_fn(
                    xc, res.norm2._gamma_1d, res.norm2._scale_f, do_silu=True, pad_t_left=c2_pt, cache_x=prev
                )
                if not skip_cache:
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

            def _run_c96_add_conv1(res, x_conv2, h_prev, feat_cache, feat_idx, skip_cache):
                c1_pt = res.conv1._w6_pt_l
                c1_hw = res.conv1._w6_hw_pad
                idx = feat_idx[0]
                prev = feat_cache[idx]
                if enable_chunk0_conv2d and _can_chunk0_conv2d(res.conv1, x_conv2, prev):
                    x_pad, h_next = triton_wan_rmsnorm_c96_add_fn(
                        x_conv2, h_prev, res.norm1._gamma_1d, res.norm1._scale_f,
                        do_silu=True, pad_t_left=0, cache_x=None, write_sum_in_place=True,
                    )
                    if not skip_cache:
                        feat_cache[idx] = x_pad.clone()
                    x1 = _run_chunk0_conv2d(res.conv1, x_pad)
                    del x_pad
                    feat_idx[0] += 1
                    return x1, h_next
                t_in = int(x_conv2.shape[2])
                x_pad, h_next = triton_wan_rmsnorm_c96_add_fn(
                    x_conv2, h_prev, res.norm1._gamma_1d, res.norm1._scale_f,
                    do_silu=True, pad_t_left=c1_pt, cache_x=prev, write_sum_in_place=True,
                )
                if not skip_cache:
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

            def _decoder_v3_fwd(self_d, x, feat_cache=None, feat_idx=[0], first_chunk=False):
                if feat_cache is None or x.dtype != torch.bfloat16 or x.shape[0] != 1:
                    return orig_dec_fwd(x, feat_cache=feat_cache, feat_idx=feat_idx, first_chunk=first_chunk)
                skip_cache = enable_last_chunk_cache_skip and _IS_LAST_CHUNK.get()

                # conv_in with Chunk-0 Conv2d + last-chunk cache skip
                idx = feat_idx[0]
                prev_in = feat_cache[idx]
                if not skip_cache:
                    cache_x = x[:, :, -2:, :, :].clone()
                    if cache_x.shape[2] < 2 and prev_in is not None:
                        cache_x = torch.cat([prev_in[:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2)
                else:
                    cache_x = None
                if enable_chunk0_conv2d and _can_chunk0_conv2d(self_d.conv_in, x, prev_in):
                    x = _run_chunk0_conv2d(self_d.conv_in, x)
                else:
                    x = self_d.conv_in(x, prev_in)
                if not skip_cache:
                    feat_cache[idx] = cache_x
                feat_idx[0] += 1

                x = self_d.mid_block(x, feat_cache=feat_cache, feat_idx=feat_idx)
                for ub in self_d.up_blocks[:3]:
                    x = ub(x, feat_cache=feat_cache, feat_idx=feat_idx, first_chunk=first_chunk)

                # up_blocks[3] (C=96) + decoder head
                r0, r1, r2 = self_d.up_blocks[3].resnets
                h0 = r0.conv_shortcut(x)
                c1_pt = r0.conv1._w6_pt_l
                c1_hw = r0.conv1._w6_hw_pad
                idx0 = feat_idx[0]
                prev0 = feat_cache[idx0]
                t_in = int(x.shape[2])
                if enable_chunk0_conv2d and _can_chunk0_conv2d(r0.conv1, x, prev0):
                    xc = x if x.is_contiguous() else x.contiguous()
                    act0 = triton_wan_rmsnorm_ncdhw_fn(xc, r0.norm1._gamma_1d, r0.norm1._scale_f, do_silu=True)
                    if not skip_cache:
                        feat_cache[idx0] = act0.clone()
                    x = _run_chunk0_conv2d(r0.conv1, act0)
                    del act0
                    feat_idx[0] += 1
                else:
                    xc = x if x.is_contiguous() else x.contiguous()
                    x_pad0 = triton_wan_rmsnorm_ncdhw_fn(
                        xc, r0.norm1._gamma_1d, r0.norm1._scale_f, do_silu=True, pad_t_left=c1_pt, cache_x=prev0
                    )
                    if not skip_cache:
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
                x = _run_c96_conv2(r0, x, feat_cache, feat_idx, skip_cache)

                x, h1 = _run_c96_add_conv1(r1, x, h0, feat_cache, feat_idx, skip_cache)
                del h0
                x = _run_c96_conv2(r1, x, feat_cache, feat_idx, skip_cache)

                x, h2 = _run_c96_add_conv1(r2, x, h1, feat_cache, feat_idx, skip_cache)
                del h1
                x = _run_c96_conv2(r2, x, feat_cache, feat_idx, skip_cache)

                # resnet 2 -> decoder head fused (x + h2) + norm_out + SiLU + pad (WRITE_SUM=False!)
                co_pt = self_d.conv_out._w6_pt_l
                co_hw = self_d.conv_out._w6_hw_pad
                idx_h = feat_idx[0]
                prev_h = feat_cache[idx_h]
                if enable_chunk0_conv2d and _can_chunk0_conv2d(self_d.conv_out, x, prev_h):
                    x_pad_h, _ = triton_wan_rmsnorm_c96_add_fn(
                        x, h2, self_d.norm_out._gamma_1d, self_d.norm_out._scale_f,
                        do_silu=True, pad_t_left=0, cache_x=None, write_sum_in_place=False,
                    )
                    del x, h2
                    if not skip_cache:
                        feat_cache[idx_h] = x_pad_h.clone()
                    out = _run_chunk0_conv2d(self_d.conv_out, x_pad_h)
                    del x_pad_h
                    feat_idx[0] += 1
                    return out

                x_pad_h, _ = triton_wan_rmsnorm_c96_add_fn(
                    x, h2, self_d.norm_out._gamma_1d, self_d.norm_out._scale_f,
                    do_silu=True, pad_t_left=co_pt, cache_x=prev_h, write_sum_in_place=False,
                )
                del x, h2
                if not skip_cache:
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

            decoder.forward = types.MethodType(_decoder_v3_fwd, decoder)
            counts["decoder_v3"] = 1
            counts["conv_in_v3"] = 1

    return counts
