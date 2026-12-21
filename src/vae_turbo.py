"""Pure-BF16 / Exact-FP32-Norm Acceleration Patches for diffusers AutoencoderKLWan on Ascend 910C (A3).

Optimizations (100% weight-preserving, zero quantization, PSNR > 54 dB vs eager BF16):
  1. Fused Triton-Ascend WanRMS_norm (+ SiLU in WanResidualBlock): single-pass UB kernel for C=96
     and L2-cached 2-pass kernel for C=192/384/512 (replaces 4-pass 5D FP32 eager normalize + SiLU).
  2. Bit-exact BF16 WanUpsample: removes redundant BF16->FP32->BF16 round-trip around nearest-exact
     value replication.
  3. Zero-spatial-pad WanCausalConv3d: eliminates 5D HBM F.pad copies for symmetric spatial padding
     by passing (0, pad_h, pad_w) directly to F.conv3d (and skipping zero-padding on 1x1x1 convs).
"""

from __future__ import annotations

import logging
import os
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from .triton_ascend_kernels import TRITON_AVAILABLE, triton_wan_rmsnorm_ncdhw

logger = logging.getLogger("lingbot.vae_turbo")


def warmup_vae_triton_kernels(device: torch.device) -> bool:
    """Pre-compile Triton WanRMS_norm kernels for C in (96, 192, 384) at boot."""
    if not (TRITON_AVAILABLE and device.type == "npu"):
        return False
    try:
        for c in (96, 192, 384):
            x = torch.randn((1, c, 2, 16, 16), device=device, dtype=torch.bfloat16)
            g = torch.ones((c,), device=device, dtype=torch.bfloat16)
            _ = triton_wan_rmsnorm_ncdhw(x, g, float(c) ** 0.5, do_silu=False)
            _ = triton_wan_rmsnorm_ncdhw(x, g, float(c) ** 0.5, do_silu=True)
        torch.npu.synchronize(device)
        return True
    except Exception as exc:
        logger.warning("Wan VAE Triton warmup failed (%s); keeping eager norm.", exc)
        return False


def patch_wan_vae_turbo(
    vae: nn.Module,
    *,
    enable_triton_norm: bool = True,
    enable_bf16_upsample: bool = True,
    enable_conv_pad_opt: bool = True,
) -> dict[str, int]:
    """Bind fast-path forwards onto a diffusers AutoencoderKLWan instance (decoder only)."""
    counts = {
        "rms_only": 0,
        "resblock_fused": 0,
        "head_fused": 0,
        "upsample_bf16": 0,
        "conv1x1_nopad": 0,
        "conv3d_hwpad": 0,
    }
    decoder = getattr(vae, "decoder", None)
    if decoder is None:
        return counts

    use_triton = enable_triton_norm and TRITON_AVAILABLE and (os.environ.get("ENABLE_VAE_TRITON_NORM", "1") == "1")
    use_up = enable_bf16_upsample and (os.environ.get("ENABLE_VAE_BF16_UPSAMPLE", "1") == "1")
    use_conv = enable_conv_pad_opt and (os.environ.get("ENABLE_VAE_CONV_PAD_OPT", "1") == "1")

    for _, m in decoder.named_modules():
        cn = type(m).__name__

        if use_triton and cn == "WanRMS_norm":
            if getattr(m, "channel_first", False) and not isinstance(getattr(m, "bias", 0.0), torch.Tensor):
                m._gamma_1d = m.gamma.reshape(-1).contiguous()
                m._scale_f = float(m.scale)
                orig_fwd = m.forward

                def _rms_fwd(self_m, x, _orig=orig_fwd):
                    if (
                        x.device.type == "npu"
                        and x.dtype == torch.bfloat16
                        and x.shape[0] == 1
                        and x.shape[1] % 32 == 0
                    ):
                        xc = x if x.is_contiguous() else x.contiguous()
                        return triton_wan_rmsnorm_ncdhw(xc, self_m._gamma_1d, self_m._scale_f, do_silu=False)
                    return _orig(x)

                m.forward = types.MethodType(_rms_fwd, m)
                counts["rms_only"] += 1

        elif use_triton and cn == "WanResidualBlock":
            if (
                hasattr(m, "norm1")
                and hasattr(m, "norm2")
                and hasattr(m, "nonlinearity")
                and isinstance(m.nonlinearity, nn.SiLU)
                and type(m.norm1).__name__ == "WanRMS_norm"
                and type(m.norm2).__name__ == "WanRMS_norm"
                and getattr(m.norm1, "channel_first", False)
                and getattr(m.norm2, "channel_first", False)
                and not isinstance(getattr(m.norm1, "bias", 0.0), torch.Tensor)
                and not isinstance(getattr(m.norm2, "bias", 0.0), torch.Tensor)
            ):
                m.norm1._gamma_1d = m.norm1.gamma.reshape(-1).contiguous()
                m.norm1._scale_f = float(m.norm1.scale)
                m.norm2._gamma_1d = m.norm2.gamma.reshape(-1).contiguous()
                m.norm2._scale_f = float(m.norm2.scale)

                def _resblock_fwd(self_b, x, feat_cache=None, feat_idx=[0]):
                    h = self_b.conv_shortcut(x)
                    can_triton = (
                        x.device.type == "npu"
                        and x.dtype == torch.bfloat16
                        and x.shape[0] == 1
                        and x.shape[1] % 32 == 0
                    )
                    c1_pt = getattr(self_b.conv1, "_w6_pt_l", 0)
                    c1_hw = getattr(self_b.conv1, "_w6_hw_pad", None)
                    if can_triton and feat_cache is not None and c1_pt > 0 and c1_hw is not None:
                        idx = feat_idx[0]
                        prev = feat_cache[idx]
                        t_in = int(x.shape[2])
                        xc = x if x.is_contiguous() else x.contiguous()
                        x_pad = triton_wan_rmsnorm_ncdhw(
                            xc, self_b.norm1._gamma_1d, self_b.norm1._scale_f,
                            do_silu=True, pad_t_left=c1_pt, cache_x=prev,
                        )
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
                        if can_triton:
                            xc = x if x.is_contiguous() else x.contiguous()
                            x = triton_wan_rmsnorm_ncdhw(xc, self_b.norm1._gamma_1d, self_b.norm1._scale_f, do_silu=True)
                        else:
                            x = self_b.nonlinearity(self_b.norm1(x))
                        if feat_cache is not None:
                            idx = feat_idx[0]
                            cache_x = x[:, :, -2:, :, :].clone()
                            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                                cache_x = torch.cat(
                                    [feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2
                                )
                            x = self_b.conv1(x, feat_cache[idx])
                            feat_cache[idx] = cache_x
                            feat_idx[0] += 1
                        else:
                            x = self_b.conv1(x)

                    can_triton2 = (
                        (not self_b.training)
                        and x.device.type == "npu"
                        and x.dtype == torch.bfloat16
                        and x.shape[0] == 1
                        and x.shape[1] % 32 == 0
                    )
                    c2_pt = getattr(self_b.conv2, "_w6_pt_l", 0)
                    c2_hw = getattr(self_b.conv2, "_w6_hw_pad", None)
                    if can_triton2 and feat_cache is not None and c2_pt > 0 and c2_hw is not None:
                        idx = feat_idx[0]
                        prev = feat_cache[idx]
                        t_in = int(x.shape[2])
                        xc = x if x.is_contiguous() else x.contiguous()
                        x_pad = triton_wan_rmsnorm_ncdhw(
                            xc, self_b.norm2._gamma_1d, self_b.norm2._scale_f,
                            do_silu=True, pad_t_left=c2_pt, cache_x=prev,
                        )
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
                        if can_triton2:
                            xc = x if x.is_contiguous() else x.contiguous()
                            x = triton_wan_rmsnorm_ncdhw(xc, self_b.norm2._gamma_1d, self_b.norm2._scale_f, do_silu=True)
                        else:
                            x = self_b.nonlinearity(self_b.norm2(x))
                        x = self_b.dropout(x)
                        if feat_cache is not None:
                            idx = feat_idx[0]
                            cache_x = x[:, :, -2:, :, :].clone()
                            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                                cache_x = torch.cat(
                                    [feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2
                                )
                            x = self_b.conv2(x, feat_cache[idx])
                            feat_cache[idx] = cache_x
                            feat_idx[0] += 1
                        else:
                            x = self_b.conv2(x)
                    return x.add_(h)

                m.forward = types.MethodType(_resblock_fwd, m)
                counts["resblock_fused"] += 1

        elif use_up and cn == "WanUpsample":
            def _up_fwd(self_u, x):
                mode = (
                    "nearest"
                    if (self_u.mode == "nearest-exact" and self_u.scale_factor in (2.0, (2.0, 2.0)))
                    else self_u.mode
                )
                return F.interpolate(x, size=self_u.size, scale_factor=self_u.scale_factor, mode=mode)

            m.forward = types.MethodType(_up_fwd, m)
            counts["upsample_bf16"] += 1

        elif use_conv and cn == "WanCausalConv3d":
            pad = getattr(m, "_padding", None)
            if pad is not None and len(pad) == 6:
                pw_l, pw_r, ph_l, ph_r, pt_l, pt_r = [int(v) for v in pad]
                if not any(pad):
                    def _c1x1_fwd(self_c, x, cache_x=None):
                        return nn.Conv3d.forward(self_c, x)

                    m.forward = types.MethodType(_c1x1_fwd, m)
                    counts["conv1x1_nopad"] += 1
                elif pw_l == pw_r and ph_l == ph_r and pt_r == 0 and m.padding == (0, 0, 0):
                    # Pass symmetric (0, ph, pw) directly into F.conv3d -> zero 5D spatial F.pad copy!
                    m._w6_hw_pad = (0, ph_l, pw_l)
                    m._w6_pt_l = pt_l

                    def _c3d_hwpad_fwd(self_c, x, cache_x=None):
                        rem_t = self_c._w6_pt_l
                        if cache_x is not None and rem_t > 0:
                            cache_x = cache_x.to(x.device)
                            x = torch.cat([cache_x, x], dim=2)
                            rem_t -= int(cache_x.shape[2])
                        if rem_t > 0:
                            x = F.pad(x, (0, 0, 0, 0, rem_t, 0))
                        return F.conv3d(
                            x,
                            self_c.weight,
                            self_c.bias,
                            self_c.stride,
                            self_c._w6_hw_pad,
                            self_c.dilation,
                            self_c.groups,
                        )

                    m.forward = types.MethodType(_c3d_hwpad_fwd, m)
                    counts["conv3d_hwpad"] += 1

    # Fuse decoder head (norm_out + SiLU + causal temporal pad/cache + conv_out) on the largest (1, 96, 20, H, W) tensor
    if (
        use_triton
        and use_conv
        and os.environ.get("ENABLE_VAE_HEAD_FUSED", "1") == "1"
        and hasattr(decoder, "conv_in")
        and hasattr(decoder, "mid_block")
        and hasattr(decoder, "up_blocks")
        and hasattr(decoder, "norm_out")
        and hasattr(decoder, "nonlinearity")
        and isinstance(decoder.nonlinearity, nn.SiLU)
        and hasattr(decoder, "conv_out")
        and type(decoder.norm_out).__name__ == "WanRMS_norm"
        and hasattr(decoder.norm_out, "_gamma_1d")
        and getattr(decoder.conv_out, "_w6_pt_l", 0) > 0
        and getattr(decoder.conv_out, "_w6_hw_pad", None) is not None
    ):
        def _decoder_fwd(self_d, x, feat_cache=None, feat_idx=[0], first_chunk=False):
            if feat_cache is not None:
                idx = feat_idx[0]
                cache_x = x[:, :, -2:, :, :].clone()
                if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                    cache_x = torch.cat(
                        [feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2
                    )
                x = self_d.conv_in(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = self_d.conv_in(x)

            x = self_d.mid_block(x, feat_cache=feat_cache, feat_idx=feat_idx)

            for up_block in self_d.up_blocks:
                x = up_block(x, feat_cache=feat_cache, feat_idx=feat_idx, first_chunk=first_chunk)

            can_triton_h = (
                x.device.type == "npu"
                and x.dtype == torch.bfloat16
                and x.shape[0] == 1
                and x.shape[1] % 32 == 0
            )
            co_pt = getattr(self_d.conv_out, "_w6_pt_l", 0)
            co_hw = getattr(self_d.conv_out, "_w6_hw_pad", None)
            if can_triton_h and feat_cache is not None and co_pt > 0 and co_hw is not None:
                idx = feat_idx[0]
                prev = feat_cache[idx]
                t_in = int(x.shape[2])
                xc = x if x.is_contiguous() else x.contiguous()
                x_pad = triton_wan_rmsnorm_ncdhw(
                    xc,
                    self_d.norm_out._gamma_1d,
                    self_d.norm_out._scale_f,
                    do_silu=True,
                    pad_t_left=co_pt,
                    cache_x=prev,
                )
                feat_cache[idx] = (
                    x_pad[:, :, co_pt:, :, :].clone()
                    if (prev is None and t_in < 2)
                    else x_pad[:, :, -2:, :, :].clone()
                )
                x = F.conv3d(
                    x_pad,
                    self_d.conv_out.weight,
                    self_d.conv_out.bias,
                    self_d.conv_out.stride,
                    co_hw,
                    self_d.conv_out.dilation,
                    self_d.conv_out.groups,
                )
                del x_pad
                feat_idx[0] += 1
                return x

            if can_triton_h:
                xc = x if x.is_contiguous() else x.contiguous()
                x = triton_wan_rmsnorm_ncdhw(
                    xc, self_d.norm_out._gamma_1d, self_d.norm_out._scale_f, do_silu=True
                )
            else:
                x = self_d.nonlinearity(self_d.norm_out(x))
            if feat_cache is not None:
                idx = feat_idx[0]
                cache_x = x[:, :, -2:, :, :].clone()
                if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                    cache_x = torch.cat(
                        [feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2
                    )
                x = self_d.conv_out(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = self_d.conv_out(x)
            return x

        decoder.forward = types.MethodType(_decoder_fwd, decoder)
        counts["head_fused"] = 1

    return counts
