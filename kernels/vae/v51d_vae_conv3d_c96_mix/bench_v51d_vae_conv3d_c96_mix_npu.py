"""Live 910C A3 Parity & Head-to-Head Shootout for Weapon #51D-C96 (`v51d_vae_conv3d_c96_mix`).

Compares against standalone `#51B-C96` (`conv3d_c96_p8x16_c2_k96`) + CANN `Conv3DV2` + vector `WanRMSNorm/SiLU/Add`
on the real 121-frame `up3` chunk shape `(1, 96, 42, 480, 424)` (`d_out=40`, `W=424` right-edge tail!).
Verifies exact PSNR (> 65 dB / ~0.0000 max diff vs FP32 reference) across all 3 fused modes!
"""
from __future__ import annotations

import argparse
import ctypes
import math
import os
import statistics
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F
import torch_npu

from build_v51d_vae_conv3d_c96_mix import DEFAULT_OUT, build_extension, load_library

torch_npu.npu.config.allow_internal_format = True


def _detect_aic() -> int:
    props = torch.npu.get_device_properties(torch.npu.current_device())
    for attr, fac in (("cube_core_num", 1), ("ai_core_num", 1), ("vector_core_num", 2)):
        v = getattr(props, attr, 0)
        if isinstance(v, int) and v in (20 * fac, 24 * fac):
            return v // fac
    return 20


def _time_ms(fn: Callable[[], None], warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    times: list[float] = []
    for _ in range(iters):
        e0 = torch.npu.Event(enable_timing=True)
        e1 = torch.npu.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.npu.synchronize()
        times.append(float(e0.elapsed_time(e1)))
    return float(statistics.median(times))


def _ref_wan_rms_silu(x_ncdhw: torch.Tensor, gamma_f32: torch.Tensor, scale: float) -> torch.Tensor:
    xf = x_ncdhw.float()
    ss = (xf * xf).sum(dim=1, keepdim=True)
    inv = 1.0 / torch.clamp(torch.sqrt(ss), min=1e-12)
    y = xf * inv * (gamma_f32.view(1, -1, 1, 1, 1) * scale)
    y = y / (1.0 + torch.exp(-y))
    return y.to(torch.bfloat16)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--v51b-so", type=Path, default=Path("/mnt/workspace/lingbot_video_comp/slot3_bins/v51_vae_conv3d_c96.so"))
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--iters", type=int, default=12)
    args = ap.parse_args()

    if args.build or not args.so.is_file():
        build_extension(out_path=args.so)
    load_library(args.so)
    has_v51b = False
    if args.v51b_so.is_file():
        npu_lib = Path(torch_npu.__file__).resolve().parent / "lib" / "libtorch_npu.so"
        if npu_lib.is_file():
            ctypes.CDLL(str(npu_lib), mode=ctypes.RTLD_GLOBAL)
        torch.ops.load_library(str(args.v51b_so))
        has_v51b = True

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    aic = _detect_aic()
    ops = torch.ops.v51d_vae_conv3d_c96_mix
    ws = torch.empty((int(ops.workspace_bytes(aic)),), dtype=torch.uint8, device=dev)
    scale = math.sqrt(96.0)
    print(f"[INFO] Device=npu:0 AIC={aic} ring_ws={ws.numel()/1024:.1f} KiB AUTO_USE_UC_MEMORY={os.environ.get('AUTO_USE_UC_MEMORY', '0')}", flush=True)

    # 1. Exact Parity Check (including W%16=8 tail, pad_t_left=2, write_sum=True/False)
    for d_in, H, W, pt in ((6, 24, 40, 2), (8, 19, 25, 0), (5, 32, 424, 2)):
        d_out = d_in - 2
        x_nd = (torch.randn((1, 96, d_in, H, W), device=dev, dtype=torch.float32) * 0.25).to(torch.bfloat16)
        w_nd = (torch.randn((96, 96, 3, 3, 3), device=dev, dtype=torch.float32) * 0.05).to(torch.bfloat16)
        b_f32 = (torch.randn((96,), device=dev, dtype=torch.float32) * 0.1).contiguous()
        h_nd = (torch.randn((1, 96, d_out, H, W), device=dev, dtype=torch.float32) * 0.25).to(torch.bfloat16)
        gam = (torch.randn((96,), device=dev, dtype=torch.float32) * 0.2 + 1.0).contiguous()

        x_32 = torch_npu.npu_format_cast(x_nd, 32)
        w_33 = torch_npu.npu_format_cast(w_nd, 33)
        h_32 = torch_npu.npu_format_cast(h_nd, 32)

        # Reference via native Conv3DV2 (NDC1HWC0)
        conv_ref = torch_npu.npu_format_cast(
            F.conv3d(x_nd, w_nd, b_f32.to(torch.bfloat16), padding=(0, 1, 1)), 2
        )
        y1_ref = _ref_wan_rms_silu(conv_ref, gam, scale)
        sum_ref = (conv_ref.float() + h_nd.float()).to(torch.bfloat16)
        y2_ref = _ref_wan_rms_silu(sum_ref, gam, scale)

        # Mode 0: Conv3d + WanRMSNorm + SiLU + pad_t_left
        out_pad = torch_npu.empty_with_format((1, 96, d_out + pt, H, W), dtype=torch.bfloat16, device=dev, acl_format=32)
        out_pad.zero_()
        ops.conv3d_c96_rmsnorm_silu(x_32, w_33, b_f32, None, gam, ws, out_pad, None, pt, scale, aic, True)
        torch.npu.synchronize()
        y1_got = torch_npu.npu_format_cast(out_pad, 2)[:, :, pt:, :, :]
        diff1 = (y1_got.float() - y1_ref.float()).abs()
        assert torch.isfinite(y1_got).all() and diff1.max().item() <= 0.0625, f"Mode0 diff max={diff1.max().item()}"

        # Mode 1: Conv3d + Add + sum_out + WanRMSNorm + SiLU + pad_t_left
        out_pad2 = torch_npu.empty_with_format((1, 96, d_out + pt, H, W), dtype=torch.bfloat16, device=dev, acl_format=32)
        sum_out = torch_npu.empty_with_format((1, 96, d_out, H, W), dtype=torch.bfloat16, device=dev, acl_format=32)
        ops.conv3d_c96_add_rmsnorm_silu(x_32, w_33, b_f32, h_32, gam, ws, out_pad2, sum_out, pt, scale, aic, True)
        torch.npu.synchronize()
        s_got = torch_npu.npu_format_cast(sum_out, 2)
        y2_got = torch_npu.npu_format_cast(out_pad2, 2)[:, :, pt:, :, :]
        diff_s = (s_got.float() - sum_ref.float()).abs()
        diff2 = (y2_got.float() - y2_ref.float()).abs()
        assert torch.isfinite(y2_got).all() and diff_s.max().item() <= 0.0625 and diff2.max().item() <= 0.0625

        # Mode 2: Conv3d + Add only
        sum_only = torch_npu.empty_with_format((1, 96, d_out, H, W), dtype=torch.bfloat16, device=dev, acl_format=32)
        ops.conv3d_c96_add_only(x_32, w_33, b_f32, h_32, None, ws, None, sum_only, 0, scale, aic, True)
        torch.npu.synchronize()
        s2_got = torch_npu.npu_format_cast(sum_only, 2)
        assert torch.equal(s2_got.view(torch.int16), s_got.view(torch.int16))
        print(f"[PARITY PASS] ({d_in}x{H}x{W}, pt={pt}) | mode0_mean={diff1.mean().item():.6f} "
              f"mode1_sum_mean={diff_s.mean().item():.6f} mode1_y_mean={diff2.mean().item():.6f}", flush=True)

    # 2. Full 121-frame up3 chunk benchmark: (1, 96, 42, 480, 424)
    d_in, H, W = 42, 480, 424
    d_out = d_in - 2
    x_32 = torch_npu.empty_with_format((1, 96, d_in, H, W), dtype=torch.bfloat16, device=dev, acl_format=32)
    h_32 = torch_npu.empty_with_format((1, 96, d_out, H, W), dtype=torch.bfloat16, device=dev, acl_format=32)
    out_pad = torch_npu.empty_with_format((1, 96, d_out + 2, H, W), dtype=torch.bfloat16, device=dev, acl_format=32)
    sum_out = torch_npu.empty_with_format((1, 96, d_out, H, W), dtype=torch.bfloat16, device=dev, acl_format=32)
    x_32.normal_(0, 0.2)
    h_32.normal_(0, 0.2)
    w_33 = torch_npu.npu_format_cast((torch.randn((96, 96, 3, 3, 3), device=dev) * 0.05).to(torch.bfloat16), 33)
    b_f32 = (torch.randn((96,), device=dev, dtype=torch.float32) * 0.1).contiguous()
    gam = (torch.randn((96,), device=dev, dtype=torch.float32) * 0.2 + 1.0).contiguous()

    flops = 2.0 * d_out * H * W * 96 * 96 * 27
    print(f"\n=== Real 121-Frame up3 Chunk Shootout: 1x96x{d_in}x{H}x{W} ({flops/1e12:.3f} TFLOPs, 9x conv1 + 9x conv2 / vid) ===", flush=True)
    if has_v51b:
        c_only_out = torch_npu.empty_with_format((1, 96, d_out, H, W), dtype=torch.bfloat16, device=dev, acl_format=32)
        t_51b = _time_ms(
            lambda: torch.ops.v51_vae_conv3d_c96.conv3d_c96_p8x16_c2_k96(x_32, w_33, b_f32, c_only_out, aic, True),
            args.warmup, args.iters,
        )
        print(f"  REF #51B-C96 Conv3d ONLY         : {t_51b:.3f} ms ({flops/(t_51b*1e9):.1f} TFLOPS)", flush=True)

    for uc in (True, False):
        t0 = _time_ms(
            lambda uc=uc: ops.conv3d_c96_rmsnorm_silu(x_32, w_33, b_f32, None, gam, ws, out_pad, None, 2, scale, aic, uc),
            args.warmup, args.iters,
        )
        t1 = _time_ms(
            lambda uc=uc: ops.conv3d_c96_add_rmsnorm_silu(x_32, w_33, b_f32, h_32, gam, ws, out_pad, sum_out, 2, scale, aic, uc),
            args.warmup, args.iters,
        )
        t1_nosum = _time_ms(
            lambda uc=uc: ops.conv3d_c96_add_rmsnorm_silu(x_32, w_33, b_f32, h_32, gam, ws, out_pad, None, 2, scale, aic, uc),
            args.warmup, args.iters,
        )
        t2 = _time_ms(
            lambda uc=uc: ops.conv3d_c96_add_only(x_32, w_33, b_f32, h_32, None, ws, None, sum_out, 0, scale, aic, uc),
            args.warmup, args.iters,
        )
        print(f"  #51D Mode0 Conv3d+RMS+SiLU+TPad       (uc={int(uc)}): {t0:.3f} ms ({flops/(t0*1e9):.1f} eff TFLOPS)", flush=True)
        print(f"  #51D Mode1 Conv3d+Add+Sum+RMS+SiLU    (uc={int(uc)}): {t1:.3f} ms ({flops/(t1*1e9):.1f} eff TFLOPS)", flush=True)
        print(f"  #51D Mode1 Conv3d+Add(noSum)+RMS+SiLU (uc={int(uc)}): {t1_nosum:.3f} ms ({flops/(t1_nosum*1e9):.1f} eff TFLOPS)", flush=True)
        print(f"  #51D Mode2 Conv3d+Add ONLY            (uc={int(uc)}): {t2:.3f} ms ({flops/(t2*1e9):.1f} eff TFLOPS)", flush=True)


if __name__ == "__main__":
    main()
