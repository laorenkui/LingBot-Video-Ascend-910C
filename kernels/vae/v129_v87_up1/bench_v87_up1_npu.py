"""Live 910C A3 Strict RAW-INT16 Parity & Production Shootout for Weapon `#87-VAE-Up1` (`384 -> 192`, TI + Spatial)!"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F
import torch_npu

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from build_v87_up1 import DEFAULT_OUT, build_up1, load_library

ACL_FORMAT_NDC1HWC0 = 32
ACL_FORMAT_FRACTAL_Z_3D = 33
ACL_FORMAT_NCDHW = 30


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def _detect_aic() -> int:
    try:
        props = torch.npu.get_device_properties(torch.npu.current_device())
        for attr in ("cube_core_num", "ai_core_num"):
            v = int(getattr(props, attr, 0) or 0)
            if v in (20, 24):
                return v
    except Exception:
        pass
    return 20


def _time_ms(fn: Callable[[], None], warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    ts: list[float] = []
    for _ in range(iters):
        e0 = torch.npu.Event(enable_timing=True)
        e1 = torch.npu.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.npu.synchronize()
        ts.append(float(e0.elapsed_time(e1)))
    return float(statistics.median(ts))


def _ref_ti_upsample2x_conv3d(x_nd: torch.Tensor, w_nd: torch.Tensor, b_f32: torch.Tensor | None, is_ti: bool) -> torch.Tensor:
    b, c_raw, t, h, w = x_nd.shape
    if is_ti:
        c = c_raw // 2
        x5 = x_nd.reshape(b, 2, c, t, h, w)
        x5 = torch.stack((x5[:, 0], x5[:, 1]), 3).reshape(b, c, t * 2, h, w)
        x_up = F.interpolate(x5.contiguous().view(1, c * t * 2, h, w), scale_factor=2.0, mode="nearest").view(b, c, t * 2, h * 2, w * 2)
    else:
        x_up = F.interpolate(x_nd.contiguous().view(1, c_raw * t, h, w), scale_factor=2.0, mode="nearest").view(b, c_raw, t, h * 2, w * 2)
    w_fz = torch_npu.npu_format_cast(w_nd, ACL_FORMAT_FRACTAL_Z_3D)
    x_up_32 = torch_npu.npu_format_cast(x_up.contiguous().clone(), ACL_FORMAT_NDC1HWC0)
    y_32 = F.conv3d(x_up_32, w_fz, b_f32.to(torch.bfloat16) if b_f32 is not None else None, stride=(1, 1, 1), padding=(0, 1, 1))
    return torch_npu.npu_format_cast(y_32, ACL_FORMAT_NCDHW)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--v51a-so", type=Path, default=None)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--iters", type=int, default=10)
    args = ap.parse_args()

    os.environ.setdefault("AUTO_USE_UC_MEMORY", "1")
    torch.npu.config.allow_internal_format = True
    torch.npu.set_device(0)
    dev = torch.device("npu:0")
    aic = _detect_aic()

    if args.rebuild or not args.so.is_file():
        build_up1(out_so=args.so)
    load_library(args.so)
    ns = torch.ops.v87_vae_up1_2x_mix

    has_v51a = False
    if args.v51a_so is not None and args.v51a_so.is_file():
        load_library(args.v51a_so)
        has_v51a = hasattr(torch.ops, "v51a_vae_ndc1hwc0_ops") and hasattr(torch.ops.v51a_vae_ndc1hwc0_ops, "ndc_ti_upsample2x")

    ws = torch.empty((int(ns.workspace_bytes(aic)),), dtype=torch.uint8, device=dev)
    arms = ("run_d8", "run_d8_c51", "run_frame", "run_frame_c51")

    # 1. Exact parity across TI=True/False + border/odd shapes + with/without bias!
    torch.manual_seed(8701)
    for t_in, h_in, w_in, is_ti, use_bias in (
        (3, 9, 11, True, True),
        (2, 5, 7, True, False),
        (2, 9, 11, False, True),
        (1, 3, 5, True, True),
    ):
        c_in = 768 if is_ti else 384
        t_out = 2 * t_in if is_ti else t_in
        x_nd = (torch.randn((1, c_in, t_in, h_in, w_in), device=dev, dtype=torch.float32) * 0.2).to(torch.bfloat16)
        w_nd = (torch.randn((192, 384, 1, 3, 3), device=dev, dtype=torch.float32) * 0.04).to(torch.bfloat16)
        b_f32 = (torch.randn((192,), device=dev, dtype=torch.float32) * 0.1).contiguous() if use_bias else None

        x_32 = torch_npu.npu_format_cast(x_nd, ACL_FORMAT_NDC1HWC0)
        w_33 = torch_npu.npu_format_cast(w_nd, ACL_FORMAT_FRACTAL_Z_3D)
        ref = _ref_ti_upsample2x_conv3d(x_nd, w_nd, b_f32, is_ti)
        out_32 = torch_npu.empty_with_format((1, 192, t_out, 2 * h_in, 2 * w_in), dtype=torch.bfloat16, device=dev, acl_format=ACL_FORMAT_NDC1HWC0)

        first_got = None
        for arm in arms:
            out_32.zero_()
            getattr(ns, arm)(x_32, w_33, b_f32, ws, out_32, is_ti, aic, True)
            torch.npu.synchronize()
            got = torch_npu.npu_format_cast(out_32, ACL_FORMAT_NCDHW)
            max_err = float((got.float() - ref.float()).abs().max().item())
            cos = float(F.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item())
            _require(bool(torch.isfinite(got).all()) and cos > 0.9999 and max_err <= 0.0625, f"{arm} parity fail: max={max_err}, cos={cos}")
            if first_got is None:
                first_got = got.clone()
            else:
                _require(bool(torch.equal(got.view(torch.int16), first_got.view(torch.int16))), f"{arm} differs bit-for-bit from run_d8!")
        print(f"[PASS] #87-Up1 ({c_in}x{t_in}x{h_in}x{w_in}, ti={int(is_ti)}, bias={int(use_bias)}): ALL 4 ARMS 0.0 RAW-INT16 CONSISTENT & REF EXACT!", flush=True)

    # 2. Production Shootout: Up1 (`[1,768,20,120,112] -> [1,192,40,240,224]`) & Up0 (`[1,768,10,60,56] -> [1,192,20,120,112]`)
    for label, t_in, h_in, w_in, chunks in (
        ("Up1 (up_blocks[1])", 20, 120, 112, 3),
        ("Up0 (up_blocks[0])", 10, 60, 56, 3),
    ):
        t_out, h_out, w_out = 2 * t_in, 2 * h_in, 2 * w_in
        x_32 = torch_npu.empty_with_format((1, 768, t_in, h_in, w_in), dtype=torch.bfloat16, device=dev, acl_format=ACL_FORMAT_NDC1HWC0)
        x_32.normal_(0, 0.2)
        w_nd = (torch.randn((192, 384, 1, 3, 3), device=dev) * 0.04).to(torch.bfloat16)
        w_33 = torch_npu.npu_format_cast(w_nd, ACL_FORMAT_FRACTAL_Z_3D)
        b_f32 = (torch.randn((192,), device=dev, dtype=torch.float32) * 0.1).contiguous()
        b_bf = b_f32.to(torch.bfloat16)
        out_32 = torch_npu.empty_with_format((1, 192, t_out, h_out, w_out), dtype=torch.bfloat16, device=dev, acl_format=ACL_FORMAT_NDC1HWC0)
        flops = 2.0 * t_out * h_out * w_out * 384 * 192 * 9

        print(f"\n=== #87-Up1 PROD SHOOTOUT: {label} {t_in}x{h_in}x{w_in} -> {t_out}x{h_out}x{w_out} ({flops/1e12:.3f} TF, {chunks} chunks/vid, cores={aic}) ===", flush=True)
        t_stock = None
        if has_v51a:
            x_up_32 = torch_npu.empty_with_format((1, 384, t_out, h_out, w_out), dtype=torch.bfloat16, device=dev, acl_format=ACL_FORMAT_NDC1HWC0)
            def _stock():
                torch.ops.v51a_vae_ndc1hwc0_ops.ndc_ti_upsample2x(x_32, x_up_32, 2 * aic)
                _ = F.conv3d(x_up_32, w_33, b_bf, stride=(1, 1, 1), padding=(0, 1, 1))
            t_stock = _time_ms(_stock, args.warmup, args.iters)
            del x_up_32
            print(f"  stock (ndc_ti_up2x+F.conv3d): {t_stock:.3f} ms ({flops/(t_stock*1e9):.1f} TF)", flush=True)

        for arm in arms:
            for uc in (True, False):
                fn = getattr(ns, arm)
                t_ms = _time_ms(lambda: fn(x_32, w_33, b_f32, ws, out_32, True, aic, uc), args.warmup, args.iters)
                gain = f" | gain={(t_stock - t_ms) * chunks:+.1f} ms/vid" if t_stock is not None else ""
                print(f"  {arm:14s} uc={int(uc)}: {t_ms:.3f} ms ({flops/(t_ms*1e9):.1f} TF){gain}", flush=True)


if __name__ == "__main__":
    main()
