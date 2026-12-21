"""Live 910C A3 Strict RAW-INT16 Parity (vs live `#51D-C192` & `#51D-C96`!) & Production Shootout for Weapon `#84-VAE`!"""
from __future__ import annotations

import argparse
import ctypes
import math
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

from build_v84_vae_vec6144 import DEFAULT_DIR, build_all, load_library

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
    return 0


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


def _ref_wan_rms_silu(x_nc: torch.Tensor, gamma_f32: torch.Tensor, scale: float) -> torch.Tensor:
    xf = x_nc.float()
    ss = (xf * xf).sum(dim=1, keepdim=True)
    inv = 1.0 / torch.clamp(torch.sqrt(ss), min=1e-12)
    y = xf * inv * (gamma_f32.view(1, -1, 1, 1, 1) * scale)
    y = y / (1.0 + torch.exp(-y))
    return y.to(torch.bfloat16)


def run_suite(
    *,
    tag: str,
    ch: int,
    prod_shape: tuple[int, int, int],
    calls_per_vid: int,
    v84_ns,
    v51d_ns,
    aic: int,
    dev: torch.device,
    warmup: int,
    iters: int,
) -> None:
    scale = math.sqrt(float(ch))
    ws84 = torch.empty((int(v84_ns.workspace_bytes(aic)),), dtype=torch.uint8, device=dev)
    ws51 = torch.empty((int(v51d_ns.workspace_bytes(aic)),), dtype=torch.uint8, device=dev) if v51d_ns is not None else None

    op_rms = getattr(v84_ns, f"conv3d_{tag}_rmsnorm_silu")
    op_add_rms = getattr(v84_ns, f"conv3d_{tag}_add_rmsnorm_silu")
    op_add = getattr(v84_ns, f"conv3d_{tag}_add_only")
    op_rms_c51 = getattr(v84_ns, f"conv3d_{tag}_rmsnorm_silu_ctrl51")
    op_add_rms_c51 = getattr(v84_ns, f"conv3d_{tag}_add_rmsnorm_silu_ctrl51")
    op_add_c51 = getattr(v84_ns, f"conv3d_{tag}_add_only_ctrl51")

    # 1. Exact Parity Check across Mode 0, Mode 1 (with & without sum_out), Mode 2 + strict RAW-INT16 vs #51D!
    torch.manual_seed(8400 + ch)
    for d_in, H, W, pt in ((6, 16, 20, 2), (5, 19, 25, 0), (5, 3, 24, 2)):
        d_out = d_in - 2
        x_nd = (torch.randn((1, ch, d_in, H, W), device=dev, dtype=torch.float32) * 0.2).to(torch.bfloat16)
        w_nd = (torch.randn((ch, ch, 3, 3, 3), device=dev, dtype=torch.float32) * 0.04).to(torch.bfloat16)
        b_f32 = (torch.randn((ch,), device=dev, dtype=torch.float32) * 0.1).contiguous()
        h_nd = (torch.randn((1, ch, d_out, H, W), device=dev, dtype=torch.float32) * 0.2).to(torch.bfloat16)
        gam = (torch.randn((ch,), device=dev, dtype=torch.float32) * 0.2 + 1.0).contiguous()

        x_32 = torch_npu.npu_format_cast(x_nd, ACL_FORMAT_NDC1HWC0)
        w_33 = torch_npu.npu_format_cast(w_nd, ACL_FORMAT_FRACTAL_Z_3D)
        h_32 = torch_npu.npu_format_cast(h_nd, ACL_FORMAT_NDC1HWC0)

        conv_ref = torch_npu.npu_format_cast(F.conv3d(x_nd, w_nd, b_f32.to(torch.bfloat16), padding=(0, 1, 1)), ACL_FORMAT_NCDHW)
        y1_ref = _ref_wan_rms_silu(conv_ref, gam, scale)
        sum_ref = (conv_ref.float() + h_nd.float()).to(torch.bfloat16)
        y2_ref = _ref_wan_rms_silu(sum_ref, gam, scale)

        for label, f_rms, f_add_rms, f_add in (
            ("base", op_rms, op_add_rms, op_add),
            ("ctrl51", op_rms_c51, op_add_rms_c51, op_add_c51),
        ):
            o0 = torch_npu.empty_with_format((1, ch, d_out + pt, H, W), dtype=torch.bfloat16, device=dev, acl_format=ACL_FORMAT_NDC1HWC0)
            o0.zero_()
            f_rms(x_32, w_33, b_f32, None, gam, ws84, o0, None, pt, scale, aic, True)
            torch.npu.synchronize()
            g0 = torch_npu.npu_format_cast(o0, ACL_FORMAT_NCDHW)[:, :, pt:, :, :]
            _require(bool(torch.isfinite(g0).all()) and float((g0.float() - y1_ref.float()).abs().max().item()) <= 0.0625, f"{tag}/{label} M0 fail")

            o1 = torch_npu.empty_with_format((1, ch, d_out + pt, H, W), dtype=torch.bfloat16, device=dev, acl_format=ACL_FORMAT_NDC1HWC0)
            s1 = torch_npu.empty_with_format((1, ch, d_out, H, W), dtype=torch.bfloat16, device=dev, acl_format=ACL_FORMAT_NDC1HWC0)
            c1 = torch_npu.empty_with_format((1, ch, min(2, d_out), H, W), dtype=torch.bfloat16, device=dev, acl_format=ACL_FORMAT_NDC1HWC0)
            o1.zero_()
            c1.zero_()
            f_add_rms(x_32, w_33, b_f32, h_32, gam, ws84, o1, s1, pt, scale, aic, True, c1, min(2, d_out))
            torch.npu.synchronize()
            g1 = torch_npu.npu_format_cast(o1, ACL_FORMAT_NCDHW)[:, :, pt:, :, :]
            gs1 = torch_npu.npu_format_cast(s1, ACL_FORMAT_NCDHW)
            gc1 = torch_npu.npu_format_cast(c1, ACL_FORMAT_NCDHW)
            _require(bool(torch.isfinite(g1).all()) and float((g1.float() - y2_ref.float()).abs().max().item()) <= 0.0625, f"{tag}/{label} M1 fail")
            _require(bool(torch.equal(gc1.view(torch.int16), g1[:, :, -min(2, d_out):, :, :].view(torch.int16))), f"{tag}/{label} cache_out mismatch!")

            s2 = torch_npu.empty_with_format((1, ch, d_out, H, W), dtype=torch.bfloat16, device=dev, acl_format=ACL_FORMAT_NDC1HWC0)
            f_add(x_32, w_33, b_f32, h_32, None, ws84, None, s2, 0, scale, aic, True)
            torch.npu.synchronize()
            gs2 = torch_npu.npu_format_cast(s2, ACL_FORMAT_NCDHW)
            _require(bool(torch.equal(gs2.view(torch.int16), gs1.view(torch.int16))), f"{tag}/{label} M2!=M1 sum")

            if v51d_ns is not None and ws51 is not None:
                ref51_o1 = torch_npu.empty_with_format((1, ch, d_out + pt, H, W), dtype=torch.bfloat16, device=dev, acl_format=ACL_FORMAT_NDC1HWC0)
                ref51_s1 = torch_npu.empty_with_format((1, ch, d_out, H, W), dtype=torch.bfloat16, device=dev, acl_format=ACL_FORMAT_NDC1HWC0)
                ref51_o1.zero_()
                getattr(v51d_ns, f"conv3d_{tag}_add_rmsnorm_silu")(x_32, w_33, b_f32, h_32, gam, ws51, ref51_o1, ref51_s1, pt, scale, aic, True)
                torch.npu.synchronize()
                r51_g1 = torch_npu.npu_format_cast(ref51_o1, ACL_FORMAT_NCDHW)[:, :, pt:, :, :]
                r51_s1 = torch_npu.npu_format_cast(ref51_s1, ACL_FORMAT_NCDHW)
                eq_y = bool(torch.equal(g1.view(torch.int16), r51_g1.view(torch.int16)))
                eq_s = bool(torch.equal(gs1.view(torch.int16), r51_s1.view(torch.int16)))
                _require(eq_y and eq_s, f"{tag}/{label} NOT BIT-EXACT vs #51D! eq_y={eq_y}, eq_s={eq_s}")

        print(f"[PASS] #84-{tag.upper()} ({d_in}x{H}x{W}, pt={pt}) base+ctrl51 ALL 3 MODES {'0.0 RAW-INT16 EXACT vs #51D' if v51d_ns is not None else 'REF OK'}!", flush=True)

    # 2. Real Production Shape Head-to-Head Shootout!
    d_in, H, W = prod_shape
    d_out = d_in - 2
    x_32 = torch_npu.empty_with_format((1, ch, d_in, H, W), dtype=torch.bfloat16, device=dev, acl_format=ACL_FORMAT_NDC1HWC0)
    h_32 = torch_npu.empty_with_format((1, ch, d_out, H, W), dtype=torch.bfloat16, device=dev, acl_format=ACL_FORMAT_NDC1HWC0)
    out_pad = torch_npu.empty_with_format((1, ch, d_out + 2, H, W), dtype=torch.bfloat16, device=dev, acl_format=ACL_FORMAT_NDC1HWC0)
    sum_out = torch_npu.empty_with_format((1, ch, d_out, H, W), dtype=torch.bfloat16, device=dev, acl_format=ACL_FORMAT_NDC1HWC0)
    cache_out = torch_npu.empty_with_format((1, ch, 2, H, W), dtype=torch.bfloat16, device=dev, acl_format=ACL_FORMAT_NDC1HWC0)
    x_32.normal_(0, 0.2)
    h_32.normal_(0, 0.2)
    w_nd = (torch.randn((ch, ch, 3, 3, 3), device=dev) * 0.04).to(torch.bfloat16)
    w_33 = torch_npu.npu_format_cast(w_nd, ACL_FORMAT_FRACTAL_Z_3D)
    b_f32 = (torch.randn((ch,), device=dev, dtype=torch.float32) * 0.1).contiguous()
    gam = (torch.randn((ch,), device=dev, dtype=torch.float32) * 0.2 + 1.0).contiguous()

    flops = 2.0 * d_out * H * W * ch * ch * 27
    print(f"\n=== #84-{tag.upper()} PROD SHOOTOUT: 1x{ch}x{d_in}x{H}x{W} ({flops/1e12:.3f} TFLOPs, {calls_per_vid} calls/vid, cores={aic}) ===", flush=True)
    for mode_name, op_suffix, use_h, use_g, use_o, use_s in (
        ("Mode0 RMS+SiLU", "rmsnorm_silu", False, True, True, False),
        ("Mode1 Add+Sum+RMS+SiLU", "add_rmsnorm_silu", True, True, True, True),
        ("Mode2 AddOnly", "add_only", True, False, False, True),
    ):
        t51 = None
        if v51d_ns is not None and ws51 is not None:
            fn51 = getattr(v51d_ns, f"conv3d_{tag}_{op_suffix}")
            t51 = _time_ms(
                lambda: fn51(x_32, w_33, b_f32, h_32 if use_h else None, gam if use_g else None, ws51, out_pad if use_o else None, sum_out if use_s else None, 2 if use_o else 0, scale, aic, True),
                warmup, iters,
            )
        fn84 = getattr(v84_ns, f"conv3d_{tag}_{op_suffix}")
        t84 = _time_ms(
            lambda: fn84(x_32, w_33, b_f32, h_32 if use_h else None, gam if use_g else None, ws84, out_pad if use_o else None, sum_out if use_s else None, 2 if use_o else 0, scale, aic, True),
            warmup, iters,
        )
        fn84_c = getattr(v84_ns, f"conv3d_{tag}_{op_suffix}_ctrl51")
        t84_c = _time_ms(
            lambda: fn84_c(x_32, w_33, b_f32, h_32 if use_h else None, gam if use_g else None, ws84, out_pad if use_o else None, sum_out if use_s else None, 2 if use_o else 0, scale, aic, True),
            warmup, iters,
        )
        t84_co = None
        if use_o:
            t84_co = _time_ms(
                lambda: fn84_c(x_32, w_33, b_f32, h_32 if use_h else None, gam if use_g else None, ws84, out_pad, sum_out if use_s else None, 2, scale, aic, True, cache_out, 2),
                warmup, iters,
            )
        co_str = f" | c51+co2={t84_co:.3f}ms" if t84_co is not None else ""
        d51 = f" | #51D={t51:.3f}ms | v84={(t51-t84)*calls_per_vid:+.1f}ms/vid | c51={(t51-t84_c)*calls_per_vid:+.1f}ms/vid" if t51 is not None else ""
        print(f"  {mode_name:24s}: v84={t84:.3f}ms ({flops/(t84*1e9):.1f} TF) | v84_c51={t84_c:.3f}ms ({flops/(t84_c*1e9):.1f} TF){co_str}{d51}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--v51d-c192-so", type=Path, default=None)
    ap.add_argument("--v51d-c96-so", type=Path, default=None)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--iters", type=int, default=10)
    args = ap.parse_args()

    os.environ.setdefault("AUTO_USE_UC_MEMORY", "1")
    torch.npu.config.allow_internal_format = True
    torch.npu.set_device(0)
    dev = torch.device("npu:0")
    aic = _detect_aic()

    c192_so = args.build_dir / "v84_vae_conv3d_c192_mix.so"
    c96_so = args.build_dir / "v84_vae_conv3d_c96_mix.so"
    if args.rebuild or not c192_so.is_file() or not c96_so.is_file():
        build_all(out_dir=args.build_dir)
    load_library(c192_so)
    load_library(c96_so)

    v51d_c192 = None
    if args.v51d_c192_so is not None and args.v51d_c192_so.is_file():
        load_library(args.v51d_c192_so)
        v51d_c192 = torch.ops.v51d_vae_conv3d_c192_mix

    v51d_c96 = None
    if args.v51d_c96_so is not None and args.v51d_c96_so.is_file():
        load_library(args.v51d_c96_so)
        v51d_c96 = torch.ops.v51d_vae_conv3d_c96_mix

    run_suite(tag="c192", ch=192, prod_shape=(42, 240, 212), calls_per_vid=18,
              v84_ns=torch.ops.v84_vae_conv3d_c192_mix, v51d_ns=v51d_c192,
              aic=aic, dev=dev, warmup=args.warmup, iters=args.iters)
    run_suite(tag="c96", ch=96, prod_shape=(42, 480, 424), calls_per_vid=18,
              v84_ns=torch.ops.v84_vae_conv3d_c96_mix, v51d_ns=v51d_c96,
              aic=aic, dev=dev, warmup=args.warmup, iters=args.iters)


if __name__ == "__main__":
    main()
