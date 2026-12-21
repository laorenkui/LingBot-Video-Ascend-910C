"""Live 910C A3 Hardened Parity (STRICT 0.0 RAW-INT16 incl. dirty-L2 UC_OUT test!) & 4-Arm Shootout for `#75-R5`!"""
from __future__ import annotations

import argparse
import ctypes
import os
import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_npu

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from build_v75_r5 import DEFAULT_OUT, build_extension, load_library

ACL_FORMAT_NDC1HWC0 = 32
ACL_FORMAT_FRACTAL_Z_3D = 33
ACL_FORMAT_NCDHW = 30

ARMS = ("run_direct_d8", "run_direct_l1p_d8", "run_direct_l1p_frame", "run_direct_l1p_frame_uc")


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def _detect_cores() -> int:
    try:
        props = torch.npu.get_device_properties(torch.npu.current_device())
        for attr in ("cube_core_num", "ai_core_num"):
            v = int(getattr(props, attr, 0) or 0)
            if v in (20, 24):
                return v
    except Exception:
        pass
    return 0


def _empty_ndc(shape: tuple[int, ...], dev: torch.device) -> torch.Tensor:
    return torch_npu.empty_with_format(shape, dtype=torch.bfloat16, device=dev, acl_format=ACL_FORMAT_NDC1HWC0)


def _time(fn, *, iters: int) -> float:
    for _ in range(3):
        fn()
    torch.npu.synchronize()
    ts = []
    for _ in range(iters):
        e0, e1 = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.npu.synchronize()
        ts.append(float(e0.elapsed_time(e1)))
    return statistics.median(ts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--v51a-so", type=Path, default=None)
    ap.add_argument("--v75-r4-so", type=Path, default=None)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--iters", type=int, default=8)
    args = ap.parse_args()

    os.environ.setdefault("AUTO_USE_UC_MEMORY", "1")
    torch.npu.config.allow_internal_format = True
    torch.npu.set_device(0)
    dev = torch.device("npu:0")
    cores = _detect_cores()

    if args.rebuild or not args.so.is_file():
        build_extension(out_path=args.so)
    load_library(args.so)

    npu_lib = Path(torch_npu.__file__).resolve().parent / "lib" / "libtorch_npu.so"
    if npu_lib.is_file():
        ctypes.CDLL(str(npu_lib), mode=ctypes.RTLD_GLOBAL)

    has_v51a = False
    if args.v51a_so is not None and args.v51a_so.is_file():
        torch.ops.load_library(str(args.v51a_so.expanduser().resolve()))
        has_v51a = hasattr(torch.ops.v51a_vae_ndc1hwc0_ops, "ndc_upsample2x_crop")

    has_r4 = False
    if args.v75_r4_so is not None and args.v75_r4_so.is_file():
        torch.ops.load_library(str(args.v75_r4_so.expanduser().resolve()))
        has_r4 = hasattr(torch.ops.v75_r4_vae_up2_2x_mix, "run_wide_or_db")

    ws_bytes = int(torch.ops.v75_r5_vae_up2_2x_mix.workspace_bytes(cores))
    uc_off = int(torch.ops.v75_r5_vae_up2_2x_mix.uc_offset(0))
    print(f"[INFO] cores={cores} (0=auto-hw), ws_bytes={ws_bytes:,} B, AUTO_USE_UC_MEMORY={os.environ.get('AUTO_USE_UC_MEMORY')}, uc_offset={uc_off}", flush=True)
    ring_ws = torch.empty((ws_bytes,), dtype=torch.uint8, device=dev)

    torch.manual_seed(20261214)
    w_ncdhw = (torch.randn((96, 192, 1, 3, 3), dtype=torch.float32, device=dev) * 0.05).to(torch.bfloat16)
    w_fz3d = torch_npu.npu_format_cast(w_ncdhw.contiguous().clone(), ACL_FORMAT_FRACTAL_Z_3D)
    bias_bf = (torch.randn((96,), dtype=torch.float32, device=dev) * 0.02).to(torch.bfloat16)
    bias_f32 = bias_bf.float().contiguous()

    # P0-75-01 negative check: raw NCDHW weight MUST be rejected!
    x_tiny = torch_npu.npu_format_cast(torch.zeros((1, 192, 2, 8, 8), dtype=torch.bfloat16, device=dev), ACL_FORMAT_NDC1HWC0)
    o_tiny = _empty_ndc((1, 96, 2, 16, 16), dev)
    rejected = False
    try:
        torch.ops.v75_r5_vae_up2_2x_mix.run(x_tiny, None, w_ncdhw.contiguous(), bias_f32, ring_ws, o_tiny, 0, 8, cores)
    except RuntimeError:
        rejected = True
    _require(rejected, "P0-75-01 FAIL: raw NCDHW weight was NOT rejected!")
    print("[PASS] P0-75-01 Negative check: raw NCDHW weight strictly rejected!", flush=True)
    del x_tiny, o_tiny

    # STRICT 0.000000 RAW-INT16 parity across ALL 4 arms (including dirty-L2 fill_(1.25) -> UC_OUT overwrite!)
    for lbl, T, Hin, Win, c_ws, c_wc, use_add, use_bias in (
        ("small_crop0_nobias", 4, 20, 22, 0, 20, False, False),
        ("small_crop12_add_bias", 4, 20, 32, 12, 19, True, True),
        ("prod_r0_40x240x224_ws0", 40, 240, 224, 0, 212, False, True),
        ("prod_r1_40x240x224_ws12", 40, 240, 224, 12, 212, False, True),
    ):
        x_nc = (torch.randn((1, 192, T, Hin, Win), dtype=torch.float32, device=dev) * 0.25).to(torch.bfloat16)
        x_ndc = torch_npu.npu_format_cast(x_nc.contiguous().clone(), ACL_FORMAT_NDC1HWC0)
        h_nc = (torch.randn((1, 192, T, Hin, Win), dtype=torch.float32, device=dev) * 0.25).to(torch.bfloat16) if use_add else None
        h_ndc = torch_npu.npu_format_cast(h_nc.contiguous().clone(), ACL_FORMAT_NDC1HWC0) if h_nc is not None else None

        x_sum = (x_nc.float() + h_nc.float()).to(torch.bfloat16) if h_nc is not None else x_nc
        x_crop = x_sum[:, :, :, :, c_ws : c_ws + c_wc]
        x_up_nc = F.interpolate(
            x_crop.permute(0, 2, 1, 3, 4).reshape(T, 192, Hin, c_wc),
            scale_factor=(2.0, 2.0),
            mode="nearest",
        ).reshape(1, T, 192, 2 * Hin, 2 * c_wc).permute(0, 2, 1, 3, 4).contiguous()
        x_up_ndc = torch_npu.npu_format_cast(x_up_nc, ACL_FORMAT_NDC1HWC0)
        ref_ndc = F.conv3d(x_up_ndc, w_fz3d, (bias_bf if use_bias else None), stride=(1, 1, 1), padding=(0, 1, 1))
        ref_nc = torch_npu.npu_format_cast(ref_ndc, ACL_FORMAT_NCDHW)
        del x_up_nc, x_up_ndc, ref_ndc

        out_ndc = _empty_ndc((1, 96, T, 2 * Hin, 2 * c_wc), dev)
        for arm in ARMS:
            out_ndc.fill_(1.25)  # Intentionally dirties L2 cache lines right before Fixpipe (incl. UC_OUT)!
            getattr(torch.ops.v75_r5_vae_up2_2x_mix, arm)(
                x_ndc, h_ndc, w_fz3d, (bias_f32 if use_bias else None), ring_ws, out_ndc, c_ws, c_wc, cores
            )
            torch.npu.synchronize()
            got_nc = torch_npu.npu_format_cast(out_ndc, ACL_FORMAT_NCDHW)
            exact = bool(torch.equal(got_nc.view(torch.int16), ref_nc.view(torch.int16)))
            max_abs = float((got_nc.float() - ref_nc.float()).abs().max().item())
            _require(exact, f"PARITY FAIL {lbl} arm={arm}: exact={exact}, max_abs={max_abs}")
        print(f"[PASS] {lbl:26s} ALL 4/4 ARMS 0.000000 RAW-INT16 EXACT!", flush=True)
        del x_nc, x_ndc, h_nc, h_ndc, ref_nc, out_ndc

    # Real production Up2 shape shootout: T=40, Hin=240, Win=224, crop_ws=12, crop_wc=212 -> 40x480x424!
    T, Hin, Win, c_ws, c_wc = 40, 240, 224, 12, 212
    x_nc_b = (torch.randn((1, 192, T, Hin, Win), dtype=torch.float32, device=dev) * 0.25).to(torch.bfloat16)
    x_ndc = torch_npu.npu_format_cast(x_nc_b.contiguous(), ACL_FORMAT_NDC1HWC0)
    del x_nc_b
    out_ndc = _empty_ndc((1, 96, T, 2 * Hin, 2 * c_wc), dev)

    x_up_pre = _empty_ndc((1, 192, T, 2 * Hin, 2 * c_wc), dev)
    x_up_pre.zero_()
    conv_only_ms = _time(lambda: F.conv3d(x_up_pre, w_fz3d, bias_bf, stride=(1, 1, 1), padding=(0, 1, 1)), iters=args.iters)
    del x_up_pre
    torch.npu.empty_cache()

    prod_base_ms = None
    prod_base_peak = 0.0
    if has_v51a:
        vc = (cores or 20) * 2
        torch.npu.reset_peak_memory_stats(dev)

        def _run_prod_v51a():
            xu = _empty_ndc((1, 192, T, 2 * Hin, 2 * c_wc), dev)
            torch.ops.v51a_vae_ndc1hwc0_ops.ndc_upsample2x_crop(x_ndc, x_ndc, xu, c_ws, c_wc, False, vc)
            y = F.conv3d(xu, w_fz3d, bias_bf, stride=(1, 1, 1), padding=(0, 1, 1))
            del xu
            return y

        prod_base_ms = _time(_run_prod_v51a, iters=args.iters)
        prod_base_peak = torch.npu.max_memory_allocated(dev) / (1024.0 ** 3)
        torch.npu.empty_cache()

    r4_ms = None
    if has_r4:
        r4_ws = torch.empty((int(torch.ops.v75_r4_vae_up2_2x_mix.workspace_bytes(cores)),), dtype=torch.uint8, device=dev)
        r4_ms = _time(
            lambda: torch.ops.v75_r4_vae_up2_2x_mix.run_wide_or_db(
                x_ndc, None, w_fz3d, bias_f32, r4_ws, out_ndc, c_ws, c_wc, cores
            ),
            iters=args.iters,
        )
        del r4_ws

    flops = 40 * 480 * 424 * 192 * 96 * 9 * 2
    print(f"\n=== #75-R5 REAL PROD SHAPE (40x240x224 ws=12 wc=212 -> 40x480x424, cores={cores}, uc_off={uc_off}) ===", flush=True)
    print(f"  F.conv3d_only (no upsample)   : {conv_only_ms:7.3f} ms ({(flops/1e12)/(conv_only_ms/1e3):5.1f} TFLOPS)", flush=True)
    if prod_base_ms is not None:
        print(f"  REAL PROD (v51a_up2x + conv3d): {prod_base_ms:7.3f} ms (peak={prod_base_peak:.2f} GiB)", flush=True)
    if r4_ms is not None:
        print(f"  #75-R4 run_wide_or_db         : {r4_ms:7.3f} ms ({(flops/1e12)/(r4_ms/1e3):5.1f} TFLOPS)", flush=True)

    for arm in ARMS:
        fn = getattr(torch.ops.v75_r5_vae_up2_2x_mix, arm)
        torch.npu.reset_peak_memory_stats(dev)
        dt = _time(lambda _fn=fn: _fn(x_ndc, None, w_fz3d, bias_f32, ring_ws, out_ndc, c_ws, c_wc, cores), iters=args.iters)
        pk = torch.npu.max_memory_allocated(dev) / (1024.0 ** 3)
        tf = (flops / 1e12) / (dt / 1e3)
        extra = ""
        if r4_ms is not None:
            extra += f" | vs R4={(r4_ms - dt) * 3:+6.1f}ms/vid"
        if prod_base_ms is not None:
            extra += f" | vs PROD={(prod_base_ms - dt) * 3:+6.1f}ms/vid"
        print(
            f"  {arm:28s}: {dt:7.3f} ms ({tf:5.1f} TFLOPS, peak={pk:.2f} GiB) | "
            f"vs conv_only={(conv_only_ms - dt) * 3:+6.1f}ms/vid{extra}",
            flush=True,
        )


if __name__ == "__main__":
    main()
