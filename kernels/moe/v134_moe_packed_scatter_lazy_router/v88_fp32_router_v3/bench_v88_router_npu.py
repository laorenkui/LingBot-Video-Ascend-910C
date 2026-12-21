"""Live 910C A3 Strict 0.0 RAW-BIT Parity (vs `#58`) & Production Shootout for Weapon `#88-Router`!"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
from pathlib import Path
from typing import Callable

import torch
import torch_npu

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from build_v88_router import DEFAULT_OUT, build_v88, load_library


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--v58-so", type=Path, default=None)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=40)
    args = ap.parse_args()

    os.environ.setdefault("AUTO_USE_UC_MEMORY", "1")
    torch.npu.set_device(0)
    dev = torch.device("npu:0")
    aic = _detect_aic()

    if args.rebuild or not args.so.is_file():
        build_v88(out_so=args.so)
    load_library(args.so)
    ns88 = torch.ops.v88_fp32_router_v3

    ns58 = None
    if args.v58_so is not None and args.v58_so.is_file():
        load_library(args.v58_so)
        ns58 = getattr(torch.ops, "v58_fp32_router_v2", None)

    arms = ("run_k128_ctrl", "run_k128_resb4", "run_k128_resb4_c51", "run_k64_resb12", "run_k64_resb12_c51")
    ws = torch.empty((int(ns88.workspace_bytes(aic)),), dtype=torch.uint8, device=dev)

    # 1. Exact 0.0 RAW-BIT parity across edge & production shapes!
    torch.manual_seed(8801)
    w_f32 = (torch.randn((128, 2048), device=dev, dtype=torch.float32) * 0.05).contiguous()
    b_f32 = (torch.randn((128,), device=dev, dtype=torch.float32) * 0.02).contiguous()
    scale = 2.5

    for n_rows in (1, 17, 128, 513, 24607, 24960):
        x = (torch.randn((n_rows, 2048), device=dev, dtype=torch.float32) * 0.25).to(torch.bfloat16).contiguous()
        idx_ctrl = torch.empty((n_rows, 8), dtype=torch.int32, device=dev)
        sc_ctrl = torch.empty((n_rows, 8), dtype=torch.bfloat16, device=dev)
        ns88.run_k128_ctrl(x, w_f32, b_f32, ws, idx_ctrl, sc_ctrl, scale, True, aic, True)
        torch.npu.synchronize()

        if ns58 is not None:
            idx58 = torch.empty_like(idx_ctrl)
            sc58 = torch.empty_like(sc_ctrl)
            ns58.run_k128_m16_reg64(x, w_f32, b_f32, ws, idx58, sc58, scale, True, aic, True)
            torch.npu.synchronize()
            _require(bool(torch.equal(idx_ctrl, idx58)) and bool(torch.equal(sc_ctrl.view(torch.int16), sc58.view(torch.int16))),
                     f"N={n_rows}: ctrl != #58!")

        for arm in arms[1:]:
            idx_g = torch.empty_like(idx_ctrl)
            sc_g = torch.empty_like(sc_ctrl)
            getattr(ns88, arm)(x, w_f32, b_f32, ws, idx_g, sc_g, scale, True, aic, True)
            torch.npu.synchronize()
            _require(bool(torch.equal(idx_g, idx_ctrl)) and bool(torch.equal(sc_g.view(torch.int16), sc_ctrl.view(torch.int16))),
                     f"N={n_rows}: {arm} != run_k128_ctrl!")
        print(f"[PASS] #88-Router N={n_rows}: ALL 5 ARMS 0.0 RAW-BIT EXACT{' vs #58' if ns58 is not None else ''}!", flush=True)

    # 2. Production Shootout @ N=24960 (and N=24607)
    for n_rows in (24960, 24607):
        x = (torch.randn((n_rows, 2048), device=dev, dtype=torch.float32) * 0.25).to(torch.bfloat16).contiguous()
        idx_o = torch.empty((n_rows, 8), dtype=torch.int32, device=dev)
        sc_o = torch.empty((n_rows, 8), dtype=torch.bfloat16, device=dev)
        flops = 2.0 * n_rows * 2048 * 128
        print(f"\n=== #88-Router PROD SHOOTOUT: N={n_rows} (aic={aic}, 384 layers/vid) ===", flush=True)
        t58 = None
        if ns58 is not None:
            t58 = _time_ms(lambda: ns58.run_k128_m16_reg64(x, w_f32, b_f32, ws, idx_o, sc_o, scale, True, aic, True), args.warmup, args.iters)
            print(f"  #58 run_k128_m16_reg64 : {t58:.4f} ms ({flops/(t58*1e9):.1f} TF)", flush=True)
        t_ctrl = _time_ms(lambda: ns88.run_k128_ctrl(x, w_f32, b_f32, ws, idx_o, sc_o, scale, True, aic, True), args.warmup, args.iters)
        print(f"  #88 run_k128_ctrl      : {t_ctrl:.4f} ms ({flops/(t_ctrl*1e9):.1f} TF)", flush=True)
        ref_t = t58 if t58 is not None else t_ctrl
        for arm in arms[1:]:
            fn = getattr(ns88, arm)
            tm = _time_ms(lambda: fn(x, w_f32, b_f32, ws, idx_o, sc_o, scale, True, aic, True), args.warmup, args.iters)
            print(f"  #88 {arm:19s}: {tm:.4f} ms ({flops/(tm*1e9):.1f} TF) | gain={(ref_t - tm)*384.0:+.1f} ms/vid", flush=True)


if __name__ == "__main__":
    main()
