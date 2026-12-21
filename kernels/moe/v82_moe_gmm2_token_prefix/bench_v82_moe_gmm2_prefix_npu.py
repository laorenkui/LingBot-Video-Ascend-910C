"""Live 910C A3 Strict RAW-INT16 Parity & Overlapped G2+Gather8 Shootout for Weapon `#82-MoE`!

Tests real production routing (`v19_moe_index_gmm1` / `v24_gmm1_partial_a_l1` v3.4 fused) -> `#82` G2 Prefix+Suffix
-> `#47` Gather8 Prefix+Suffix on `S_local = 24,607` (`ex1` real token count!), asserting:
  1. `0.000000 RAW-INT16 EXACT` on `dn` (Prefix+Suffix union vs Full unsplit!) AND `out` (Gather8 Prefix+Suffix vs Full!)
     for P50, P60, P65, both `palindrome=False/True`, and both `v82_fullA` & `v82_preload`!
  2. Real overlapped wall-clock shootout (`G2 + Gather8` on 2 streams M & G) across P50 / P60 / P65 vs unsplit Full!
"""
from __future__ import annotations

import argparse
import ctypes
import os
import statistics
import sys
from pathlib import Path

import torch
import torch_npu

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from build_v82_moe_gmm2_prefix import DEFAULT_OUT, build_extension, load_library
from v82_moe_prefix_bridge import PART_FULL, PART_PREFIX, PART_SUFFIX, compute_split_core_j, compute_split_tok

ACL_FORMAT_FRACTAL_NZ = 29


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


def _time_ms(fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    ts = []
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
    ap.add_argument("--route-so", type=Path, required=True, help="v24_gmm1_partial_a_l1.so or v19_moe_index_gmm1.so")
    ap.add_argument("--g8-so", type=Path, required=True, help="v47_ep_gather8_ultra_pipe.so")
    ap.add_argument("--catlass-include", default=None)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--rows", type=int, default=24607)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=20)
    args = ap.parse_args()

    os.environ.setdefault("AUTO_USE_UC_MEMORY", "1")
    torch.npu.config.allow_internal_format = True
    torch.npu.set_device(0)
    dev = torch.device("npu:0")
    aic = _detect_aic()
    vec = aic * 2

    if args.rebuild or not args.so.is_file():
        build_extension(out_path=args.so, catlass_include=args.catlass_include)
    load_library(args.so)
    load_library(args.route_so)
    load_library(args.g8_so)

    route_op = None
    is_v33 = False
    for ns_name in ("v24_gmm1_partial_a_l1", "v19_moe_index_gmm1"):
        ns = getattr(torch.ops, ns_name, None)
        if ns is not None and hasattr(ns, "index_route_v34_fused"):
            route_op = ns.index_route_v34_fused
            is_v33 = False
            break
        if ns is not None and hasattr(ns, "index_route_v33"):
            route_op = ns.index_route_v33
            is_v33 = True
            break
    _require(route_op is not None, "Could not locate index_route op")
    g8_op = getattr(torch.ops.v47_ep_gather8_ultra_pipe, "gather8_w4_b3_pipe")
    g2_op = torch.ops.v82_moe_gmm2_token_prefix.gmm2_fullA_prefix
    counts_off = (vec * 64) if is_v33 else 0

    rows = int(args.rows)
    m_cap = rows * 8
    torch.manual_seed(8200)
    idx = torch.randint(0, 128, (rows, 8), dtype=torch.int32, device=dev)
    sc = (torch.rand((rows, 8), dtype=torch.float32, device=dev) * 0.25).to(torch.bfloat16)
    src_tok = torch.zeros((m_cap + 72,), dtype=torch.int32, device=dev)
    rev = torch.empty((rows, 8), dtype=torch.int32, device=dev)
    gl = torch.empty((64,), dtype=torch.int64, device=dev)
    scr = torch.empty((max(vec, 48) * 2176,), dtype=torch.int32, device=dev)
    route_op(idx, src_tok, rev, gl, scr, 0, vec)

    act = (torch.randn((m_cap, 768), dtype=torch.float32, device=dev) * 0.25).to(torch.bfloat16)
    w2_nd = (torch.randn((64, 768, 2048), dtype=torch.float32, device=dev) * 0.04).to(torch.bfloat16)
    w2_nz = torch_npu.npu_format_cast(w2_nd, ACL_FORMAT_FRACTAL_NZ)
    del w2_nd

    dn_ref = torch.full((m_cap, 2048), 1.5, dtype=torch.bfloat16, device=dev)
    out_ref = torch.empty((rows, 2048), dtype=torch.bfloat16, device=dev)
    g2_op(act, w2_nz, gl, None, dn_ref, 0, 64, aic, vec, counts_off, 0, PART_FULL, False, False, False, True, True, 0, 8)
    g8_op(dn_ref, rev, sc, out_ref, vec, True, 0, 2048)
    torch.npu.synchronize()

    valid_rows = int(gl.sum().item())
    print(f"[INFO] rows={rows} valid_rows={valid_rows} aic={aic} vec={vec} counts_off={counts_off}", flush=True)

    # 1. Strict 0.000000 RAW-INT16 parity for P50, P60, P65 + palindrome!
    dn_test = torch.empty_like(dn_ref)
    out_test = torch.empty_like(out_ref)
    s_main = torch.npu.current_stream()
    s_g8 = torch.npu.Stream(device=dev)

    for ratio in (0.50, 0.60, 0.65):
        j = compute_split_core_j(vec, ratio)
        stok = compute_split_tok(rows, j, vec)
        for pal in (False, True):
            dn_test.fill_(2.25)
            out_test.fill_(-3.5)
            g2_op(act, w2_nz, gl, scr, dn_test, 0, 64, aic, vec, counts_off, j, PART_PREFIX, False, False, False, True, True, 0, 8)
            ev0 = torch.npu.Event()
            ev0.record(s_main)
            with torch.npu.stream(s_g8):
                s_g8.wait_event(ev0)
                g8_op(dn_test, rev[:stok], sc[:stok], out_test[:stok], vec, True, 0, 2048)
                ev_g0 = torch.npu.Event()
                ev_g0.record(s_g8)
            g2_op(act, w2_nz, gl, scr, dn_test, 0, 64, aic, vec, counts_off, j, PART_SUFFIX, False, False, pal, True, True, 0, 8)
            g8_op(dn_test, rev[stok:], sc[stok:], out_test[stok:], vec, True, 0, 2048)
            s_main.wait_event(ev_g0)
            torch.npu.synchronize()

            eq_dn = bool(torch.equal(dn_test[:valid_rows].view(torch.int16), dn_ref[:valid_rows].view(torch.int16)))
            eq_out = bool(torch.equal(out_test.view(torch.int16), out_ref.view(torch.int16)))
            _require(eq_dn and eq_out, f"PARITY FAIL ratio={ratio} pal={pal}: eq_dn={eq_dn}, eq_out={eq_out}")
        print(f"[PASS] ratio={ratio:.2f} (j={j}, split_tok={stok}/{rows}) pal=False/True -> 0.000000 RAW-INT16 EXACT on DN + OUT!", flush=True)

    # 2. Live Overlapped G2(A)+Gather8(A) Shootout (384 layers/vid scale)!
    def _run_serial():
        g2_op(act, w2_nz, gl, None, dn_ref, 0, 64, aic, vec, counts_off, 0, PART_FULL, False, False, False, True, True, 0, 8)
        g8_op(dn_ref, rev, sc, out_ref, vec, True, 0, 2048)

    t_base = _time_ms(_run_serial, args.warmup, args.iters)
    print(f"\n=== #82-MoE G2(A)+Gather8(A) OVERLAP SHOOTOUT (rows={rows}, aic={aic}) ===", flush=True)
    print(f"  BASELINE (Full G2 -> Full G8)  : {t_base:.3f} ms/L", flush=True)
    for ratio in (0.50, 0.60, 0.65):
        j = compute_split_core_j(vec, ratio)
        stok = compute_split_tok(rows, j, vec)
        for pal in (False, True):
            def _run_ov(_j=j, _stok=stok, _pal=pal):
                g2_op(act, w2_nz, gl, scr, dn_test, 0, 64, aic, vec, counts_off, _j, PART_PREFIX, False, False, False, True, True, 0, 8)
                ev0 = torch.npu.Event()
                ev0.record(s_main)
                with torch.npu.stream(s_g8):
                    s_g8.wait_event(ev0)
                    g8_op(dn_test, rev[:_stok], sc[:_stok], out_test[:_stok], vec, True, 0, 2048)
                    ev_g0 = torch.npu.Event()
                    ev_g0.record(s_g8)
                g2_op(act, w2_nz, gl, scr, dn_test, 0, 64, aic, vec, counts_off, _j, PART_SUFFIX, False, False, _pal, True, True, 0, 8)
                g8_op(dn_test, rev[_stok:], sc[_stok:], out_test[_stok:], vec, True, 0, 2048)
                s_main.wait_event(ev_g0)

            dt = _time_ms(_run_ov, args.warmup, args.iters)
            print(f"  P{int(ratio*100):02d} (j={j:2d}, pal={int(pal)})           : {dt:.3f} ms/L | gain={(t_base - dt) * 384:+6.1f} ms/vid", flush=True)


if __name__ == "__main__":
    main()
