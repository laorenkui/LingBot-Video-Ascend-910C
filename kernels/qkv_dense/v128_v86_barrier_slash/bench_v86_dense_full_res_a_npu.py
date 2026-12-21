"""On-NPU Same-.so ABBA Benchmark + 0.000000 RAW-INT16 Parity Verification for Weapon #86 (`v86_dense_full_res_a`).

Benchmarks ALL 3 dense operators under production 30B shapes (ex1=24607, ex2=24735, ex3=24998, Q=16):
  1. OutP+Post1 (`[M, 1024] @ [1024, 2048]`): `outp_nz_ctrl` vs `outp_nz_resa` (with_rtr=True & False)
  2. ShDn+Post2 (`[M, 768]  @ [768,  2048]`): `shdn_nz_ctrl` vs `shdn_nz_resa` (has_next=True & False)
  3. OutProj_local (`[M, 1024] @ [1024, 2048]`): `outproj_local_fla_b2` vs `outproj_local_fla_b3`
Also projects exact 384-layer video savings (`384 * delta_ms`).
"""
from __future__ import annotations

import argparse
import ctypes
import statistics
from pathlib import Path

import torch
import torch_npu

HERE = Path(__file__).resolve().parent


def load_so(so_path: Path) -> None:
    npu_lib = Path(torch_npu.__file__).resolve().parent / "lib" / "libtorch_npu.so"
    if npu_lib.is_file():
        ctypes.CDLL(str(npu_lib), mode=ctypes.RTLD_GLOBAL)
    torch.ops.load_library(str(so_path))


def time_fn_ms(fn, warmup: int = 8, iters: int = 40) -> float:
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    ev0 = torch.npu.Event(enable_timing=True)
    ev1 = torch.npu.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    torch.npu.synchronize()
    return float(ev0.elapsed_time(ev1)) / float(iters)


def abba_ms(fn_a, fn_b, rounds: int = 4, warmup: int = 8, iters: int = 40) -> tuple[float, float]:
    ta: list[float] = []
    tb: list[float] = []
    for r in range(rounds):
        order = (0, 1, 1, 0) if (r % 2 == 0) else (1, 0, 0, 1)
        for pick in order:
            if pick == 0:
                ta.append(time_fn_ms(fn_a, warmup=warmup, iters=iters))
            else:
                tb.append(time_fn_ms(fn_b, warmup=warmup, iters=iters))
    return statistics.median(ta), statistics.median(tb)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", type=Path, default=HERE / "build" / "v86_dense_full_res_a.so")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--aic", type=int, default=0, help="0=auto detect HW AIC cores")
    ap.add_argument("--quantum", type=int, default=16)
    ap.add_argument("--shapes", type=str, default="24607,24735,24998")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--iters", type=int, default=40)
    args = ap.parse_args()

    torch.npu.config.allow_internal_format = True
    torch.npu.set_device(args.device)
    dev = torch.device(f"npu:{args.device}")
    load_so(args.so.resolve())
    ops = torch.ops.v86_dense_full_res_a

    aic = args.aic
    ws_bytes = int(ops.workspace_bytes(aic))
    ws = torch.empty((ws_bytes,), dtype=torch.uint8, device=dev)

    g = torch.Generator(device="cpu").manual_seed(8686)
    w_out_nz = torch_npu.npu_format_cast((torch.randn((1024, 2048), generator=g) * 0.05).to(torch.bfloat16).to(dev), 29)
    w_dn_nz = torch_npu.npu_format_cast((torch.randn((768, 2048), generator=g) * 0.05).to(torch.bfloat16).to(dev), 29)
    bias_f32 = (torch.randn((2048,), generator=g) * 0.05).to(torch.float32).to(dev)
    v_f32 = [((torch.randn((2048,), generator=g) * 0.25 + 1.0).to(torch.float32).to(dev)) for _ in range(5)]

    shapes = [int(x.strip()) for x in args.shapes.split(",") if x.strip()]
    for m_rows in shapes:
        print(f"\n=== Shape M={m_rows} (Q={args.quantum}, aic={aic}, ws={ws_bytes // 1048576} MiB) ===", flush=True)
        a1024 = (torch.randn((m_rows, 1024), generator=g) * 0.25).to(torch.bfloat16).to(dev)
        a768 = (torch.randn((m_rows, 768), generator=g) * 0.25).to(torch.bfloat16).to(dev)
        s1 = (torch.randn((m_rows, 2048), generator=g) * 0.25).to(torch.bfloat16).to(dev)
        s2 = (torch.randn((m_rows, 2048), generator=g) * 0.25).to(torch.bfloat16).to(dev)
        xl = (torch.randn((m_rows, 2048), generator=g) * 0.25).to(torch.bfloat16).to(dev)

        # 1. OutP+Post1 4-arm B0/B1/B2/B3 parity & ABBA (with_rtr=True is production hot path)
        xd0, ib0 = torch.empty_like(xl), torch.empty_like(xl)
        xd1, ib1 = torch.zeros_like(xl), torch.zeros_like(xl)
        rtr0 = torch.empty((m_rows, 2048), dtype=torch.float32, device=dev)
        rtr1 = torch.zeros_like(rtr0)
        ops.outp_nz_ctrl(a1024, w_out_nz, s1, xl, *v_f32, ws, xd0, ib0, rtr0, 1e-6, aic, args.quantum, False, False, True, True, False, True)
        torch.npu.synchronize()
        for arm_idx, arm_nm in enumerate(("cube", "aiv", "resa"), start=1):
            xd1.zero_(); ib1.zero_(); rtr1.zero_()
            getattr(ops, f"outp_nz_{arm_nm}")(a1024, w_out_nz, s1, xl, *v_f32, ws, xd1, ib1, rtr1, 1e-6, aic, args.quantum, False, False, True, True, False, True)
            torch.npu.synchronize()
            ok_outp = (
                torch.equal(xd0.view(torch.int16), xd1.view(torch.int16))
                and torch.equal(ib0.view(torch.int16), ib1.view(torch.int16))
                and torch.equal(rtr0.view(torch.int32), rtr1.view(torch.int32))
            )
            if not ok_outp:
                raise RuntimeError(f"OutP+Post1 B{arm_idx} ({arm_nm}) parity MISMATCH at M={m_rows}!")
        best_outp = 0.0
        for arm_idx, arm_nm in enumerate(("cube", "aiv", "resa"), start=1):
            fn_b = getattr(ops, f"outp_nz_{arm_nm}")
            t_c, t_x = abba_ms(
                lambda: ops.outp_nz_ctrl(a1024, w_out_nz, s1, xl, *v_f32, ws, xd0, ib0, rtr0, 1e-6, aic, args.quantum, False, False, True, True, False, True),
                lambda _fn=fn_b: _fn(a1024, w_out_nz, s1, xl, *v_f32, ws, xd1, ib1, rtr1, 1e-6, aic, args.quantum, False, False, True, True, False, True),
                rounds=args.rounds, iters=args.iters,
            )
            d_v = (t_c - t_x) * 384.0
            best_outp = max(best_outp, d_v)
            print(f"  [OutP+Post1 B{arm_idx}:{arm_nm:4s}] BIT-EXACT=OK | B0={t_c:.4f} ms | B{arm_idx}={t_x:.4f} ms | delta={t_c - t_x:+.4f} ms/L ({d_v:+.1f} ms/vid)", flush=True)
        d_outp = best_outp

        # 2. ShDn+Post2 4-arm B0/B1/B2/B3 parity (has_next=True & False) & ABBA (has_next=True is 47/48 layers)
        for hn in (True, False):
            xd0.zero_()
            ib_a = ib0 if hn else None
            ib_b = ib1 if hn else None
            if hn:
                ib0.zero_()
            ops.shdn_nz_ctrl(a768, w_dn_nz, s1, s2, xl, v_f32[0], v_f32[1], v_f32[2] if hn else None, v_f32[3] if hn else None, v_f32[4] if hn else None, ws, xd0, ib_a, 1e-6, aic, args.quantum, True, True, False)
            torch.npu.synchronize()
            for arm_idx, arm_nm in enumerate(("cube", "aiv", "resa"), start=1):
                xd1.zero_()
                if hn:
                    ib1.zero_()
                getattr(ops, f"shdn_nz_{arm_nm}")(a768, w_dn_nz, s1, s2, xl, v_f32[0], v_f32[1], v_f32[2] if hn else None, v_f32[3] if hn else None, v_f32[4] if hn else None, ws, xd1, ib_b, 1e-6, aic, args.quantum, True, True, False)
                torch.npu.synchronize()
                ok_shdn = torch.equal(xd0.view(torch.int16), xd1.view(torch.int16)) and (
                    (not hn) or torch.equal(ib0.view(torch.int16), ib1.view(torch.int16))
                )
                if not ok_shdn:
                    raise RuntimeError(f"ShDn+Post2 B{arm_idx} ({arm_nm}) parity MISMATCH at M={m_rows}, has_next={hn}!")
        best_shdn = 0.0
        for arm_idx, arm_nm in enumerate(("cube", "aiv", "resa"), start=1):
            fn_b = getattr(ops, f"shdn_nz_{arm_nm}")
            t_c, t_x = abba_ms(
                lambda: ops.shdn_nz_ctrl(a768, w_dn_nz, s1, s2, xl, v_f32[0], v_f32[1], v_f32[2], v_f32[3], v_f32[4], ws, xd0, ib0, 1e-6, aic, args.quantum, True, True, False),
                lambda _fn=fn_b: _fn(a768, w_dn_nz, s1, s2, xl, v_f32[0], v_f32[1], v_f32[2], v_f32[3], v_f32[4], ws, xd1, ib1, 1e-6, aic, args.quantum, True, True, False),
                rounds=args.rounds, iters=args.iters,
            )
            d_v = (t_c - t_x) * 384.0
            best_shdn = max(best_shdn, d_v)
            print(f"  [ShDn+Post2 B{arm_idx}:{arm_nm:4s}] BIT-EXACT=OK | B0={t_c:.4f} ms | B{arm_idx}={t_x:.4f} ms | delta={t_c - t_x:+.4f} ms/L ({d_v:+.1f} ms/vid)", flush=True)
        d_shdn = best_shdn

        # 3. OutProj_local b2 vs b3 parity & ABBA
        c0 = torch.empty_like(xl)
        c1 = torch.zeros_like(xl)
        ops.outproj_local_fla_b2(a1024, w_out_nz, bias_f32, c0, aic, args.quantum, False, True, False, False)
        ops.outproj_local_fla_b3(a1024, w_out_nz, bias_f32, c1, aic, args.quantum, False, True, False, False)
        torch.npu.synchronize()
        if not torch.equal(c0.view(torch.int16), c1.view(torch.int16)):
            raise RuntimeError(f"OutProj_local b2 vs b3 parity MISMATCH at M={m_rows}!")
        t_ol_b2, t_ol_b3 = abba_ms(
            lambda: ops.outproj_local_fla_b2(a1024, w_out_nz, bias_f32, c0, aic, args.quantum, False, True, False, False),
            lambda: ops.outproj_local_fla_b3(a1024, w_out_nz, bias_f32, c1, aic, args.quantum, False, True, False, False),
            rounds=args.rounds, iters=args.iters,
        )
        d_ol = (t_ol_b2 - t_ol_b3) * 384.0
        print(f"  [OutProj_local   ] BIT-EXACT=OK |   b2={t_ol_b2:.4f} ms |   b3={t_ol_b3:.4f} ms | delta={t_ol_b2 - t_ol_b3:+.4f} ms/L ({d_ol:+.1f} ms/vid)", flush=True)
        print(f"  ==> Combined projected 384-layer delta (OutP+ShDn+OL_best): {d_outp + d_shdn + max(0.0, d_ol):+.1f} ms/vid", flush=True)


if __name__ == "__main__":
    main()
