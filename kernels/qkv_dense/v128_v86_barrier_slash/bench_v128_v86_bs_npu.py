"""Same-.so 3-Shape ABBA Benchmark + 0.000000 RAW-INT16 Parity Gate for #128-V86-BarrierSlash."""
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


def abba_multi_ms(fns: dict[str, object], rounds: int = 3, warmup: int = 8, iters: int = 40) -> dict[str, float]:
    keys = list(fns.keys())
    hist = {k: [] for k in keys}
    for r in range(rounds):
        order = keys if (r % 2 == 0) else list(reversed(keys))
        for k in order:
            hist[k].append(time_fn_ms(fns[k], warmup=warmup, iters=iters))
    return {k: statistics.median(v) for k, v in hist.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", type=Path, default=HERE / "build" / "v86_dense_full_res_a.so")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--aic", type=int, default=0)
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

    g = torch.Generator(device="cpu").manual_seed(12886)
    w_out_nz = torch_npu.npu_format_cast((torch.randn((1024, 2048), generator=g) * 0.05).to(torch.bfloat16).to(dev), 29)
    w_dn_nz = torch_npu.npu_format_cast((torch.randn((768, 2048), generator=g) * 0.05).to(torch.bfloat16).to(dev), 29)
    bias_f32 = (torch.randn((2048,), generator=g) * 0.05).to(torch.float32).to(dev)
    v_f32 = [((torch.randn((2048,), generator=g) * 0.25 + 1.0).to(torch.float32).to(dev)) for _ in range(5)]

    outp_arms = ("resa", "bs", "bs_noaddr", "resa_noaddr")
    shdn_arms = ("resa", "bs", "bs_noaddr", "resa_noaddr")
    ol_arms = ("fla_b3", "fla_b3_noaddr")

    shapes = [int(x.strip()) for x in args.shapes.split(",") if x.strip()]
    for m_rows in shapes:
        print(f"\n=== [#128-V86-BarrierSlash M={m_rows} Q={args.quantum} aic={aic}] ===", flush=True)
        a1024 = (torch.randn((m_rows, 1024), generator=g) * 0.25).to(torch.bfloat16).to(dev)
        a768 = (torch.randn((m_rows, 768), generator=g) * 0.25).to(torch.bfloat16).to(dev)
        s1 = (torch.randn((m_rows, 2048), generator=g) * 0.25).to(torch.bfloat16).to(dev)
        s2 = (torch.randn((m_rows, 2048), generator=g) * 0.25).to(torch.bfloat16).to(dev)
        xl = (torch.randn((m_rows, 2048), generator=g) * 0.25).to(torch.bfloat16).to(dev)
        xd0, ib0 = torch.empty_like(xl), torch.empty_like(xl)
        xd1, ib1 = torch.zeros_like(xl), torch.zeros_like(xl)

        # Gate A + B: OutP+Post1 (production with_rtr=False AND with_rtr=True parity!)
        for with_rtr in (False, True):
            rtr0 = torch.empty((m_rows, 2048), dtype=torch.float32, device=dev) if with_rtr else None
            rtr1 = torch.zeros_like(rtr0) if with_rtr else None
            ops.outp_nz_resa(a1024, w_out_nz, s1, xl, *v_f32, ws, xd0, ib0, rtr0, 1e-6, aic, args.quantum, False, False, True, True, False, True)
            torch.npu.synchronize()
            for arm in outp_arms[1:]:
                xd1.zero_(); ib1.zero_()
                if rtr1 is not None:
                    rtr1.zero_()
                getattr(ops, f"outp_nz_{arm}")(a1024, w_out_nz, s1, xl, *v_f32, ws, xd1, ib1, rtr1, 1e-6, aic, args.quantum, False, False, True, True, False, True)
                torch.npu.synchronize()
                ok = torch.equal(xd0.view(torch.int16), xd1.view(torch.int16)) and torch.equal(ib0.view(torch.int16), ib1.view(torch.int16))
                if with_rtr:
                    ok = ok and torch.equal(rtr0.view(torch.int32), rtr1.view(torch.int32))
                if not ok:
                    raise RuntimeError(f"OutP {arm} parity MISMATCH at M={m_rows} with_rtr={with_rtr}")
        t_outp = abba_multi_ms(
            {arm: (lambda _fn=getattr(ops, f"outp_nz_{arm}"): _fn(a1024, w_out_nz, s1, xl, *v_f32, ws, xd1, ib1, None, 1e-6, aic, args.quantum, False, False, True, True, False, True)) for arm in outp_arms},
            rounds=args.rounds, iters=args.iters,
        )
        b0 = t_outp["resa"]
        for arm in outp_arms:
            print(f"  [OutP  {arm:12s}] BIT-EXACT | {t_outp[arm]:.4f} ms/L | d={(t_outp[arm] - b0) * 384:+6.1f} ms/vid", flush=True)

        # Gate A + B: ShDn+Post2 (has_next=True & False parity!)
        for hn in (True, False):
            ops.shdn_nz_resa(a768, w_dn_nz, s1, s2, xl, v_f32[0], v_f32[1], v_f32[2] if hn else None, v_f32[3] if hn else None, v_f32[4] if hn else None, ws, xd0, ib0 if hn else None, 1e-6, aic, args.quantum, True, True, False)
            torch.npu.synchronize()
            for arm in shdn_arms[1:]:
                xd1.zero_()
                if hn:
                    ib1.zero_()
                getattr(ops, f"shdn_nz_{arm}")(a768, w_dn_nz, s1, s2, xl, v_f32[0], v_f32[1], v_f32[2] if hn else None, v_f32[3] if hn else None, v_f32[4] if hn else None, ws, xd1, ib1 if hn else None, 1e-6, aic, args.quantum, True, True, False)
                torch.npu.synchronize()
                ok = torch.equal(xd0.view(torch.int16), xd1.view(torch.int16)) and ((not hn) or torch.equal(ib0.view(torch.int16), ib1.view(torch.int16)))
                if not ok:
                    raise RuntimeError(f"ShDn {arm} parity MISMATCH at M={m_rows} hn={hn}")
        t_shdn = abba_multi_ms(
            {arm: (lambda _fn=getattr(ops, f"shdn_nz_{arm}"): _fn(a768, w_dn_nz, s1, s2, xl, v_f32[0], v_f32[1], v_f32[2], v_f32[3], v_f32[4], ws, xd1, ib1, 1e-6, aic, args.quantum, True, True, False)) for arm in shdn_arms},
            rounds=args.rounds, iters=args.iters,
        )
        b1 = t_shdn["resa"]
        for arm in shdn_arms:
            print(f"  [ShDn  {arm:12s}] BIT-EXACT | {t_shdn[arm]:.4f} ms/L | d={(t_shdn[arm] - b1) * 384:+6.1f} ms/vid", flush=True)

        # Gate A + B: OutProj_local b3 vs b3_noaddr
        c0, c1 = torch.empty_like(xl), torch.zeros_like(xl)
        ops.outproj_local_fla_b3(a1024, w_out_nz, bias_f32, c0, aic, args.quantum, False, True, False, False)
        ops.outproj_local_fla_b3_noaddr(a1024, w_out_nz, bias_f32, c1, aic, args.quantum, False, True, False, False)
        torch.npu.synchronize()
        if not torch.equal(c0.view(torch.int16), c1.view(torch.int16)):
            raise RuntimeError(f"OutProj_local b3_noaddr parity MISMATCH at M={m_rows}")
        t_ol = abba_multi_ms(
            {arm: (lambda _fn=getattr(ops, f"outproj_local_{arm}"): _fn(a1024, w_out_nz, bias_f32, c1, aic, args.quantum, False, True, False, False)) for arm in ol_arms},
            rounds=args.rounds, iters=args.iters,
        )
        b2 = t_ol["fla_b3"]
        for arm in ol_arms:
            print(f"  [OL    {arm:12s}] BIT-EXACT | {t_ol[arm]:.4f} ms/L | d={(t_ol[arm] - b2) * 384:+6.1f} ms/vid", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
