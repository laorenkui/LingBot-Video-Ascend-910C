"""Live Ascend 910C A3 Parity & Direct ABBA Benchmark for `v20_fused_outproj_post1_v2.so`:
  1. Verifies exact parity of `run_nz_po`, `run_nz_fla`, and `run_cm_po` (with & without `router_f32`)
     against PyTorch `F.linear(peer_recv, w_out_peer) + Exact FP32 Post1` across 11 edge & production shapes.
  2. Runs palindrome ABBA at LingBot-30B `M = 24,607` comparing:
     - bare `F.linear`
     - v1 `v20_fused_outproj_post1.so` (if `--v1-so` provided or auto-found)
     - v2 `nz_po` / `nz_fla` / `cm_po` x granular UC combos (`uc_xl`, `uc_sub1`, `uc_peer`)!
"""
from __future__ import annotations

import argparse
import os
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_npu

from build_v20_fused_outproj_post1_v2 import DEFAULT_OUT, build_extension, load_library


def ref_outproj_post1(
    peer_recv: torch.Tensor,
    w_peer_nd: torch.Tensor,
    attn_sub1: torch.Tensor,
    x_local: torch.Tensor,
    w_post: torch.Tensor,
    gt_a: torch.Tensor,
    w_next: torch.Tensor,
    sc_m: torch.Tensor,
    sh_m: torch.Tensor,
    eps: float = 1e-6,
    want_rtr: bool = False,
):
    sub2 = F.linear(peer_recv, w_peer_nd)
    sub = attn_sub1.float() + sub2.float()
    rstd1 = torch.rsqrt((sub * sub).mean(dim=-1, keepdim=True) + eps)
    x1_bf = (x_local.float() + sub * rstd1 * (w_post * gt_a)).to(torch.bfloat16)
    x1f = x1_bf.float()
    rstd2 = torch.rsqrt((x1f * x1f).mean(dim=-1, keepdim=True) + eps)
    in_bf = (x1f * rstd2 * (w_next * sc_m) + sh_m).to(torch.bfloat16)
    rtr = in_bf.float() if want_rtr else None
    return x1_bf, in_bf, rtr


def bench_abba(fn_a, fn_b, warmup: int = 8, iters: int = 20) -> tuple[float, float, float]:
    def run_block(fn):
        for _ in range(warmup):
            fn()
        torch.npu.synchronize()
        ts = []
        for _ in range(iters):
            s = torch.npu.Event(enable_timing=True)
            e = torch.npu.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            torch.npu.synchronize()
            ts.append(s.elapsed_time(e))
        return statistics.median(ts)

    a0 = run_block(fn_a)
    b0 = run_block(fn_b)
    b1 = run_block(fn_b)
    a1 = run_block(fn_a)
    return 0.5 * (a0 + a1), 0.5 * (b0 + b1), a1 - a0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--v1-so", type=Path, default=None)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--device", type=int, default=0)
    args = ap.parse_args()

    os.environ.setdefault("AUTO_USE_UC_MEMORY", "1")
    if args.rebuild or not args.so.is_file():
        build_extension(out_path=args.so)
    load_library(args.so)

    has_v1 = False
    v1_cands = [args.v1_so] if args.v1_so else [
        Path("/tmp/v20_fused_outproj_post1/build/v20_fused_outproj_post1.so"),
        Path("native/v20_fused_outproj_post1.so"),
    ]
    for vc in v1_cands:
        if vc and vc.is_file():
            try:
                load_library(vc)
                has_v1 = hasattr(torch.ops, "v20_fused_outproj_post1")
                if has_v1:
                    print(f"[INFO] Loaded v1 baseline: {vc}", flush=True)
                    break
            except Exception as e:
                print(f"[WARN] Could not load v1 {vc}: {e}", flush=True)

    dev = torch.device(f"npu:{args.device}")
    torch.npu.set_device(dev)
    torch_npu.npu.config.allow_internal_format = True

    props = torch.npu.get_device_properties(dev)
    cores = getattr(props, "cube_core_num", 20)
    if cores not in (20, 24):
        cores = 20
    ws = torch.empty((int(torch.ops.v20_fused_outproj_post1_v2.workspace_bytes(cores)),), device=dev, dtype=torch.uint8)

    torch.manual_seed(20261213)
    w_cm = (torch.randn((2048, 1024), device="cpu", dtype=torch.float32) * 0.03).to(device=dev, dtype=torch.bfloat16)
    w_nz = torch_npu.npu_format_cast(w_cm.t().contiguous(), 29)
    w_lin_nz = torch_npu.npu_format_cast(w_cm.contiguous(), 29)
    w_post = (torch.ones((2048,), dtype=torch.float32) + 0.1 * torch.randn((2048,))).to(dev)
    gt_a = (torch.randn((2048,), dtype=torch.float32) * 0.5).to(dev)
    w_next = (torch.ones((2048,), dtype=torch.float32) + 0.1 * torch.randn((2048,))).to(dev)
    sc_m = (torch.ones((2048,), dtype=torch.float32) + 0.2 * torch.randn((2048,))).to(dev)
    sh_m = (torch.randn((2048,), dtype=torch.float32) * 0.2).to(dev)
    eps = 1e-6

    print(f"=== PARITY CHECK (cores={cores}, ws={ws.numel()/1048576:.1f} MiB) ===", flush=True)
    for m in (1, 2, 3, 4, 5, 63, 64, 65, 127, 128, 129, 257, 24607):
        pr = (torch.randn((m, 1024), device="cpu") * 0.5).to(device=dev, dtype=torch.bfloat16)
        s1 = (torch.randn((m, 2048), device="cpu") * 0.5).to(device=dev, dtype=torch.bfloat16)
        xl = (torch.randn((m, 2048), device="cpu") * 0.5).to(device=dev, dtype=torch.bfloat16)
        ref_x, ref_in, _ = ref_outproj_post1(pr, w_cm, s1, xl, w_post, gt_a, w_next, sc_m, sh_m, eps, want_rtr=True)

        for var, w_use in (("nz_po", w_nz), ("nz_fla", w_nz), ("cm_po", w_cm)):
            for want_rtr in (False, True):
                xd = torch.full((m, 2048), -33.0, device=dev, dtype=torch.bfloat16)
                ib = torch.full((m, 2048), -33.0, device=dev, dtype=torch.bfloat16)
                rb = torch.full((m, 2048), -33.0, device=dev, dtype=torch.float32) if want_rtr else None
                getattr(torch.ops.v20_fused_outproj_post1_v2, f"run_{var}")(
                    pr, w_use, s1, xl, w_post, gt_a, w_next, sc_m, sh_m, ws, xd, ib, rb,
                    eps, cores, False, False, True, True, False, True,
                )
                torch.npu.synchronize()
                cos_x = float(F.cosine_similarity(xd.float().flatten(), ref_x.float().flatten(), dim=0))
                cos_i = float(F.cosine_similarity(ib.float().flatten(), ref_in.float().flatten(), dim=0))
                max_x = float((xd.float() - ref_x.float()).abs().max())
                max_i = float((ib.float() - ref_in.float()).abs().max())
                assert cos_x >= 0.99999 and cos_i >= 0.99999, (m, var, want_rtr, cos_x, cos_i, max_x, max_i)
                if want_rtr:
                    assert torch.equal(rb, ib.float()), f"router_f32 not bit-exact match to in_buf.float() for m={m} {var}"
                if m in (1, 65, 24607) and not want_rtr:
                    print(
                        f"  M={m:5d} {var:6s}: cos_x={cos_x:.7f} max_x={max_x:.6f} | cos_in={cos_i:.7f} max_in={max_i:.6f}",
                        flush=True,
                    )

    print("=== ISOLATED ABBA (M=24607, LingBot-30B production) ===", flush=True)
    m = 24607
    pr = (torch.randn((m, 1024), device="cpu") * 0.5).to(device=dev, dtype=torch.bfloat16)
    s1 = (torch.randn((m, 2048), device="cpu") * 0.5).to(device=dev, dtype=torch.bfloat16)
    xl = (torch.randn((m, 2048), device="cpu") * 0.5).to(device=dev, dtype=torch.bfloat16)
    xd = torch.empty((m, 2048), device=dev, dtype=torch.bfloat16)
    ib = torch.empty((m, 2048), device=dev, dtype=torch.bfloat16)

    def fn_linear_only():
        return F.linear(pr, w_lin_nz)

    def fn_v1():
        torch.ops.v20_fused_outproj_post1.run_nz(
            pr, w_nz, s1, xl, w_post, gt_a, w_next, sc_m, sh_m, ws, xd, ib, None,
            eps, cores, True, False, True,
        )

    baseline_fn = fn_v1 if has_v1 else fn_linear_only
    base_name = "v1_nz" if has_v1 else "bare_F_linear"

    for label, var, w_use, ucp, ucs1, ucxl in (
        ("v2_nz_po_ucxl1",      "nz_po",  w_nz, False, False, True),
        ("v2_nz_po_ucall1",     "nz_po",  w_nz, True,  True,  True),
        ("v2_nz_po_ucin0",      "nz_po",  w_nz, False, False, False),
        ("v2_nz_fla_ucxl1",     "nz_fla", w_nz, False, False, True),
        ("v2_nz_fla_ucall1",    "nz_fla", w_nz, True,  True,  True),
        ("v2_cm_po_ucxl1",      "cm_po",  w_cm, False, False, True),
    ):
        def fn_v2(v=var, wu=w_use, up=ucp, us1=ucs1, uxl=ucxl):
            getattr(torch.ops.v20_fused_outproj_post1_v2, f"run_{v}")(
                pr, wu, s1, xl, w_post, gt_a, w_next, sc_m, sh_m, ws, xd, ib, None,
                eps, cores, up, us1, uxl, True, False, True,
            )

        t_a, t_b, drift = bench_abba(baseline_fn, fn_v2)
        print(
            f"  {label:18s}: {base_name}={t_a:.4f} ms | v2={t_b:.4f} ms | "
            f"delta={t_a - t_b:+.4f} ms/L ({(t_a - t_b)*384:+.1f} ms/vid) drift={drift:+.4f}",
            flush=True,
        )
    print("BENCH_V20_OUTP_POST1_V2_DONE", flush=True)


if __name__ == "__main__":
    main()
