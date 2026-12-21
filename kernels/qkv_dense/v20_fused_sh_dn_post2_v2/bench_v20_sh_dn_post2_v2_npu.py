"""Live 910C A3 Parity + Zero-Drift ABBA Shootout: `v20_fused_sh_dn_post2` v1 vs v2 (`kChunk=4` + `FullLoadA` + `uc_inputs`)."""
from __future__ import annotations

import argparse
import ctypes
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_npu


def _load_so(p: Path) -> None:
    npu_lib = Path(torch_npu.__file__).resolve().parent / "lib" / "libtorch_npu.so"
    if npu_lib.is_file():
        ctypes.CDLL(str(npu_lib), mode=ctypes.RTLD_GLOBAL)
    torch.ops.load_library(str(p))


def _ref_shdn_post2(sh_act, w_cm, sub1, sub2, x_local, wp, gt, wn, sc, sh, eps, has_next):
    sh_out = F.linear(sh_act, w_cm)
    sub = (sub1.float() + sub2.float()) + sh_out.float()
    rstd1 = torch.rsqrt((sub * sub).mean(dim=-1, keepdim=True) + eps)
    x1 = (x_local.float() + sub * rstd1 * (wp * gt)).to(torch.bfloat16)
    if not has_next:
        return x1, None
    x1f = x1.float()
    rstd2 = torch.rsqrt((x1f * x1f).mean(dim=-1, keepdim=True) + eps)
    nxt = (x1f * rstd2 * (wn * sc) + sh).to(torch.bfloat16)
    return x1, nxt


def verify_parity(dev: torch.device, aic_cores: int) -> None:
    torch.manual_seed(20261213)
    w_cm = (torch.randn((2048, 768), device=dev, dtype=torch.bfloat16) * 0.04).contiguous()
    torch_npu.npu.config.allow_internal_format = True
    w_nz = torch_npu.npu_format_cast(w_cm.t().contiguous(), 29)
    wp = (0.9 + 0.2 * torch.rand((2048,), device=dev, dtype=torch.float32)).contiguous()
    gt = (0.5 * torch.randn((2048,), device=dev, dtype=torch.float32)).contiguous()
    wn = (0.9 + 0.2 * torch.rand((2048,), device=dev, dtype=torch.float32)).contiguous()
    sc = (1.0 + 0.3 * torch.randn((2048,), device=dev, dtype=torch.float32)).contiguous()
    sh = (0.2 * torch.randn((2048,), device=dev, dtype=torch.float32)).contiguous()
    ws = torch.empty((int(torch.ops.v20_fused_sh_dn_post2_v2.workspace_bytes(aic_cores)),), device=dev, dtype=torch.uint8)

    for m in (1, 2, 3, 4, 5, 63, 64, 65, 127, 128, 257, 24607):
        sh_act = (torch.randn((m, 768), device=dev, dtype=torch.bfloat16) * 0.25).contiguous()
        sub1 = (torch.randn((m, 2048), device=dev, dtype=torch.bfloat16) * 0.25).contiguous()
        sub2 = (torch.randn((m, 2048), device=dev, dtype=torch.bfloat16) * 0.25).contiguous()
        x_loc = (torch.randn((m, 2048), device=dev, dtype=torch.bfloat16) * 0.25).contiguous()
        for has_next in (True, False):
            ref_x, ref_in = _ref_shdn_post2(sh_act, w_cm, sub1, sub2, x_loc, wp, gt, wn, sc, sh, 1e-6, has_next)
            for tag, fn, w_use in (
                ("nz_po", torch.ops.v20_fused_sh_dn_post2_v2.run_nz_po, w_nz),
                ("nz_fla", torch.ops.v20_fused_sh_dn_post2_v2.run_nz_fla, w_nz),
                ("cm_po", torch.ops.v20_fused_sh_dn_post2_v2.run_cm_po, w_cm),
            ):
                xd = torch.empty_like(x_loc)
                ib = torch.empty_like(x_loc) if has_next else None
                fn(
                    sh_act, w_use, sub1, sub2, x_loc, wp, gt,
                    wn if has_next else None, sc if has_next else None, sh if has_next else None,
                    ws, xd, ib, 1e-6, aic_cores, True, True, False,
                )
                torch.npu.synchronize()
                cos_x = F.cosine_similarity(xd.float().flatten(), ref_x.float().flatten(), dim=0).item()
                assert cos_x > 0.99999, f"cos_x={cos_x} failed for {tag} m={m} next={has_next}"
                if has_next:
                    cos_in = F.cosine_similarity(ib.float().flatten(), ref_in.float().flatten(), dim=0).item()
                    assert cos_in > 0.99999, f"cos_in={cos_in} failed for {tag} m={m}"
                    if m == 24607:
                        print(f"[PARITY M=24607 {tag:6s}] cos_x={cos_x:.7f} cos_in={cos_in:.7f} PASS", flush=True)
    print("[PARITY] ALL 12 shapes x 3 variants x next={0,1}: 100% PASS!", flush=True)


def bench_abba(dev: torch.device, aic_cores: int, v1_so: Path | None, m: int = 24607, iters: int = 30, warmup: int = 8) -> None:
    torch.manual_seed(20261213)
    w_cm = (torch.randn((2048, 768), device=dev, dtype=torch.bfloat16) * 0.04).contiguous()
    torch_npu.npu.config.allow_internal_format = True
    w_nz = torch_npu.npu_format_cast(w_cm.t().contiguous(), 29)
    wp = (0.9 + 0.2 * torch.rand((2048,), device=dev, dtype=torch.float32)).contiguous()
    gt = (0.5 * torch.randn((2048,), device=dev, dtype=torch.float32)).contiguous()
    wn = (0.9 + 0.2 * torch.rand((2048,), device=dev, dtype=torch.float32)).contiguous()
    sc = (1.0 + 0.3 * torch.randn((2048,), device=dev, dtype=torch.float32)).contiguous()
    sh = (0.2 * torch.randn((2048,), device=dev, dtype=torch.float32)).contiguous()
    ws = torch.empty((int(torch.ops.v20_fused_sh_dn_post2_v2.workspace_bytes(aic_cores)),), device=dev, dtype=torch.uint8)
    sh_act = (torch.randn((m, 768), device=dev, dtype=torch.bfloat16) * 0.25).contiguous()
    sub1 = (torch.randn((m, 2048), device=dev, dtype=torch.bfloat16) * 0.25).contiguous()
    sub2 = (torch.randn((m, 2048), device=dev, dtype=torch.bfloat16) * 0.25).contiguous()
    x_loc = (torch.randn((m, 2048), device=dev, dtype=torch.bfloat16) * 0.25).contiguous()
    xd = torch.empty_like(x_loc)
    ib = torch.empty_like(x_loc)

    has_v1 = False
    if v1_so is not None and v1_so.is_file():
        _load_so(v1_so)
        has_v1 = hasattr(torch.ops, "v20_fused_sh_dn_post2") and hasattr(torch.ops.v20_fused_sh_dn_post2, "run_nz")

    def measure(fn) -> float:
        for _ in range(warmup):
            fn()
        torch.npu.synchronize()
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            fn()
            torch.npu.synchronize()
            ts.append((time.perf_counter() - t0) * 1e3)
        return statistics.median(ts)

    arms = []
    if has_v1:
        arms.append(("v1_nz_k2_ucin0", lambda: torch.ops.v20_fused_sh_dn_post2.run_nz(
            sh_act, w_nz, sub1, sub2, x_loc, wp, gt, wn, sc, sh, ws, xd, ib, 1e-6, aic_cores, True, False
        )))
    arms.extend([
        ("v2_nz_po_ucin0", lambda: torch.ops.v20_fused_sh_dn_post2_v2.run_nz_po(
            sh_act, w_nz, sub1, sub2, x_loc, wp, gt, wn, sc, sh, ws, xd, ib, 1e-6, aic_cores, False, True, False
        )),
        ("v2_nz_po_ucin1", lambda: torch.ops.v20_fused_sh_dn_post2_v2.run_nz_po(
            sh_act, w_nz, sub1, sub2, x_loc, wp, gt, wn, sc, sh, ws, xd, ib, 1e-6, aic_cores, True, True, False
        )),
        ("v2_nz_fla_ucin0", lambda: torch.ops.v20_fused_sh_dn_post2_v2.run_nz_fla(
            sh_act, w_nz, sub1, sub2, x_loc, wp, gt, wn, sc, sh, ws, xd, ib, 1e-6, aic_cores, False, True, False
        )),
        ("v2_nz_fla_ucin1", lambda: torch.ops.v20_fused_sh_dn_post2_v2.run_nz_fla(
            sh_act, w_nz, sub1, sub2, x_loc, wp, gt, wn, sc, sh, ws, xd, ib, 1e-6, aic_cores, True, True, False
        )),
        ("v2_cm_po_ucin1", lambda: torch.ops.v20_fused_sh_dn_post2_v2.run_cm_po(
            sh_act, w_cm, sub1, sub2, x_loc, wp, gt, wn, sc, sh, ws, xd, ib, 1e-6, aic_cores, True, True, False
        )),
        ("v2_L47_next0_fla", lambda: torch.ops.v20_fused_sh_dn_post2_v2.run_nz_fla(
            sh_act, w_nz, sub1, sub2, x_loc, wp, gt, None, None, None, ws, xd, None, 1e-6, aic_cores, True, True, False
        )),
    ])
    fwd = {nm: measure(fn) for nm, fn in arms}
    rev = {nm: measure(fn) for nm, fn in reversed(arms)}
    ref_nm = arms[0][0]
    ref_ms = 0.5 * (fwd[ref_nm] + rev[ref_nm])
    print(f"\n[PALINDROME ABBA M={m} aic={aic_cores}] ref ({ref_nm}) = {ref_ms:.4f} ms/L", flush=True)
    for nm, _ in arms:
        avg = 0.5 * (fwd[nm] + rev[nm])
        diff = ref_ms - avg
        print(f"  {nm:18s}: {avg:.4f} ms/L ({fwd[nm]:.4f}/{rev[nm]:.4f}) | delta={diff:+.4f} ms/L ({diff * 384.0:+.1f} ms/vid)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2-so", type=Path, required=True)
    ap.add_argument("--v1-so", type=Path, default=None)
    ap.add_argument("--aic", type=int, default=20)
    ap.add_argument("--m", type=int, default=24607)
    args = ap.parse_args()

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    _load_so(args.v2_so)
    verify_parity(dev, args.aic)
    bench_abba(dev, args.aic, args.v1_so, m=args.m)


if __name__ == "__main__":
    main()
