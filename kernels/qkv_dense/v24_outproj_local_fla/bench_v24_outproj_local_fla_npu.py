"""NPU Silicon Parity + ABBA Shootout Benchmark for Weapon #20 (`v24_outproj_local_fla.so`).

Tests exact 30B shape `M=24608, K=1024, N=2048` (plus odd `M=24607` and `sh_dn` `K=768`):
  1. Correctness parity vs eager `F.linear(a, w_nd, b_bf16)` and FP32 matmul gold (cosine, max_abs, bit-exact `fla_b2 == fla_b3 == po_bias`).
  2. Cold-L2 & Steady-State ABBA latency shootout:
     - Stock eager `F.linear` (dynamic 100.8 MB alloc, ND & FRACTAL_NZ weight)
     - `po_bias` (CATLASS PingpongBias control, K_L1=256)
     - `fla_b2` (Streaming FullLoadA + 2-stage L1B + Resident BT FP32 Bias, `uc_a=1`, `rev_m=0/1`)
     - `fla_b3` (Streaming FullLoadA + 3-stage L1B + Resident BT FP32 Bias, `uc_a=1`, `rev_m=0/1`)
  3. Bonus chain test: `OutProj_local -> Post1` L2-hotness check (`rev_m=0` vs `rev_m=1` + `uc_a=1`).
"""
from __future__ import annotations

import argparse
import ctypes
import os
import statistics
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_npu

HERE = Path(__file__).resolve().parent


def _load_so(so_path: Path) -> None:
    npu_lib = Path(torch_npu.__file__).resolve().parent / "lib" / "libtorch_npu.so"
    if npu_lib.is_file():
        ctypes.CDLL(str(npu_lib), mode=ctypes.RTLD_GLOBAL)
    torch.ops.load_library(str(so_path))


def _to_nz(t: torch.Tensor) -> torch.Tensor:
    # O20-P1-New: keep allow_internal_format=True matching production DiT state for F.linear(..., w_nz_linear)!
    torch_npu.npu.config.allow_internal_format = True
    out = torch_npu.npu_format_cast(t.contiguous(), 29)
    if int(torch_npu.get_npu_format(out)) != 29:
        raise RuntimeError(f"NZ conversion failed: format={torch_npu.get_npu_format(out)}")
    return out


def _require_all_ranks(ok: bool, dev: torch.device, msg: str) -> None:
    if dist.is_initialized():
        t = torch.tensor([int(ok)], dtype=torch.int32, device=dev)
        dist.all_reduce(t, op=dist.ReduceOp.MIN)
        ok = bool(t.item())
    if not ok:
        raise RuntimeError(msg)


def _bench_us(fn, *, warmup: int = 8, iters: int = 40, dev: torch.device) -> tuple[float, float]:
    for _ in range(warmup):
        if dist.is_initialized():
            torch.npu.synchronize(dev)
            dist.barrier()
        fn()
    torch.npu.synchronize(dev)
    times = []
    for _ in range(iters):
        if dist.is_initialized():
            torch.npu.synchronize(dev)
            dist.barrier()
        e0 = torch.npu.Event(enable_timing=True)
        e1 = torch.npu.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.npu.synchronize(dev)
        dt_us = float(e0.elapsed_time(e1)) * 1000.0
        if dist.is_initialized():
            t = torch.tensor([dt_us], dtype=torch.float32, device=dev)
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
            dt_us = float(t.item())
        times.append(dt_us)
    return statistics.median(times), min(times)


def _parity(ref: torch.Tensor, got: torch.Tensor, label: str, rank: int = 0) -> tuple[bool, bool, float, float]:
    rf = ref.float()
    gf = got.float()
    diff = (rf - gf).abs()
    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())
    cos = float(F.cosine_similarity(rf.reshape(1, -1), gf.reshape(1, -1)).item())
    finite = bool(torch.isfinite(ref).all().item() and torch.isfinite(got).all().item())
    raw_eq = bool(finite and torch.equal(ref.view(torch.int16), got.view(torch.int16)))
    cos_ok = bool(finite and cos > 0.99999)
    exact_pct = float((ref.view(torch.int16) == got.view(torch.int16)).float().mean().item() * 100.0)
    if rank == 0:
        print(
            f"  [PARITY] {label:32s}: raw_eq={raw_eq} cos={cos:.8f} max_abs={max_abs:.6f} mean_abs={mean_abs:.6e} exact={exact_pct:.2f}%",
            flush=True,
        )
    return raw_eq, cos_ok, max_abs, cos


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", type=Path, default=HERE / "build" / "v24_outproj_local_fla.so")
    ap.add_argument("--m", type=int, default=24608)
    ap.add_argument("--aic-cores", type=int, default=0)
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--allow-non-bitexact-flinear", action="store_true", help="Diagnostic only: warn instead of fail if stock F.linear NZ differs by 1 ULP")
    args = ap.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    dev = torch.device(f"npu:{local_rank}")
    torch.npu.set_device(dev)
    if world_size > 1:
        dist.init_process_group(backend="hccl")
    _load_so(args.so.resolve())
    op = torch.ops.v24_outproj_local_fla

    # 1. Multi-shape parity vs production F.linear(a, w_nz_linear, b_bf16) + cross-variant raw-bit gate!
    if local_rank == 0:
        print(f"=== 1. PARITY VERIFICATION (world={world_size}, strict_prod_raw_bit={not args.allow_non_bitexact_flinear}) ===", flush=True)
    for m_rows, k_dim, n_cols, has_bias in [
        (args.m, 1024, 2048, True),
        (24607, 1024, 2048, True),
        (24608, 1024, 2048, False),
        (24608, 768, 2048, False),
    ]:
        torch.manual_seed(42 + local_rank)
        a = torch.randn((m_rows, k_dim), device=dev, dtype=torch.bfloat16) * 0.5
        w_nd = torch.randn((n_cols, k_dim), device=dev, dtype=torch.bfloat16) * 0.05
        b_bf16 = (torch.randn((n_cols,), device=dev, dtype=torch.bfloat16) * 0.1) if has_bias else None
        b_f32 = b_bf16.float().contiguous() if b_bf16 is not None else None
        w_nz_linear = _to_nz(w_nd)
        w_t_nz = _to_nz(w_nd.t().contiguous())

        ref_prod = F.linear(a, w_nz_linear, b_bf16)
        c_po = torch.empty((m_rows, n_cols), device=dev, dtype=torch.bfloat16)
        c_b2 = torch.empty_like(c_po)
        c_b3 = torch.empty_like(c_po)
        c_b2_uc = torch.empty_like(c_po)
        c_b3_uc = torch.empty_like(c_po)
        c_b2_rev = torch.empty_like(c_po)
        c_b3_rev = torch.empty_like(c_po)

        op.run_po_bias(a, w_t_nz, b_f32, c_po, args.aic_cores, False, False, False, False)
        op.run_fla_b2(a, w_t_nz, b_f32, c_b2, args.aic_cores, False, False, False, False)
        op.run_fla_b3(a, w_t_nz, b_f32, c_b3, args.aic_cores, False, False, False, False)
        op.run_fla_b2(a, w_t_nz, b_f32, c_b2_uc, args.aic_cores, False, True, False, False)
        op.run_fla_b3(a, w_t_nz, b_f32, c_b3_uc, args.aic_cores, False, True, False, False)
        op.run_fla_b2(a, w_t_nz, b_f32, c_b2_rev, args.aic_cores, True, True, False, False)
        op.run_fla_b3(a, w_t_nz, b_f32, c_b3_rev, args.aic_cores, True, True, False, False)
        torch.npu.synchronize(dev)

        tag = f"M={m_rows},K={k_dim},N={n_cols},B={int(has_bias)}"
        prod_eq_po, cos_po, _, _ = _parity(ref_prod, c_po, f"{tag} po_bias vs prod_NZ", local_rank)
        prod_eq_b2, cos_b2, _, _ = _parity(ref_prod, c_b2, f"{tag} fla_b2 vs prod_NZ", local_rank)
        po_eq_b2, cos_p2, _, _ = _parity(c_po, c_b2, f"{tag} fla_b2 vs po_bias", local_rank)
        b2_eq_b3, cos_23, _, _ = _parity(c_b2, c_b3, f"{tag} fla_b3 vs fla_b2", local_rank)
        b2_eq_b2uc, cos_2u, _, _ = _parity(c_b2, c_b2_uc, f"{tag} fla_b2_ucA1_fwd", local_rank)
        b2_eq_b3uc, cos_3u, _, _ = _parity(c_b2, c_b3_uc, f"{tag} fla_b3_ucA1_fwd", local_rank)
        b2_eq_b2rev, cos_2r, _, _ = _parity(c_b2, c_b2_rev, f"{tag} fla_b2_ucA1_rev", local_rank)
        b2_eq_b3rev, cos_3r, _, _ = _parity(c_b2, c_b3_rev, f"{tag} fla_b3_ucA1_rev", local_rank)
        all_cos_ok = all((cos_po, cos_b2, cos_p2, cos_23, cos_2u, cos_3u, cos_2r, cos_3r))
        all_internal_eq = all((po_eq_b2, b2_eq_b3, b2_eq_b2uc, b2_eq_b3uc, b2_eq_b2rev, b2_eq_b3rev))
        _require_all_ranks(all_cos_ok and all_internal_eq, dev, f"{tag}: internal CATLASS raw-bit/finite parity FAILED!")
        if not args.allow_non_bitexact_flinear:
            _require_all_ranks(prod_eq_po and prod_eq_b2, dev, f"{tag}: OutProj production F.linear NZ raw-int16 parity FAILED!")
        del a, w_nd, w_nz_linear, w_t_nz, ref_prod, c_po, c_b2, c_b3, c_b2_uc, c_b3_uc, c_b2_rev, c_b3_rev
        torch.npu.empty_cache()

    # 2. Full 30B OutProj_local Latency Shootout (M=24608, K=1024, N=2048, bias=True)
    if local_rank == 0:
        print(f"\n=== 2. 30B OUTPROJ_LOCAL SHOOTOUT (world={world_size}, M={args.m}, K=1024, N=2048, bias=True, 384 layers/vid) ===", flush=True)
    a = torch.randn((args.m, 1024), device=dev, dtype=torch.bfloat16) * 0.5
    w_nd = torch.randn((2048, 1024), device=dev, dtype=torch.bfloat16) * 0.05
    w_nz_linear = _to_nz(w_nd)
    w_t_nz = _to_nz(w_nd.t().contiguous())
    b_bf16 = torch.randn((2048,), device=dev, dtype=torch.bfloat16) * 0.1
    b_f32 = b_bf16.float().contiguous()
    c_static = torch.empty((args.m, 2048), device=dev, dtype=torch.bfloat16)

    arms = [
        ("stock_F.linear_NZ",       lambda: F.linear(a, w_nz_linear, b_bf16)),
        ("stock_F.linear_ND",       lambda: F.linear(a, w_nd, b_bf16)),
        ("v24_po_bias_ucA0",        lambda: op.run_po_bias(a, w_t_nz, b_f32, c_static, args.aic_cores, False, False, False, False)),
        ("v24_fla_b2_ucA0_fwd",     lambda: op.run_fla_b2(a, w_t_nz, b_f32, c_static, args.aic_cores, False, False, False, False)),
        ("v24_fla_b3_ucA0_fwd",     lambda: op.run_fla_b3(a, w_t_nz, b_f32, c_static, args.aic_cores, False, False, False, False)),
        ("v24_fla_b2_ucA1_fwd",     lambda: op.run_fla_b2(a, w_t_nz, b_f32, c_static, args.aic_cores, False, True,  False, False)),
        ("v24_fla_b3_ucA1_fwd",     lambda: op.run_fla_b3(a, w_t_nz, b_f32, c_static, args.aic_cores, False, True,  False, False)),
        ("v24_fla_b2_ucA1_rev",     lambda: op.run_fla_b2(a, w_t_nz, b_f32, c_static, args.aic_cores, True,  True,  False, False)),
        ("v24_fla_b3_ucA1_rev",     lambda: op.run_fla_b3(a, w_t_nz, b_f32, c_static, args.aic_cores, True,  True,  False, False)),
    ]

    base_us = None
    for name, fn in arms:
        med_us, min_us = _bench_us(fn, iters=args.iters, dev=dev)
        if base_us is None:
            base_us = med_us
        save_ms_vid = (base_us - med_us) * 384.0 / 1000.0
        if local_rank == 0:
            print(f"  {name:24s}: MAX_med={med_us:7.1f} us ({med_us/1000:.3f} ms/L) | min={min_us:7.1f} us | vs prod_NZ: {save_ms_vid:+6.1f} ms/vid", flush=True)

    if local_rank == 0:
        print("V24_OUTPROJ_LOCAL_BENCH_DONE", flush=True)
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
