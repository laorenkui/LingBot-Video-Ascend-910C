"""Realistic Cold-L2-Flushed Back-to-Back G1(A) -> G1(B) ABBA Shootout for Weapon #49A (`v49a_moe_gmm1_palindrome`).

Measures the TRUE 30B production pair across 64 experts x 6 MiB W13 = 384 MiB (2x per-Die 192 MiB L2!):
  1. `g1_fwd_fwd_uc0` : Baseline (A:0->63, B:0->63, UC_ACT=0 -> 0% W13 L2 hit on B!)
  2. `g1_fwd_rev_uc0` : #49A Palindrome (A:0->63, B:63->0, UC_ACT=0)
  3. `g1_fwd_fwd_uc1` : UC_ACT=1 forward control (A:0->63, B:0->63, UC_ACT=1)
  4. `g1_fwd_rev_uc1` : NUCLEAR COMBO (#49A Palindrome + UC_ACT=1 -> 192 MiB W13[32..63] unevicted in L2!)
"""
from __future__ import annotations

import argparse
import ctypes
import os
import statistics
from pathlib import Path

import torch
import torch_npu

from build_v49a_moe_gmm1_palindrome import DEFAULT_OUT, build_extension, load_library
from v49a_gmm1_30b_loader import _detect_aic_cores, verify_v49a_startup_gate


def _try_load_prod_g1(so_path: str | None):
    for ns_name in ("v24_gmm1_partial_a_l1", "v19_moe_index_gmm1"):
        ns = getattr(torch.ops, ns_name, None)
        if ns is not None and hasattr(ns, "gmm1_idx_preload_ord"):
            return ns.gmm1_idx_preload_ord
    npu_lib = Path(torch_npu.__file__).resolve().parent / "lib" / "libtorch_npu.so"
    if npu_lib.is_file():
        ctypes.CDLL(str(npu_lib), mode=ctypes.RTLD_GLOBAL)
    cands = ([so_path] if so_path else []) + [
        "/tmp/v24_gmm1_partial_a_l1/build/v24_gmm1_partial_a_l1.so",
        "/opt/atomgit/h3_work/v24_gmm1_partial_a_l1/build/v24_gmm1_partial_a_l1.so",
    ]
    for c in cands:
        p = Path(c)
        try:
            if p.is_file():
                torch.ops.load_library(str(p))
                ns = getattr(torch.ops, "v24_gmm1_partial_a_l1", None)
                if ns is not None and hasattr(ns, "gmm1_idx_preload_ord"):
                    return ns.gmm1_idx_preload_ord
        except OSError:
            continue
    return None


def _make_gl(n_exp: int, total_rows: int, seed: int, device: torch.device) -> torch.Tensor:
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    weights = torch.rand((n_exp,), generator=g, device="cpu") * 0.7 + 0.65
    weights = weights / weights.sum()
    cnts = torch.floor(weights * total_rows).to(torch.int64)
    cnts[0] += total_rows - int(cnts.sum().item())
    return cnts.to(device)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--so", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--v24-g1-so", type=str, default=os.environ.get("V24_GMM1_SO"))
    ap.add_argument("--allow-no-prod-ref", action="store_true")
    ap.add_argument("--aic-cores", type=int, default=0)
    ap.add_argument("--n-tok", type=int, default=24607)
    ap.add_argument("--warmup", type=int, default=6)
    ap.add_argument("--iters", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--flush-mb", type=int, default=256)
    args = ap.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    torch_npu.npu.set_device(local_rank)
    device = torch.device(f"npu:{local_rank}")

    dist = None
    if world_size > 1:
        import torch.distributed as _dist
        dist = _dist
        dist.init_process_group(backend="hccl")

    build_ok, build_err = 1, ""
    if local_rank == 0 and (args.rebuild or not args.so.is_file()):
        try:
            build_extension(out_path=args.so)
        except Exception as exc:
            build_ok, build_err = 0, str(exc)
    if dist is not None:
        b_t = torch.tensor([build_ok], dtype=torch.int32, device=device)
        dist.all_reduce(b_t, op=dist.ReduceOp.MIN)
        build_ok = int(b_t.item())
    if not build_ok:
        raise RuntimeError(f"v49a build failed on rank 0: {build_err}")

    load_library(args.so)
    ns = torch.ops.v49a_moe_gmm1_palindrome
    aic_cores = _detect_aic_cores(args.aic_cores, device=device)
    real_uc_off = int(ns.query_uc_offset(local_rank)) if hasattr(ns, "query_uc_offset") else 0
    prod_ref = _try_load_prod_g1(args.v24_g1_so)
    if prod_ref is None and not args.allow_no_prod_ref:
        raise RuntimeError("Production v24_gmm1_partial_a_l1.gmm1_idx_preload_ord not found (pass --v24-g1-so or --allow-no-prod-ref)")

    if local_rank == 0:
        print(
            f"=== Weapon #49A GMM1 Palindrome NPU Shootout "
            f"(world={world_size}, aic={aic_cores}, N={args.n_tok}, uc_off=0x{real_uc_off:x}, rounds={args.rounds}) ===",
            flush=True,
        )

    gate = verify_v49a_startup_gate(
        ns.gmm1_idx_preload_ord_dir,
        device=device,
        aic_cores=aic_cores,
        ref_op_fn=prod_ref,
        require_npu_ref=(not args.allow_no_prod_ref),
    )
    if local_rank == 0:
        print(f"[GATE PASS] gmm1_idx_preload_ord_dir: {gate}", flush=True)

    n_exp = 64
    n_tok = int(args.n_tok)
    m_half = n_tok * 4  # ~98,428 active routed pairs per half
    g = torch.Generator(device="cpu")
    g.manual_seed(49123 + local_rank)

    old_fmt = getattr(torch_npu.npu.config, "allow_internal_format", True)
    try:
        torch_npu.npu.config.allow_internal_format = True
        w13_nd = (torch.randn((n_exp, 2048, 1536), generator=g, dtype=torch.float32, device="cpu") * 0.04).to(torch.bfloat16).to(device)
        w13_nz = torch_npu.npu_format_cast(w13_nd.contiguous(), 29)
        del w13_nd
    finally:
        torch_npu.npu.config.allow_internal_format = old_fmt

    x_a = (torch.randn((n_tok, 2048), generator=g, dtype=torch.float32, device="cpu") * 0.25).to(torch.bfloat16).to(device)
    x_b = (torch.randn((n_tok, 2048), generator=g, dtype=torch.float32, device="cpu") * 0.25).to(torch.bfloat16).to(device)
    src_a = torch.randint(0, n_tok, (n_tok * 8 + 72,), generator=g, dtype=torch.int32, device="cpu").to(device)
    src_b = torch.randint(0, n_tok, (n_tok * 8 + 72,), generator=g, dtype=torch.int32, device="cpu").to(device)
    gl_a = _make_gl(n_exp, m_half, 49201 + local_rank, device)
    gl_b = _make_gl(n_exp, m_half, 49301 + local_rank, device)
    ws = torch.empty((int(ns.workspace_bytes(aic_cores)),), dtype=torch.uint8, device=device)
    act_a = torch.empty((n_tok * 8, 768), dtype=torch.bfloat16, device=device)
    act_b = torch.empty((n_tok * 8, 768), dtype=torch.bfloat16, device=device)
    flush_buf = torch.zeros((args.flush_mb * 1024 * 1024 // 4,), dtype=torch.float32, device=device)

    ref_a = torch.empty_like(act_a)
    ref_b = torch.empty_like(act_b)
    if prod_ref is not None:
        prod_ref(x_a, src_a, w13_nz, gl_a, ws, ref_a, 0, n_exp, aic_cores, False, False, False)
        prod_ref(x_b, src_b, w13_nz, gl_b, ws, ref_b, 0, n_exp, aic_cores, False, False, False)
    else:
        ns.gmm1_idx_preload_ord_dir(x_a, src_a, w13_nz, gl_a, ws, ref_a, 0, n_exp, aic_cores, False, False, False, False)
        ns.gmm1_idx_preload_ord_dir(x_b, src_b, w13_nz, gl_b, ws, ref_b, 0, n_exp, aic_cores, False, False, False, False)
    torch_npu.npu.synchronize()
    ref_a_i16 = ref_a[:m_half].view(torch.int16)
    ref_b_i16 = ref_b[:m_half].view(torch.int16)

    arms = [
        ("g1_fwd_fwd_uc0", False, False, False),
        ("g1_fwd_rev_uc0", False, True,  False),
        ("g1_fwd_fwd_uc1", False, False, True),
        ("g1_fwd_rev_uc1", False, True,  True),
    ]

    for name, rev_a, rev_b, uc_act in arms:
        act_a.fill_(-1.5); act_b.fill_(-1.5)
        ns.gmm1_idx_preload_ord_dir(x_a, src_a, w13_nz, gl_a, ws, act_a, 0, n_exp, aic_cores, False, rev_a, False, uc_act)
        ns.gmm1_idx_preload_ord_dir(x_b, src_b, w13_nz, gl_b, ws, act_b, 0, n_exp, aic_cores, False, rev_b, False, uc_act)
        torch_npu.npu.synchronize()
        da = int((act_a[:m_half].view(torch.int16) != ref_a_i16).sum().item())
        db = int((act_b[:m_half].view(torch.int16) != ref_b_i16).sum().item())
        if da != 0 or db != 0:
            raise RuntimeError(f"PARITY FAIL on {name}: diff_a={da}, diff_b={db}")
    if local_rank == 0:
        print("[PASS] ALL 4/4 arms verified 0.000000 RAW-INT16 BIT-EXACT on full 64-expert 30B W13 (384 MiB)!", flush=True)

    stats_pair: dict[str, list[float]] = {a[0]: [] for a in arms}
    stats_a: dict[str, list[float]] = {a[0]: [] for a in arms}
    stats_b: dict[str, list[float]] = {a[0]: [] for a in arms}

    for rd in range(args.rounds):
        order = arms if (rd % 2 == 0) else list(reversed(arms))
        for name, rev_a, rev_b, uc_act in order:
            for _ in range(args.warmup):
                flush_buf.add_(1.0)
                ns.gmm1_idx_preload_ord_dir(x_a, src_a, w13_nz, gl_a, ws, act_a, 0, n_exp, aic_cores, False, rev_a, False, uc_act)
                ns.gmm1_idx_preload_ord_dir(x_b, src_b, w13_nz, gl_b, ws, act_b, 0, n_exp, aic_cores, False, rev_b, False, uc_act)
            torch_npu.npu.synchronize()
            if dist is not None:
                dist.barrier()

            ev0 = [torch_npu.npu.Event(enable_timing=True) for _ in range(args.iters)]
            ev1 = [torch_npu.npu.Event(enable_timing=True) for _ in range(args.iters)]
            ev2 = [torch_npu.npu.Event(enable_timing=True) for _ in range(args.iters)]
            for i in range(args.iters):
                flush_buf.add_(1.0)
                ev0[i].record()
                ns.gmm1_idx_preload_ord_dir(x_a, src_a, w13_nz, gl_a, ws, act_a, 0, n_exp, aic_cores, False, rev_a, False, uc_act)
                ev1[i].record()
                ns.gmm1_idx_preload_ord_dir(x_b, src_b, w13_nz, gl_b, ws, act_b, 0, n_exp, aic_cores, False, rev_b, False, uc_act)
                ev2[i].record()
            torch_npu.npu.synchronize()

            ta = statistics.median(float(ev0[i].elapsed_time(ev1[i])) for i in range(args.iters))
            tb = statistics.median(float(ev1[i].elapsed_time(ev2[i])) for i in range(args.iters))
            tp = statistics.median(float(ev0[i].elapsed_time(ev2[i])) for i in range(args.iters))
            if dist is not None:
                vec = torch.tensor([ta, tb, tp], device=device, dtype=torch.float32)
                dist.all_reduce(vec, op=dist.ReduceOp.MAX)
                ta, tb, tp = float(vec[0].item()), float(vec[1].item()), float(vec[2].item())
            stats_a[name].append(ta); stats_b[name].append(tb); stats_pair[name].append(tp)

    if local_rank == 0:
        base_p = statistics.median(stats_pair["g1_fwd_fwd_uc0"])
        print("\n=== Cold-L2-Flushed Back-to-Back G1(A) + G1(B) Results (x384 layers/vid) ===", flush=True)
        for name, *_ in arms:
            ta = statistics.median(stats_a[name]); tb = statistics.median(stats_b[name]); tp = statistics.median(stats_pair[name])
            print(f"  {name:16s}: A={ta:6.3f} ms | B={tb:6.3f} ms | A+B={tp:6.3f} ms/L | vs base: {(base_p - tp) * 384.0:+7.1f} ms/vid", flush=True)

    if dist is not None:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
