"""Isolated & Dual-Die NPU Parity + Even-Round ABBA Shootout for Weapon #47 R2 (`v47_ep_gather8_ultra_pipe`).

Compares production `v24_gmm2_colsplit_gather8.gather8_cols` against all 5 `#47 R2` W>=4 arms (<= 182 KiB UB):
  - `w4_b3_pipe`     : RB=8, W=4, K=3, OUT=4 (182 KiB, 32 KiB lookahead, LIVE 1,018.6 GB/s champion control)
  - `w4_b4_pipe`     : RB=8, W=4, K=4, OUT=2 (182 KiB, 48 KiB lookahead = 3 full 4-row waves!)
  - `w4_b5_rb6_pipe` : RB=6, W=4, K=5, OUT=2 (181.6 KiB, 64 KiB lookahead = 4 full 4-row waves!)
  - `w6_b2_pipe`     : RB=8, W=6, K=2, OUT=2 (182 KiB, W=6 ultra-wide bursts up to 24 KiB!)
  - `w4_b3_lvl`      : RB=8, W=4, K=3, OUT=4 (182 KiB, level-by-level ablation on W=4)

R2 fixes:
  - `build_ok` all-reduce prevents rank-1 deadlock if rank 0 build fails.
  - Prints actual `rtGetL2CacheOffset` hex value from host C++ helper.
  - Default `--rounds 4` (symmetric 2 fwd + 2 rev ABBA).
  - Enforces production `v24_gmm2_colsplit_gather8.gather8_cols` gold ref by default (`--allow-no-v24` opt-out).
"""
from __future__ import annotations

import argparse
import ctypes
import os
import statistics
from pathlib import Path

import torch
import torch_npu

from build_v47_ep_gather8_ultra_pipe import DEFAULT_OUT, build_extension, load_library
from v47_gather8_30b_loader import VALID_ARMS, _detect_vec_cores, verify_v47_startup_gate


def _try_load_baseline(so_path: str | None, default_cands: list[str], ns_name: str, op_name: str):
    ns = getattr(torch.ops, ns_name, None)
    if ns is not None and hasattr(ns, op_name):
        return getattr(ns, op_name)
    cands = ([so_path] if so_path else []) + default_cands
    npu_lib = Path(torch_npu.__file__).resolve().parent / "lib" / "libtorch_npu.so"
    if npu_lib.is_file():
        ctypes.CDLL(str(npu_lib), mode=ctypes.RTLD_GLOBAL)
    for c in cands:
        p = Path(c)
        try:
            if p.is_file():
                torch.ops.load_library(str(p))
                ns = getattr(torch.ops, ns_name, None)
                if ns is not None and hasattr(ns, op_name):
                    return getattr(ns, op_name)
        except OSError:
            continue
    return None


def _make_routing_inputs(n_tok: int, pattern: str, device: torch.device, seed: int):
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    n_experts = 64
    local_lo, local_hi = 0, 32

    if pattern == "clustered":
        group_sz = 16
        n_groups = (n_tok + group_sz - 1) // group_sz
        base_scores = torch.rand((n_groups, n_experts), generator=g, device="cpu")
        token_noise = torch.rand((n_tok, n_experts), generator=g, device="cpu") * 0.42
        grp_ids = torch.arange(n_tok, device="cpu") // group_sz
        idx = torch.topk(base_scores[grp_ids] + token_noise, k=8, dim=1).indices.to(torch.int32)
    else:
        scores = torch.rand((n_tok, n_experts), generator=g, device="cpu")
        idx = torch.topk(scores, k=8, dim=1).indices.to(torch.int32)

    flat_e = idx.reshape(-1)
    local_mask = (flat_e >= local_lo) & (flat_e < local_hi)
    local_slots = torch.nonzero(local_mask, as_tuple=False).reshape(-1)
    local_e = flat_e[local_slots].to(torch.int64)
    order = torch.argsort(local_e, stable=True)
    sorted_slots = local_slots[order]
    rev_flat = torch.full((n_tok * 8,), -1, dtype=torch.int32, device="cpu")
    run = int(sorted_slots.numel())
    if run > 0:
        rev_flat[sorted_slots] = torch.arange(run, dtype=torch.int32, device="cpu")
    rev_cpu = rev_flat.view(n_tok, 8)
    cap = max(64, run + 64)

    dn = (torch.randn((cap, 2048), generator=g, dtype=torch.float32, device="cpu") * 0.5).to(torch.bfloat16).to(device)
    probs = (torch.rand((n_tok, 8), generator=g, dtype=torch.float32, device="cpu") * 0.35 + 0.05).to(torch.bfloat16).to(device)
    rev_dev = rev_cpu.to(device)
    return dn, rev_dev, probs, run


def _time_op_ms(fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch_npu.npu.synchronize()
    ev_s = [torch_npu.npu.Event(enable_timing=True) for _ in range(iters)]
    ev_e = [torch_npu.npu.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        ev_s[i].record()
        fn()
        ev_e[i].record()
    torch_npu.npu.synchronize()
    times = [float(ev_s[i].elapsed_time(ev_e[i])) for i in range(iters)]
    return float(statistics.median(times))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--so", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--v24-so", type=str, default=os.environ.get("V24_GMM2_COLSPLIT_SO"))
    ap.add_argument("--v20-so", type=str, default=os.environ.get("V20_EP_GATHER8_POST2_SO"))
    ap.add_argument("--allow-no-v24", action="store_true")
    ap.add_argument("--vec-cores", type=int, default=0)
    ap.add_argument("--shapes", type=str, default="24607,24735,24998")
    ap.add_argument("--patterns", type=str, default="clustered,uniform")
    ap.add_argument("--warmup", type=int, default=12)
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--rounds", type=int, default=4)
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
        raise RuntimeError(f"v47 R2 build failed on rank 0: {build_err}")

    load_library(args.so)
    v47_ns = torch.ops.v47_ep_gather8_ultra_pipe
    vec_cores = _detect_vec_cores(args.vec_cores, device=device)
    real_uc_off = int(v47_ns.query_uc_offset(local_rank)) if hasattr(v47_ns, "query_uc_offset") else 0

    v24_op = _try_load_baseline(
        args.v24_so,
        [
            "/tmp/v24_gmm2_colsplit_gather8/build/v24_gmm2_colsplit_gather8.so",
            "/opt/atomgit/h3_work/v24_gmm2_colsplit_gather8/build/v24_gmm2_colsplit_gather8.so",
        ],
        "v24_gmm2_colsplit_gather8",
        "gather8_cols",
    )
    if v24_op is None and not args.allow_no_v24:
        raise RuntimeError(
            "Production v24_gmm2_colsplit_gather8.gather8_cols not found! "
            "Pass --v24-so <path> (or --allow-no-v24 for standalone test)."
        )
    v20_op = _try_load_baseline(
        args.v20_so,
        ["/tmp/v20_ep_gather8_post2/build/v20_ep_gather8_post2.so"],
        "v20_ep_gather8_post2",
        "gather8_only",
    )

    if local_rank == 0:
        print(
            f"=== Weapon #47 R2 Ultra-Wide Gather8 NPU Shootout "
            f"(world={world_size}, vec_cores={vec_cores}, uc_off=0x{real_uc_off:x}, rounds={args.rounds}) ===",
            flush=True,
        )
        print(f"Baselines loaded: v24={v24_op is not None}, v20={v20_op is not None}", flush=True)

    for arm in VALID_ARMS:
        fn = getattr(v47_ns, f"gather8_{arm}")
        res = verify_v47_startup_gate(fn, device=device, vec_cores=vec_cores, test_uc=True, ref_op_fn=v24_op)
        if local_rank == 0:
            print(f"[GATE PASS] {arm}: {res}", flush=True)

    shapes = [int(x) for x in args.shapes.split(",") if x.strip()]
    patterns = [x.strip() for x in args.patterns.split(",") if x.strip()]

    for pattern in patterns:
        for n_tok in shapes:
            dn, rev, probs, active_hits = _make_routing_inputs(n_tok, pattern, device, seed=1000 + n_tok)
            out_ref = torch.empty((n_tok, 2048), dtype=torch.bfloat16, device=device)
            out_cand = torch.empty((n_tok, 2048), dtype=torch.bfloat16, device=device)

            if v24_op is not None:
                v24_op(dn, rev, probs, out_ref, vec_cores, False, 0, 2048)
            else:
                v47_ns.gather8_w4_b3_lvl(dn, rev, probs, out_ref, vec_cores, False, 0, 2048)
            torch_npu.npu.synchronize()
            ref_i16 = out_ref.view(torch.int16)

            for uc_dn in (False, True):
                arms: list[tuple[str, object]] = []
                if v24_op is not None:
                    arms.append(("v24_base", lambda o=out_cand, u=uc_dn: v24_op(dn, rev, probs, o, vec_cores, u, 0, 2048)))
                if v20_op is not None:
                    arms.append(("v20_only", lambda o=out_cand, u=uc_dn: v20_op(dn, rev, probs, o, vec_cores, u)))
                for arm in VALID_ARMS:
                    op = getattr(v47_ns, f"gather8_{arm}")
                    arms.append((arm, lambda op=op, o=out_cand, u=uc_dn: op(dn, rev, probs, o, vec_cores, u, 0, 2048)))

                for name, fn in arms:
                    out_cand.fill_(-3.5)
                    fn()
                    torch_npu.npu.synchronize()
                    if not bool(torch.isfinite(out_cand).all().item()):
                        raise RuntimeError(f"NON-FINITE {name} on N={n_tok} {pattern} uc={uc_dn}")
                    diff = int((out_cand.view(torch.int16) != ref_i16).sum().item())
                    if diff != 0:
                        raise RuntimeError(f"PARITY FAIL {name} on N={n_tok} {pattern} uc={uc_dn}: {diff} elems!")

                meds: dict[str, list[float]] = {name: [] for name, _ in arms}
                for rd in range(args.rounds):
                    order = arms if (rd % 2 == 0) else list(reversed(arms))
                    for name, fn in order:
                        if dist is not None:
                            dist.barrier()
                        ms = _time_op_ms(fn, args.warmup, args.iters)
                        if dist is not None:
                            t_ms = torch.tensor([ms], device=device, dtype=torch.float32)
                            dist.all_reduce(t_ms, op=dist.ReduceOp.MAX)
                            ms = float(t_ms.item())
                        meds[name].append(ms)

                if local_rank == 0:
                    avg_ms = {k: statistics.median(v) for k, v in meds.items()}
                    base_ms = avg_ms.get("v24_base", avg_ms["w4_b3_pipe"])
                    print(
                        f"\n--- N={n_tok} ({pattern}, hits={active_hits}, uc_dn={int(uc_dn)}, "
                        f"AUTO_UC={os.environ.get('AUTO_USE_UC_MEMORY', '0')}, uc_off=0x{real_uc_off:x}) ---",
                        flush=True,
                    )
                    for name, _ in arms:
                        ms = avg_ms[name]
                        delta_call = (base_ms - ms) * 1000.0
                        delta_vid = (base_ms - ms) * 768.0
                        bw_gbs = ((active_hits + n_tok) * 4096.0) / (ms * 1e6)
                        print(
                            f"  {name:16s}: {ms:7.4f} ms/call | {bw_gbs:6.1f} GB/s | "
                            f"vs base: {delta_call:+7.1f} us/call ({delta_vid:+6.1f} ms/vid)",
                            flush=True,
                        )

    if dist is not None:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
