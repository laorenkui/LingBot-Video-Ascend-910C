"""Palindrome ABBA Shootout for Weapon #16 (`v24_gmm1_partial_a_l1`):
  Compares Ordered Partial-A L1-Resident 2-MB Index-GMM1 (`R=6, 8, 10` panels, K_L1=128)
  directly against `gmm1_idx_preload_ord` (K_L1=256) in the SAME `.so` on real LingBot 30B shapes:
    - `W19_HALF_24788` (x768 calls/video, 2-MB production half-batch)
    - `ONE_MB_49576`   (x384 calls/video)

  Supports BOTH single-die (`python3`) AND dual-die (`torchrun --standalone --nproc-per-node=2`).

Run on CANNLab:
  AUTO_USE_UC_MEMORY=1 torchrun --standalone --nproc-per-node=2 bench_v24_gmm1_partial_a_npu.py --rebuild
"""
from __future__ import annotations

import argparse
import os
import statistics
import subprocess
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_npu

from build_v24_gmm1_partial_a import DEFAULT_OUT, GMM1_ARMS, build_extension, load_library


def npu_smi_power_temp() -> str:
    try:
        out = subprocess.check_output(["npu-smi", "info"], text=True, timeout=3)
        lines = [ln.strip() for ln in out.splitlines() if "910" in ln or "W" in ln]
        return " | ".join(lines[:4])
    except Exception:
        return "n/a"


def detect_aic(dev_idx: int = 0) -> int:
    for k in ("V19_MOE_AIC_CORES", "V18_MOE_AIC_CORES", "T14_AIC_CORES"):
        v = os.environ.get(k, "")
        if v.isdigit() and int(v) > 0:
            return int(v)
    try:
        props = torch.npu.get_device_properties(dev_idx)
        for attr in ("cube_core_num", "ai_core_num"):
            v = getattr(props, attr, 0)
            if isinstance(v, int) and v >= 16:
                return v
    except Exception:
        pass
    return 20


def bench_dual_or_single(fn, device: torch.device, warmup: int = 6, iters: int = 24) -> tuple[float, float, float]:
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    if dist.is_initialized():
        dist.barrier()

    t_loc = torch.empty((1,), dtype=torch.float32, device=device) if dist.is_initialized() else None
    gs = [torch.empty_like(t_loc) for _ in range(dist.get_world_size())] if dist.is_initialized() else None

    r0_ms, r1_ms, max_ms = [], [], []
    for _ in range(iters):
        if dist.is_initialized():
            dist.barrier()
        e0 = torch.npu.Event(enable_timing=True)
        e1 = torch.npu.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.npu.synchronize()
        dt = float(e0.elapsed_time(e1))
        if dist.is_initialized():
            assert t_loc is not None and gs is not None
            t_loc[0] = dt
            dist.all_gather(gs, t_loc)
            t0, t1 = float(gs[0].item()), float(gs[1].item())
            r0_ms.append(t0)
            r1_ms.append(t1)
            max_ms.append(max(t0, t1))
        else:
            r0_ms.append(dt)
            r1_ms.append(dt)
            max_ms.append(dt)
    return statistics.median(r0_ms), statistics.median(r1_ms), statistics.median(max_ms)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--catlass-include", type=str, default=None)
    ap.add_argument("--warmup", type=int, default=6)
    ap.add_argument("--iters", type=int, default=24)
    ap.add_argument("--uc-x-tok", action="store_true")
    ap.add_argument("--uc-act", action="store_true")
    args = ap.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    torch.npu.set_device(local_rank)
    device = torch.device(f"npu:{local_rank}")
    if world_size > 1:
        dist.init_process_group(backend="hccl")

    if local_rank == 0 and (args.rebuild or not args.so.is_file()):
        build_extension(out_path=args.so, catlass_include=args.catlass_include, jobs=6)
    if dist.is_initialized():
        dist.barrier()
    load_library(args.so)
    ops = torch.ops.v24_gmm1_partial_a_l1

    cores = detect_aic(local_rank)
    vcores = 2 * cores
    if local_rank == 0:
        print(
            f"=== Weapon #16 v24_gmm1_partial_a_l1 Shootout (world={world_size}, aic={cores}, vec={vcores}, "
            f"uc_x={args.uc_x_tok}, uc_act={args.uc_act}) ===",
            flush=True,
        )
        print(f"SMI_START: {npu_smi_power_temp()}", flush=True)

    ws = torch.empty((int(ops.workspace_bytes(cores)),), device=device, dtype=torch.uint8)
    torch.manual_seed(2026 + local_rank)
    w13_nd = (torch.randn((64, 2048, 1536), device=device, dtype=torch.bfloat16) * 0.02).contiguous()
    torch.npu.config.allow_internal_format = True
    w13_nz = torch_npu.npu_format_cast(w13_nd, 29)
    torch.npu.config.allow_internal_format = False
    del w13_nd

    # 1. Zero-GL & Edge-M deadlock + raw-int16 bit-exact parity gate!
    for edge_n, lo in ((16, 64), (1, 0), (8, 0), (9, 0), (16, 0), (17, 0)):
        xe = (torch.randn((edge_n, 2048), device=device, dtype=torch.bfloat16) * 0.1).contiguous()
        ie = torch.zeros((edge_n, 8), device=device, dtype=torch.int32)
        st = torch.zeros((8 * edge_n + 72,), device=device, dtype=torch.int32)
        rv = torch.empty((edge_n, 8), device=device, dtype=torch.int32)
        gl = torch.zeros((64,), device=device, dtype=torch.int64)
        sc = torch.empty((int(ops.index_route_scratch_elems(vcores)),), device=device, dtype=torch.int32)
        ac_ref = torch.zeros((8 * edge_n, 768), device=device, dtype=torch.bfloat16)
        ac_tst = torch.zeros_like(ac_ref)
        ops.index_route(ie, st, rv, gl, sc, lo, vcores)
        ops.gmm1_idx_preload_ord(xe, st, w13_nz, gl, ws, ac_ref, 0, 64, cores, False, False, False)
        torch.npu.synchronize()
        ref_bits = ac_ref.contiguous().view(torch.int16)
        m_v = int(gl.sum().item())
        for arm in GMM1_ARMS[1:]:
            ac_tst.zero_()
            getattr(ops, arm)(xe, st, w13_nz, gl, ws, ac_tst, 0, 64, cores, False, False, False)
            torch.npu.synchronize()
            ok_edge = True
            mx = 0.0
            if m_v > 0:
                ok_edge = bool(torch.equal(ref_bits[:m_v], ac_tst.contiguous().view(torch.int16)[:m_v]))
                mx = (ac_ref[:m_v].float() - ac_tst[:m_v].float()).abs().max().item()
            if dist.is_initialized():
                ok_t = torch.tensor([int(ok_edge)], dtype=torch.int32, device=device)
                dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
                ok_edge = bool(ok_t.item())
            if not ok_edge:
                raise RuntimeError(f"EDGE PARITY FAIL {arm} m_v={m_v} max_abs={mx}")
    if local_rank == 0:
        print("  [ZERO-GL & EDGE-M GATE] PASS (0, 8, 64, 72, 128, 136 rows x ALL 4 arms = 0.0 RAW-INT16 BIT-EXACT!)", flush=True)

    # 2. Full 30B production shapes: W19_HALF_24788 (x768) & ONE_MB_49576 (x384)
    for tag, n_tok, mult in (("W19_HALF_24788", 24788, 768), ("ONE_MB_49576", 49576, 384)):
        torch.manual_seed(2400 + n_tok + local_rank * 19)
        x_tok = (torch.randn((n_tok, 2048), device=device, dtype=torch.bfloat16) * 0.1).contiguous()
        idx = torch.randint(0, 128, (n_tok, 8), device=device, dtype=torch.int32)
        idx = torch.where((idx == 0) | (idx == 17), torch.full_like(idx, 1), idx).contiguous()

        m_cap = 8 * n_tok
        src_tok = torch.zeros((m_cap + 72,), device=device, dtype=torch.int32)
        rev = torch.empty((n_tok, 8), device=device, dtype=torch.int32)
        gl = torch.empty((64,), device=device, dtype=torch.int64)
        scr = torch.empty((int(ops.index_route_scratch_elems(vcores)),), device=device, dtype=torch.int32)
        act_ref = torch.empty((m_cap, 768), device=device, dtype=torch.bfloat16)
        act_tst = torch.empty_like(act_ref)

        ops.index_route(idx, src_tok, rev, gl, scr, 0, vcores)
        ops.gmm1_idx_preload_ord(x_tok, src_tok, w13_nz, gl, ws, act_ref, 0, 64, cores, False, args.uc_x_tok, args.uc_act)
        torch.npu.synchronize()
        m_valid = int(gl.sum().item())
        ref_bits = act_ref[:m_valid].contiguous().view(torch.int16)

        if local_rank == 0:
            print(f"\n--- {tag} (m_valid={m_valid}, x{mult}=full video) ---", flush=True)
        for arm in GMM1_ARMS[1:]:
            act_tst.zero_()
            getattr(ops, arm)(x_tok, src_tok, w13_nz, gl, ws, act_tst, 0, 64, cores, False, args.uc_x_tok, args.uc_act)
            torch.npu.synchronize()
            got = act_tst[:m_valid]
            bit_eq = bool(torch.equal(ref_bits, got.contiguous().view(torch.int16)))
            finite = bool(torch.isfinite(got).all().item())
            cos = F.cosine_similarity(got.float().flatten(), act_ref[:m_valid].float().flatten(), dim=0).item()
            mx = (got.float() - act_ref[:m_valid].float()).abs().max().item()
            if local_rank == 0:
                print(
                    f"  [PARITY {arm:<22s}] raw_bit_eq={bit_eq} finite={finite} cos={cos:.7f} max_abs={mx:.6g}",
                    flush=True,
                )
            ok_full = bool(bit_eq and finite)
            if dist.is_initialized():
                ok_t = torch.tensor([int(ok_full)], dtype=torch.int32, device=device)
                dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
                ok_full = bool(ok_t.item())
            if not ok_full:
                raise RuntimeError(f"PARITY FAIL {arm} raw_bit_eq={bit_eq} finite={finite} cos={cos} max={mx}")

        # Palindrome ABBA on GMM1-only (purest attribution!)
        rec = {a: [] for a in GMM1_ARMS}
        for arm in GMM1_ARMS + list(reversed(GMM1_ARMS)):
            fn = getattr(ops, arm)
            r0, r1, mx_t = bench_dual_or_single(
                lambda f=fn: f(x_tok, src_tok, w13_nz, gl, ws, act_tst, 0, 64, cores, False, args.uc_x_tok, args.uc_act),
                device,
                warmup=args.warmup,
                iters=args.iters,
            )
            rec[arm].append((r0, r1, mx_t))

        if local_rank == 0:
            base_max = 0.5 * (rec["gmm1_idx_preload_ord"][0][2] + rec["gmm1_idx_preload_ord"][1][2])
            print(f"  [GMM1-ONLY PALINDROME ABBA vs preload_ord ({base_max:.4f} ms)]", flush=True)
            for arm in GMM1_ARMS:
                a0, a1 = rec[arm]
                avg_mx = 0.5 * (a0[2] + a1[2])
                avg_r0 = 0.5 * (a0[0] + a1[0])
                avg_r1 = 0.5 * (a0[1] + a1[1])
                gain_vid = (base_max - avg_mx) * mult
                print(
                    f"    {arm:<22s}: MAX={avg_mx:.4f}ms (R0={avg_r0:.4f} R1={avg_r1:.4f}, pair={a0[2]:.4f}/{a1[2]:.4f}) "
                    f"=> {gain_vid:+7.1f} ms/vid",
                    flush=True,
                )

        del x_tok, idx, src_tok, rev, gl, scr, act_ref, act_tst
        torch.npu.empty_cache()

    if local_rank == 0:
        print(f"\nSMI_END: {npu_smi_power_temp()}", flush=True)
        print("V24_GMM1_PARTIAL_A_L1_BENCH_DONE", flush=True)
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
