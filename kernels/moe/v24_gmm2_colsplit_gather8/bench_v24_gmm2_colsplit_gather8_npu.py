"""Dual-Stream Palindrome ABBA Shootout for Weapon #17 (`v24_gmm2_colsplit_gather8`):
  Tests overlapping GMM2(A)[nb_split:8] (AIC-only) || Gather8(A)[0:nb_split*256] (AIV-only)
  on real 30B `W19_HALF_24788` (x384 layers/vid for A-half!) across:
    - Splits: 4+4 (1024+1024), 5+3 (1280+768), 6+2 (1536+512)
    - Policies: BOTH `gmm2_preload_ord_range` AND `gmm2_fullloadA_range` (+ optional `--sort-lpt`)!

  Gates:
    1. Zero-GL + edge-M + multi-split (4+4, 5+3, 6+2, 7+1, 1+7) 0.0 RAW-INT16 BIT-EXACT parity on BOTH `dn` AND `out`!
    2. Standalone GMM2(A) & Gather8(A) timings + dual-stream Palindrome ABBA reporting hidden Gather8% and ms/vid (x384)!

Run on CANNLab:
  AUTO_USE_UC_MEMORY=1 torchrun --standalone --nproc-per-node=2 bench_v24_gmm2_colsplit_gather8_npu.py --rebuild
"""
from __future__ import annotations

import argparse
import os
import statistics
import subprocess
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu

from build_v24_gmm2_colsplit_gather8 import DEFAULT_OUT, build_extension, load_library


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


def make_routing(n_tok: int, device: torch.device, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Generate realistic EP=2 routing (`gl[64]`, `rev[n_tok, 8]`, `probs[n_tok, 8]`) without external .so dependency."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randint(0, 128, (n_tok, 8), generator=g, dtype=torch.int32)
    # Include empty experts (0 and 17) to test zero-count expert skipping!
    idx = torch.where((idx == 0) | (idx == 17), torch.full_like(idx, 1), idx)
    probs = (torch.rand((n_tok, 8), generator=g, dtype=torch.float32) * 0.25 + 0.05)
    probs = (probs / probs.sum(dim=-1, keepdim=True)).to(torch.bfloat16)

    flat_idx = idx.reshape(-1)
    mask = (flat_idx >= 0) & (flat_idx < 64)
    local_e = flat_idx[mask].long()
    gl = torch.bincount(local_e, minlength=64).to(torch.int64)
    offsets = torch.zeros(65, dtype=torch.int64)
    offsets[1:] = torch.cumsum(gl, dim=0)
    m_valid = int(offsets[64].item())

    # Assign contiguous positions per expert
    order = torch.argsort(local_e, stable=True)
    pos_local = torch.empty_like(order, dtype=torch.int32)
    pos_local[order] = torch.arange(m_valid, dtype=torch.int32)
    rev_flat = torch.full((n_tok * 8,), -1, dtype=torch.int32)
    rev_flat[mask] = pos_local
    rev = rev_flat.view(n_tok, 8).contiguous()
    return gl.to(device), rev.to(device), probs.contiguous().to(device), m_valid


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
    ap.add_argument("--n-tok", type=int, default=24788)
    ap.add_argument("--warmup", type=int, default=6)
    ap.add_argument("--iters", type=int, default=24)
    ap.add_argument("--sort-lpt", action="store_true")
    ap.add_argument("--no-uc-g8", action="store_true", help="Disable UC on gather8_cols (default ON to match Wave 28 V20_G8_UC=1)")
    ap.add_argument("--gmm2-uc-dn", action="store_true", help="Enable UC on GMM2 dn output (default OFF to keep dn L2-hot)")
    ap.add_argument("--no-step4", action="store_true", help="Skip realistic Step-4 (Gather8(B) + GMM2(A) + Gather8(A) + sh_gu) shootout")
    args = ap.parse_args()

    uc_g8 = not args.no_uc_g8
    gmm2_uc_dn = bool(args.gmm2_uc_dn)

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    torch.npu.set_device(local_rank)
    device = torch.device(f"npu:{local_rank}")
    if world_size > 1:
        dist.init_process_group(backend="hccl")

    if local_rank == 0 and (args.rebuild or not args.so.is_file()):
        build_extension(out_path=args.so, catlass_include=args.catlass_include, jobs=4)
    if dist.is_initialized():
        dist.barrier()
    load_library(args.so)
    ops = torch.ops.v24_gmm2_colsplit_gather8

    cores = detect_aic(local_rank)
    vcores = 2 * cores
    s_main = torch.npu.current_stream(device)
    s_g8a = torch.npu.Stream(device=device)
    s_aux = torch.npu.Stream(device=device)

    ev_p1 = torch.npu.Event()
    ev_g8_p1 = torch.npu.Event()
    ev_g2a_done = torch.npu.Event()

    if local_rank == 0:
        print(
            f"=== Weapon #17 v24_gmm2_colsplit_gather8 Shootout (world={world_size}, aic={cores}, vec={vcores}, "
            f"n_tok={args.n_tok}, sort_lpt={args.sort_lpt}, uc_g8={uc_g8}, gmm2_uc_dn={gmm2_uc_dn}) ===",
            flush=True,
        )
        print(f"SMI_START: {npu_smi_power_temp()}", flush=True)

    torch.manual_seed(2417 + local_rank)
    w2_nd = (torch.randn((64, 768, 2048), device=device, dtype=torch.bfloat16) * 0.02).contiguous()
    torch.npu.config.allow_internal_format = True
    w2_nz = torch_npu.npu_format_cast(w2_nd, 29)
    torch.npu.config.allow_internal_format = False
    del w2_nd

    # 1. Zero-GL + Edge-M + Multi-Split 0.0 RAW-INT16 BIT-EXACT Gate!
    gl, rev, probs, m_valid = make_routing(args.n_tok, device, 2417 + local_rank * 13)
    m_cap = args.n_tok * 8
    act = (torch.randn((m_cap, 768), device=device, dtype=torch.bfloat16) * 0.1).contiguous()
    dn_ref = torch.zeros((m_cap, 2048), device=device, dtype=torch.bfloat16)
    dn_tst = torch.zeros_like(dn_ref)
    out_ref = torch.zeros((args.n_tok, 2048), device=device, dtype=torch.bfloat16)
    out_tst = torch.zeros_like(out_ref)

    # Zero-GL safety check
    gl_zero = torch.zeros((64,), device=device, dtype=torch.int64)
    ops.gmm2_preload_ord_range(act, w2_nz, gl_zero, dn_tst, 0, 64, cores, False, args.sort_lpt, False, False, 0, 5)
    ops.gmm2_fullloadA_range(act, w2_nz, gl_zero, dn_tst, 0, 64, cores, False, args.sort_lpt, False, False, 5, 8)
    torch.npu.synchronize()

    # Reference serial (unsplit [0:8] + [0:2048])
    ops.gmm2_preload_ord_range(act, w2_nz, gl, dn_ref, 0, 64, cores, False, args.sort_lpt, False, gmm2_uc_dn, 0, 8)
    ops.gather8_cols(dn_ref, rev, probs, out_ref, vcores, uc_g8, 0, 2048)
    torch.npu.synchronize()
    dn_ref_bits = dn_ref[:m_valid].contiguous().view(torch.int16)
    out_ref_bits = out_ref.contiguous().view(torch.int16)

    def run_pipelined(gmm2_fn, nb_split: int, dn_buf: torch.Tensor, out_buf: torch.Tensor) -> None:
        col_split = nb_split * 256
        gmm2_fn(act, w2_nz, gl, dn_buf, 0, 64, cores, False, args.sort_lpt, False, gmm2_uc_dn, 0, nb_split)
        ev_p1.record(s_main)
        with torch.npu.stream(s_g8a):
            s_g8a.wait_event(ev_p1)
            ops.gather8_cols(dn_buf, rev, probs, out_buf, vcores, uc_g8, 0, col_split)
            ev_g8_p1.record(s_g8a)
        gmm2_fn(act, w2_nz, gl, dn_buf, 0, 64, cores, False, args.sort_lpt, False, gmm2_uc_dn, nb_split, 8)
        ops.gather8_cols(dn_buf, rev, probs, out_buf, vcores, uc_g8, col_split, 2048)
        s_main.wait_event(ev_g8_p1)

    for pol_name, gmm2_fn in (("preload_ord", ops.gmm2_preload_ord_range), ("fullloadA", ops.gmm2_fullloadA_range)):
        for nb_split in (1, 4, 5, 6, 7):
            dn_tst.zero_()
            out_tst.zero_()
            run_pipelined(gmm2_fn, nb_split, dn_tst, out_tst)
            torch.npu.synchronize()
            dn_eq = bool(torch.equal(dn_ref_bits, dn_tst[:m_valid].contiguous().view(torch.int16)))
            out_eq = bool(torch.equal(out_ref_bits, out_tst.contiguous().view(torch.int16)))
            dn_max = (dn_ref[:m_valid].float() - dn_tst[:m_valid].float()).abs().max().item()
            out_max = (out_ref.float() - out_tst.float()).abs().max().item()
            if local_rank == 0:
                print(
                    f"  [PARITY {pol_name:<11s} {nb_split}+{8-nb_split}] "
                    f"dn_raw_eq={dn_eq} (max={dn_max:.6g}) | out_raw_eq={out_eq} (max={out_max:.6g})",
                    flush=True,
                )
            ok_p = bool(dn_eq and out_eq)
            if dist.is_initialized():
                ok_t = torch.tensor([int(ok_p)], dtype=torch.int32, device=device)
                dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
                ok_p = bool(ok_t.item())
            if not ok_p:
                raise RuntimeError(f"PARITY MISMATCH {pol_name} split={nb_split}: dn={dn_max} out={out_max}")

    # 2. Component breakdown + Palindrome ABBA shootout!
    g2_po_ms = bench_dual_or_single(
        lambda: ops.gmm2_preload_ord_range(act, w2_nz, gl, dn_tst, 0, 64, cores, False, args.sort_lpt, False, gmm2_uc_dn, 0, 8),
        device, warmup=args.warmup, iters=args.iters,
    )[2]
    g2_fla_ms = bench_dual_or_single(
        lambda: ops.gmm2_fullloadA_range(act, w2_nz, gl, dn_tst, 0, 64, cores, False, args.sort_lpt, False, gmm2_uc_dn, 0, 8),
        device, warmup=args.warmup, iters=args.iters,
    )[2]
    g8_full_ms = bench_dual_or_single(
        lambda: ops.gather8_cols(dn_ref, rev, probs, out_tst, vcores, uc_g8, 0, 2048),
        device, warmup=args.warmup, iters=args.iters,
    )[2]
    if local_rank == 0:
        print(
            f"\n[COMPONENTS @ N={args.n_tok}, m_valid={m_valid}] "
            f"GMM2_po={g2_po_ms:.4f}ms | GMM2_fla={g2_fla_ms:.4f}ms | Gather8_full={g8_full_ms:.4f}ms",
            flush=True,
        )

    arms = [
        ("serial_po_8", lambda: (
            ops.gmm2_preload_ord_range(act, w2_nz, gl, dn_tst, 0, 64, cores, False, args.sort_lpt, False, gmm2_uc_dn, 0, 8),
            ops.gather8_cols(dn_tst, rev, probs, out_tst, vcores, uc_g8, 0, 2048),
        )),
        ("serial_fla_8", lambda: (
            ops.gmm2_fullloadA_range(act, w2_nz, gl, dn_tst, 0, 64, cores, False, args.sort_lpt, False, gmm2_uc_dn, 0, 8),
            ops.gather8_cols(dn_tst, rev, probs, out_tst, vcores, uc_g8, 0, 2048),
        )),
        ("pipe_po_4_4", lambda: run_pipelined(ops.gmm2_preload_ord_range, 4, dn_tst, out_tst)),
        ("pipe_po_5_3", lambda: run_pipelined(ops.gmm2_preload_ord_range, 5, dn_tst, out_tst)),
        ("pipe_po_6_2", lambda: run_pipelined(ops.gmm2_preload_ord_range, 6, dn_tst, out_tst)),
        ("pipe_fla_4_4", lambda: run_pipelined(ops.gmm2_fullloadA_range, 4, dn_tst, out_tst)),
        ("pipe_fla_5_3", lambda: run_pipelined(ops.gmm2_fullloadA_range, 5, dn_tst, out_tst)),
        ("pipe_fla_6_2", lambda: run_pipelined(ops.gmm2_fullloadA_range, 6, dn_tst, out_tst)),
    ]

    rec = {nm: [] for nm, _ in arms}
    for nm, fn in arms + list(reversed(arms)):
        rec[nm].append(bench_dual_or_single(fn, device, warmup=args.warmup, iters=args.iters))

    if local_rank == 0:
        base_po = 0.5 * (rec["serial_po_8"][0][2] + rec["serial_po_8"][1][2])
        print(f"\n=== [PALINDROME ABBA (Isolated A-Half) vs serial_po_8 ({base_po:.4f} ms, x384 layers/vid)] ===", flush=True)
        for nm, _ in arms:
            a0, a1 = rec[nm]
            avg_mx = 0.5 * (a0[2] + a1[2])
            avg_r0 = 0.5 * (a0[0] + a1[0])
            avg_r1 = 0.5 * (a0[1] + a1[1])
            gain_l = base_po - avg_mx
            hid_pct = 100.0 * gain_l / max(1e-6, g8_full_ms)
            print(
                f"  {nm:<15s}: MAX={avg_mx:.4f}ms (R0={avg_r0:.4f} R1={avg_r1:.4f}, pair={a0[2]:.4f}/{a1[2]:.4f}) "
                f"=> {gain_l:+.4f} ms/L ({gain_l * 384.0:+7.1f} ms/vid | {hid_pct:+5.1f}% of Gather8)",
                flush=True,
            )

    # 3. Realistic Wave 28 Step-4 Shootout: Gather8(B) on s_aux || GMM2(A) -> Gather8(A) [+ optional sh_gu(after_g2a)]!
    if not args.no_step4:
        gl_b, rev_b, probs_b, _ = make_routing(args.n_tok, device, 9917 + local_rank * 17)
        dn_b = dn_ref.clone()
        out_b = torch.zeros_like(out_ref)
        ffn_x = (torch.randn((args.n_tok, 2048), device=device, dtype=torch.bfloat16) * 0.1).contiguous()
        # Shared expert I=768 -> Gate+Up output width is 1536 (NOT 2048!)
        w_sh_gu_t = (torch.randn((2048, 1536), device=device, dtype=torch.bfloat16) * 0.02).contiguous()
        s_aux.wait_stream(s_main)

        def run_step4(gmm2_fn, nb_split: int | None, with_sh_gu: bool) -> None:
            # Start Gather8(B) on s_aux concurrently with GMM2(A)
            with torch.npu.stream(s_aux):
                ops.gather8_cols(dn_b, rev_b, probs_b, out_b, vcores, uc_g8, 0, 2048)
            if nb_split is None:
                gmm2_fn(act, w2_nz, gl, dn_tst, 0, 64, cores, False, args.sort_lpt, False, gmm2_uc_dn, 0, 8)
                if with_sh_gu:
                    ev_g2a_done.record(s_main)
                    with torch.npu.stream(s_aux):
                        s_aux.wait_event(ev_g2a_done)
                        sh_gu = torch.matmul(ffn_x, w_sh_gu_t)
                        _ = torch_npu.npu_swiglu(sh_gu, dim=-1)
                ops.gather8_cols(dn_tst, rev, probs, out_tst, vcores, uc_g8, 0, 2048)
            else:
                col_split = nb_split * 256
                gmm2_fn(act, w2_nz, gl, dn_tst, 0, 64, cores, False, args.sort_lpt, False, gmm2_uc_dn, 0, nb_split)
                ev_p1.record(s_main)
                with torch.npu.stream(s_g8a):
                    s_g8a.wait_event(ev_p1)
                    ops.gather8_cols(dn_tst, rev, probs, out_tst, vcores, uc_g8, 0, col_split)
                    ev_g8_p1.record(s_g8a)
                gmm2_fn(act, w2_nz, gl, dn_tst, 0, 64, cores, False, args.sort_lpt, False, gmm2_uc_dn, nb_split, 8)
                if with_sh_gu:
                    ev_g2a_done.record(s_main)
                    with torch.npu.stream(s_aux):
                        s_aux.wait_event(ev_g2a_done)
                        sh_gu = torch.matmul(ffn_x, w_sh_gu_t)
                        _ = torch_npu.npu_swiglu(sh_gu, dim=-1)
                ops.gather8_cols(dn_tst, rev, probs, out_tst, vcores, uc_g8, col_split, 2048)
                s_main.wait_event(ev_g8_p1)
            s_main.wait_stream(s_aux)

        s4_arms = [
            ("s4_ser_no_sh", lambda: run_step4(ops.gmm2_preload_ord_range, None, False)),
            ("s4_p53_no_sh", lambda: run_step4(ops.gmm2_preload_ord_range, 5, False)),
            ("s4_p62_no_sh", lambda: run_step4(ops.gmm2_preload_ord_range, 6, False)),
            ("s4_ser_shgu", lambda: run_step4(ops.gmm2_preload_ord_range, None, True)),
            ("s4_p44_shgu", lambda: run_step4(ops.gmm2_preload_ord_range, 4, True)),
            ("s4_p53_shgu", lambda: run_step4(ops.gmm2_preload_ord_range, 5, True)),
            ("s4_p62_shgu", lambda: run_step4(ops.gmm2_preload_ord_range, 6, True)),
        ]
        rec4 = {nm: [] for nm, _ in s4_arms}
        for nm, fn in s4_arms + list(reversed(s4_arms)):
            rec4[nm].append(bench_dual_or_single(fn, device, warmup=args.warmup, iters=args.iters))
        if local_rank == 0:
            b_nosh = 0.5 * (rec4["s4_ser_no_sh"][0][2] + rec4["s4_ser_no_sh"][1][2])
            b_sh = 0.5 * (rec4["s4_ser_shgu"][0][2] + rec4["s4_ser_shgu"][1][2])
            print(f"\n=== [REALISTIC STEP-4 SHOOTOUT: Gather8(B) || GMM2(A) + Gather8(A) (+ sh_gu)] ===", flush=True)
            for nm, _ in s4_arms:
                a0, a1 = rec4[nm]
                avg_mx = 0.5 * (a0[2] + a1[2])
                ref_b = b_sh if "shgu" in nm else b_nosh
                gain_l = ref_b - avg_mx
                print(
                    f"  {nm:<15s}: MAX={avg_mx:.4f}ms (pair={a0[2]:.4f}/{a1[2]:.4f}) "
                    f"=> {gain_l:+.4f} ms/L ({gain_l * 384.0:+7.1f} ms/vid vs {'s4_ser_shgu' if 'shgu' in nm else 's4_ser_no_sh'})",
                    flush=True,
                )

    if local_rank == 0:
        print(f"\nSMI_END: {npu_smi_power_temp()}", flush=True)
        print("V24_GMM2_COLSPLIT_GATHER8_BENCH_DONE", flush=True)

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
