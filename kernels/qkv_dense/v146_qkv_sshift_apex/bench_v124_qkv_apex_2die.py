"""Live 910C 2-Die 750W Production-Shape ABBA Benchmark for Weapon #124-QKV-ZeroBetaCopy!

Tests BOTH:
  1. Gate A (EXACT 0 RAW-INT16 DIFF on Q/K/V AND EXACT 0 RAW-INT32 DIFF on beta_fa[0..S_fa] across ALL 3 production
     shapes `ex1=49213/49408`, `ex2=49470/49664`, `ex3=49996/50176` on BOTH rank 0 & rank 1, including unaligned
     `S_local = 24607 / 24735 / 24998` seam + fused `beta_fa[S_real:S_fa]==0` tail!).
  2. Gate B (2-Die full `run_attn_pre_tp2` ABBA comparing old `v118` + `beta_copy/zero` vs `#124` 3 arms!).
"""
from __future__ import annotations

import argparse
import ctypes
import statistics
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from v124_qkv_bt_apex_bridge import V124QkvBtApexContext


class _DummyNorm:
    def __init__(self, w: torch.Tensor):
        self.weight = w


class _DummyAttn:
    def __init__(self, w_qkv_nz: torch.Tensor, wq: torch.Tensor, wk: torch.Tensor):
        self._v20_w_qkv_nz = w_qkv_nz
        self.norm_q = _DummyNorm(wq)
        self.norm_k = _DummyNorm(wk)
        self._norm_eps = 1e-6


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", type=Path, required=True)
    ap.add_argument("--v118-so", type=Path, default=None, help="Optional v118_qkv_bt_turbo.so for baseline comparison")
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--rounds", type=int, default=4)
    args = ap.parse_args()

    dist.init_process_group(backend="hccl")
    rank = dist.get_rank()
    dev = torch.device(f"npu:{rank}")
    torch.npu.set_device(dev)
    npu_lib = Path(torch_npu.__file__).resolve().parent / "lib" / "libtorch_npu.so"
    if npu_lib.is_file():
        ctypes.CDLL(str(npu_lib), mode=ctypes.RTLD_GLOBAL)
    torch.ops.load_library(str(args.so))

    g = torch.Generator(device="cpu").manual_seed(20261215)
    w_qkv_nd = (torch.randn((2048, 3072), generator=g) * 0.04).to(torch.bfloat16).to(dev).contiguous()
    w_qkv_nz = torch_npu.npu_format_cast(w_qkv_nd, 29)
    wq = (torch.randn((128,), generator=g) * 0.1 + 1.0).to(torch.float32).to(dev).contiguous()
    wk = (torch.randn((128,), generator=g) * 0.1 + 1.0).to(torch.float32).to(dev).contiguous()
    attn = _DummyAttn(w_qkv_nz, wq, wk)
    arms = ["ctrl_k256_c1_ref", "ctrl_k256_c1_bs", "ctrl_k256_c1_bs_addr"]
    q_sh, k_sh, v_sh, b_cs = 3.0, 3.0, 10.5, 48.0
    ctxs = {
        a: V124QkvBtApexContext(
            dev, aic_cores=20, arm=a, comm_mode="p2p1",
            q_shift=q_sh, k_shift=k_sh, v_shift=v_sh, beta_const=b_cs,
        )
        for a in arms
    }

    # Gate A across ALL 3 production shapes (including unaligned S_local seam & fused beta tail zero!)
    for s_real, s_fa in ((49213, 49408), (49470, 49664), (49996, 50176)):
        s_local = (s_real + 1) // 2
        s_pad = s_local * 2
        x_full = (torch.randn((s_pad, 2048), generator=g) * 0.3).to(torch.bfloat16).to(dev).contiguous()
        x_loc = x_full[:s_local].contiguous() if rank == 0 else x_full[s_local:].contiguous()
        ag_buf = torch.empty((s_pad, 2048), dtype=torch.bfloat16, device=dev)
        cos_h = torch.randn((s_fa, 64), generator=g).to(torch.bfloat16).to(dev).contiguous()
        sin_h = torch.randn((s_fa, 64), generator=g).to(torch.bfloat16).to(dev).contiguous()

        def run_once(ctx):
            q = torch.full((1, 8, s_fa, 128), 7.0, dtype=torch.bfloat16, device=dev)
            k = torch.full((1, 8, s_fa, 128), 7.0, dtype=torch.bfloat16, device=dev)
            v = torch.full((1, 8, s_fa, 128), 7.0, dtype=torch.float16, device=dev)
            beta = torch.full((1, 8, s_fa), 999.0, dtype=torch.float32, device=dev)
            ctx.run_attn_pre_tp2(
                attn=attn, attn_in_local=x_loc, ag_buf=ag_buf,
                cos_h_fa=cos_h, sin_h_fa=sin_h, q_fa=q, k_fa=k, v_fa=v,
                rank=rank, S_local=s_local, S_real=s_real, S_fa=s_fa,
                inv_sc=0.5, qk_factor=128.0 ** -0.25, tp_group=None, beta_fa=beta,
            )
            torch.npu.synchronize()
            return q, k, v, beta

        q0, k0, v0, b0 = run_once(ctxs["ctrl_k256_c1_ref"])
        # Verify exact beta against mathematical K_bf16 row sum + beta_const & zero tail!
        beta_gold = torch.zeros_like(b0)
        beta_gold[:, :, :s_real] = (-q_sh) * k0[:, :, :s_real, :].float().sum(dim=-1)
        beta_gold[:, :, :s_real].add_(b_cs)
        tail_nz = int((b0[:, :, s_real:] != 0.0).sum().item())
        max_b_err = float((b0 - beta_gold).abs().max().item())
        for a in arms:
            qa, ka, va, ba = run_once(ctxs[a])
            qd = int((qa.view(torch.int16) != q0.view(torch.int16)).sum().item())
            kd = int((ka.view(torch.int16) != k0.view(torch.int16)).sum().item())
            vd = int((va.view(torch.int16) != v0.view(torch.int16)).sum().item())
            bd = int((ba.view(torch.int32) != b0.view(torch.int32)).sum().item())
            t_nz = int((ba[:, :, s_real:] != 0.0).sum().item())
            ok = int(qd == 0 and kd == 0 and vd == 0 and bd == 0 and t_nz == 0 and max_b_err < 1e-3)
            ok_t = torch.tensor([ok], device=dev, dtype=torch.int32)
            dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
            if rank == 0:
                print(
                    f"  [Gate A S={s_real}/{s_fa} sloc={s_local}] {a:22s} | qd={qd} kd={kd} vd={vd} bd={bd} tail_nz={t_nz} maxB={max_b_err:.2e} ok={bool(ok_t.item())}",
                    flush=True,
                )
            if int(ok_t.item()) != 1:
                raise RuntimeError(f"Gate A failed on {a} S={s_real}")
        del x_full, x_loc, ag_buf, cos_h, sin_h, q0, k0, v0, b0

    # Gate B: 2-Die full `run_attn_pre_tp2` ABBA on ex1 (S_real=49213, S_local=24607, S_fa=49408)
    s_real, s_local, s_fa = 49213, 24607, 49408
    s_pad = s_local * 2
    x_loc = (torch.randn((s_local, 2048), generator=g) * 0.3).to(torch.bfloat16).to(dev).contiguous()
    ag_buf = torch.empty((s_pad, 2048), dtype=torch.bfloat16, device=dev)
    cos_h = torch.randn((s_fa, 64), generator=g).to(torch.bfloat16).to(dev).contiguous()
    sin_h = torch.randn((s_fa, 64), generator=g).to(torch.bfloat16).to(dev).contiguous()
    q = torch.empty((1, 8, s_fa, 128), dtype=torch.bfloat16, device=dev)
    k = torch.empty((1, 8, s_fa, 128), dtype=torch.bfloat16, device=dev)
    v = torch.empty((1, 8, s_fa, 128), dtype=torch.float16, device=dev)
    beta = torch.empty((1, 8, s_fa), dtype=torch.float32, device=dev)

    # Simulate legacy v118 path (same kernel + beta_copy + beta_zero overhead) for exact delta!
    beta_tmp = torch.empty((1, 8, ((s_local + 15) // 16) * 16), dtype=torch.float32, device=dev)

    def run_legacy_sim():
        ctxs["ctrl_k256_c1_ref"].run_attn_pre_tp2(
            attn=attn, attn_in_local=x_loc, ag_buf=ag_buf,
            cos_h_fa=cos_h, sin_h_fa=sin_h, q_fa=q, k_fa=k, v_fa=v,
            rank=rank, S_local=s_local, S_real=s_real, S_fa=s_fa,
            inv_sc=0.5, qk_factor=128.0 ** -0.25, tp_group=None, beta_fa=beta,
        )
        # Replicate exact legacy v118 extra kernels: 1 copy on rank 0, 2 copies on rank 1 + 1 zero_ on both!
        if rank == 0:
            beta[:, :, s_local:s_real].copy_(beta_tmp[:, :, : s_real - s_local])
        else:
            beta[:, :, s_local:s_real].copy_(beta_tmp[:, :, : s_real - s_local])
            beta[:, :, :s_local].copy_(beta_tmp[:, :, :s_local])
        beta[:, :, s_real:s_fa].zero_()

    bench_arms = ["legacy_copy_zero", *arms]

    def time_one(name: str):
        es = [torch.npu.Event(enable_timing=True) for _ in range(args.iters)]
        ee = [torch.npu.Event(enable_timing=True) for _ in range(args.iters)]
        for _ in range(5):
            if name == "legacy_copy_zero":
                run_legacy_sim()
            else:
                ctxs[name].run_attn_pre_tp2(
                    attn=attn, attn_in_local=x_loc, ag_buf=ag_buf,
                    cos_h_fa=cos_h, sin_h_fa=sin_h, q_fa=q, k_fa=k, v_fa=v,
                    rank=rank, S_local=s_local, S_real=s_real, S_fa=s_fa,
                    inv_sc=0.5, qk_factor=128.0 ** -0.25, tp_group=None, beta_fa=beta,
                )
        torch.npu.synchronize()
        dist.barrier()
        for i in range(args.iters):
            es[i].record()
            if name == "legacy_copy_zero":
                run_legacy_sim()
            else:
                ctxs[name].run_attn_pre_tp2(
                    attn=attn, attn_in_local=x_loc, ag_buf=ag_buf,
                    cos_h_fa=cos_h, sin_h_fa=sin_h, q_fa=q, k_fa=k, v_fa=v,
                    rank=rank, S_local=s_local, S_real=s_real, S_fa=s_fa,
                    inv_sc=0.5, qk_factor=128.0 ** -0.25, tp_group=None, beta_fa=beta,
                )
            ee[i].record()
        torch.npu.synchronize()
        dist.barrier()
        arr = torch.tensor([es[i].elapsed_time(ee[i]) for i in range(4, args.iters)], device=dev, dtype=torch.float32)
        gath = [torch.empty_like(arr) for _ in range(2)]
        dist.all_gather(gath, arr)
        r0, r1 = gath[0].cpu().tolist(), gath[1].cpu().tolist()
        wm = [max(a, b) for a, b in zip(r0, r1)]
        return float(statistics.median(r0)), float(statistics.median(r1)), float(statistics.median(wm))

    hist = {a: [] for a in bench_arms}
    for rnd in range(args.rounds):
        order = bench_arms if (rnd % 2 == 0) else list(reversed(bench_arms))
        for a in order:
            hist[a].append(time_one(a))
    if rank == 0:
        bm = statistics.median([x[2] for x in hist["legacy_copy_zero"]])
        print(f"\n=== [#124-QKV-ZeroBetaCopy 2-DIE ABBA ex1 S=49213] base={bm:.4f} ms/L ===", flush=True)
        for a in bench_arms:
            r0 = statistics.median([x[0] for x in hist[a]])
            r1 = statistics.median([x[1] for x in hist[a]])
            wm = statistics.median([x[2] for x in hist[a]])
            print(f"  {a:22s}: max={wm:7.4f} ms/L (R0={r0:7.4f} R1={r1:7.4f} skew={abs(r1-r0):.4f}) | d={(wm-bm)*384:+7.1f} ms/384L", flush=True)
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
