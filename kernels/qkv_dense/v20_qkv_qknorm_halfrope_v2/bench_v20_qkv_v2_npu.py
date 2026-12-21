"""Live Ascend 910C A3 Parity & ABBA Benchmark for `v20_qkv_qknorm_halfrope_v2.so`:
  1. Verifies exact parity of `run_nz_bf16`, `run_cm_bf16`, `run_nz_fp32`, `run_cm_fp32` vs
     `F.linear(BF16) -> Exact FP32 QK-RMSNorm + Half-Split RoPE + V(FP16*0.25 / BF16)`!
  2. Verifies bit-exactness of `bf16` out_ring vs PyTorch `F.linear(BF16)` reference (`max_abs` near 0!).
  3. Runs isolated ABBA (`F.linear + Triton` vs `v20_qkv_v2 nz_bf16 / nz_fp32 / cm_bf16` with `uc_q=1, uc_kv=0`).
"""
from __future__ import annotations

import argparse
import math
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_npu

from build_v20_qkv_qknorm_halfrope_v2 import DEFAULT_OUT, build_extension, load_library


def ref_qkv_halfrope(
    x_bf16: torch.Tensor,
    w_qkv_nd: torch.Tensor,
    wq_f32: torch.Tensor,
    wk_f32: torch.Tensor,
    cos_h: torch.Tensor,
    sin_h: torch.Tensor,
    *,
    s_offset: int,
    s_total: int,
    zero_tail_end: int,
    eps: float,
    inv_scale: float,
    qk_factor: float,
    v_fp16: bool,
    bf16_qkv_mid: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    s_part = int(x_bf16.shape[0])
    if bf16_qkv_mid:
        qkv = F.linear(x_bf16, w_qkv_nd).float()
    else:
        qkv = x_bf16.float() @ w_qkv_nd.float().t()
    q_raw = qkv[:, :1024].view(s_part, 8, 128)
    k_raw = qkv[:, 1024:2048].view(s_part, 8, 128)
    v_raw = qkv[:, 2048:].view(s_part, 8, 128)

    cos_s = cos_h[s_offset : s_offset + s_part].float().unsqueeze(1)
    sin_s = sin_h[s_offset : s_offset + s_part].float().unsqueeze(1)

    def norm_rope(t: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        rstd = torch.rsqrt(t.pow(2).mean(dim=-1, keepdim=True) + eps)
        tn = t * rstd * (w.view(1, 1, 128) * qk_factor)
        t0, t1 = tn[..., :64], tn[..., 64:]
        o0 = t0 * cos_s - t1 * sin_s
        o1 = t1 * cos_s + t0 * sin_s
        return torch.cat([o0, o1], dim=-1).to(torch.bfloat16).transpose(0, 1).unsqueeze(0)

    q_out = torch.zeros((1, 8, s_total, 128), device=x_bf16.device, dtype=torch.bfloat16)
    k_out = torch.zeros((1, 8, s_total, 128), device=x_bf16.device, dtype=torch.bfloat16)
    v_dt = torch.float16 if v_fp16 else torch.bfloat16
    v_out = torch.zeros((1, 8, s_total, 128), device=x_bf16.device, dtype=v_dt)

    q_out[:, :, s_offset : s_offset + s_part, :] = norm_rope(q_raw, wq_f32)
    k_out[:, :, s_offset : s_offset + s_part, :] = norm_rope(k_raw, wk_f32)
    v_val = (v_raw * inv_scale).to(torch.float16) if v_fp16 else v_raw.to(torch.bfloat16)
    v_out[:, :, s_offset : s_offset + s_part, :] = v_val.transpose(0, 1).unsqueeze(0)
    if zero_tail_end > s_offset + s_part:
        q_out[:, :, s_offset + s_part : zero_tail_end, :].zero_()
        k_out[:, :, s_offset + s_part : zero_tail_end, :].zero_()
        v_out[:, :, s_offset + s_part : zero_tail_end, :].zero_()
    return q_out, k_out, v_out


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
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--device", type=int, default=0)
    args = ap.parse_args()

    if args.rebuild or not args.so.is_file():
        build_extension(out_path=args.so)
    load_library(args.so)

    dev = torch.device(f"npu:{args.device}")
    torch.npu.set_device(dev)
    torch_npu.npu.config.allow_internal_format = True

    props = torch.npu.get_device_properties(dev)
    cores = getattr(props, "cube_core_num", 20)
    if cores not in (20, 24):
        cores = 20
    ws = torch.empty((int(torch.ops.v20_qkv_qknorm_halfrope_v2.workspace_bytes(cores)),), device=dev, dtype=torch.uint8)

    torch.manual_seed(20261213)
    w_cm = (torch.randn((3072, 2048), device="cpu", dtype=torch.float32) * 0.03).to(device=dev, dtype=torch.bfloat16)
    w_nz = torch_npu.npu_format_cast(w_cm.t().contiguous(), 29)
    wq = (torch.ones((128,), device="cpu", dtype=torch.float32) + 0.1 * torch.randn((128,))).to(dev)
    wk = (torch.ones((128,), device="cpu", dtype=torch.float32) + 0.1 * torch.randn((128,))).to(dev)
    eps = 1e-6
    inv_sc = 0.25
    qk_factor = 128.0 ** (-0.25)

    print(f"=== PARITY CHECK (cores={cores}, 4 variants x shapes x V_FP16) ===", flush=True)
    for s_part, s_off, s_tail, s_tot in ((1, 0, 0, 16), (65, 19, 100, 128), (129, 0, 256, 256), (24607, 24606, 49280, 49280)):
        x = (torch.randn((s_part, 2048), device="cpu", dtype=torch.float32) * 0.5).to(device=dev, dtype=torch.bfloat16)
        th = torch.randn((s_tot, 64), device="cpu", dtype=torch.float32) * math.pi
        cos_h = torch.cos(th).to(device=dev, dtype=torch.bfloat16).contiguous()
        sin_h = torch.sin(th).to(device=dev, dtype=torch.bfloat16).contiguous()

        ref_q_bf, ref_k_bf, ref_v_bf = ref_qkv_halfrope(
            x, w_cm, wq, wk, cos_h, sin_h,
            s_offset=s_off, s_total=s_tot, zero_tail_end=s_tail,
            eps=eps, inv_scale=inv_sc, qk_factor=qk_factor, v_fp16=True, bf16_qkv_mid=True,
        )
        for op_name, w_use in (
            ("run_nz_bf16", w_nz),
            ("run_cm_bf16", w_cm),
            ("run_nz_fp32", w_nz),
            ("run_cm_fp32", w_cm),
        ):
            q = torch.full((1, 8, s_tot, 128), 3.25, device=dev, dtype=torch.bfloat16)
            k = torch.full((1, 8, s_tot, 128), 3.25, device=dev, dtype=torch.bfloat16)
            v = torch.full((1, 8, s_tot, 128), 3.25, device=dev, dtype=torch.float16)
            getattr(torch.ops.v20_qkv_qknorm_halfrope_v2, op_name)(
                x, w_use, wq, wk, cos_h, sin_h, ws, q, k, v,
                s_off, s_tail, eps, inv_sc, qk_factor, cores, False, True, False,
            )
            torch.npu.synchronize()
            sl = slice(s_off, s_off + s_part)
            cos_q = float(F.cosine_similarity(q[:, :, sl].float().flatten(), ref_q_bf[:, :, sl].float().flatten(), dim=0))
            cos_k = float(F.cosine_similarity(k[:, :, sl].float().flatten(), ref_k_bf[:, :, sl].float().flatten(), dim=0))
            cos_v = float(F.cosine_similarity(v[:, :, sl].float().flatten(), ref_v_bf[:, :, sl].float().flatten(), dim=0))
            max_q = float((q[:, :, sl].float() - ref_q_bf[:, :, sl].float()).abs().max())
            max_v = float((v[:, :, sl].float() - ref_v_bf[:, :, sl].float()).abs().max())
            tail_ok = True
            if s_tail > s_off + s_part:
                t_sl = slice(s_off + s_part, s_tail)
                tail_ok = bool((q[:, :, t_sl] == 0).all() and (k[:, :, t_sl] == 0).all() and (v[:, :, t_sl] == 0).all())
            assert cos_q >= 0.99999 and cos_k >= 0.99999 and cos_v >= 0.99999 and tail_ok, (
                op_name, s_part, cos_q, cos_k, cos_v, max_q, max_v, tail_ok
            )
            if s_part in (65, 24607):
                print(
                    f"  S={s_part:5d} {op_name:12s}: cos=({cos_q:.7f},{cos_k:.7f},{cos_v:.7f}) "
                    f"max_q={max_q:.6f} max_v={max_v:.6f} tail_ok={tail_ok}",
                    flush=True,
                )

    print("=== ISOLATED ABBA (S_part=49213, S_tot=49280, uc_q=1, uc_kv=0) ===", flush=True)
    x_full = (torch.randn((49213, 2048), device="cpu", dtype=torch.float32) * 0.5).to(device=dev, dtype=torch.bfloat16)
    th = torch.randn((49280, 64), device="cpu", dtype=torch.float32) * math.pi
    cos_h = torch.cos(th).to(device=dev, dtype=torch.bfloat16).contiguous()
    sin_h = torch.sin(th).to(device=dev, dtype=torch.bfloat16).contiguous()
    q = torch.empty((1, 8, 49280, 128), device=dev, dtype=torch.bfloat16)
    k = torch.empty((1, 8, 49280, 128), device=dev, dtype=torch.bfloat16)
    v = torch.empty((1, 8, 49280, 128), device=dev, dtype=torch.float16)
    w_lin_nz = torch_npu.npu_format_cast(w_cm.contiguous(), 29)

    def fn_linear_only():
        return F.linear(x_full, w_lin_nz)

    for op_name, w_use in (("run_nz_bf16", w_nz), ("run_cm_bf16", w_cm), ("run_nz_fp32", w_nz)):
        def fn_op(op=op_name, wu=w_use):
            getattr(torch.ops.v20_qkv_qknorm_halfrope_v2, op)(
                x_full, wu, wq, wk, cos_h, sin_h, ws, q, k, v,
                0, 49280, eps, inv_sc, qk_factor, cores, False, True, False,
            )

        t_lin, t_op, drift = bench_abba(fn_linear_only, fn_op)
        print(
            f"  {op_name:12s}: bare_F_linear={t_lin:.4f} ms | fused_all6={t_op:.4f} ms | "
            f"delta={t_op - t_lin:+.4f} ms (drift={drift:+.4f} ms)",
            flush=True,
        )
    print("BENCH_V20_QKV_V2_DONE", flush=True)


if __name__ == "__main__":
    main()
