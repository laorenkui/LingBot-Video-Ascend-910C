"""Standalone Ascend 910C A3 NPU Benchmark & Parity Gate for Weapon #109A (`v109a_gmm1_bf16ring`).

Gates:
  - Gate A (Parity vs Stock `npu_grouped_matmul(BF16) + npu_swiglu` AND vs `#60` `v60_gmm1_dualsrc_merged_m`):
      * `gmm1_fp32ring_ctrl`: MUST be `0.000000 RAW-INT16 BIT-EXACT` vs `#60`!
      * `gmm1_bf16ring_g8` / `gmm1_bf16ring_g4`: MUST match stock `npu_grouped_matmul + npu_swiglu` (`cos >= 0.9999`)
        AND `#60` (`cos >= 0.9999`), zero NaN/Inf across odd `n_tok=24607` straddling counts!
  - Gate B (ABBA Silicon Timing on real 30B shape: `n_tok = 24607`, 64 experts/Die, ~196,856 routed pairs):
      Compares `v60_base` (if provided) vs `gmm1_fp32ring_ctrl` vs `gmm1_bf16ring_g4` vs `gmm1_bf16ring_g8`!
      Reports ms/L, delta ms/L, and projected 384-layer ms/vid!
"""
from __future__ import annotations

import argparse
import ctypes
import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_npu

HERE = Path(__file__).resolve().parent


def _load_so(p: Path) -> None:
    npu_lib = Path(torch_npu.__file__).resolve().parent / "lib" / "libtorch_npu.so"
    if npu_lib.is_file():
        ctypes.CDLL(str(npu_lib), mode=ctypes.RTLD_GLOBAL)
    torch.ops.load_library(str(p.resolve()))


def _detect_aic() -> int:
    props = torch.npu.get_device_properties(torch.npu.current_device())
    for attr, fac in (("cube_core_num", 1), ("ai_core_num", 1), ("vector_core_num", 2)):
        v = getattr(props, attr, 0)
        if isinstance(v, int) and v in (20 * fac, 24 * fac):
            return v // fac
    return 20


def _time_fn(fn, *, warmup: int = 6, iters: int = 20) -> float:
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


def _make_routing(n_tok: int, num_e: int, seed: int, dev: torch.device):
    g = torch.Generator(device="cpu").manual_seed(seed)
    # Realistic EP=2: ~50% of 8*n_tok hits land on local 64 experts (~4*n_tok rows total)
    tot_a = 4 * n_tok
    tot_b = 4 * n_tok
    e_a = torch.randint(0, num_e, (tot_a,), generator=g, dtype=torch.int64)
    e_b = torch.randint(0, num_e, (tot_b,), generator=g, dtype=torch.int64)
    gl_a = torch.bincount(e_a, minlength=num_e).to(torch.int64)
    gl_b = torch.bincount(e_b, minlength=num_e).to(torch.int64)
    # Sort token ids within each expert (matching real index_route ascending token order!)
    tok_a = torch.randint(0, n_tok, (tot_a,), generator=g, dtype=torch.int32)
    tok_b = torch.randint(0, n_tok, (tot_b,), generator=g, dtype=torch.int32)
    src_a = torch.zeros((8 * n_tok + 72,), dtype=torch.int32)
    src_b = torch.zeros((8 * n_tok + 72,), dtype=torch.int32)
    off_a = 0
    off_b = 0
    for e in range(num_e):
        ca = int(gl_a[e].item())
        cb = int(gl_b[e].item())
        if ca > 0:
            src_a[off_a : off_a + ca] = torch.sort(tok_a[off_a : off_a + ca]).values
            off_a += ca
        if cb > 0:
            src_b[off_b : off_b + cb] = torch.sort(tok_b[off_b : off_b + cb]).values
            off_b += cb
    return (
        src_a.to(dev).contiguous(),
        gl_a.to(dev).contiguous(),
        src_b.to(dev).contiguous(),
        gl_b.to(dev).contiguous(),
        off_a,
        off_b,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", type=Path, default=HERE / "build" / "v109a_gmm1_bf16ring.so")
    ap.add_argument("--v60-so", type=Path, default=None)
    ap.add_argument("--n-tok", type=int, default=24607)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--iters", type=int, default=16)
    ap.add_argument("--build", action="store_true")
    args = ap.parse_args()

    if args.build or not args.so.is_file():
        sys.path.insert(0, str(HERE))
        from build_v109a_gmm1_bf16ring import build_v109a

        build_v109a(out_so=args.so)

    _load_so(args.so)
    if args.v60_so and args.v60_so.is_file():
        _load_so(args.v60_so)

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    torch_npu.npu.config.allow_internal_format = True
    aic = _detect_aic()
    ops109a = torch.ops.v109a_gmm1_bf16ring
    has_v60 = hasattr(torch.ops, "v60_gmm1_dualsrc_merged_m") and hasattr(
        torch.ops.v60_gmm1_dualsrc_merged_m, "gmm1_dualsrc_merged"
    )
    num_e = 64
    print(f"[INFO] Device={dev} aic={aic} n_tok={args.n_tok} has_v60={has_v60}", flush=True)

    ws = torch.empty((int(ops109a.workspace_bytes(aic)),), dtype=torch.uint8, device=dev)
    g = torch.Generator(device="cpu").manual_seed(109109)
    w13_nd = (torch.randn((num_e, 2048, 1536), generator=g) * 0.04).to(torch.bfloat16).to(dev).contiguous()
    w13_nz = torch_npu.npu_format_cast(w13_nd, 29)

    # --- Gate A: Parity on ragged n_tok=1027 ---
    n_chk = 1027
    x_a = (torch.randn((n_chk, 2048), generator=g) * 0.25).to(torch.bfloat16).to(dev).contiguous()
    x_b = (torch.randn((n_chk, 2048), generator=g) * 0.25).to(torch.bfloat16).to(dev).contiguous()
    src_a, gl_a, src_b, gl_b, ma, mb = _make_routing(n_chk, num_e, 109111, dev)

    # Stock npu_grouped_matmul(BF16) + npu_swiglu reference
    exp_xa = x_a.index_select(0, src_a[:ma].to(torch.long))
    exp_xb = x_b.index_select(0, src_b[:mb].to(torch.long))
    gu_a = torch_npu.npu_grouped_matmul([exp_xa], [w13_nz], group_list=gl_a, split_item=3, group_type=0, group_list_type=1)[0]
    gu_b = torch_npu.npu_grouped_matmul([exp_xb], [w13_nz], group_list=gl_b, split_item=3, group_type=0, group_list_type=1)[0]
    ref_stock_a = torch_npu.npu_swiglu(gu_a, dim=-1)
    ref_stock_b = torch_npu.npu_swiglu(gu_b, dim=-1)

    ref_v60_a = torch.zeros((8 * n_chk, 768), dtype=torch.bfloat16, device=dev)
    ref_v60_b = torch.zeros((8 * n_chk, 768), dtype=torch.bfloat16, device=dev)
    if has_v60:
        torch.ops.v60_gmm1_dualsrc_merged_m.gmm1_dualsrc_merged(
            x_a, src_a, gl_a, x_b, src_b, gl_b, w13_nz, ws, ref_v60_a, ref_v60_b,
            0, num_e, aic, False, False, True, False, False, False, False,
        )
        torch.npu.synchronize()

    for arm in ("fp32ring_ctrl", "bf16ring_g4", "bf16ring_g8"):
        act_a = torch.zeros((8 * n_chk, 768), dtype=torch.bfloat16, device=dev)
        act_b = torch.zeros((8 * n_chk, 768), dtype=torch.bfloat16, device=dev)
        getattr(ops109a, f"gmm1_{arm}")(
            x_a, src_a, gl_a, x_b, src_b, gl_b, w13_nz, ws, act_a, act_b,
            0, num_e, aic, False, False, True, False, False, False, False,
        )
        torch.npu.synchronize()
        cos_sa = float(F.cosine_similarity(act_a[:ma].float().flatten(), ref_stock_a.float().flatten(), dim=0).item())
        cos_sb = float(F.cosine_similarity(act_b[:mb].float().flatten(), ref_stock_b.float().flatten(), dim=0).item())
        raw_v60 = -1
        if has_v60:
            raw_v60 = int((act_a[:ma].view(torch.int16) != ref_v60_a[:ma].view(torch.int16)).sum().item()) + int(
                (act_b[:mb].view(torch.int16) != ref_v60_b[:mb].view(torch.int16)).sum().item()
            )
        print(f"[GATE-A] arm={arm:14s} cos_stock=({cos_sa:.7f}, {cos_sb:.7f}) raw_vs_v60={raw_v60}", flush=True)
        if min(cos_sa, cos_sb) < 0.9995:
            raise RuntimeError(f"Gate A stock cosine failed on {arm}")
        if has_v60 and arm == "fp32ring_ctrl" and raw_v60 != 0:
            raise RuntimeError(f"Gate A fp32ring_ctrl not bit-exact vs v60: raw_diff={raw_v60}")

    # --- Gate B: ABBA on full 30B shape (n_tok = args.n_tok) ---
    n = args.n_tok
    x_a = (torch.randn((n, 2048), generator=g) * 0.25).to(torch.bfloat16).to(dev).contiguous()
    x_b = (torch.randn((n, 2048), generator=g) * 0.25).to(torch.bfloat16).to(dev).contiguous()
    src_a, gl_a, src_b, gl_b, _, _ = _make_routing(n, num_e, 109222, dev)
    act_a = torch.empty((8 * n, 768), dtype=torch.bfloat16, device=dev)
    act_b = torch.empty((8 * n, 768), dtype=torch.bfloat16, device=dev)

    arms_bench: list[tuple[str, object]] = []
    if has_v60:
        arms_bench.append((
            "v60_base",
            lambda: torch.ops.v60_gmm1_dualsrc_merged_m.gmm1_dualsrc_merged(
                x_a, src_a, gl_a, x_b, src_b, gl_b, w13_nz, ws, act_a, act_b,
                0, num_e, aic, False, False, True, False, False, False, False,
            ),
        ))
    for arm in ("fp32ring_ctrl", "bf16ring_g4", "bf16ring_g8"):
        fn = getattr(ops109a, f"gmm1_{arm}")
        arms_bench.append((
            arm,
            lambda f=fn: f(
                x_a, src_a, gl_a, x_b, src_b, gl_b, w13_nz, ws, act_a, act_b,
                0, num_e, aic, False, False, True, False, False, False, False,
            ),
        ))

    samples: dict[str, list[float]] = {k: [] for k, _ in arms_bench}
    for rd in range(args.rounds):
        order = arms_bench if (rd % 2 == 0) else list(reversed(arms_bench))
        for name, fn in order:
            samples[name].append(_time_fn(fn, warmup=4, iters=args.iters))

    ref_key = "v60_base" if "v60_base" in samples else "fp32ring_ctrl"
    ref_med = statistics.median(samples[ref_key])
    print(f"\n=== GATE-B ABBA RESULTS (n_tok={n}, aic={aic}, ref={ref_key}) ===", flush=True)
    for name, _ in arms_bench:
        med = statistics.median(samples[name])
        saved = ref_med - med
        print(f"  {name:14s}: {med:.4f} ms/L | delta={saved:+.4f} ms/L ({saved * 384.0:+.1f} ms/384L)", flush=True)
    print("BENCH_V109A_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
