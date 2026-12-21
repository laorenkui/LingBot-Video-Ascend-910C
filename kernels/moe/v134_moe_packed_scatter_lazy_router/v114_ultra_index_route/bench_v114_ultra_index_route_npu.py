"""Hardware Parity & Interleaved ABBA Benchmark for Weapon #114 (`v114_ultra_index_route`) on Ascend 910C A3.

Gate A:
  - Verifies 0.000000 BIT-EXACT parity on `gl`, `src_tok`, `reverse`, AND `scratch[offsets, counts]` against
    production `v24_gmm1_partial_a_l1.index_route_v33` across BOTH uniform AND skewed hot-expert distributions
    (testing `AsyncFlushInterior` mid-loop double-buffered flushes!) and `rows in (4193, 24607)`.

Gate B:
  - Interleaved ABBA @ `rows=24607` comparing:
      1. `v33_legacy`    (production 4-kernel `-O2` `index_route_v33`)
      2. `v34_legacy`    (legacy 1-kernel `-O2` `index_route`)
      3. `v114_3k`       (new 3-kernel `-O3+dcci+addr` + Vectorized Prefix + 4-bank hist + 4-slot commit)
      4. `v114_1k_ffts`  (new 1-kernel `-O3+dcci+addr` FFTS + `flag_base` + Vectorized Prefix + v3.3 offsets!)
  - Reports per-call `ms/call` AND `x768 calls/vid` (Route A + Route B across 384 layers!).
"""
from __future__ import annotations

import argparse
import ctypes
import os
import statistics
from pathlib import Path

import torch

try:
    import torch_npu
except ImportError as exc:
    raise SystemExit("bench_v114_ultra_index_route_npu.py must be run on an Ascend NPU host with torch_npu") from exc

HERE = Path(__file__).resolve().parent


def _load_so(so_path: Path) -> None:
    npu_lib = Path(torch_npu.__file__).resolve().parent / "lib" / "libtorch_npu.so"
    if npu_lib.is_file():
        ctypes.CDLL(str(npu_lib), mode=ctypes.RTLD_GLOBAL)
    torch.ops.load_library(str(so_path))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", type=Path, default=HERE / "build" / "v114_ultra_index_route.so")
    ap.add_argument("--ref-so", type=Path, default=None)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--vec", type=int, default=40)
    ap.add_argument("--rows", type=int, default=24607)
    ap.add_argument("--warmup", type=int, default=12)
    ap.add_argument("--iters", type=int, default=80)
    ap.add_argument("--rounds", type=int, default=3)
    args = ap.parse_args()

    torch.npu.set_device(args.device)
    dev = torch.device(f"npu:{args.device}")
    _load_so(args.so.resolve())
    ops114 = torch.ops.v114_ultra_index_route

    fn_v33, fn_v34 = None, None
    cands = []
    if args.ref_so is not None:
        cands.append(args.ref_so)
    ev = os.environ.get("V24_GMM1_SO", "").strip()
    if ev:
        cands.append(Path(ev))
    cands.extend([
        Path("/opt/atomgit/h3_work/ascend-video-gen-competition/submission/LingBot-Video/src/native/v24_gmm1_partial_a_l1.so"),
        Path("/opt/atomgit/h3_work/ascend-video-gen-competition/submission/LingBot-Video/src/native/v19_moe_index_gmm1.so"),
    ])
    for p in cands:
        if p.is_file():
            _load_so(p.resolve())
            for ns_n in ("v24_gmm1_partial_a_l1", "v19_moe_index_gmm1"):
                ns = getattr(torch.ops, ns_n, None)
                if ns is not None and hasattr(ns, "index_route_v33"):
                    fn_v33 = ns.index_route_v33
                    fn_v34 = getattr(ns, "index_route", None)
                    break
            if fn_v33 is not None:
                break
    print(f"[INFO] Loaded v114={args.so}, vec={args.vec}, has_v33={fn_v33 is not None}, has_v34={fn_v34 is not None}", flush=True)

    scr_elems = int(ops114.scratch_elems(args.vec))
    meta = args.vec * 64
    g = torch.Generator(device="cpu").manual_seed(114009)

    # ---------------- Gate A: Parity (Uniform + Hot-Skewed) ----------------
    print("\n=== Gate A: Parity (gl, src_tok, reverse, scratch[offsets, counts]) ===", flush=True)
    for rows in (4193, args.rows):
        for tag in ("uniform", "hot_skew"):
            if tag == "uniform":
                idx = torch.randint(0, 128, (rows, 8), generator=g, dtype=torch.int32).to(dev).contiguous()
            else:
                # 60% of tokens hit experts 0..7 so ecnt exceeds kFlushCap=128 multiple times per core!
                raw = torch.randint(0, 128, (rows, 8), generator=g, dtype=torch.int32)
                hot_mask = torch.rand((rows, 8), generator=g) < 0.60
                idx = torch.where(hot_mask, torch.randint(0, 8, (rows, 8), generator=g, dtype=torch.int32), raw).to(dev).contiguous()

            for lo in (0, 64):
                tok_ref = torch.zeros((rows * 8 + 72,), dtype=torch.int32, device=dev)
                rev_ref = torch.empty((rows, 8), dtype=torch.int32, device=dev)
                gl_ref = torch.empty((64,), dtype=torch.int64, device=dev)
                scr_ref = torch.zeros((scr_elems,), dtype=torch.int32, device=dev)
                if fn_v33 is not None:
                    fn_v33(idx, tok_ref, rev_ref, gl_ref, scr_ref, lo, args.vec)
                else:
                    ops114.route_3k(idx, tok_ref, rev_ref, gl_ref, scr_ref, lo, args.vec)
                torch.npu.synchronize()
                valid = int(gl_ref.sum().item())

                for arm in ("3k", "1k_ffts"):
                    tok_t = torch.zeros_like(tok_ref)
                    rev_t = torch.empty_like(rev_ref)
                    gl_t = torch.empty_like(gl_ref)
                    scr_t = torch.zeros_like(scr_ref)
                    if arm == "3k":
                        ops114.route_3k(idx, tok_t, rev_t, gl_t, scr_t, lo, args.vec)
                    else:
                        ops114.route_1k_ffts(idx, tok_t, rev_t, gl_t, scr_t, lo, args.vec, 0 if lo == 0 else 2)
                    torch.npu.synchronize()
                    ok_gl = bool(torch.equal(gl_ref, gl_t))
                    ok_rv = bool(torch.equal(rev_ref, rev_t))
                    ok_tk = True if valid == 0 else bool(torch.equal(tok_ref[:valid], tok_t[:valid]))
                    ok_sc = bool(torch.equal(scr_ref[: 2 * meta], scr_t[: 2 * meta]))
                    print(f"  rows={rows:5d} {tag:8s} lo={lo:2d} arm={arm:7s} | valid={valid:6d} eq=(gl:{ok_gl} rev:{ok_rv} tok:{ok_tk} scr:{ok_sc})", flush=True)
                    if not (ok_gl and ok_rv and ok_tk and ok_sc):
                        raise SystemExit(f"GATE A FAIL rows={rows} {tag} lo={lo} arm={arm}")

    # ---------------- Gate B: Interleaved ABBA ----------------
    rows = args.rows
    print(f"\n=== Gate B: Interleaved ABBA @ rows={rows}, vec={args.vec} (2 calls/L -> x768/vid) ===", flush=True)
    idx = torch.randint(0, 128, (rows, 8), generator=g, dtype=torch.int32).to(dev).contiguous()
    tok = torch.zeros((rows * 8 + 72,), dtype=torch.int32, device=dev)
    rev = torch.empty((rows, 8), dtype=torch.int32, device=dev)
    gl = torch.empty((64,), dtype=torch.int64, device=dev)
    scr = torch.zeros((scr_elems,), dtype=torch.int32, device=dev)

    def _time(fn) -> float:
        for _ in range(args.warmup):
            fn()
        torch.npu.synchronize()
        ev0, ev1 = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        ev0.record()
        for _ in range(args.iters):
            fn()
        ev1.record()
        torch.npu.synchronize()
        return float(ev0.elapsed_time(ev1)) / float(args.iters)

    runners: list[tuple[str, object]] = []
    if fn_v33 is not None:
        runners.append(("v33_legacy_4k", lambda: fn_v33(idx, tok, rev, gl, scr, 0, args.vec)))
    if fn_v34 is not None:
        runners.append(("v34_legacy_1k", lambda: fn_v34(idx, tok, rev, gl, scr, 0, args.vec)))
    runners.append(("v114_3k", lambda: ops114.route_3k(idx, tok, rev, gl, scr, 0, args.vec)))
    runners.append(("v114_1k_ffts", lambda: ops114.route_1k_ffts(idx, tok, rev, gl, scr, 0, args.vec, 0)))

    res: dict[str, list[float]] = {k: [] for k, _ in runners}
    for r in range(args.rounds):
        order = runners if (r % 2 == 0) else list(reversed(runners))
        for nm, fn in order:
            res[nm].append(_time(fn))

    base_key = "v33_legacy_4k" if "v33_legacy_4k" in res else "v114_3k"
    base_med = statistics.median(res[base_key])
    for nm, _ in runners:
        med = statistics.median(res[nm])
        d_call = med - base_med
        print(
            f"  {nm:15s}: median={med:.4f} ms/call ({med*2:.4f} ms/2calls) "
            f"| vs_base={d_call:+.4f} ms/call ({d_call*384.0:+.1f} ms/1call*384, {d_call*768.0:+.1f} ms/2calls*384)",
            flush=True,
        )


if __name__ == "__main__":
    main()
