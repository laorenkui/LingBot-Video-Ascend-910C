"""Live 910C Gate A (0.000000 RAW-INT16 Parity) + Gate B (Wave-Aligned + Coherent Cached dn_a ABBA) for Weapon #115B."""
from __future__ import annotations

import argparse
import ctypes
from pathlib import Path
import time

import torch
import torch_npu

HERE = Path(__file__).resolve().parent
PART_PREFIX = 0
PART_SUFFIX = 1
PART_FULL = 2
PART_NONE = 3
PART_SUFFIX_META = 4
PART_FULL_META = 5


def _load_so(p: Path) -> None:
    npu_lib = Path(torch_npu.__file__).resolve().parent / "lib" / "libtorch_npu.so"
    if npu_lib.is_file():
        ctypes.CDLL(str(npu_lib), mode=ctypes.RTLD_GLOBAL)
    torch.ops.load_library(str(p))


def _make_v33_meta(counts_cpu: torch.Tensor, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor, int]:
    vec_cores, num_e = counts_cpu.shape
    gl_cpu = counts_cpu.sum(dim=0, dtype=torch.int64)
    off_cpu = torch.zeros((vec_cores, 64), dtype=torch.int32)
    c64_cpu = torch.zeros((vec_cores, 64), dtype=torch.int32)
    c64_cpu[:, :num_e] = counts_cpu
    base = 0
    for e in range(num_e):
        run = base
        for c in range(vec_cores):
            off_cpu[c, e] = run
            run += int(counts_cpu[c, e].item())
        base = run
    scr = torch.cat([off_cpu.reshape(-1), c64_cpu.reshape(-1)], dim=0).to(dev).contiguous()
    return gl_cpu.to(dev).contiguous(), scr, int(gl_cpu.sum().item())


def _split_j(vec_cores: int, ratio: float) -> int:
    return max(1, min(vec_cores - 1, int(round(vec_cores * ratio))))


def _bench_ms(fn, warmup: int, iters: int, dev: torch.device) -> float:
    for _ in range(warmup):
        fn()
    torch.npu.synchronize(dev)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.npu.synchronize(dev)
    return (time.perf_counter() - t0) * 1000.0 / iters


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v115-so", type=Path, default=HERE / "build" / "v115_gmm2_merged_prefix.so")
    ap.add_argument("--aic", type=int, default=20)
    ap.add_argument("--n-tok", type=int, default=24607)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--iters", type=int, default=32)
    args = ap.parse_args()

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    _load_so(args.v115_so)
    op = torch.ops.v115_gmm2_merged_prefix.gmm2_merged_fullA

    aic = int(args.aic)
    vec = 2 * aic
    num_e = 64
    coff = vec * 64

    g = torch.Generator(device="cpu").manual_seed(115042)
    avg_per_core_e = max(1, int(round(args.n_tok * 4.0 / (vec * num_e))))
    skew = torch.linspace(0.65, 1.35, num_e)
    cb_cpu = torch.clamp(torch.round(torch.rand((vec, num_e), generator=g) * (2.0 * avg_per_core_e) * skew), min=0).to(torch.int32)
    ca_cpu = torch.clamp(torch.round(torch.rand((vec, num_e), generator=g) * (2.0 * avg_per_core_e) * skew.flip(0)), min=0).to(torch.int32)
    cb_cpu[:, 3] = 0
    ca_cpu[:, 17] = 0

    gl_b, scr_b, mb = _make_v33_meta(cb_cpu, dev)
    gl_a, scr_a, ma = _make_v33_meta(ca_cpu, dev)
    print(f"[SETUP #115B] aic={aic} vec={vec} rows_B={mb} rows_A={ma}", flush=True)

    act_b = (torch.randn((mb, 768), generator=g) * 0.2).to(torch.bfloat16).to(dev).contiguous()
    act_a = (torch.randn((ma, 768), generator=g) * 0.2).to(torch.bfloat16).to(dev).contiguous()
    w2_nd = (torch.randn((num_e, 768, 2048), generator=g) * 0.05).to(torch.bfloat16).to(dev).contiguous()
    w2_nz = torch_npu.npu_format_cast(w2_nd, 29).contiguous()
    del w2_nd
    torch.npu.synchronize(dev)

    dn_b_ref = torch.zeros((mb, 2048), dtype=torch.bfloat16, device=dev)
    dn_a_ref = torch.zeros((ma, 2048), dtype=torch.bfloat16, device=dev)
    op(act_b, gl_b, None, dn_b_ref, None, None, None, None, w2_nz, PART_FULL, 0, PART_NONE, 0, aic, 0, 0, False, False, True, True, False, -1)
    op(None, None, None, None, act_a, gl_a, None, dn_a_ref, w2_nz, PART_NONE, 0, PART_FULL, 0, aic, 0, 0, False, False, True, True, False, -1)
    torch.npu.synchronize(dev)

    print("\n=== GATE A: 0.000000 RAW-INT16 PARITY (#115B WAVE-ALIGN + UC_DN_A) ===", flush=True)
    dn_b = torch.empty_like(dn_b_ref)
    dn_a = torch.empty_like(dn_a_ref)
    dn_a_cached = torch.empty_like(dn_a_ref)

    def _check(tag: str, cur_a: torch.Tensor) -> None:
        torch.npu.synchronize(dev)
        db = int((dn_b.view(torch.int16) != dn_b_ref.view(torch.int16)).sum().item())
        da = int((cur_a.view(torch.int16) != dn_a_ref.view(torch.int16)).sum().item())
        print(f"  [{tag:26s}] raw_diff_b={db} raw_diff_a={da} {'PASS' if (db == 0 and da == 0) else 'FAIL'}", flush=True)
        if db != 0 or da != 0:
            raise RuntimeError(f"Gate A FAIL on {tag}: db={db}, da={da}")

    jb65, ja65, ja55 = _split_j(vec, 0.65), _split_j(vec, 0.65), _split_j(vec, 0.55)

    def run_v115_base_65() -> None:
        op(act_b, gl_b, scr_b, dn_b, None, None, None, None, w2_nz, PART_PREFIX, jb65, PART_NONE, 0, aic, vec, coff, True, False, True, True, False, -1)
        op(act_b, gl_b, scr_b, dn_b, act_a, gl_a, scr_a, dn_a, w2_nz, PART_SUFFIX, jb65, PART_PREFIX, ja65, aic, vec, coff, True, True, True, True, False, -1)
        op(None, None, None, None, act_a, gl_a, scr_a, dn_a, w2_nz, PART_NONE, 0, PART_SUFFIX, ja65, aic, vec, coff, True, False, True, True, False, -1)

    def run_v115b_wa_65() -> None:
        op(act_b, gl_b, scr_b, dn_b, None, None, None, None, w2_nz, PART_PREFIX, jb65, PART_NONE, 0, aic, vec, coff, True, False, True, True, False, -1)
        op(act_b, gl_b, scr_b, dn_b, act_a, gl_a, scr_a, dn_a, w2_nz, PART_SUFFIX, jb65, PART_PREFIX, ja65, aic, vec, coff, True, True, True, True, True, -1)
        op(None, gl_b, scr_b, dn_b, act_a, gl_a, scr_a, dn_a, w2_nz, PART_SUFFIX_META, jb65, PART_SUFFIX, ja65, aic, vec, coff, True, False, True, True, True, -1)

    def run_v115b_wa_65_55() -> None:
        op(act_b, gl_b, scr_b, dn_b, None, None, None, None, w2_nz, PART_PREFIX, jb65, PART_NONE, 0, aic, vec, coff, True, False, True, True, False, -1)
        op(act_b, gl_b, scr_b, dn_b, act_a, gl_a, scr_a, dn_a, w2_nz, PART_SUFFIX, jb65, PART_PREFIX, ja55, aic, vec, coff, True, True, True, True, True, -1)
        op(None, gl_b, scr_b, dn_b, act_a, gl_a, scr_a, dn_a, w2_nz, PART_SUFFIX_META, jb65, PART_SUFFIX, ja55, aic, vec, coff, True, False, True, True, True, -1)

    def run_v115b_wa_cached_a() -> None:
        op(act_b, gl_b, scr_b, dn_b, None, None, None, None, w2_nz, PART_PREFIX, jb65, PART_NONE, 0, aic, vec, coff, True, False, True, True, False, 0)
        op(act_b, gl_b, scr_b, dn_b, act_a, gl_a, scr_a, dn_a_cached, w2_nz, PART_SUFFIX, jb65, PART_PREFIX, ja65, aic, vec, coff, True, True, True, True, True, 0)
        op(None, gl_b, scr_b, dn_b, act_a, gl_a, scr_a, dn_a_cached, w2_nz, PART_SUFFIX_META, jb65, PART_SUFFIX, ja65, aic, vec, coff, True, False, True, True, True, 0)

    for tag, fn, buf_a in (
        ("v115_base_65_65", run_v115_base_65, dn_a),
        ("v115b_wa_65_65", run_v115b_wa_65, dn_a),
        ("v115b_wa_65_55", run_v115b_wa_65_55, dn_a),
        ("v115b_wa_cached_dn_a", run_v115b_wa_cached_a, dn_a_cached),
    ):
        dn_b.zero_()
        buf_a.zero_()
        fn()
        _check(tag, buf_a)

    print("\n=== GATE B: #115 vs #115B ABBA TIMING (ms/layer, proj_384L) ===", flush=True)
    arms = [
        ("v115_base_65_65", run_v115_base_65),
        ("v115b_wa_65_65", run_v115b_wa_65),
        ("v115b_wa_65_55", run_v115b_wa_65_55),
        ("v115b_wa_cached_dn_a", run_v115b_wa_cached_a),
    ]
    res: dict[str, list[float]] = {k: [] for k, _ in arms}
    for name, fn in arms:
        res[name].append(_bench_ms(fn, args.warmup, args.iters, dev))
    for name, fn in reversed(arms):
        res[name].append(_bench_ms(fn, args.warmup, args.iters, dev))

    base_ms = sum(res["v115_base_65_65"]) / 2.0
    for name, _ in arms:
        avg = sum(res[name]) / 2.0
        delta = avg - base_ms
        print(
            f"  {name:22s}: {avg:.4f} ms/L (AB={res[name][0]:.4f}, BA={res[name][1]:.4f}) | "
            f"delta={delta:+.4f} ms/L | proj_384L={delta * 384.0:+.1f} ms/vid",
            flush=True,
        )


if __name__ == "__main__":
    main()
