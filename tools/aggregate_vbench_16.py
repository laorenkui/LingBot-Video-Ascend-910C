#!/usr/bin/env python3
"""Aggregate per-part VBench logs into full 16-dim JSON, comparison table, and official metrics.csv."""
from __future__ import annotations

import csv
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from run_vbench_mini import ALL_16_DIMS, MODEL_ID, compute_vbench_total

LOG_LINE_RE = re.compile(r"\[VBench\]\s+(\S+)\s+=\s+([0-9.eE+-]+)")


def parse_logs(paths: list[str]) -> dict[str, float]:
    dims: dict[str, float] = {}
    for p in paths:
        fp = pathlib.Path(p)
        if not fp.is_file():
            continue
        for line in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
            m = LOG_LINE_RE.search(line)
            if m:
                dims[m.group(1)] = float(m.group(2))
    return dims


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--cand-name", default="e003")
    ap.add_argument("--cand-logs", nargs="+", default=[
        "logs/vb_eval_e003_p1.log",
        "logs/vb_eval_e003_p1b.log",
        "logs/vb_eval_e003_p2.log",
        "logs/vb_eval_e003_p4.log",
        "logs/vb_eval_e003_p5.log",
    ])
    ap.add_argument("--gold-logs", nargs="+", default=[
        "logs/vb_eval_gold_p1.log",
        "logs/vb_eval_gold_p1b.log",
        "logs/vb_eval_gold_p2.log",
        "logs/vb_eval_gold_p4.log",
        "logs/vb_eval_gold_p5.log",
    ])
    ap.add_argument("--subset", default="VBench_kmeans_info_0.01.json")
    ap.add_argument("--num-videos", type=int, default=11)
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("experiments/vbench_e003_001"))
    args = ap.parse_args()

    cand_dims = parse_logs(args.cand_logs)
    gold_dims = parse_logs(args.gold_logs)

    missing_c = [d for d in ALL_16_DIMS if d not in cand_dims]
    missing_g = [d for d in ALL_16_DIMS if d not in gold_dims]
    c_agg = compute_vbench_total(cand_dims)
    g_agg = compute_vbench_total(gold_dims)

    rel_diff = (
        abs(c_agg["vbench_total"] - g_agg["vbench_total"]) / g_agg["vbench_total"]
        if g_agg["vbench_total"] > 0
        else 0.0
    )

    print(f"=== 16-DIM VBENCH-1.0-MINI ({args.subset}, N={args.num_videos}) COMPARISON ===")
    print(f"{'Dimension':24s} | {args.cand_name:>10s} | {'Gold(FP32)':>10s} | {'Delta':>10s}")
    print("-" * 64)
    for d in ALL_16_DIMS:
        cv = cand_dims.get(d, float("nan"))
        gv = gold_dims.get(d, float("nan"))
        print(f"{d:24s} | {cv:10.6f} | {gv:10.6f} | {cv - gv:+10.6f}")
    print("-" * 64)
    print(f"{'vbench_quality':24s} | {c_agg['vbench_quality']:10.6f} | {g_agg['vbench_quality']:10.6f} | {c_agg['vbench_quality'] - g_agg['vbench_quality']:+10.6f}")
    print(f"{'vbench_semantic':24s} | {c_agg['vbench_semantic']:10.6f} | {g_agg['vbench_semantic']:10.6f} | {c_agg['vbench_semantic'] - g_agg['vbench_semantic']:+10.6f}")
    print(f"{'vbench_total':24s} | {c_agg['vbench_total']:10.6f} | {g_agg['vbench_total']:10.6f} | {c_agg['vbench_total'] - g_agg['vbench_total']:+10.6f} ({rel_diff*100:.2f}%)")
    print(f"MISSING {args.cand_name}={missing_c} gold={missing_g}")

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "subset": args.subset,
        "num_videos": args.num_videos,
        args.cand_name: {"dimensions": cand_dims, **c_agg},
        "gold_reference": {"dimensions": gold_dims, **g_agg},
        "abs_diff_total": round(abs(c_agg["vbench_total"] - g_agg["vbench_total"]), 6),
        "rel_diff_total_pct": round(rel_diff * 100.0, 4),
    }
    (out_dir / "vbench_16dim_compare.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    with (out_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "dataset", "metric", "value"])
        w.writerow([MODEL_ID, "VBench-1.0-mini", "vbench_total", f"{c_agg['vbench_total']:.6f}"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
