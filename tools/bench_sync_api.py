#!/usr/bin/env python3
"""Official-contract E2E Benchmark & Compliance Validator for LingBot-Video.

Strictly mirrors the competition evaluation contract:
  - GET /health -> HTTP 200, status in {"healthy", "ready"}, model id present
  - GET /v1/models -> model id == "lingbot-video-moe-dmd-30b-a3b"
  - POST /v1/videos/sync -> multipart/form-data with locked parameters:
      832x480, 121 frames, 24 fps, 8 steps, guidance_scale=1.0, flow_shift=3.0, seed=2
  - Validates HTTP 200 + video Content-Type + ftyp box at bytes [4:8]
  - Runs 5 consecutive requests per case (example_1/2/3), averages the last 3 runs
  - Emits competition-compliant results.csv and detailed logs/
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import pathlib
import sys
import time
from typing import Any

import requests

MODEL_ID = "lingbot-video-moe-dmd-30b-a3b"
DEFAULT_IMAGE = "quay.io/ascend/vllm-omni:v0.34.0-a3"
DEFAULT_RESOURCES = "A3;1物理卡;"
DEFAULT_CASES = ("example_1", "example_2", "example_3")


def is_valid_mp4_ftyp(payload: bytes) -> bool:
    return len(payload) >= 12 and payload[4:8] == b"ftyp"


def check_health_and_models(base_url: str, timeout: float = 15.0) -> tuple[dict[str, Any], dict[str, Any]]:
    r_health = requests.get(f"{base_url}/health", timeout=timeout)
    if r_health.status_code != 200:
        raise RuntimeError(f"GET /health failed: HTTP {r_health.status_code} body={r_health.text[:300]}")
    health = r_health.json()
    if str(health.get("status", "")).lower() not in {"healthy", "ready"}:
        raise RuntimeError(f"GET /health unhealthy payload: {health}")

    r_models = requests.get(f"{base_url}/v1/models", timeout=timeout)
    if r_models.status_code != 200:
        raise RuntimeError(f"GET /v1/models failed: HTTP {r_models.status_code} body={r_models.text[:300]}")
    models = r_models.json()
    ids = [item.get("id") for item in models.get("data", []) if isinstance(item, dict)]
    if MODEL_ID not in ids:
        raise RuntimeError(f"GET /v1/models missing expected id {MODEL_ID!r}; got {ids}")
    return health, models


def load_prompt_json_text(cases_dir: pathlib.Path, case_name: str) -> str:
    p = cases_dir / case_name / "prompt.json"
    if not p.is_file():
        raise FileNotFoundError(f"Missing official prompt.json: {p}")
    # Ensure valid JSON and normalize duration to official 5.0416666667 if absent
    obj = json.loads(p.read_text(encoding="utf-8"))
    if "duration" not in obj:
        obj["duration"] = 5.0416666667
    return json.dumps(obj, ensure_ascii=False)


def run_benchmark(
    base_url: str,
    cases_dir: pathlib.Path,
    out_dir: pathlib.Path,
    cases: tuple[str, ...] = DEFAULT_CASES,
    runs_per_case: int = 5,
    warmup_runs: int = 2,
    seed: int = 2,
    timeout: float = 900.0,
    image: str = DEFAULT_IMAGE,
    resources: str = DEFAULT_RESOURCES,
    save_videos: bool = True,
) -> dict[str, Any]:
    if runs_per_case <= warmup_runs:
        raise ValueError(f"runs_per_case ({runs_per_case}) must exceed warmup_runs ({warmup_runs})")

    base_url = base_url.rstrip("/")
    logs_dir = out_dir / "logs"
    videos_dir = out_dir / "videos"
    logs_dir.mkdir(parents=True, exist_ok=True)
    if save_videos:
        videos_dir.mkdir(parents=True, exist_ok=True)

    health, models = check_health_and_models(base_url)

    case_summaries: list[dict[str, Any]] = []
    all_runs: list[dict[str, Any]] = []
    log_lines: list[str] = [
        f"Benchmark start: {dt.datetime.now(dt.timezone.utc).isoformat()}",
        f"Base URL: {base_url}",
        f"Health: {json.dumps(health, ensure_ascii=False)}",
        f"Models: {json.dumps(models, ensure_ascii=False)}",
        f"Config: runs_per_case={runs_per_case}, warmup_runs={warmup_runs}, seed={seed}, timeout={timeout}s",
    ]

    for case_name in cases:
        prompt_str = load_prompt_json_text(cases_dir, case_name)
        latencies: list[float] = []
        case_ok = True

        for run_idx in range(1, runs_per_case + 1):
            t_start_iso = dt.datetime.now(dt.timezone.utc).isoformat()
            t0 = time.perf_counter()
            files = {
                "prompt": (None, prompt_str),
                "num_frames": (None, "121"),
                "fps": (None, "24"),
                "num_inference_steps": (None, "8"),
                "guidance_scale": (None, "1.0"),
                "flow_shift": (None, "3.0"),
                "seed": (None, str(seed)),
                "width": (None, "832"),
                "height": (None, "480"),
            }
            error_msg = ""
            status_code = 0
            content_type = ""
            nbytes = 0
            ftyp_ok = False
            try:
                resp = requests.post(f"{base_url}/v1/videos/sync", files=files, timeout=timeout)
                elapsed = time.perf_counter() - t0
                status_code = resp.status_code
                content_type = resp.headers.get("Content-Type", "")
                payload = resp.content
                nbytes = len(payload)
                ftyp_ok = is_valid_mp4_ftyp(payload)
                if status_code != 200 or ("video" not in content_type.lower() and "mp4" not in content_type.lower()) or not ftyp_ok:
                    case_ok = False
                    preview = payload[:240].decode("utf-8", errors="replace") if not ftyp_ok else "<binary>"
                    error_msg = f"Invalid response: HTTP={status_code}, ct={content_type!r}, ftyp={ftyp_ok}, bytes={nbytes}, preview={preview!r}"
                else:
                    latencies.append(elapsed)
                    if save_videos and run_idx == runs_per_case:
                        (videos_dir / f"{case_name}_run{run_idx}.mp4").write_bytes(payload)
            except Exception as exc:
                elapsed = time.perf_counter() - t0
                case_ok = False
                error_msg = f"{type(exc).__name__}: {exc}"

            t_end_iso = dt.datetime.now(dt.timezone.utc).isoformat()
            rec = {
                "case": case_name,
                "run": run_idx,
                "is_warmup": run_idx <= warmup_runs,
                "start_utc": t_start_iso,
                "end_utc": t_end_iso,
                "e2e_seconds": round(elapsed, 4),
                "http_status": status_code,
                "content_type": content_type,
                "bytes": nbytes,
                "ftyp_ok": ftyp_ok,
                "error": error_msg,
            }
            all_runs.append(rec)
            line = (
                f"[{case_name} run {run_idx}/{runs_per_case}] "
                f"e2e={elapsed:.3f}s status={status_code} bytes={nbytes} ftyp={ftyp_ok}"
                + (f" ERROR={error_msg}" if error_msg else "")
            )
            print(line, flush=True)
            log_lines.append(line)

        measured = latencies[warmup_runs:] if (case_ok and len(latencies) == runs_per_case) else []
        avg_last3 = (sum(measured) / len(measured)) if measured else None
        case_summaries.append(
            {
                "case": case_name,
                "ok": case_ok,
                "all_latencies_s": [round(x, 4) for x in latencies],
                "measured_latencies_s": [round(x, 4) for x in measured],
                "avg_last3_s": round(avg_last3, 4) if avg_last3 is not None else None,
            }
        )

    valid_avgs = [c["avg_last3_s"] for c in case_summaries if c["ok"] and c["avg_last3_s"] is not None]
    grand_avg = round(sum(valid_avgs) / len(valid_avgs), 4) if len(valid_avgs) == len(cases) else None

    # Write competition-compliant results.csv
    results_csv_path = out_dir / "results.csv"
    with results_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "dataset", "image", "resources", "precision", "case", "e2e_latency_seconds"])
        for c in case_summaries:
            writer.writerow([
                MODEL_ID,
                "lingbot-video-t2v-3cases",
                image,
                resources,
                "bfloat16",
                c["case"],
                f"{c['avg_last3_s']:.4f}" if c["avg_last3_s"] is not None else "FAIL",
            ])

    summary = {
        "base_url": base_url,
        "health": health,
        "models": models,
        "cases": case_summaries,
        "grand_e2e_avg_seconds": grand_avg,
        "all_cases_passed": grand_avg is not None,
        "runs": all_runs,
    }
    (logs_dir / "e2e_benchmark.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    log_lines.append(f"Grand E2E Avg (3-case last-3 mean): {grand_avg} s")
    (logs_dir / "e2e_benchmark.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    default_cases_dir = repo_root / "resources" / "lingbot-video" / "assets" / "cases" / "t2v"

    parser = argparse.ArgumentParser(description="Official-contract /v1/videos/sync E2E benchmarker.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8099")
    parser.add_argument("--cases-dir", type=pathlib.Path, default=default_cases_dir)
    parser.add_argument("--out-dir", type=pathlib.Path, default=repo_root / "experiments" / "latest_bench")
    parser.add_argument("--cases", nargs="+", default=list(DEFAULT_CASES))
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--resources", default=DEFAULT_RESOURCES)
    parser.add_argument("--no-save-videos", action="store_true")
    args = parser.parse_args()

    summary = run_benchmark(
        base_url=args.base_url,
        cases_dir=args.cases_dir,
        out_dir=args.out_dir,
        cases=tuple(args.cases),
        runs_per_case=args.runs,
        warmup_runs=args.warmup,
        seed=args.seed,
        timeout=args.timeout,
        image=args.image,
        resources=args.resources,
        save_videos=not args.no_save_videos,
    )
    print(f"\n=== SUMMARY: grand_e2e_avg_seconds={summary['grand_e2e_avg_seconds']} passed={summary['all_cases_passed']} ===")
    if not summary["all_cases_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
