"""Build BOTH `#132B-MoE-IdxPrefetch-FullRing-Apex` native libraries with `ZERO_RPATH_OK`!"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--catlass-include", type=str, default=None)
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()

    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    c1 = [
        sys.executable, str(HERE / "v109a_gmm1_bf16ring" / "build_v109a_gmm1_bf16ring.py"),
        "--out", str(out_dir / "v109a_gmm1_bf16ring.so"),
        "--jobs", str(args.jobs),
    ]
    if args.catlass_include:
        c1.extend(["--catlass-include", args.catlass_include])
    c2 = [
        sys.executable, str(HERE / "v47_ep_gather8_ultra_pipe" / "build_v47_ep_gather8_ultra_pipe.py"),
        "--out", str(out_dir / "v47_ep_gather8_ultra_pipe.so"),
    ]
    for label, cmd in (("v109a_gmm1_bf16ring", c1), ("v47_ep_gather8_ultra_pipe", c2)):
        print(f"=== Building {label} ===", flush=True)
        p = subprocess.run(cmd, check=False)
        if p.returncode != 0:
            raise SystemExit(p.returncode)
    print("ALL_V132B_MOE_LIBS_BUILT_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
