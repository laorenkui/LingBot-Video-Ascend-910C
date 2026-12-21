"""Build BOTH Weapon `#134-MoE-A` (`v114_ultra_index_route.so`) and `#134-MoE-B` (`v88_fp32_router_v3.so`) with ZERO_RPATH_OK!"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--native-dir", type=Path, required=True)
    args = ap.parse_args()
    nd = args.native_dir.expanduser().resolve()
    nd.mkdir(parents=True, exist_ok=True)

    for script, out_name in (
        (HERE / "v114_ultra_index_route" / "build_v114_ultra_index_route.py", "v114_ultra_index_route.so"),
        (HERE / "v88_fp32_router_v3" / "build_v88_router.py", "v88_fp32_router_v3.so"),
    ):
        cmd = [sys.executable, str(script), "--out", str(nd / out_name)]
        print(f"==> Building {out_name} ...", flush=True)
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0:
            raise SystemExit(proc.returncode)
    print("ALL_V134_MOE_BUILT_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
