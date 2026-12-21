"""Build `v24_gmm1_partial_a_l1.so` (0-RPATH, 0 direct libruntime.so):
  Weapon #16 — 4 selectable 100% 0.0-bit-exact 2-MB Index-GMM1 + SwiGLU arms:
    - gmm1_idx_preload_ord : Reference K_L1=256 MmadAtlasA2Preload<true, false>
    - gmm1_idx_part_a_6    : Ordered Partial-A L1-Resident (K_L1=128, R=6 panels, 384 KiB L1, -31.3% A reads)
    - gmm1_idx_part_a_8    : Ordered Partial-A L1-Resident (K_L1=128, R=8 panels, 448 KiB L1, -41.7% A reads)
    - gmm1_idx_part_a_10   : Ordered Partial-A L1-Resident (K_L1=128, R=10 panels, 512 KiB L1, -52.1% A reads)
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.util
import json
import os
import platform
import shlex
import shutil
import subprocess
import sysconfig
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "build" / "v24_gmm1_partial_a_l1.so"

GMM1_ARMS = [
    "gmm1_idx_preload_ord",
    "gmm1_idx_part_a_6",
    "gmm1_idx_part_a_8",
    "gmm1_idx_part_a_10",
]


def find_bisheng() -> Path:
    candidates = [
        os.environ.get("BISHENG"),
        shutil.which("bisheng"),
        *(Path(p) / "bin/bisheng" for key in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME") if (p := os.environ.get(key))),
        Path("/usr/local/Ascend/cann/bin/bisheng"),
        Path("/usr/local/Ascend/ascend-toolkit/latest/bin/bisheng"),
        *sorted(Path("/usr/local/Ascend").glob("cann*/bin/bisheng"), reverse=True),
    ]
    for cand in candidates:
        if cand and Path(cand).is_file() and os.access(cand, os.X_OK):
            return Path(cand).resolve()
    raise RuntimeError("bisheng compiler not found")


def find_cann_root(compiler: Path) -> Path:
    for cand in (os.environ.get("ASCEND_HOME_PATH"), os.environ.get("ASCEND_TOOLKIT_HOME"), *compiler.parents):
        if cand and ((Path(cand) / "toolkit/toolchain/hcc/bin").is_dir() or (Path(cand) / "aarch64-linux/tikcpp").is_dir()):
            return Path(cand).resolve()
    return Path(os.environ.get("ASCEND_HOME_PATH", compiler.parents[1])).resolve()


def find_catlass_include(explicit: str | None = None) -> Path:
    env_paths = [explicit, os.environ.get("V18_CATLASS_INCLUDE"), os.environ.get("H3_CATLASS_INCLUDE")]
    rel_paths = [Path("catlass/include"), Path("include"), Path("catlass_ref/include")]
    candidates: list[Path] = [Path(p) for p in env_paths if p]
    for base in (
        HERE,
        *HERE.parents,
        Path("/tmp/v19_moe_v3"),
        Path("/tmp/v18_catlass_moe"),
        Path("/tmp/v18_catlass_moe_v2"),
        Path("/mnt/workspace"),
        Path("/mnt/workspace/catlass"),
    ):
        for rel in rel_paths:
            candidates.append(base / rel)
    for cand in candidates:
        inc = cand.expanduser().resolve()
        if (
            (inc / "catlass/catlass.hpp").is_file()
            and (inc / "catlass/gemm/block/block_mmad_preload.hpp").is_file()
        ):
            return inc
    raise RuntimeError("CATLASS headers not found; set V18_CATLASS_INCLUDE")


def _run(cmd: list[str], *, verbose: bool) -> None:
    if verbose:
        print(shlex.join(cmd), flush=True)
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}):\n{shlex.join(cmd)}\n"
            f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
        )


def check_elf(so_path: Path) -> None:
    readelf = shutil.which("readelf")
    if not readelf:
        return
    out = subprocess.check_output([readelf, "-d", str(so_path)], text=True)
    if "RPATH" in out or "RUNPATH" in out:
        raise RuntimeError(f"Unexpected RPATH/RUNPATH entry in {so_path}")


def build_extension(
    *,
    out_path: Path = DEFAULT_OUT,
    catlass_include: str | None = None,
    jobs: int = 6,
    verbose: bool = False,
) -> Path:
    import torch

    npu_spec = importlib.util.find_spec("torch_npu")
    if npu_spec is None or npu_spec.origin is None:
        raise RuntimeError("torch_npu is required")

    compiler = find_bisheng()
    root = find_cann_root(compiler)
    inc_catlass = find_catlass_include(catlass_include)
    arch_dir = root / f"{platform.machine()}-linux"
    runtime_dir = Path(os.environ.get("ASCEND_HOME_PATH", root)).resolve()
    torch_dir = Path(torch.__file__).resolve().parent
    npu_dir = Path(npu_spec.origin).resolve().parent
    abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)
    gxx = shutil.which("g++") or "g++"

    dev_headers = [
        HERE, inc_catlass,
        arch_dir / "tikcpp/tikcfw", arch_dir / "tikcpp/tikcfw/impl", arch_dir / "tikcpp/tikcfw/interface",
        arch_dir / "tikcpp/include", root / "compiler/tikcpp/include",
        arch_dir / "ascendc/include/basic_api", arch_dir / "ascendc/include/basic_api/impl",
        arch_dir / "ascendc/include/basic_api/interface", arch_dir / "ascendc/include/high_level_api",
        arch_dir / "asc/include", root / "include", root / "pkg_inc", root / "pkg_inc/profiling",
        root / "runtime/include", root / "include/experiment/runtime", runtime_dir / "include",
    ]
    host_headers = [
        Path(sysconfig.get_path("include")), torch_dir / "include",
        torch_dir / "include/torch/csrc/api/include", npu_dir / "include", *dev_headers,
    ]
    lib_dirs = [
        runtime_dir / "lib64", arch_dir / "lib64", root / "compiler/lib64",
        root / "lib64", torch_dir / "lib", npu_dir / "lib",
    ]
    common = ["-O2", "-fPIC", "-std=c++17", f"-D_GLIBCXX_USE_CXX11_ABI={abi}"]
    asc = [str(compiler), "--npu-arch=dav-2201", "-DCATLASS_ARCH=2201"]

    out_path = out_path.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".v24-gmm1-parta-", dir=out_path.parent) as tmp:
        d = Path(tmp)
        dev_inc = [f"-I{p}" for p in dev_headers if p.is_dir()]
        host_inc = [f"-I{p}" for p in host_headers if p.is_dir()]
        libs = [f"-L{p}" for p in lib_dirs if p.is_dir()]

        targets = [
            ("route.o", "v19_ep2_index_routing.cpp", ["-DV19_MOE_K_L1=256"]),
            ("gmm1_po.o", "v24_catlass_gmm1_partial_a_swiglu.cpp", ["-DV24_GMM1_MODE=0", "-DV19_MOE_K_L1=256"]),
            ("gmm1_r6.o", "v24_catlass_gmm1_partial_a_swiglu.cpp", ["-DV24_GMM1_MODE=1", "-DV19_MOE_K_L1=128", "-DV24_RESIDENT_K_PANELS=6"]),
            ("gmm1_r8.o", "v24_catlass_gmm1_partial_a_swiglu.cpp", ["-DV24_GMM1_MODE=1", "-DV19_MOE_K_L1=128", "-DV24_RESIDENT_K_PANELS=8"]),
            ("gmm1_r10.o", "v24_catlass_gmm1_partial_a_swiglu.cpp", ["-DV24_GMM1_MODE=1", "-DV19_MOE_K_L1=128", "-DV24_RESIDENT_K_PANELS=10"]),
        ]
        objs = [str(d / t[0]) for t in targets] + [str(d / "host.o")]
        cmds = [
            [*asc, "-x", "asc", *common, *extra, *dev_inc, "-c", str(HERE / src), "-o", str(d / out_o)]
            for out_o, src, extra in targets
        ]
        cmds.append([gxx, *common, "-DV19_MOE_K_L1=256", *host_inc, "-c", str(HERE / "v24_gmm1_partial_a_host.cpp"), "-o", str(d / "host.o")])

        with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
            list(pool.map(lambda c: _run(c, verbose=verbose), cmds))

        staged = d / out_path.name
        _run([
            str(compiler), "--npu-arch=dav-2201", "-shared", "-Wl,--as-needed",
            *objs, *libs,
            "-ldl", "-lascendcl", "-ltorch", "-ltorch_cpu", "-lc10", "-ltorch_npu",
            "-o", str(staged),
        ], verbose=verbose)
        check_elf(staged)
        staged.replace(out_path)

    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()[:12]
    manifest = {"so": str(out_path), "sha": sha, "arms": GMM1_ARMS}
    (out_path.parent / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"BUILT OK: {out_path} ({out_path.stat().st_size:,} B, sha={sha}, ABI={abi}, arms={GMM1_ARMS}, ZERO_RPATH_OK)", flush=True)
    return out_path


def load_library(so_path: Path = DEFAULT_OUT) -> Path:
    import torch
    import torch_npu

    npu_lib = Path(torch_npu.__file__).resolve().parent / "lib" / "libtorch_npu.so"
    if npu_lib.is_file():
        ctypes.CDLL(str(npu_lib), mode=ctypes.RTLD_GLOBAL)
    torch.ops.load_library(str(so_path))
    return so_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--catlass-include", type=str, default=None)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    build_extension(out_path=args.out, catlass_include=args.catlass_include, jobs=args.jobs, verbose=args.verbose)
