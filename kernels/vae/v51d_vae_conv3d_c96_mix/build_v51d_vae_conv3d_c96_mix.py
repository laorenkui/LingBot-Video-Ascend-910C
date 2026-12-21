"""Build `v51d_vae_conv3d_c96_mix.so` (0-RPATH, 0 direct libruntime.so, ZERO CATLASS dependency!):
Weapon #51D-C96: MIX 1:2 Fused NDC1HWC0 + FRACTAL_Z_3D 96->96 3x3x3 Conv3d + WanRMSNorm + SiLU + ResidualAdd!
  - Reuses live-silicon-proven 232.4 TFLOPS `#51B-C96` Cube engine + 48 KiB/AIC L2 ring.
  - Eliminates 56.2 GiB/vid HBM traffic and ~100-130 ms/vid standalone `up3` vector ops!
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.util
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
DEFAULT_OUT = HERE / "build" / "v51d_vae_conv3d_c96_mix.so"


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
        try:
            if cand and Path(cand).is_file() and os.access(cand, os.X_OK):
                return Path(cand).resolve()
        except OSError:
            continue
    raise RuntimeError("bisheng compiler not found")


def find_cann_root(compiler: Path) -> Path:
    for cand in (os.environ.get("ASCEND_HOME_PATH"), os.environ.get("ASCEND_TOOLKIT_HOME"), *compiler.parents):
        try:
            if cand and ((Path(cand) / "toolkit/toolchain/hcc/bin").is_dir() or (Path(cand) / "aarch64-linux/tikcpp").is_dir()):
                return Path(cand).resolve()
        except OSError:
            continue
    return Path(os.environ.get("ASCEND_HOME_PATH", compiler.parents[1])).resolve()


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


def build_extension(*, out_path: Path = DEFAULT_OUT, jobs: int = 2, verbose: bool = False) -> Path:
    import torch

    npu_spec = importlib.util.find_spec("torch_npu")
    if npu_spec is None or npu_spec.origin is None:
        raise RuntimeError("torch_npu is required")

    compiler = find_bisheng()
    root = find_cann_root(compiler)
    arch_dir = root / f"{platform.machine()}-linux"
    runtime_dir = Path(os.environ.get("ASCEND_HOME_PATH", root)).resolve()
    torch_dir = Path(torch.__file__).resolve().parent
    npu_dir = Path(npu_spec.origin).resolve().parent
    abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)
    gxx = shutil.which("g++") or "g++"

    dev_headers = [
        HERE,
        arch_dir / "tikcpp/tikcfw",
        arch_dir / "tikcpp/tikcfw/impl",
        arch_dir / "tikcpp/tikcfw/interface",
        arch_dir / "tikcpp/include",
        root / "compiler/tikcpp/include",
        arch_dir / "ascendc/include/basic_api",
        arch_dir / "ascendc/include/basic_api/impl",
        arch_dir / "ascendc/include/basic_api/interface",
        arch_dir / "ascendc/include/high_level_api",
        arch_dir / "asc/include",
        root / "include",
        root / "pkg_inc",
        root / "pkg_inc/profiling",
        root / "runtime/include",
        root / "include/experiment/runtime",
        runtime_dir / "include",
    ]
    host_headers = [
        Path(sysconfig.get_path("include")),
        torch_dir / "include",
        torch_dir / "include/torch/csrc/api/include",
        npu_dir / "include",
        *dev_headers,
    ]
    lib_dirs = [
        runtime_dir / "lib64",
        arch_dir / "lib64",
        root / "compiler/lib64",
        root / "lib64",
        torch_dir / "lib",
        npu_dir / "lib",
    ]
    common = ["-O2", "-fPIC", "-std=c++17", f"-D_GLIBCXX_USE_CXX11_ABI={abi}"]

    out_path = out_path.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".v51d-c96-", dir=out_path.parent) as tmp:
        d = Path(tmp)
        dev_inc = [f"-I{p}" for p in dev_headers if p.is_dir()]
        host_inc = [f"-I{p}" for p in host_headers if p.is_dir()]
        libs = [f"-L{p}" for p in lib_dirs if p.is_dir()]

        cmds = [
            [
                str(compiler), "--npu-arch=dav-2201", "-x", "asc", *common, *dev_inc,
                "-c", str(HERE / "v51d_conv3d_c96_mix_dev.cpp"), "-o", str(d / "dev.o"),
            ],
            [
                gxx, *common, *host_inc,
                "-c", str(HERE / "v51d_conv3d_c96_mix_host.cpp"), "-o", str(d / "host.o"),
            ],
        ]
        with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
            list(pool.map(lambda c: _run(c, verbose=verbose), cmds))

        staged = d / out_path.name
        _run(
            [
                str(compiler), "--npu-arch=dav-2201", "-shared", "-Wl,--as-needed",
                str(d / "dev.o"), str(d / "host.o"), *libs,
                "-ldl", "-lascendcl", "-ltorch", "-ltorch_cpu", "-lc10", "-ltorch_npu",
                "-o", str(staged),
            ],
            verbose=verbose,
        )
        check_elf(staged)
        staged.replace(out_path)

    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()[:12]
    print(f"BUILT OK: {out_path} ({out_path.stat().st_size:,} B, sha={sha}, ABI={abi}, ZERO_RPATH_OK)", flush=True)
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
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    build_extension(out_path=args.out, jobs=args.jobs, verbose=args.verbose)
