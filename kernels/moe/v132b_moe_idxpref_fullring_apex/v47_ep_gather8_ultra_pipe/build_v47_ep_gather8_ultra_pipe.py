"""Build v47_ep_gather8_ultra_pipe.so (R2: W>=4 Ultra-Wide Gather8, ZERO CATLASS, ZERO RPATH/RUNPATH):
  - gather8_w4_b3_pipe     : RB=8, W=4, K=3, OUT=4 (182 KiB UB, 32 KiB lookahead, LIVE 1,018.6 GB/s ctrl)
  - gather8_w4_b4_pipe     : RB=8, W=4, K=4, OUT=2 (182 KiB UB, 48 KiB lookahead = 3 full 4-row waves)
  - gather8_w4_b5_rb6_pipe : RB=6, W=4, K=5, OUT=2 (181.6 KiB UB, 64 KiB lookahead = 4 full 4-row waves)
  - gather8_w6_b2_pipe     : RB=8, W=6, K=2, OUT=2 (182 KiB UB, W=6 up to 24 KiB coalesced bursts)
  - gather8_w4_b3_lvl      : RB=8, W=4, K=3, OUT=4 (182 KiB UB, level-by-level ablation on W=4)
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
DEFAULT_OUT = HERE / "build" / "v47_ep_gather8_ultra_pipe.so"


def _safe_is_file(p: Path) -> bool:
    try:
        return p.is_file()
    except OSError:
        return False


def _safe_is_dir(p: Path) -> bool:
    try:
        return p.is_dir()
    except OSError:
        return False


def find_bisheng() -> Path:
    candidates: list[str | Path | None] = [
        os.environ.get("BISHENG"),
        shutil.which("bisheng"),
        *(Path(p) / "bin/bisheng" for key in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME") if (p := os.environ.get(key))),
        Path("/usr/local/Ascend/cann/bin/bisheng"),
        Path("/usr/local/Ascend/ascend-toolkit/latest/bin/bisheng"),
    ]
    try:
        candidates.extend(sorted(Path("/usr/local/Ascend").glob("cann*/bin/bisheng"), reverse=True))
    except OSError:
        pass
    for cand in candidates:
        if not cand:
            continue
        p = Path(cand)
        if _safe_is_file(p) and os.access(p, os.X_OK):
            return p.resolve()
    raise RuntimeError("bisheng compiler not found")


def find_cann_root(compiler: Path) -> Path:
    for cand in (os.environ.get("ASCEND_HOME_PATH"), os.environ.get("ASCEND_TOOLKIT_HOME"), *compiler.parents):
        if not cand:
            continue
        p = Path(cand)
        if _safe_is_dir(p / "toolkit/toolchain/hcc/bin") or _safe_is_dir(p / "aarch64-linux/tikcpp"):
            return p.resolve()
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
    common = ["-O3", "-fPIC", "-std=c++17", f"-D_GLIBCXX_USE_CXX11_ABI={abi}"]
    opt_llvm_pairs = [
        ("dcci", ["-mllvm", "-cce-aicore-dcci-insert-for-scalar=false"]),
        ("no_ovf", ["-mllvm", "-cce-aicore-record-overflow=false"]),
    ]

    out_path = out_path.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".v47-g8-", dir=out_path.parent) as tmp:
        d = Path(tmp)
        dev_inc = [f"-I{p}" for p in dev_headers if _safe_is_dir(p)]
        host_inc = [f"-I{p}" for p in host_headers if _safe_is_dir(p)]
        libs = [f"-L{p}" for p in lib_dirs if _safe_is_dir(p)]

        extra_llvm: list[str] = []
        probe_cpp = d / "_probe_v47.cpp"
        probe_cpp.write_text('#include "kernel_operator.h"\nextern "C" __global__ __aicore__ void _v47_p() { KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY); }\n', encoding="utf-8")
        for _tag, _pair in opt_llvm_pairs:
            _p = subprocess.run(
                [str(compiler), "--npu-arch=dav-2201", "-x", "asc", *common, *_pair, *dev_inc, "-c", str(probe_cpp), "-o", str(d / f"_p_{_tag}.o")],
                cwd=d, check=False, capture_output=True, text=True,
            )
            if _p.returncode == 0:
                extra_llvm.extend(_pair)
        dev_o = str(d / "dev.o")
        host_o = str(d / "host.o")
        cmds = [
            [
                str(compiler), "--npu-arch=dav-2201", "-x", "asc", *common, *extra_llvm, *dev_inc, "-c",
                str(HERE / "v47_ep_gather8_ultra_pipe_dev.cpp"), "-o", dev_o,
            ],
            [
                gxx, *common, *host_inc, "-c",
                str(HERE / "v47_ep_gather8_ultra_pipe_host.cpp"), "-o", host_o,
            ],
        ]
        with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
            list(pool.map(lambda c: _run(c, verbose=verbose), cmds))

        staged = d / out_path.name
        _run([
            str(compiler), "--npu-arch=dav-2201", "-shared", "-Wl,--as-needed",
            dev_o, host_o, *libs,
            "-ldl", "-lascendcl", "-ltorch", "-ltorch_cpu", "-lc10", "-ltorch_npu",
            "-o", str(staged),
        ], verbose=verbose)
        check_elf(staged)
        staged.replace(out_path)

    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()[:12]
    print(f"BUILT OK: {out_path} ({out_path.stat().st_size:,} B, sha={sha}, ABI={abi}, ZERO_RPATH_OK)", flush=True)
    return out_path


def load_library(so_path: Path = DEFAULT_OUT) -> Path:
    import torch
    import torch_npu

    npu_lib = Path(torch_npu.__file__).resolve().parent / "lib" / "libtorch_npu.so"
    if _safe_is_file(npu_lib):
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
