"""Build Weapon #114 (`v114_ultra_index_route.so`) — -O3 + BiSheng `dcci` + `addr` + ZERO RPATH."""
from __future__ import annotations

import argparse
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
DEFAULT_OUT = HERE / "build" / "v114_ultra_index_route.so"

FLAG_DCCI: tuple[str, str] = ("-mllvm", "-cce-aicore-dcci-insert-for-scalar=false")
FLAG_ADDR: tuple[str, str] = ("-mllvm", "-cce-aicore-addr-transform")


def find_bisheng() -> Path:
    cands = [
        os.environ.get("BISHENG"), shutil.which("bisheng"),
        *(Path(p) / "bin/bisheng" for k in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME") if (p := os.environ.get(k))),
        Path("/usr/local/Ascend/cann/bin/bisheng"),
        Path("/usr/local/Ascend/ascend-toolkit/latest/bin/bisheng"),
        *sorted(Path("/usr/local/Ascend").glob("cann*/bin/bisheng"), reverse=True),
    ]
    for c in cands:
        if c and Path(c).is_file() and os.access(c, os.X_OK):
            return Path(c).resolve()
    raise RuntimeError("bisheng compiler not found")


def find_cann_root(compiler: Path) -> Path:
    for c in (os.environ.get("ASCEND_HOME_PATH"), os.environ.get("ASCEND_TOOLKIT_HOME"), *compiler.parents):
        if c and ((Path(c) / "toolkit/toolchain/hcc/bin").is_dir() or (Path(c) / "aarch64-linux/tikcpp").is_dir()):
            return Path(c).resolve()
    return Path(os.environ.get("ASCEND_HOME_PATH", compiler.parents[1])).resolve()


def _run(cmd: list[str], *, verbose: bool) -> None:
    if verbose:
        print(shlex.join(cmd), flush=True)
    p = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed (rc={p.returncode}):\n{shlex.join(cmd)}\n{p.stdout}\n{p.stderr}")


def check_elf(so_path: Path) -> None:
    readelf = shutil.which("readelf")
    if not readelf:
        return
    out = subprocess.check_output([readelf, "-d", str(so_path)], text=True)
    if "RPATH" in out or "RUNPATH" in out:
        raise RuntimeError(f"Unexpected RPATH/RUNPATH in {so_path}")


def _probe_mllvm(compiler: Path, d: Path, dev_inc: list[str], abi: int, flag_pair: tuple[str, str]) -> bool:
    stub = d / "_probe_mllvm.cpp"
    if not stub.is_file():
        stub.write_text('#include "kernel_operator.h"\nextern "C" __global__ __aicore__ void _v114_p() {}\n', encoding="utf-8")
    cmd = [
        str(compiler), "--npu-arch=dav-2201", "-x", "asc", "-O3", "-fPIC", "-std=c++17",
        f"-D_GLIBCXX_USE_CXX11_ABI={abi}", *flag_pair, *dev_inc, "-c", str(stub), "-o", str(d / "_p.o"),
    ]
    return subprocess.run(cmd, cwd=d, check=False, capture_output=True, text=True).returncode == 0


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
    dev_inc = [f"-I{p}" for p in dev_headers if p.is_dir()]
    host_inc = [f"-I{p}" for p in host_headers if p.is_dir()]
    libs = [f"-L{p}" for p in lib_dirs if p.is_dir()]

    out_path = out_path.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".v114-route-", dir=out_path.parent) as tmp:
        d = Path(tmp)
        has_dcci = _probe_mllvm(compiler, d, dev_inc, abi, FLAG_DCCI)
        has_addr = _probe_mllvm(compiler, d, dev_inc, abi, FLAG_ADDR)
        extra_llvm: list[str] = []
        if has_dcci:
            extra_llvm.extend(FLAG_DCCI)
        if has_addr:
            extra_llvm.extend(FLAG_ADDR)
        print(f"[v114_ultra_index_route] probe has_dcci={has_dcci} has_addr={has_addr}", flush=True)

        dev_o, host_o = d / "route_dev.o", d / "route_host.o"
        cmds = [
            [
                str(compiler), "--npu-arch=dav-2201", "-x", "asc", "-O3", "-fPIC", "-std=c++17",
                f"-D_GLIBCXX_USE_CXX11_ABI={abi}", *extra_llvm, *dev_inc,
                "-c", str(HERE / "v114_ultra_index_route_dev.cpp"), "-o", str(dev_o),
            ],
            [
                gxx, "-O2", "-fPIC", "-std=c++17", f"-D_GLIBCXX_USE_CXX11_ABI={abi}", *host_inc,
                "-c", str(HERE / "v114_ultra_index_route_host.cpp"), "-o", str(host_o),
            ],
        ]
        with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
            list(pool.map(lambda c: _run(c, verbose=verbose), cmds))

        staged = d / out_path.name
        _run(
            [
                str(compiler), "--npu-arch=dav-2201", "-shared", "-Wl,--as-needed",
                str(dev_o), str(host_o), *libs,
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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    build_extension(out_path=args.out, jobs=args.jobs, verbose=args.verbose)
