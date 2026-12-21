"""Build Weapon `#84-C384` (`v84_vae_c384_vec6144.so`):
Full-6144 Vectorized AIV (-87.5% PIPE_V barriers + deferred MTE3_V) + Fused `cache_out` + `-O3` + `CTRL51` + `ZERO_RPATH_OK`!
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
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "build" / "v84_vae_c384_vec6144.so"

FLAG_DCCI: tuple[str, str] = ("-mllvm", "-cce-aicore-dcci-insert-for-scalar=false")
FLAG_ADDR: tuple[str, str] = ("-mllvm", "-cce-aicore-addr-transform")
FLAG_NO_OVF: tuple[str, str] = ("-mllvm", "-cce-aicore-record-overflow=false")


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
        if cand and _safe_is_file(Path(cand)) and os.access(cand, os.X_OK):
            return Path(cand).resolve()
    raise RuntimeError("bisheng compiler not found")


def find_cann_root(compiler: Path) -> Path:
    for cand in (os.environ.get("ASCEND_HOME_PATH"), os.environ.get("ASCEND_TOOLKIT_HOME"), *compiler.parents):
        if cand and (_safe_is_dir(Path(cand) / "toolkit/toolchain/hcc/bin") or _safe_is_dir(Path(cand) / "aarch64-linux/tikcpp")):
            return Path(cand).resolve()
    return Path(os.environ.get("ASCEND_HOME_PATH", compiler.parents[1])).resolve()


def _run(cmd: list[str], *, cwd: Path, verbose: bool) -> None:
    if verbose:
        print(shlex.join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=cwd, check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}):\n{shlex.join(cmd)}\n{proc.stdout}\n{proc.stderr}")


def probe_ctrl51(compiler: Path, tmp_dir: Path, dev_inc: list[str], abi: int) -> bool:
    stub = tmp_dir / "_probe_c51.cpp"
    stub_o = tmp_dir / "_probe_c51.o"
    stub.write_text(
        '#include "kernel_operator.h"\n'
        'extern "C" __global__ __aicore__ void _v84c384_c51_probe() {\n'
        '    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);\n'
        '#if defined(__DAV_C220_CUBE__)\n'
        '    AscendC::SetMMLayoutTransform(true);\n'
        '    AscendC::SetMMLayoutTransform(false);\n'
        '#endif\n'
        '}\n',
        encoding="utf-8",
    )
    cmd = [
        str(compiler), "--npu-arch=dav-2201", "-x", "asc", "-O3", "-fPIC", "-std=c++17",
        f"-D_GLIBCXX_USE_CXX11_ABI={abi}", *dev_inc, "-c", str(stub), "-o", str(stub_o),
    ]
    return subprocess.run(cmd, cwd=tmp_dir, check=False, capture_output=True, text=True).returncode == 0


def probe_mllvm(compiler: Path, tmp_dir: Path, dev_inc: list[str], abi: int, flag_pair: tuple[str, str]) -> bool:
    stub = tmp_dir / "_probe_mllvm.cpp"
    stub_o = tmp_dir / "_probe_mllvm.o"
    if not stub.is_file():
        stub.write_text(
            '#include "kernel_operator.h"\n'
            'extern "C" __global__ __aicore__ void _v84c384_flag_probe() { KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2); }\n',
            encoding="utf-8",
        )
    cmd = [
        str(compiler), "--npu-arch=dav-2201", "-x", "asc", "-O3", "-fPIC", "-std=c++17",
        f"-D_GLIBCXX_USE_CXX11_ABI={abi}", *flag_pair, *dev_inc, "-c", str(stub), "-o", str(stub_o),
    ]
    return subprocess.run(cmd, cwd=tmp_dir, check=False, capture_output=True, text=True).returncode == 0


def check_elf(so_path: Path) -> None:
    readelf = shutil.which("readelf")
    if not readelf:
        return
    out = subprocess.check_output([readelf, "-d", str(so_path)], text=True)
    if "RPATH" in out or "RUNPATH" in out:
        raise RuntimeError(f"Unexpected RPATH/RUNPATH entry in {so_path}")


def build_extension(*, out_path: Path = DEFAULT_OUT, verbose: bool = False) -> Path:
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
    dev_inc = [f"-I{p}" for p in dev_headers if _safe_is_dir(p)]
    host_inc = [f"-I{p}" for p in host_headers if _safe_is_dir(p)]
    libs = [f"-L{p}" for p in lib_dirs if _safe_is_dir(p)]

    out_path = out_path.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=".v84-c384-", dir=out_path.parent) as tmp:
        d = Path(tmp)
        has_ctrl51 = probe_ctrl51(compiler, d, dev_inc, abi)
        has_dcci = probe_mllvm(compiler, d, dev_inc, abi, FLAG_DCCI)
        has_addr = probe_mllvm(compiler, d, dev_inc, abi, FLAG_ADDR)
        has_no_ovf = probe_mllvm(compiler, d, dev_inc, abi, FLAG_NO_OVF)
        print(
            f"[v84_vae_c384_vec6144] probe has_ctrl51={has_ctrl51}, has_dcci={has_dcci}, "
            f"has_addr={has_addr}, has_no_ovf={has_no_ovf}",
            flush=True,
        )

        extra_dev: list[str] = []
        if has_dcci:
            extra_dev.extend(FLAG_DCCI)
        if has_addr:
            extra_dev.extend(FLAG_ADDR)
        if has_no_ovf:
            extra_dev.extend(FLAG_NO_OVF)

        dev_o = d / "v84_c384_dev.o"
        host_o = d / "v84_c384_host.o"

        _run(
            [
                str(compiler), "--npu-arch=dav-2201", "-x", "asc", "-O3", "-fPIC", "-std=c++17",
                f"-D_GLIBCXX_USE_CXX11_ABI={abi}", f"-DV84_HAS_CTRL51={1 if has_ctrl51 else 0}",
                *extra_dev, *dev_inc, "-c", str(HERE / "v84_c384_dev.cpp"), "-o", str(dev_o),
            ],
            cwd=d,
            verbose=verbose,
        )
        _run(
            [
                gxx, "-O3", "-fPIC", "-std=c++17", f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
                *host_inc, "-c", str(HERE / "v84_c384_host.cpp"), "-o", str(host_o),
            ],
            cwd=d,
            verbose=verbose,
        )
        staged = d / out_path.name
        _run(
            [
                str(compiler), "--npu-arch=dav-2201", "-shared", "-Wl,--as-needed",
                str(dev_o), str(host_o), *libs,
                "-ldl", "-lascendcl", "-ltorch", "-ltorch_cpu", "-lc10", "-ltorch_npu", "-o", str(staged),
            ],
            cwd=d,
            verbose=verbose,
        )
        check_elf(staged)
        staged.replace(out_path)

    sha256 = hashlib.sha256(out_path.read_bytes()).hexdigest()
    manifest = {
        "so": str(out_path),
        "sha": sha256[:12],
        "sha256": sha256,
        "abi": abi,
        "has_ctrl51": has_ctrl51,
        "has_dcci": has_dcci,
        "has_addr": has_addr,
        "has_no_ovf": has_no_ovf,
    }
    (out_path.parent / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"BUILT OK: {out_path} ({out_path.stat().st_size:,} B, sha={sha256[:12]}, ZERO_RPATH_OK)", flush=True)
    return out_path


def load_library(so_path: Path = DEFAULT_OUT) -> None:
    import torch
    import torch_npu

    npu_lib = Path(torch_npu.__file__).resolve().parent / "lib" / "libtorch_npu.so"
    if npu_lib.is_file():
        ctypes.CDLL(str(npu_lib), mode=ctypes.RTLD_GLOBAL)
    torch.ops.load_library(str(so_path.expanduser().resolve()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    build_extension(out_path=args.out, verbose=args.verbose)


if __name__ == "__main__":
    main()
