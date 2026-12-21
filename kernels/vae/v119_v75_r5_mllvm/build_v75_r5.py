"""Build Weapon `#75-R5` (`v75_r5_vae_up2_2x_mix.so`) — Direct-Fixpipe + 4-Slot 1-Way Ring + L1A Prefetch + Frame-Outer + UC_OUT."""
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

FLAG_DCCI: tuple[str, str] = ("-mllvm", "-cce-aicore-dcci-insert-for-scalar=false")
FLAG_ADDR: tuple[str, str] = ("-mllvm", "-cce-aicore-addr-transform")
FLAG_NO_OVF: tuple[str, str] = ("-mllvm", "-cce-aicore-record-overflow=false")


def probe_single_mllvm(compiler: Path, d: Path, dev_inc: list[str], abi: int, flag_pair: tuple[str, str]) -> bool:
    stub = d / "_probe_mllvm.cpp"
    stub_o = d / "_probe_mllvm.o"
    if not stub.is_file():
        stub.write_text(
            '#include "kernel_operator.h"\n'
            'extern "C" __global__ __aicore__ void _v119_v75_fp() {\n'
            '    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);\n'
            '}\n',
            encoding="utf-8",
        )
    cmd = [
        str(compiler), "--npu-arch=dav-2201", "-x", "asc", "-O3", "-fPIC", "-std=c++17",
        f"-D_GLIBCXX_USE_CXX11_ABI={abi}", *flag_pair, *dev_inc, "-c", str(stub), "-o", str(stub_o),
    ]
    return subprocess.run(cmd, cwd=d, check=False, capture_output=True, text=True).returncode == 0

DEFAULT_OUT = HERE / "build" / "v75_r5_vae_up2_2x_mix.so"


def find_bisheng() -> Path:
    for cand in (
        os.environ.get("BISHENG"),
        shutil.which("bisheng"),
        *(Path(p) / "bin/bisheng" for k in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME") if (p := os.environ.get(k))),
        Path("/usr/local/Ascend/cann/bin/bisheng"),
        Path("/usr/local/Ascend/ascend-toolkit/latest/bin/bisheng"),
        *sorted(Path("/usr/local/Ascend").glob("cann*/bin/bisheng"), reverse=True),
    ):
        if cand and Path(cand).is_file() and os.access(cand, os.X_OK):
            return Path(cand).resolve()
    raise RuntimeError("bisheng compiler not found")


def find_cann_root(compiler: Path) -> Path:
    for cand in (os.environ.get("ASCEND_HOME_PATH"), os.environ.get("ASCEND_TOOLKIT_HOME"), *compiler.parents):
        if cand and ((Path(cand) / "toolkit/toolchain/hcc/bin").is_dir() or (Path(cand) / "aarch64-linux/tikcpp").is_dir()):
            return Path(cand).resolve()
    return Path(os.environ.get("ASCEND_HOME_PATH", compiler.parents[1])).resolve()


def check_elf(so_path: Path) -> None:
    readelf = shutil.which("readelf")
    if not readelf:
        return
    out = subprocess.check_output([readelf, "-d", str(so_path)], text=True)
    if "RPATH" in out or "RUNPATH" in out:
        raise RuntimeError(f"Unexpected RPATH/RUNPATH in {so_path}")


def probe_ctrl51(compiler: Path, tmp_dir: Path, dev_inc: list[str], abi: int) -> bool:
    stub = tmp_dir / "_probe_ctrl51.cpp"
    stub_o = tmp_dir / "_probe_ctrl51.o"
    stub.write_text(
        '#include "kernel_operator.h"\n'
        'extern "C" __global__ __aicore__ void _v75_r5_ctrl51_probe() {\n'
        '    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);\n'
        '#ifdef __DAV_C220_CUBE__\n'
        '    AscendC::SetMMLayoutTransform(true);\n'
        '    AscendC::SetMMLayoutTransform(false);\n'
        '#endif\n'
        '}\n',
        encoding="utf-8",
    )
    cmd = [
        str(compiler), "--npu-arch=dav-2201",
        "-x", "asc", "-O3", "-fPIC", "-std=c++17", f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
        *dev_inc, "-c", str(stub), "-o", str(stub_o),
    ]
    return subprocess.run(cmd, cwd=tmp_dir, check=False, capture_output=True, text=True).returncode == 0


def _run(cmd: list[str], *, cwd: Path, verbose: bool) -> None:
    if verbose:
        print(shlex.join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=cwd, check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}):\n{shlex.join(cmd)}\n{proc.stdout}\n{proc.stderr}")


def build_extension(*, out_path: Path = DEFAULT_OUT, opt: str = "-O3", ctrl51: bool = True, verbose: bool = False) -> Path:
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
    dev_inc = [f"-I{p}" for p in dev_headers if p.is_dir()]
    host_inc = [f"-I{p}" for p in host_headers if p.is_dir()]
    libs = [f"-L{p}" for p in lib_dirs if p.is_dir()]

    out_path = out_path.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dev_src = HERE / "v75_r5_dev.cpp"
    host_src = HERE / "v75_r5_host.cpp"

    with tempfile.TemporaryDirectory(prefix=".v75-r5-", dir=out_path.parent) as td:
        d = Path(td)
        eff_ctrl51 = bool(ctrl51 and probe_ctrl51(compiler, d, dev_inc, abi))
        has_dcci = probe_single_mllvm(compiler, d, dev_inc, abi, FLAG_DCCI)
        has_addr = probe_single_mllvm(compiler, d, dev_inc, abi, FLAG_ADDR)
        has_no_ovf = probe_single_mllvm(compiler, d, dev_inc, abi, FLAG_NO_OVF)
        extra_llvm: list[str] = []
        if has_dcci:
            extra_llvm.extend(FLAG_DCCI)
        if has_addr:
            extra_llvm.extend(FLAG_ADDR)
        if has_no_ovf:
            extra_llvm.extend(FLAG_NO_OVF)
        print(f"[v119_v75_r5] probe ctrl51={eff_ctrl51} dcci={has_dcci} addr={has_addr} no_ovf={has_no_ovf}", flush=True)
        dev_o = d / "v75_r5_dev.o"
        host_o = d / "v75_r5_host.o"
        staged = d / out_path.name
        _run(
            [
                str(compiler), "--npu-arch=dav-2201",
                "-x", "asc", opt, "-fPIC", "-std=c++17", f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
                *extra_llvm, f"-DV75_CTRL51={int(eff_ctrl51)}", *dev_inc, "-c", str(dev_src), "-o", str(dev_o),
            ],
            cwd=d,
            verbose=verbose,
        )
        _run(
            [
                gxx, "-O2", "-fPIC", "-std=c++17", f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
                *host_inc, "-c", str(host_src), "-o", str(host_o),
            ],
            cwd=d,
            verbose=verbose,
        )
        _run(
            [
                str(compiler), "--npu-arch=dav-2201", "-shared", "-Wl,--as-needed",
                str(dev_o), str(host_o), *libs,
                "-ldl", "-lascendcl", "-ltorch", "-ltorch_cpu", "-lc10", "-ltorch_npu",
                "-o", str(staged),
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
        "opt": opt,
        "eff_ctrl51": eff_ctrl51,
        "abi": abi,
        "arms": ["run_direct_d8", "run_direct_l1p_d8", "run_direct_l1p_frame", "run_direct_l1p_frame_uc"],
    }
    (out_path.parent / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"BUILT OK: {out_path} ({out_path.stat().st_size:,} B, sha={sha256[:12]}, opt={opt}, ctrl51={eff_ctrl51}, ZERO_RPATH_OK)", flush=True)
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
    ap.add_argument("--opt", default="-O3")
    ap.add_argument("--no-ctrl51", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    build_extension(out_path=args.out, opt=args.opt, ctrl51=not args.no_ctrl51, verbose=args.verbose)


if __name__ == "__main__":
    main()
