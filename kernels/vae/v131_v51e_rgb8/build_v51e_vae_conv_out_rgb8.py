"""Build Weapon `#129-v51e` (`v51e_vae_conv_out_rgb8.so`: 4-Slot L1A Sliding Window + CTRL51 + -O3 + mllvm + Lock-Free Host, 0-RPATH)."""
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
DEFAULT_OUT = HERE / "build" / "v51e_vae_conv_out_rgb8.so"

OPT_LLVM_FLAGS: tuple[tuple[str, list[str]], ...] = (
    ("dcci", ["-mllvm", "-cce-aicore-dcci-insert-for-scalar=false"]),
    ("addr", ["-mllvm", "-cce-aicore-addr-transform"]),
    ("no_ovf", ["-mllvm", "-cce-aicore-record-overflow=false"]),
)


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


def _probe_asc(compiler: Path, tmp_dir: Path, dev_inc: list[str], abi: int, name: str, src: str, extra: list[str]) -> bool:
    stub = tmp_dir / f"_probe_{name}.cpp"
    stub_o = tmp_dir / f"_probe_{name}.o"
    stub.write_text(src, encoding="utf-8")
    cmd = [
        str(compiler), "--npu-arch=dav-2201",
        "-x", "asc", "-O3", "-fPIC", "-std=c++17", f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
        *extra, *dev_inc, "-c", str(stub), "-o", str(stub_o),
    ]
    return subprocess.run(cmd, cwd=tmp_dir, check=False, capture_output=True, text=True).returncode == 0


def build_extension(*, out_path: Path = DEFAULT_OUT, ctrl51: bool = True, verbose: bool = False) -> Path:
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

    out_path = out_path.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".v51e-", dir=out_path.parent) as tmp:
        d = Path(tmp)
        dev_inc = [f"-I{p}" for p in dev_headers if p.is_dir()]
        host_inc = [f"-I{p}" for p in host_headers if p.is_dir()]
        libs = [f"-L{p}" for p in lib_dirs if p.is_dir()]

        ctrl51_src = (
            '#include "kernel_operator.h"\n'
            'extern "C" __global__ __aicore__ void _v51e_ctrl51_probe() {\n'
            '    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);\n'
            '#ifdef __DAV_C220_CUBE__\n'
            '    AscendC::SetMMLayoutTransform(true);\n'
            '    AscendC::SetMMLayoutTransform(false);\n'
            '#endif\n'
            '}\n'
        )
        min_src = (
            '#include "kernel_operator.h"\n'
            'extern "C" __global__ __aicore__ void _v51e_flag_probe() {\n'
            '    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);\n'
            '}\n'
        )
        eff_ctrl51 = bool(ctrl51 and _probe_asc(compiler, d, dev_inc, abi, "ctrl51", ctrl51_src, []))
        llvm_flags: list[str] = []
        llvm_tags: list[str] = []
        for tag, flg in OPT_LLVM_FLAGS:
            if _probe_asc(compiler, d, dev_inc, abi, f"llvm_{tag}", min_src, flg):
                llvm_flags.extend(flg)
                llvm_tags.append(tag)

        dev_o = d / "dev.o"
        host_o = d / "host.o"
        _run([
            str(compiler), "--npu-arch=dav-2201", "-x", "asc", *common,
            f"-DV51E_HAS_CTRL51={1 if eff_ctrl51 else 0}", *llvm_flags, *dev_inc,
            "-c", str(HERE / "v51e_conv_out_rgb8_dev.cpp"), "-o", str(dev_o),
        ], verbose=verbose)
        _run([
            gxx, *common, *host_inc,
            "-c", str(HERE / "v51e_conv_out_rgb8_host.cpp"), "-o", str(host_o),
        ], verbose=verbose)
        staged = d / out_path.name
        _run([
            str(compiler), "--npu-arch=dav-2201", "-shared", "-Wl,--as-needed",
            str(dev_o), str(host_o), *libs,
            "-ldl", "-lascendcl", "-ltorch", "-ltorch_cpu", "-lc10", "-ltorch_npu",
            "-o", str(staged),
        ], verbose=verbose)
        check_elf(staged)
        staged.replace(out_path)

    npu_lib = npu_dir / "lib" / "libtorch_npu.so"
    if npu_lib.is_file():
        ctypes.CDLL(str(npu_lib), mode=ctypes.RTLD_GLOBAL)
    torch.ops.load_library(str(out_path))
    sha256 = hashlib.sha256(out_path.read_bytes()).hexdigest()
    (out_path.parent / "v51e_manifest.json").write_text(
        json.dumps({"weapon": "#129-v51e-R2", "so": str(out_path), "sha": sha256[:12], "sha256": sha256, "ctrl51": eff_ctrl51, "llvm": llvm_tags}, indent=2),
        encoding="utf-8",
    )
    print(f"BUILT OK [v51e-R2]: {out_path} ({out_path.stat().st_size:,} B, sha={sha256[:12]}, ctrl51={eff_ctrl51}, llvm={llvm_tags}, ZERO_RPATH_OK)", flush=True)
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--no-ctrl51", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    build_extension(out_path=args.out, ctrl51=not args.no_ctrl51, verbose=args.verbose)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
