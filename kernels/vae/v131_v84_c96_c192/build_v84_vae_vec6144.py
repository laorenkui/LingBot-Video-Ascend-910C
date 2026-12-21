"""Build Weapon `#84-VAE R2` (`v84_vae_conv3d_c192_mix.so` + `v84_vae_conv3d_c96_mix.so`, `-O3`, auto-probed LLVM flags, `CTRL51` arms, fused `cache_out`, 0-RPATH)."""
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
DEFAULT_DIR = HERE / "build"

OPT_LLVM_FLAGS: tuple[tuple[str, list[str]], ...] = (
    ("dcci", ["-mllvm", "-cce-aicore-dcci-insert-for-scalar=false"]),
    ("addr", ["-mllvm", "-cce-aicore-addr-transform"]),
    ("no_ovf", ["-mllvm", "-cce-aicore-record-overflow=false"]),
)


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
        'extern "C" __global__ __aicore__ void _v84_ctrl51_probe() {\n'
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


def probe_llvm_flag(compiler: Path, tmp_dir: Path, dev_inc: list[str], abi: int, tag: str, flg: list[str]) -> bool:
    stub = tmp_dir / f"_probe_llvm_{tag}.cpp"
    stub_o = tmp_dir / f"_probe_llvm_{tag}.o"
    stub.write_text(
        '#include "kernel_operator.h"\n'
        'extern "C" __global__ __aicore__ void _v84_flag_probe() {\n'
        '    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);\n'
        '}\n',
        encoding="utf-8",
    )
    cmd = [
        str(compiler), "--npu-arch=dav-2201",
        "-x", "asc", "-O3", "-fPIC", "-std=c++17", f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
        *flg, *dev_inc, "-c", str(stub), "-o", str(stub_o),
    ]
    return subprocess.run(cmd, cwd=tmp_dir, check=False, capture_output=True, text=True).returncode == 0


def _run(cmd: list[str], *, cwd: Path, verbose: bool) -> None:
    if verbose:
        print(shlex.join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=cwd, check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}):\n{shlex.join(cmd)}\n{proc.stdout}\n{proc.stderr}")


def _build_one(
    *,
    tag: str,
    dev_src: Path,
    host_src: Path,
    out_path: Path,
    compiler: Path,
    gxx: str,
    abi: int,
    opt: str,
    eff_ctrl51: bool,
    llvm_flags: list[str],
    llvm_tags: list[str],
    dev_inc: list[str],
    host_inc: list[str],
    libs: list[str],
    verbose: bool,
) -> dict[str, object]:
    out_path = out_path.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".v84-{tag}-", dir=out_path.parent) as td:
        d = Path(td)
        dev_o = d / f"{tag}_dev.o"
        host_o = d / f"{tag}_host.o"
        staged = d / out_path.name
        cmds = [
            [
                str(compiler), "--npu-arch=dav-2201", "-x", "asc", opt, "-fPIC", "-std=c++17",
                f"-D_GLIBCXX_USE_CXX11_ABI={abi}", f"-DV84_HAS_CTRL51={int(eff_ctrl51)}",
                *llvm_flags, *dev_inc, "-c", str(dev_src), "-o", str(dev_o),
            ],
            [
                gxx, "-O3", "-fPIC", "-std=c++17", f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
                *host_inc, "-c", str(host_src), "-o", str(host_o),
            ],
        ]
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(lambda c: _run(c, cwd=d, verbose=verbose), cmds))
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
    print(f"BUILT OK [{tag}]: {out_path} ({out_path.stat().st_size:,} B, sha={sha256[:12]}, opt={opt}, ctrl51={eff_ctrl51}, llvm={llvm_tags}, ZERO_RPATH_OK)", flush=True)
    return {"tag": tag, "so": str(out_path), "sha": sha256[:12], "sha256": sha256, "opt": opt, "ctrl51": eff_ctrl51, "llvm_flags": llvm_tags}


def build_all(*, out_dir: Path = DEFAULT_DIR, opt: str = "-O3", ctrl51: bool = True, verbose: bool = False) -> dict[str, Path]:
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

    out_dir = out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".v84-probe-", dir=out_dir) as pd:
        pd_path = Path(pd)
        eff_ctrl51 = bool(ctrl51 and probe_ctrl51(compiler, pd_path, dev_inc, abi))
        llvm_flags: list[str] = []
        llvm_tags: list[str] = []
        for ltag, flg in OPT_LLVM_FLAGS:
            if probe_llvm_flag(compiler, pd_path, dev_inc, abi, ltag, flg):
                llvm_flags.extend(flg)
                llvm_tags.append(ltag)

    c192_out = out_dir / "v84_vae_conv3d_c192_mix.so"
    c96_out = out_dir / "v84_vae_conv3d_c96_mix.so"

    m192 = _build_one(
        tag="c192", dev_src=HERE / "v84_c192_dev.cpp", host_src=HERE / "v84_c192_host.cpp",
        out_path=c192_out, compiler=compiler, gxx=gxx, abi=abi, opt=opt, eff_ctrl51=eff_ctrl51,
        llvm_flags=llvm_flags, llvm_tags=llvm_tags,
        dev_inc=dev_inc, host_inc=host_inc, libs=libs, verbose=verbose,
    )
    m96 = _build_one(
        tag="c96", dev_src=HERE / "v84_c96_dev.cpp", host_src=HERE / "v84_c96_host.cpp",
        out_path=c96_out, compiler=compiler, gxx=gxx, abi=abi, opt=opt, eff_ctrl51=eff_ctrl51,
        llvm_flags=llvm_flags, llvm_tags=llvm_tags,
        dev_inc=dev_inc, host_inc=host_inc, libs=libs, verbose=verbose,
    )
    (out_dir / "manifest.json").write_text(json.dumps({"c192": m192, "c96": m96}, indent=2), encoding="utf-8")
    return {"c192": c192_out, "c96": c96_out}


def load_library(so_path: Path) -> None:
    import torch
    import torch_npu

    npu_lib = Path(torch_npu.__file__).resolve().parent / "lib" / "libtorch_npu.so"
    if npu_lib.is_file():
        ctypes.CDLL(str(npu_lib), mode=ctypes.RTLD_GLOBAL)
    torch.ops.load_library(str(so_path.expanduser().resolve()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--opt", default="-O3")
    ap.add_argument("--no-ctrl51", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    build_all(out_dir=args.out_dir, opt=args.opt, ctrl51=not args.no_ctrl51, verbose=args.verbose)


if __name__ == "__main__":
    main()
