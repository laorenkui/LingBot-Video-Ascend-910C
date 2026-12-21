"""Build Weapon `#88-Router` (`v88_fp32_router_v3.so`, `-O3`, auto-probed `CTRL51` + LLVM flags, 0-RPATH)."""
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
DEFAULT_OUT = HERE / "build" / "v88_fp32_router_v3.so"

OPT_LLVM_FLAGS: tuple[tuple[str, list[str]], ...] = (
    ("dcci", ["-mllvm", "-cce-aicore-dcci-insert-for-scalar=false"]),
    ("addr", ["-mllvm", "-cce-aicore-addr-transform"]),
    ("no_ovf", ["-mllvm", "-cce-aicore-record-overflow=false"]),
)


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
    for cand in (
        os.environ.get("BISHENG"),
        shutil.which("bisheng"),
        *(Path(p) / "bin/bisheng" for k in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME") if (p := os.environ.get(k))),
        Path("/usr/local/Ascend/cann/bin/bisheng"),
        Path("/usr/local/Ascend/ascend-toolkit/latest/bin/bisheng"),
        *sorted(Path("/usr/local/Ascend").glob("cann*/bin/bisheng"), reverse=True),
    ):
        if cand and _safe_is_file(Path(cand)) and os.access(cand, os.X_OK):
            return Path(cand).resolve()
    raise RuntimeError("bisheng compiler not found")


def find_cann_root(compiler: Path) -> Path:
    for cand in (os.environ.get("ASCEND_HOME_PATH"), os.environ.get("ASCEND_TOOLKIT_HOME"), *compiler.parents):
        if cand and (_safe_is_dir(Path(cand) / "toolkit/toolchain/hcc/bin") or _safe_is_dir(Path(cand) / "aarch64-linux/tikcpp")):
            return Path(cand).resolve()
    return Path(os.environ.get("ASCEND_HOME_PATH", compiler.parents[1])).resolve()


def find_catlass_include(explicit: str | None = None) -> Path:
    env_paths = [explicit, os.environ.get("V18_CATLASS_INCLUDE"), os.environ.get("H3_CATLASS_INCLUDE")]
    rel_paths = [Path("catlass/include"), Path("include"), Path("catlass_ref/include")]
    candidates: list[Path] = [Path(p) for p in env_paths if p]
    for base in (
        HERE, *HERE.parents,
        Path("/tmp/v19_moe_v3"), Path("/tmp/v18_catlass_moe"), Path("/tmp/v18_catlass_moe_v2"),
        Path("/opt/atomgit/h3_work"), Path("/mnt/workspace"), Path("/mnt/workspace/catlass"),
    ):
        for rel in rel_paths:
            candidates.append(base / rel)
    for cand in candidates:
        try:
            inc = cand.expanduser().resolve()
            if _safe_is_file(inc / "catlass/catlass.hpp") and _safe_is_file(inc / "catlass/gemm/block/block_mmad.hpp"):
                return inc
        except OSError:
            continue
    raise RuntimeError("CATLASS headers not found; set V18_CATLASS_INCLUDE")


def check_elf(so_path: Path) -> None:
    readelf = shutil.which("readelf")
    if not readelf:
        return
    out = subprocess.check_output([readelf, "-d", str(so_path)], text=True)
    if "RPATH" in out or "RUNPATH" in out:
        raise RuntimeError(f"Unexpected RPATH/RUNPATH in {so_path}")


def _probe_asc(compiler: Path, tmp_dir: Path, dev_inc: list[str], abi: int, name: str, src: str, extra: list[str]) -> bool:
    stub = tmp_dir / f"_probe_{name}.cpp"
    stub_o = tmp_dir / f"_probe_{name}.o"
    stub.write_text(src, encoding="utf-8")
    cmd = [
        str(compiler), "--npu-arch=dav-2201", "-DCATLASS_ARCH=2201",
        "-x", "asc", "-O3", "-fPIC", "-std=c++17", f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
        *extra, *dev_inc, "-c", str(stub), "-o", str(stub_o),
    ]
    return subprocess.run(cmd, cwd=tmp_dir, check=False, capture_output=True, text=True).returncode == 0


def _run(cmd: list[str], *, cwd: Path, verbose: bool) -> None:
    if verbose:
        print(shlex.join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=cwd, check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}):\n{shlex.join(cmd)}\n{proc.stdout}\n{proc.stderr}")


def build_v88(
    *,
    out_so: Path = DEFAULT_OUT,
    catlass_include: str | None = None,
    opt: str = "-O3",
    ctrl51: bool = True,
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
    dev_inc = [f"-I{p}" for p in dev_headers if _safe_is_dir(p)]
    host_inc = [f"-I{p}" for p in host_headers if _safe_is_dir(p)]
    libs = [f"-L{p}" for p in lib_dirs if _safe_is_dir(p)]

    out_so = out_so.expanduser().resolve()
    out_so.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".v88-rtr-", dir=out_so.parent) as td:
        d = Path(td)
        ctrl51_src = (
            '#include "kernel_operator.h"\n'
            'extern "C" __global__ __aicore__ void _v88_ctrl51_probe() {\n'
            '    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);\n'
            '#ifdef __DAV_C220_CUBE__\n'
            '    AscendC::SetMMLayoutTransform(true);\n'
            '    AscendC::SetMMLayoutTransform(false);\n'
            '#endif\n'
            '}\n'
        )
        min_src = (
            '#include "kernel_operator.h"\n'
            'extern "C" __global__ __aicore__ void _v88_flag_probe() {\n'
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

        dev_o = d / "v88_router_dev.o"
        host_o = d / "v88_router_host.o"
        staged = d / out_so.name
        cmds = [
            [
                str(compiler), "--npu-arch=dav-2201", "-DCATLASS_ARCH=2201",
                "-x", "asc", opt, "-fPIC", "-std=c++17",
                f"-D_GLIBCXX_USE_CXX11_ABI={abi}", f"-DV88_HAS_CTRL51={int(eff_ctrl51)}",
                *llvm_flags, *dev_inc, "-c", str(HERE / "v88_router_dev.cpp"), "-o", str(dev_o),
            ],
            [
                gxx, "-O2", "-fPIC", "-std=c++17", f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
                *host_inc, "-c", str(HERE / "v88_router_host.cpp"), "-o", str(host_o),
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
        staged.replace(out_so)

    sha = hashlib.sha256(out_so.read_bytes()).hexdigest()
    meta = {"so": str(out_so), "bytes": out_so.stat().st_size, "sha256": sha, "opt": opt, "ctrl51": eff_ctrl51, "llvm_flags": llvm_tags}
    (out_so.parent / "v88_router_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"BUILT OK [v88_router]: {out_so} ({out_so.stat().st_size:,} B, sha={sha[:12]}, ctrl51={eff_ctrl51}, llvm={llvm_tags}, ZERO_RPATH_OK)", flush=True)
    return out_so


def load_library(so_path: Path) -> None:
    import torch
    import torch_npu

    npu_lib = Path(torch_npu.__file__).resolve().parent / "lib" / "libtorch_npu.so"
    if npu_lib.is_file():
        ctypes.CDLL(str(npu_lib), mode=ctypes.RTLD_GLOBAL)
    torch.ops.load_library(str(so_path.expanduser().resolve()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--catlass-include", type=str, default=None)
    ap.add_argument("--opt", default="-O3")
    ap.add_argument("--no-ctrl51", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    build_v88(out_so=args.out, catlass_include=args.catlass_include, opt=args.opt, ctrl51=not args.no_ctrl51, verbose=args.verbose)


if __name__ == "__main__":
    main()
