"""Build Weapon `#82-MoE` (`v82_moe_gmm2_token_prefix.so`) — Wave-Conserving Token-Prefix Full-N GMM2 + CTRL51 + -O3."""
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
DEFAULT_OUT = HERE / "build" / "v82_moe_gmm2_token_prefix.so"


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
    cands: list[str | Path | None] = [
        os.environ.get("BISHENG"),
        shutil.which("bisheng"),
        *(Path(p) / "bin/bisheng" for k in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME") if (p := os.environ.get(k))),
        Path("/usr/local/Ascend/cann/bin/bisheng"),
        Path("/usr/local/Ascend/ascend-toolkit/latest/bin/bisheng"),
    ]
    try:
        cands.extend(sorted(Path("/usr/local/Ascend").glob("cann*/bin/bisheng"), reverse=True))
    except OSError:
        pass
    for c in cands:
        if c and _safe_is_file(Path(c)) and os.access(Path(c), os.X_OK):
            return Path(c).resolve()
    raise RuntimeError("bisheng compiler not found")


def find_cann_root(compiler: Path) -> Path:
    for c in (os.environ.get("ASCEND_HOME_PATH"), os.environ.get("ASCEND_TOOLKIT_HOME"), *compiler.parents):
        if c and (_safe_is_dir(Path(c) / "toolkit/toolchain/hcc/bin") or _safe_is_dir(Path(c) / "aarch64-linux/tikcpp")):
            return Path(c).resolve()
    return Path(os.environ.get("ASCEND_HOME_PATH", compiler.parents[1])).resolve()


def find_catlass_include(explicit: str | None = None) -> Path:
    env_paths = [explicit, os.environ.get("V18_CATLASS_INCLUDE"), os.environ.get("H3_CATLASS_INCLUDE")]
    rel_paths = [Path("catlass/include"), Path("include"), Path("catlass_ref/include")]
    cands: list[Path] = [Path(p) for p in env_paths if p]
    for base in (
        HERE, *HERE.parents,
        Path("/tmp/v19_moe_v3"), Path("/tmp/v18_catlass_moe"), Path("/tmp/v18_catlass_moe_v2"),
        Path("/opt/atomgit/h3_work"), Path("/mnt/workspace"), Path("/mnt/workspace/catlass"),
    ):
        for rel in rel_paths:
            cands.append(base / rel)
    for c in cands:
        if _safe_is_file(c / "catlass/catlass.hpp"):
            return c.resolve()
    raise RuntimeError("CATLASS include dir not found (set --catlass-include or V18_CATLASS_INCLUDE)")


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
        'extern "C" __global__ __aicore__ void _v82_ctrl51_probe() {\n'
        '    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);\n'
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


def build_extension(
    *,
    out_path: Path = DEFAULT_OUT,
    catlass_include: str | None = None,
    opt: str = "-O3",
    ctrl51: bool = True,
    jobs: int = 3,
    verbose: bool = False,
) -> Path:
    import torch

    npu_spec = importlib.util.find_spec("torch_npu")
    if npu_spec is None or npu_spec.origin is None:
        raise RuntimeError("torch_npu is required")

    compiler = find_bisheng()
    root = find_cann_root(compiler)
    catlass_inc = find_catlass_include(catlass_include)
    arch_dir = root / f"{platform.machine()}-linux"
    runtime_dir = Path(os.environ.get("ASCEND_HOME_PATH", root)).resolve()
    torch_dir = Path(torch.__file__).resolve().parent
    npu_dir = Path(npu_spec.origin).resolve().parent
    abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)
    gxx = shutil.which("g++") or "g++"

    dev_headers = [
        HERE,
        catlass_inc,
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
    dev_inc = [f"-I{p}" for p in dev_headers if _safe_is_dir(p)]
    host_inc = [f"-I{p}" for p in host_headers if _safe_is_dir(p)]
    libs = [f"-L{p}" for p in lib_dirs if _safe_is_dir(p)]

    out_path = out_path.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".v82-gmm2-", dir=out_path.parent) as td:
        d = Path(td)
        eff_ctrl51 = bool(ctrl51 and probe_ctrl51(compiler, d, dev_inc, abi))
        dev_common = [
            str(compiler), "--npu-arch=dav-2201", "-x", "asc", opt, "-fPIC", "-std=c++17",
            f"-D_GLIBCXX_USE_CXX11_ABI={abi}", "-DCATLASS_ARCH=2201", "-DV82_GMM2_K_L1=256",
            f"-DV82_USE_CTRL51={int(eff_ctrl51)}", *dev_inc,
        ]
        cmds = [
            [*dev_common, "-DV82_GMM2_MODE=1", "-c", str(HERE / "v82_catlass_gmm2_prefix.cpp"), "-o", str(d / "g2_fullA.o")],
            [*dev_common, "-DV82_GMM2_MODE=0", "-c", str(HERE / "v82_catlass_gmm2_prefix.cpp"), "-o", str(d / "g2_preload.o")],
            [gxx, "-O2", "-fPIC", "-std=c++17", f"-D_GLIBCXX_USE_CXX11_ABI={abi}", "-DV82_GMM2_K_L1=256", *host_inc,
             "-c", str(HERE / "v82_moe_gmm2_host.cpp"), "-o", str(d / "host.o")],
        ]
        with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
            list(pool.map(lambda c: _run(c, cwd=d, verbose=verbose), cmds))
        staged = d / out_path.name
        _run(
            [
                str(compiler), "--npu-arch=dav-2201", "-shared", "-Wl,--as-needed",
                str(d / "g2_fullA.o"), str(d / "g2_preload.o"), str(d / "host.o"), *libs,
                "-ldl", "-lascendcl", "-ltorch", "-ltorch_cpu", "-lc10", "-ltorch_npu",
                "-o", str(staged),
            ],
            cwd=d,
            verbose=verbose,
        )
        check_elf(staged)
        staged.replace(out_path)

    sha256 = hashlib.sha256(out_path.read_bytes()).hexdigest()
    manifest = {"so": str(out_path), "sha": sha256[:12], "sha256": sha256, "opt": opt, "ctrl51": eff_ctrl51, "abi": abi}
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
    ap.add_argument("--catlass-include", default=None)
    ap.add_argument("--opt", default="-O3")
    ap.add_argument("--no-ctrl51", action="store_true")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    build_extension(out_path=args.out, catlass_include=args.catlass_include, opt=args.opt, ctrl51=not args.no_ctrl51, jobs=args.jobs, verbose=args.verbose)


if __name__ == "__main__":
    main()
