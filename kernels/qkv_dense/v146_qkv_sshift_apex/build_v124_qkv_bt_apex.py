"""Build Weapon `#124-QKV-ZeroBetaCopy` (`v124_qkv_bt_apex.so`) — 3-Arm Zero-BetaCopy + RMSNorm Barrier-Slash!

Arms in ONE zero-RPATH `.so` (ALL 0.000000 RAW-INT16 BIT-EXACT):
  1. `run_ctrl_k256_c1_bs`      : CTRL51=1 + DCCI=1 + NO_OVF=1 + ADDR=0 + V124_BARRIER_SLASH=1 + DataCopyPad beta + fused ZeroTail
  2. `run_ctrl_k256_c1_bs_addr` : CTRL51=1 + DCCI=1 + NO_OVF=1 + ADDR=1 + V124_BARRIER_SLASH=1 + DataCopyPad beta + fused ZeroTail
  3. `run_ctrl_k256_c1_ref`     : CTRL51=1 + DCCI=1 + NO_OVF=0 + ADDR=1 + V124_BARRIER_SLASH=0 + DataCopyPad beta + fused ZeroTail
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
DEFAULT_OUT = HERE / "build" / "v124_qkv_bt_apex.so"

FLAG_DCCI: tuple[str, str] = ("-mllvm", "-cce-aicore-dcci-insert-for-scalar=false")
FLAG_ADDR: tuple[str, str] = ("-mllvm", "-cce-aicore-addr-transform")
FLAG_NO_OVF: tuple[str, str] = ("-mllvm", "-cce-aicore-record-overflow=false")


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
        HERE, *HERE.parents,
        Path("/tmp/v19_moe_v3"), Path("/tmp/v18_catlass_moe"), Path("/tmp/v18_catlass_moe_v2"),
        Path("/opt/atomgit/h3_work"), Path("/mnt/workspace"), Path("/mnt/workspace/catlass"),
    ):
        for rel in rel_paths:
            candidates.append(base / rel)
    for cand in candidates:
        try:
            inc = cand.expanduser().resolve()
            if (inc / "catlass/catlass.hpp").is_file() and (inc / "catlass/gemm/block/block_mmad_preload.hpp").is_file():
                return inc
        except OSError:
            continue
    raise RuntimeError("CATLASS headers not found; set V18_CATLASS_INCLUDE")


def _run(cmd: list[str], *, verbose: bool) -> None:
    if verbose:
        print(shlex.join(cmd), flush=True)
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}):\n{shlex.join(cmd)}\n{proc.stdout}\n{proc.stderr}")


def check_elf(so_path: Path) -> None:
    readelf = shutil.which("readelf")
    if not readelf:
        return
    out = subprocess.check_output([readelf, "-d", str(so_path)], text=True)
    if "RPATH" in out or "RUNPATH" in out:
        raise RuntimeError(f"Unexpected RPATH/RUNPATH entry in {so_path}")


def _probe_mllvm(compiler: Path, d: Path, dev_inc: list[str], abi: int, flag_pair: tuple[str, str]) -> bool:
    stub = d / "_probe_mllvm.cpp"
    stub_o = d / "_probe_mllvm.o"
    if not stub.is_file():
        stub.write_text(
            '#include "kernel_operator.h"\n'
            'extern "C" __global__ __aicore__ void _v124q_fp() {\n'
            '    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);\n'
            '}\n',
            encoding="utf-8",
        )
    cmd = [
        str(compiler), "--npu-arch=dav-2201", "-x", "asc", "-O3", "-fPIC", "-std=c++17",
        f"-D_GLIBCXX_USE_CXX11_ABI={abi}", *flag_pair, *dev_inc, "-c", str(stub), "-o", str(stub_o),
    ]
    return subprocess.run(cmd, cwd=d, check=False, capture_output=True, text=True).returncode == 0


def build_extension(*, out_path: Path = DEFAULT_OUT, catlass_include: str | None = None, jobs: int = 4, verbose: bool = False) -> Path:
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
    common = ["-O3", "-fPIC", "-std=c++17", f"-D_GLIBCXX_USE_CXX11_ABI={abi}"]
    asc = [str(compiler), "--npu-arch=dav-2201", "-DCATLASS_ARCH=2201"]

    out_path = out_path.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".v124-qkv-", dir=out_path.parent) as tmp:
        d = Path(tmp)
        dev_inc = [f"-I{p}" for p in dev_headers if p.is_dir()]
        host_inc = [f"-I{p}" for p in host_headers if p.is_dir()]
        libs = [f"-L{p}" for p in lib_dirs if p.is_dir()]

        has_dcci = _probe_mllvm(compiler, d, dev_inc, abi, FLAG_DCCI)
        has_addr = _probe_mllvm(compiler, d, dev_inc, abi, FLAG_ADDR)
        has_no_ovf = _probe_mllvm(compiler, d, dev_inc, abi, FLAG_NO_OVF)
        print(f"[v124_qkv_bt_apex] probe dcci={has_dcci} addr={has_addr} no_ovf={has_no_ovf}", flush=True)

        f_dcci = list(FLAG_DCCI) if has_dcci else []
        f_addr = list(FLAG_ADDR) if has_addr else []
        f_no_ovf = list(FLAG_NO_OVF) if has_no_ovf else []

        targets = [
            ("v124_c1_bs.o",      [*f_dcci, *f_no_ovf, "-DV124_ARM_ID=1", "-DV124_QKV_BARRIER_SLASH=1"]),
            ("v124_c1_bs_addr.o", [*f_dcci, *f_no_ovf, *f_addr, "-DV124_ARM_ID=2", "-DV124_QKV_BARRIER_SLASH=1"]),
            ("v124_c1_ref.o",     [*f_dcci, *f_addr, "-DV124_ARM_ID=3", "-DV124_QKV_BARRIER_SLASH=0"]),
        ]
        objs = [str(d / t[0]) for t in targets] + [str(d / "host.o")]
        cmds = [
            [*asc, "-x", "asc", *common, *extra, *dev_inc, "-c", str(HERE / "v124_qkv_bt_apex_dev.cpp"), "-o", str(d / out_o)]
            for out_o, extra in targets
        ]
        cmds.append([gxx, *common, *host_inc, "-c", str(HERE / "v124_qkv_bt_apex_host.cpp"), "-o", str(d / "host.o")])

        with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
            list(pool.map(lambda c: _run(c, verbose=verbose), cmds))

        staged = d / out_path.name
        _run(
            [
                str(compiler), "--npu-arch=dav-2201", "-shared", "-Wl,--as-needed",
                *objs, *libs,
                "-ldl", "-lascendcl", "-ltorch", "-ltorch_cpu", "-lc10", "-ltorch_npu",
                "-o", str(staged),
            ],
            verbose=verbose,
        )
        check_elf(staged)
        staged.replace(out_path)

    npu_lib = npu_dir / "lib" / "libtorch_npu.so"
    if npu_lib.is_file():
        ctypes.CDLL(str(npu_lib), mode=ctypes.RTLD_GLOBAL)
    torch.ops.load_library(str(out_path))
    for fn in ("run_ctrl_k256_c1_bs", "run_ctrl_k256_c1_bs_addr", "run_ctrl_k256_c1_ref", "workspace_bytes"):
        if not hasattr(torch.ops.v124_qkv_bt_apex, fn):
            raise RuntimeError(f"Built library missing torch.ops.v124_qkv_bt_apex.{fn}")

    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    (out_path.parent / "v124_manifest.json").write_text(
        json.dumps({"weapon": "#124-QKV-ZeroBetaCopy", "so": str(out_path), "sha256": sha}, indent=2),
        encoding="utf-8",
    )
    print(f"BUILT OK: {out_path} ({out_path.stat().st_size:,} B, sha={sha[:12]}, ZERO_RPATH_OK)", flush=True)
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--catlass-include", type=str, default=None)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    build_extension(out_path=args.out, catlass_include=args.catlass_include, jobs=args.jobs, verbose=args.verbose)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
