"""Build Weapon #86 (`v86_dense_full_res_a`):
Full-Resident-A + Seamless Preload + Early AIV Ring Release + Overlapped MTE3 Dense MIX Fleet.

Compiles ALL 6 arms into ONE `v86_dense_full_res_a.so` for zero-noise same-.so ABBA + direct 30B drop-in:
  1. `outp_nz_ctrl`          (#45 MmadAtlasA2FullLoadA<true> + #45 AIV control)
  2. `outp_nz_resa`          (#86 BlockMmadFullResidentAPreload<true, 4> 512 KiB L1 + early ring release + overlapped MTE3)
  3. `shdn_nz_ctrl`          (#45 MmadAtlasA2FullLoadA<true> + #45 AIV control)
  4. `shdn_nz_resa`          (#86 BlockMmadFullResidentAPreload<true, 3> 448 KiB L1 + early ring release + overlapped MTE3 + barrier fix)
  5. `outproj_local_fla_b2`  (#45 Streaming FLA + BT Bias, L1B_STAGES=2, 392 KiB L1)
  6. `outproj_local_fla_b3`  (#86 Streaming FLA + BT Bias, L1B_STAGES=3, 456 KiB L1)

Auto-probes `CTRL51` (`AscendC::SetMMLayoutTransform`), `-mllvm -cce-aicore-dcci-insert-for-scalar=false`,
`-mllvm -cce-aicore-addr-transform`, and `-mllvm -cce-aicore-record-overflow=false`, and verifies `ZERO_RPATH_OK`.
"""
from __future__ import annotations

import argparse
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
DEFAULT_OUT = HERE / "build" / "v86_dense_full_res_a.so"

DEV_TARGETS: tuple[tuple[str, str, tuple[str, ...], bool], ...] = (
    ("v86_outp_ctrl.o",        "v86_outp_post1_dev.cpp",    ("-DV86_OUTP_USE_RESA=0", "-DV86_OUTP_USE_AIV_OPT=0", "-DV86_OUTP_USE_BS=0"), True),
    ("v86_outp_cube.o",        "v86_outp_post1_dev.cpp",    ("-DV86_OUTP_USE_RESA=1", "-DV86_OUTP_USE_AIV_OPT=0", "-DV86_OUTP_USE_BS=0"), True),
    ("v86_outp_aiv.o",         "v86_outp_post1_dev.cpp",    ("-DV86_OUTP_USE_RESA=0", "-DV86_OUTP_USE_AIV_OPT=1", "-DV86_OUTP_USE_BS=0"), True),
    ("v86_outp_resa.o",        "v86_outp_post1_dev.cpp",    ("-DV86_OUTP_USE_RESA=1", "-DV86_OUTP_USE_AIV_OPT=1", "-DV86_OUTP_USE_BS=0"), True),
    ("v86_outp_bs.o",          "v86_outp_post1_dev.cpp",    ("-DV86_OUTP_USE_RESA=1", "-DV86_OUTP_USE_AIV_OPT=1", "-DV86_OUTP_USE_BS=1", "-DV86_OUTP_CUSTOM_KERNEL_NAME=v86_outp_post1_bs_kernel", "-DV86_OUTP_CUSTOM_LAUNCH_NAME=launch_v86_outp_post1_bs"), True),
    ("v86_outp_bs_noaddr.o",   "v86_outp_post1_dev.cpp",    ("-DV86_OUTP_USE_RESA=1", "-DV86_OUTP_USE_AIV_OPT=1", "-DV86_OUTP_USE_BS=1", "-DV86_OUTP_CUSTOM_KERNEL_NAME=v86_outp_post1_bs_noaddr_kernel", "-DV86_OUTP_CUSTOM_LAUNCH_NAME=launch_v86_outp_post1_bs_noaddr"), False),
    ("v86_outp_resa_noaddr.o", "v86_outp_post1_dev.cpp",    ("-DV86_OUTP_USE_RESA=1", "-DV86_OUTP_USE_AIV_OPT=1", "-DV86_OUTP_USE_BS=0", "-DV86_OUTP_CUSTOM_KERNEL_NAME=v86_outp_post1_resa_noaddr_kernel", "-DV86_OUTP_CUSTOM_LAUNCH_NAME=launch_v86_outp_post1_resa_noaddr"), False),
    ("v86_shdn_ctrl.o",        "v86_shdn_post2_dev.cpp",    ("-DV86_SHDN_USE_RESA=0", "-DV86_SHDN_USE_AIV_OPT=0", "-DV86_SHDN_USE_BS=0"), True),
    ("v86_shdn_cube.o",        "v86_shdn_post2_dev.cpp",    ("-DV86_SHDN_USE_RESA=1", "-DV86_SHDN_USE_AIV_OPT=0", "-DV86_SHDN_USE_BS=0"), True),
    ("v86_shdn_aiv.o",         "v86_shdn_post2_dev.cpp",    ("-DV86_SHDN_USE_RESA=0", "-DV86_SHDN_USE_AIV_OPT=1", "-DV86_SHDN_USE_BS=0"), True),
    ("v86_shdn_resa.o",        "v86_shdn_post2_dev.cpp",    ("-DV86_SHDN_USE_RESA=1", "-DV86_SHDN_USE_AIV_OPT=1", "-DV86_SHDN_USE_BS=0"), True),
    ("v86_shdn_bs.o",          "v86_shdn_post2_dev.cpp",    ("-DV86_SHDN_USE_RESA=1", "-DV86_SHDN_USE_AIV_OPT=1", "-DV86_SHDN_USE_BS=1", "-DV86_SHDN_CUSTOM_KERNEL_NAME=v86_shdn_post2_bs_kernel", "-DV86_SHDN_CUSTOM_LAUNCH_NAME=launch_v86_shdn_post2_bs"), True),
    ("v86_shdn_bs_noaddr.o",   "v86_shdn_post2_dev.cpp",    ("-DV86_SHDN_USE_RESA=1", "-DV86_SHDN_USE_AIV_OPT=1", "-DV86_SHDN_USE_BS=1", "-DV86_SHDN_CUSTOM_KERNEL_NAME=v86_shdn_post2_bs_noaddr_kernel", "-DV86_SHDN_CUSTOM_LAUNCH_NAME=launch_v86_shdn_post2_bs_noaddr"), False),
    ("v86_shdn_resa_noaddr.o", "v86_shdn_post2_dev.cpp",    ("-DV86_SHDN_USE_RESA=1", "-DV86_SHDN_USE_AIV_OPT=1", "-DV86_SHDN_USE_BS=0", "-DV86_SHDN_CUSTOM_KERNEL_NAME=v86_shdn_post2_resa_noaddr_kernel", "-DV86_SHDN_CUSTOM_LAUNCH_NAME=launch_v86_shdn_post2_resa_noaddr"), False),
    ("v86_ol_b2.o",            "v86_outproj_local_dev.cpp", ("-DV86_OL_B_STAGES=2",), True),
    ("v86_ol_b3.o",            "v86_outproj_local_dev.cpp", ("-DV86_OL_B_STAGES=3",), True),
    ("v86_ol_b3_noaddr.o",     "v86_outproj_local_dev.cpp", ("-DV86_OL_B_STAGES=3", "-DV86_OL_CUSTOM_KERNEL_NAME=v86_outproj_local_fla_b3_noaddr_kernel", "-DV86_OL_CUSTOM_LAUNCH_NAME=launch_v86_outproj_local_fla_b3_noaddr"), False),
)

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
            if _safe_is_file(inc / "catlass/catlass.hpp") and _safe_is_file(inc / "catlass/gemm/block/block_mmad_pingpong_full_loadA.hpp"):
                return inc
        except OSError:
            continue
    raise RuntimeError("CATLASS headers not found; set V18_CATLASS_INCLUDE")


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


def _probe_asc(compiler: Path, tmp_dir: Path, dev_inc: list[str], abi: int, name: str, src: str, extra_flags: list[str]) -> bool:
    stub = tmp_dir / f"_probe_{name}.cpp"
    stub_o = tmp_dir / f"_probe_{name}.o"
    stub.write_text(src, encoding="utf-8")
    cmd = [
        str(compiler), "--npu-arch=dav-2201", "-DCATLASS_ARCH=2201",
        "-x", "asc", "-O3", "-fPIC", "-std=c++17", f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
        *extra_flags, *dev_inc, "-c", str(stub), "-o", str(stub_o),
    ]
    proc = subprocess.run(cmd, cwd=tmp_dir, check=False, capture_output=True, text=True)
    return proc.returncode == 0


def build_v86(
    *,
    out_so: Path = DEFAULT_OUT,
    catlass_include: str | None = None,
    ctrl51: int = 1,
    opt: str = "-O3",
    jobs: int = 7,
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

    base_dev_headers = [
        HERE, inc_catlass,
        arch_dir / "tikcpp/tikcfw", arch_dir / "tikcpp/tikcfw/impl", arch_dir / "tikcpp/tikcfw/interface",
        arch_dir / "tikcpp/include", root / "compiler/tikcpp/include",
        arch_dir / "ascendc/include/basic_api", arch_dir / "ascendc/include/basic_api/impl",
        arch_dir / "ascendc/include/basic_api/interface", arch_dir / "ascendc/include/high_level_api",
        arch_dir / "asc/include", root / "include", root / "pkg_inc", root / "pkg_inc/profiling",
        root / "runtime/include", root / "include/experiment/runtime", runtime_dir / "include",
    ]
    base_host_headers = [
        Path(sysconfig.get_path("include")), torch_dir / "include",
        torch_dir / "include/torch/csrc/api/include", npu_dir / "include", *base_dev_headers,
    ]
    lib_dirs = [
        runtime_dir / "lib64", arch_dir / "lib64", root / "compiler/lib64",
        root / "lib64", torch_dir / "lib", npu_dir / "lib",
    ]
    libs = [f"-L{p}" for p in lib_dirs if _safe_is_dir(p)]
    dev_inc = [f"-I{p}" for p in base_dev_headers if _safe_is_dir(p)]
    host_inc = [f"-I{p}" for p in base_host_headers if _safe_is_dir(p)]
    asc = [str(compiler), "--npu-arch=dav-2201", "-DCATLASS_ARCH=2201"]

    out_so = out_so.expanduser().resolve()
    out_so.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=".v86-dense-", dir=out_so.parent) as tmp:
        d = Path(tmp)
        ctrl51_src = (
            '#include "kernel_operator.h"\n'
            'extern "C" __global__ __aicore__ void _v86_ctrl51_probe() {\n'
            '    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);\n'
            '#if defined(__DAV_C220_CUBE__)\n'
            '    AscendC::SetMMLayoutTransform(true);\n'
            '    AscendC::SetMMLayoutTransform(false);\n'
            '#endif\n'
            '}\n'
        )
        has_ctrl51 = _probe_asc(compiler, d, dev_inc, abi, "ctrl51", ctrl51_src, []) if ctrl51 else False
        eff_ctrl51 = 1 if (ctrl51 and has_ctrl51) else 0

        min_src = (
            '#include "kernel_operator.h"\n'
            'extern "C" __global__ __aicore__ void _v86_flag_probe() {\n'
            '    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);\n'
            '}\n'
        )
        accepted_llvm_addr: list[str] = []
        accepted_llvm_noaddr: list[str] = []
        accepted_tags: list[str] = []
        for tag, flg in OPT_LLVM_FLAGS:
            if _probe_asc(compiler, d, dev_inc, abi, f"llvm_{tag}", min_src, flg):
                accepted_llvm_addr.extend(flg)
                if tag != "addr":
                    accepted_llvm_noaddr.extend(flg)
                accepted_tags.append(tag)

        print(
            f"[INFO] V128-V86 Dense Build: opt={opt}, host=-O3, ctrl51={eff_ctrl51} (has={has_ctrl51}), "
            f"llvm_flags={accepted_tags}, abi={abi}",
            flush=True,
        )

        compile_cmds: list[list[str]] = []
        objs: list[str] = []
        for out_o, src_name, extra, use_addr in DEV_TARGETS:
            obj = str(d / out_o)
            objs.append(obj)
            llvm_sel = accepted_llvm_addr if use_addr else accepted_llvm_noaddr
            compile_cmds.append([
                *asc, "-x", "asc", opt, "-fPIC", "-std=c++17", f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
                f"-DV86_USE_CTRL51={eff_ctrl51}", *llvm_sel, *extra, *dev_inc,
                "-c", str(HERE / src_name), "-o", obj,
            ])

        host_o = str(d / "v86_dense_host.o")
        objs.append(host_o)
        compile_cmds.append([
            gxx, "-O3", "-fPIC", "-std=c++17", f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
            *host_inc, "-c", str(HERE / "v86_dense_host.cpp"), "-o", host_o,
        ])

        with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
            list(pool.map(lambda c: _run(c, verbose=verbose), compile_cmds))

        staged = d / out_so.name
        _run([
            str(compiler), "--npu-arch=dav-2201", "-shared", "-Wl,--as-needed",
            *objs, *libs, "-ldl", "-lascendcl", "-ltorch", "-ltorch_cpu", "-lc10", "-ltorch_npu",
            "-o", str(staged),
        ], verbose=verbose)
        check_elf(staged)
        staged.replace(out_so)

    sha = hashlib.sha256(out_so.read_bytes()).hexdigest()[:16]
    meta = {
        "so": str(out_so),
        "bytes": out_so.stat().st_size,
        "sha256_16": sha,
        "ctrl51": eff_ctrl51,
        "opt": opt,
        "llvm_flags": accepted_tags,
        "abi": abi,
    }
    (out_so.parent / "v86_dense_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"BUILT OK: {out_so} ({out_so.stat().st_size:,} B, sha={sha}, ZERO_RPATH_OK)", flush=True)
    return out_so


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--catlass-include", type=str, default=None)
    ap.add_argument("--ctrl51", type=int, default=1)
    ap.add_argument("--opt", type=str, default="-O3")
    ap.add_argument("--jobs", type=int, default=7)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    build_v86(
        out_so=args.out,
        catlass_include=args.catlass_include,
        ctrl51=args.ctrl51,
        opt=args.opt,
        jobs=args.jobs,
        verbose=args.verbose,
    )
