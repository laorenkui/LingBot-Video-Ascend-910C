#!/usr/bin/env python3
"""Unified GLIBC<=2.34 parallel rebuild runner for all 29 Ascend 910C native kernels.

Compiles all 29 Ascend C / CATLASS C++ kernels with a __GLIBC_USE_C2X_STRTOL=0
compatibility wrapper so binaries built on newer hosts (e.g. Ubuntu 24.04 / GCC 13)
remain 100% ABI-compatible with Ubuntu 22.04 (GLIBC 2.35) and openEuler (GLIBC 2.34)
containers, then optionally runs tools/audit_elf_glibc_gate.py.

Usage:
    source /usr/local/Ascend/cann/set_env.sh
    python3 kernels/build_all_kernels.py \
        --catlass-include /path/to/catlass/include \
        --out-dir src/native \
        --jobs 4 \
        --verify-elf
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
KERNELS_ROOT = pathlib.Path(__file__).resolve().parent


def make_glibc_compat_env(tmp_dir: pathlib.Path, catlass_inc: str) -> dict[str, str]:
    compat_h = tmp_dir / "glibc217_compat.h"
    compat_h.write_text(
        "#pragma once\n"
        "#include <features.h>\n"
        "#undef __GLIBC_USE_C2X_STRTOL\n"
        "#define __GLIBC_USE_C2X_STRTOL 0\n",
        encoding="utf-8",
    )
    wrap_dir = tmp_dir / "gxx_glibc217"
    wrap_dir.mkdir(parents=True, exist_ok=True)
    for tool in ("g++", "c++", "gcc"):
        real = shutil.which(tool) or f"/usr/bin/{tool}"
        wp = wrap_dir / tool
        wp.write_text(
            f"""#!/usr/bin/env bash
inject=0
for a in "$@"; do
  case "$a" in
    -c|*.cpp|*.cc|*.cxx|*.c) inject=1 ;;
  esac
done
if [ "$inject" -eq 1 ]; then
  exec "{real}" -include "{compat_h}" "$@"
else
  exec "{real}" "$@"
fi
""",
            encoding="utf-8",
        )
        wp.chmod(0o755)

    env = os.environ.copy()
    env["PATH"] = f"{wrap_dir}:{env.get('PATH', '')}"
    env["CXX"] = str(wrap_dir / "g++")
    env["CC"] = str(wrap_dir / "gcc")
    if catlass_inc:
        env["V18_CATLASS_INCLUDE"] = catlass_inc
        env["CATLASS_INCLUDE"] = catlass_inc
    return env


def help_text(script: pathlib.Path, env: dict[str, str]) -> str:
    p = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True, env=env)
    return (p.stdout or "") + (p.stderr or "")


def run_single(
    name: str,
    script: pathlib.Path,
    out_so_name: str,
    out_dir: pathlib.Path,
    catlass_inc: str,
    env: dict[str, str],
    extra_args: list[str] | None = None,
) -> tuple[str, bool, float, int, str, str]:
    t0 = time.time()
    out_so = out_dir / out_so_name
    h = help_text(script, env)
    cmd = [sys.executable, str(script)]
    if extra_args:
        cmd.extend(extra_args)
    else:
        if "--out-so" in h:
            cmd.extend(["--out-so", str(out_so)])
        elif "--out-path" in h:
            cmd.extend(["--out-path", str(out_so)])
        elif "--output" in h:
            cmd.extend(["--output", str(out_so)])
        elif "--out" in h:
            cmd.extend(["--out", str(out_so)])
        if catlass_inc and "--catlass-include" in h:
            cmd.extend(["--catlass-include", catlass_inc])
        if "--jobs" in h:
            cmd.extend(["--jobs", "2"])

    p = subprocess.run(cmd, cwd=str(script.parent), env=env, capture_output=True, text=True)
    dt = time.time() - t0
    ok = (p.returncode == 0) and out_so.is_file()
    if not ok and p.returncode == 0:
        for cand in (script.parent / "build" / out_so_name, script.parent / out_so_name):
            if cand.is_file():
                shutil.copy2(cand, out_so)
                ok = True
                break
    return name, ok, dt, p.returncode, (p.stdout or "")[-800:], (p.stderr or "")[-800:]


def run_multi_dir(
    name: str,
    script: pathlib.Path,
    want: dict[str, list[str]],
    out_dir: pathlib.Path,
    catlass_inc: str,
    env: dict[str, str],
    extra_flags: list[str] | None = None,
) -> tuple[str, bool, float, int, str, str]:
    t0 = time.time()
    h = help_text(script, env)
    td = pathlib.Path(tempfile.mkdtemp(prefix=f"build_{name}_"))
    cmd = [sys.executable, str(script)]
    if "--out-dir" in h:
        cmd.extend(["--out-dir", str(td)])
    if catlass_inc and "--catlass-include" in h:
        cmd.extend(["--catlass-include", catlass_inc])
    if "--jobs" in h:
        cmd.extend(["--jobs", "2"])
    if extra_flags:
        cmd.extend(extra_flags)

    p = subprocess.run(cmd, cwd=str(script.parent), env=env, capture_output=True, text=True)
    ok = p.returncode == 0
    for dst_name, cands in want.items():
        hit = None
        for sd in (td, script.parent / "build", script.parent):
            if not sd.is_dir():
                continue
            for cn in cands:
                for cand in sd.rglob(cn):
                    if cand.is_file():
                        hit = cand
                        break
                if hit:
                    break
            if hit:
                break
        if hit:
            shutil.copy2(hit, out_dir / dst_name)
        else:
            ok = False
    shutil.rmtree(td, ignore_errors=True)
    return name, ok, time.time() - t0, p.returncode, (p.stdout or "")[-800:], (p.stderr or "")[-800:]


def main() -> int:
    ap = argparse.ArgumentParser(description="Rebuild all 29 Ascend 910C native kernels with GLIBC<=2.34 compatibility.")
    ap.add_argument("--catlass-include", default=os.environ.get("CATLASS_INCLUDE", ""), help="Path to upstream CATLASS include/ directory")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "src" / "native"), help="Destination directory for compiled .so libraries")
    ap.add_argument("--jobs", type=int, default=4, help="Max concurrent kernel builds")
    ap.add_argument("--only", default="", help="Comma-separated subset of target names to build")
    ap.add_argument("--verify-elf", action="store_true", help="Run tools/audit_elf_glibc_gate.py after build")
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    only_set = {x.strip() for x in args.only.split(",") if x.strip()}

    with tempfile.TemporaryDirectory(prefix="lingbot_glibc234_") as td_str:
        env = make_glibc_compat_env(pathlib.Path(td_str), args.catlass_include)

        single_jobs: list[tuple[str, pathlib.Path, str, list[str] | None]] = [
            ("v134_fa", KERNELS_ROOT / "flash_attention/v134_fa_apex8/build_v134_fa_apex8.py", "v134_fa_release.so", ["--release", "--dual-mode", "dual", "--out", str(out_dir / "v134_fa_release.so"), "--jobs", "2"]),
            ("v146_qkv", KERNELS_ROOT / "qkv_dense/v146_qkv_sshift_apex/build_v124_qkv_bt_apex.py", "v124_qkv_bt_apex.so", None),
            ("v86_v128", KERNELS_ROOT / "qkv_dense/v128_v86_barrier_slash/build_v86_dense_full_res_a.py", "v86_dense_full_res_a.so", None),
            ("v20_outp", KERNELS_ROOT / "qkv_dense/v20_fused_outproj_post1_v2/build_v20_fused_outproj_post1_v2.py", "v20_fused_outproj_post1_v2.so", None),
            ("v20_shdn", KERNELS_ROOT / "qkv_dense/v20_fused_sh_dn_post2_v2/build_v20_fused_sh_dn_post2_v2.py", "v20_fused_sh_dn_post2_v2.so", None),
            ("v20_qkv", KERNELS_ROOT / "qkv_dense/v20_qkv_qknorm_halfrope_v2/build_v20_qkv_qknorm_halfrope_v2.py", "v20_qkv_qknorm_halfrope_v2.so", None),
            ("v24_outproj", KERNELS_ROOT / "qkv_dense/v24_outproj_local_fla/build_v24_outproj_local_fla.py", "v24_outproj_local_fla.so", None),
            ("v114_route", KERNELS_ROOT / "moe/v134_moe_packed_scatter_lazy_router/v114_ultra_index_route/build_v114_ultra_index_route.py", "v114_ultra_index_route.so", None),
            ("v88_router", KERNELS_ROOT / "moe/v134_moe_packed_scatter_lazy_router/v88_fp32_router_v3/build_v88_router.py", "v88_fp32_router_v3.so", None),
            ("v115b", KERNELS_ROOT / "moe/v115b_moe_apex/build_v115_gmm2_merged_prefix.py", "v115_gmm2_merged_prefix.so", None),
            ("v82_r2", KERNELS_ROOT / "moe/v82_moe_gmm2_token_prefix/build_v82_moe_gmm2_prefix.py", "v82_moe_gmm2_token_prefix.so", None),
            ("v49a", KERNELS_ROOT / "moe/v49a_moe_gmm1_palindrome/build_v49a_moe_gmm1_palindrome.py", "v49a_moe_gmm1_palindrome.so", None),
            ("v24_gmm1", KERNELS_ROOT / "moe/v24_gmm1_partial_a_l1/build_v24_gmm1_partial_a.py", "v24_gmm1_partial_a_l1.so", None),
            ("v24_gmm2", KERNELS_ROOT / "moe/v24_gmm2_colsplit_gather8/build_v24_gmm2_colsplit_gather8.py", "v24_gmm2_colsplit_gather8.so", None),
            ("v51a", KERNELS_ROOT / "vae/v51a_vae_ndc1hwc0/build_v51a_vae_ndc1hwc0.py", "v51a_vae_ndc1hwc0_ops.so", None),
            ("v51d_c96", KERNELS_ROOT / "vae/v51d_vae_conv3d_c96_mix/build_v51d_vae_conv3d_c96_mix.py", "v51d_vae_conv3d_c96_mix.so", None),
            ("v51d_c192", KERNELS_ROOT / "vae/v51d_vae_conv3d_c192_mix/build_v51d_vae_conv3d_c192_mix.py", "v51d_vae_conv3d_c192_mix.so", None),
            ("v51d_c384", KERNELS_ROOT / "vae/v51d_vae_conv3d_c384_mix/build_v51d_vae_conv3d_c384_mix.py", "v51d_vae_conv3d_c384_mix.so", None),
            ("v84_c384", KERNELS_ROOT / "vae/v133a_vae_c384_apex/build_v84_vae_c384_vec6144.py", "v84_vae_c384_vec6144.so", None),
            ("v87_up1", KERNELS_ROOT / "vae/v129_v87_up1/build_v87_up1.py", "v87_vae_up1_2x_mix.so", None),
            ("v75_r5", KERNELS_ROOT / "vae/v119_v75_r5_mllvm/build_v75_r5.py", "v75_r5_vae_up2_2x_mix.so", None),
            ("v51e_rgb8", KERNELS_ROOT / "vae/v131_v51e_rgb8/build_v51e_vae_conv_out_rgb8.py", "v51e_vae_conv_out_rgb8.so", None),
        ]

        multi_jobs = [
            (
                "v132b_moe",
                KERNELS_ROOT / "moe/v132b_moe_idxpref_fullring_apex/build_all_v132b.py",
                {
                    "v109a_gmm1_bf16ring.so": ["v109a_gmm1_bf16ring.so"],
                    "v47_ep_gather8_ultra_pipe.so": ["v47_ep_gather8_ultra_pipe.so"],
                },
                None,
            ),
            (
                "v77_fleet",
                KERNELS_ROOT / "qkv_dense/v77_ctrl51_o3_fleet/build_v77_ctrl51_o3_fleet.py",
                {
                    "v60_gmm1_dualsrc_merged_m.so": ["v60_gmm1_dualsrc_merged_m.so"],
                    "v48_moe_gmm2_fullA_palindrome.so": ["v48_moe_gmm2_fullA_palindrome.so"],
                    "v45_dense_mix_balanced_mtail.so": ["v45_dense_mix_balanced_mtail.so", "v45_dense_mix_mtail.so"],
                },
                ["--engines", "gmm1,gmm2,dense45"],
            ),
            (
                "v84_c96_c192",
                KERNELS_ROOT / "vae/v131_v84_c96_c192/build_v84_vae_vec6144.py",
                {
                    "v84_vae_conv3d_c96_mix.so": ["v84_vae_conv3d_c96_mix.so"],
                    "v84_vae_conv3d_c192_mix.so": ["v84_vae_conv3d_c192_mix.so"],
                },
                None,
            ),
        ]

        t_all = time.time()
        failures = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
            futs = []
            for name, script, want, extra in multi_jobs:
                if only_set and name not in only_set:
                    continue
                futs.append(ex.submit(run_multi_dir, name, script, want, out_dir, args.catlass_include, env, extra))
            for name, script, so_name, extra in single_jobs:
                if only_set and name not in only_set:
                    continue
                futs.append(ex.submit(run_single, name, script, so_name, out_dir, args.catlass_include, env, extra))

            for f in concurrent.futures.as_completed(futs):
                name, ok, dt, rc, out, err = f.result()
                print(f"[{'PASS' if ok else 'FAIL'}] {name:16s} {dt:5.1f}s rc={rc}", flush=True)
                if not ok:
                    failures.append(name)
                    if out:
                        print("  STDOUT:", out, flush=True)
                    if err:
                        print("  STDERR:", err, flush=True)

        print(f"\nBuild finished in {time.time() - t_all:.1f}s (failures={len(failures)})", flush=True)
        if failures:
            print("FAILED TARGETS:", failures, flush=True)
            return 1

    if args.verify_elf:
        gate = REPO_ROOT / "tools" / "audit_elf_glibc_gate.py"
        cmd = [
            sys.executable, str(gate), str(out_dir),
            "--max-glibc", "2.34", "--max-glibcxx", "3.4.29", "--max-cxxabi", "1.3.13",
        ]
        print("Running ELF64 ABI gate:", " ".join(cmd), flush=True)
        return subprocess.run(cmd).returncode

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
