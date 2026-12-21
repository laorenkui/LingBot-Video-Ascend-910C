"""Build Weapon `#134-FA` (`v134_fa_apex8.so`) — Wave 126 8-Arm Single-Factor + Dual-Kernel Phase20On24!

Usage:
  # Ultra-fast Stage 2A 8-arm native 20c screening (~15s at --jobs 8):
  python3 v134_fa_apex8/build_v134_fa_apex8.py --out $V27/src/native/v134_fa_apex8_screen.so --dual-mode native --jobs 8
  # Full production dual-kernel (20c native + 24c static-p20 + 16c static-p20) for selected winner(s):
  python3 v134_fa_apex8/build_v134_fa_apex8.py --out $V27/src/native/v134_fa_apex8.so --dual-mode dual --arms d134_ctrl_d8_el1_bt3,d134_p54_d12_o1 --jobs 8
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import platform
import shlex
import shutil
import subprocess
import sysconfig
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "build" / "v134_fa_apex8.so"

FLAG_DCCI: tuple[str, str] = ("-mllvm", "-cce-aicore-dcci-insert-for-scalar=false")
FLAG_NO_OVF: tuple[str, str] = ("-mllvm", "-cce-aicore-record-overflow=false")


@dataclass(frozen=True)
class FaArm:
    sp_pad: int = 16896
    nd_phase_step: int = 4096
    odd_shift: int = 0
    bt_mode: int = 3
    v_multi_nd: int = 0
    sum0_ahead: int = 0
    ones_once: int = 0
    merge_flow: int = 0

    def flag_dict(self, *, phase20_mode: int = 0, dual_dispatch: int = 1, enable_test_cores: int = 1) -> dict[str, int]:
        return {
            "V15_KX": 32,
            "V15_ROWS": 4,
            "V15_CORE_STRIDE_PAD": int(self.sp_pad),
            "V15_CUBE_PREFETCH": 1,
            "V15_VEC_PREFETCH": 1,
            "V15_KEEP_Q": 1,
            "V15_K256": 1,
            "V15_PV256": 1,
            "V15_L0Q": 1,
            "V15_BATCH_ALPHA": 1,
            "V4_DIRECT_REDUCE": 1,
            "T9_L2HEAD": 1,
            "T9_SKIPO": 1,
            "T12_HEIGHT": 2,
            "F1_K_MULTI_ND": 1,
            "F1_P_MULTI_ND": 1,
            "F1_V_MULTI_ND": int(self.v_multi_nd),
            "F1_Q_MULTI_ND": 1,
            "T14_INIT_ONCE": 0,
            "T14_CONT_HEAD": 1,
            "F1_SKIP_PV_EVENT7": 1,
            "F2_DIRECT_BROADCAST": 1,
            "F3_L1_K0_PREFETCH": 1,
            "F4_EARLY_ACK": 1,
            "F4_MERGE_PREFETCH": 1,
            "F4_CLEAN_BARRIERS": 0,
            "T13_COND_RESCALE": 0,
            "T13_UC_L2_BYPASS": 1,
            "T13_NZ": 0,
            "T13_RING": 0,
            "V21_KMAJOR": 0,
            "V21_KM_GAP": 0,
            "V21_SPLIT_READY": 1,
            "V21_P0_LEAD": 1,
            "V22_KM0_32ND": 0,
            "V22_V0_PREFETCH": 1,
            "V23_SKIPO_1ROW": 0,
            "V23_KX32_FAST": 0,
            "V24_SP_PAD": int(self.sp_pad),
            "V24_PARITY_GAP_PER_CORE": 0,
            "V24_EARLY_V0_K0BANK": 0,
            "V24_SKIPO_HYBRID": 0,
            "V25_SP_PHASE_MAP": 0,
            "V25_R8_DMA": 0,
            "V25_R8_MERGE_PIPE_ALL": 0,
            "V26_V_NZ16": 0,
            "V26_K0_LEAD": 2,
            "V27_SPLIT_TICKET_A": 1,
            "V27_SPLIT_TICKET_B": 1,
            "V31_HEAD_PHASE_SWAP": 0,
            "V32_EARLY_Q0": 1,
            "V32_Q0_LEAD": 2,
            "V32_PV1_PREFETCH": 1,
            "V32_K0_SPLIT_PV": 0,
            "V33_V_STRIP_ROWS": 256,
            "V37_LATE_P0": 0,
            "V37_P0_HALF_READY": 0,
            "V37_P0_HALF_LEAD": 4,
            "V37_ODD_SHIFT_BYTES": int(self.odd_shift),
            "V41_K0_STAGGER_MODE": 0,
            "V44_TICKET_QUARTERS": 4,
            "V49_P_QUARTERS": 4,
            "V49_V_QUARTERS": 0,
            "V49_V_PHASE_OFFSET": 0,
            "V49_SAFE_PROB_LOCKSTEP": 1,
            "V50_LIVE_Q": 0,
            "V50_SKIP_DEAD_K": 2,
            "V55_ND_PHASE_STEP": int(self.nd_phase_step),
            "V55_ND_PHASE_MOD": 4,
            "V55_PV_P_FIRST": 0,
            "V55_HOIST_PV_ADDR": 0,
            "V55_DEAD_V_HALF": 0,
            "V55_CONT_SLOT": 0,
            "V55_DEFER_PACK": 0,
            "V55_OVERLAP_LJ_CONV": 1,
            "V61_PHASE16": 0,
            "V61_ROTATE_GROUPS": 0,
            "V67_MAX2_MODE": 0,
            "V68_PV_EARLY_V1": 0,
            "V72_K_NZ128": 0,
            "V71_UB_BG_STAGGER": 0,
            "V73_DUAL_TREE": 2,
            "V73_HIT_PROBE": 0,
            "V78_FA_CTRL51": 1,
            "V78_L0C_DB": 0,
            "V79_SUM0_AHEAD": int(self.sum0_ahead),
            "V79_ACK_AFTER_P15": 0,
            "V79_H1_LAST_WAVE": 0,
            "V80_EPILOGUE_SUB_OVERLAP": 0,
            "V80_MERGE_DUAL_SCALE": 0,
            "V80_HOIST_SEC_RING": 0,
            "V80_EARLY_DIFF_ONLY": 0,
            "V80_INIT_PAIR": 0,
            "V81_DUAL_PAIR": 0,
            "V81_HEAD_CURSOR": 0,
            "V89_EARLY_BANK0": 0,
            "V89_SHORT_DUAL4": 0,
            "V90_TAIL_QROW16": 0,
            "V90_SHORT_DB_DUAL": 1,
            "V102_FP32_SUM": 1,
            "V108_BT_BIAS": 1,
            "V108_BT_MODE": int(self.bt_mode),
            "V121_INTERLEAVE_LEAF": 0,
            "V123_FP32_EPILOGUE_OVERLAP": 0,
            "V123_MERGE_ONE_RELEASE": 0,
            "V127_PHASE_SHIFT_SUM": 0,
            "V127_PREFETCH_BETA": 0,
            "V127_MERGE_FLOW": int(self.merge_flow),
            "V127_ONES_ONCE": int(self.ones_once),
            "V130_GATHER_SREC": 1,
            "V131_GATHER_ALPHA": 0,
            "V131_EARLY_L1_REL": 1,
            "V132_LOCAL_BARRIER": 0,
            "V132_EARLY_L1_PLUS": 0,
            "V132_PHASE20_MODE": int(phase20_mode),
            "V132_DUAL_KERNEL_DISPATCH": int(dual_dispatch),
            "V132_ENABLE_TEST_CORES": int(enable_test_cores),
        }

    def compile_flags(self, *, phase20_mode: int = 0, dual_dispatch: int = 1, enable_test_cores: int = 1) -> list[str]:
        return [
            f"-D{k}={int(v)}"
            for k, v in self.flag_dict(
                phase20_mode=phase20_mode, dual_dispatch=dual_dispatch, enable_test_cores=enable_test_cores
            ).items()
        ]


ARMS: dict[str, FaArm] = {
    # 8 single-factor Wave 126 ablation arms (GPT Turn 33 Section 2.4-2.5)
    "d134_ctrl_d8_el1_bt3": FaArm(),
    "d134_d8_el1_bt1":      FaArm(bt_mode=1),
    "d134_p54_d12_o1":      FaArm(sp_pad=27648, nd_phase_step=6144, odd_shift=512),
    "d134_p58_d8_o1":       FaArm(sp_pad=29696, nd_phase_step=4096, odd_shift=512),
    "d134_d8_v16":          FaArm(v_multi_nd=1),
    "d134_d8_sum0ahead":    FaArm(sum0_ahead=1),
    "d134_d8_ones_once":    FaArm(ones_once=1),
    "d134_d8_merge_flow":   FaArm(merge_flow=1),
    # 3 optional Stage 2B stacking arms (selectable via --arms after Stage 2A)
    "d134_p54_v16":         FaArm(sp_pad=27648, nd_phase_step=6144, odd_shift=512, v_multi_nd=1),
    "d134_p54_sum0":        FaArm(sp_pad=27648, nd_phase_step=6144, odd_shift=512, sum0_ahead=1),
    "d134_p54_v16_sum0":    FaArm(sp_pad=27648, nd_phase_step=6144, odd_shift=512, v_multi_nd=1, sum0_ahead=1),
}

DEFAULT_ARMS: tuple[str, ...] = (
    "d134_ctrl_d8_el1_bt3",
    "d134_d8_el1_bt1",
    "d134_p54_d12_o1",
    "d134_p58_d8_o1",
    "d134_d8_v16",
    "d134_d8_sum0ahead",
    "d134_d8_ones_once",
    "d134_d8_merge_flow",
)


def resolve_fa_src_dir(explicit: Path | None = None) -> Path:
    cands: list[Path] = []
    if explicit is not None:
        cands.append(explicit.expanduser())
    cands.extend([HERE / "fa_src", HERE])
    for c in cands:
        if (c / "v15_laser_l1d_dev.cpp").is_file() and (c / "CubeForward_l1d.h").is_file():
            return c.resolve()
    raise FileNotFoundError(f"FA source dir not found (tried {[str(c) for c in cands]})")


def specialize_dev_source(src: str, sym_base: str) -> str:
    out = src.replace("lingbot_l1d", sym_base).replace("v15_l1d_launch", f"{sym_base}_launch")
    out = out.replace("LingBotV15LaserL1d", sym_base)
    out = out.replace(
        "#define V15_DEVICE",
        f"#define Address {sym_base}_address\n#define V15 {sym_base}_layout\n#define V15_DEVICE",
    )
    if f"{sym_base}<<<" not in out or f"{sym_base}_launch(" not in out:
        raise RuntimeError(f"specialize_dev_source failed for {sym_base}")
    return out


def specialize_api_source(src: str, name: str) -> str:
    out = src.replace("lingbot_l1d", name)
    out = out.replace("v15_l1d_p20_24c_launch", f"{name}_p20_24c_launch")
    out = out.replace("v15_l1d_p20_16c_launch", f"{name}_p20_16c_launch")
    out = out.replace("v15_l1d_launch", f"{name}_launch")
    out = out.replace("LingBotV15LaserL1d", name)
    if f"{name}_uc(" not in out or f"TORCH_LIBRARY({name}, m)" not in out or f"{name}_ws_bytes(" not in out:
        raise RuntimeError(f"specialize_api_source failed for {name}")
    return out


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


def _run(cmd: list[str], *, cwd: Path, verbose: bool) -> None:
    if verbose:
        print(shlex.join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=cwd, check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}):\n{shlex.join(cmd)}\n{proc.stdout}\n{proc.stderr}")


def probe_bt3(compiler: Path, tmp_dir: Path, dev_inc: list[str], abi: int) -> bool:
    stub = tmp_dir / "_probe_bt3.cpp"
    stub_o = tmp_dir / "_probe_bt3.o"
    stub.write_text(
        '#include "kernel_operator.h"\n'
        'extern "C" __global__ __aicore__ void _probe_bt3_k() {\n'
        '#ifdef __DAV_C220_CUBE__\n'
        '    copy_cbuf_to_bt(0ULL, reinterpret_cast<__cbuf__ float *>(uintptr_t(0)), 0, 1, 8, 0, 0);\n'
        '    AscendC::LocalTensor<float> bt_lt(AscendC::TPosition::C2, 0u, 128);\n'
        '    AscendC::LocalTensor<float> c_lt(AscendC::TPosition::CO1, 0u, 128 * 128);\n'
        '    AscendC::LocalTensor<bfloat16_t> a_lt(AscendC::TPosition::A2, 0u, 128 * 128);\n'
        '    AscendC::LocalTensor<bfloat16_t> b_lt(AscendC::TPosition::B2, 0u, 128 * 128);\n'
        '    AscendC::MmadParams mp; mp.m=128; mp.n=128; mp.k=128; mp.unitFlag=3; mp.cmatrixInitVal=false; mp.cmatrixSource=true; mp.isBias=true;\n'
        '    AscendC::Mmad(c_lt, a_lt, b_lt, bt_lt, mp);\n'
        '#endif\n}\n',
        encoding="utf-8",
    )
    cmd = [
        str(compiler), "--npu-arch=dav-2201", "--cce-auto-infer-kernel-type=false",
        "-x", "asc", "-O2", "-std=c++17", "-fPIC",
        f"-D_GLIBCXX_USE_CXX11_ABI={abi}", *dev_inc, "-c", str(stub), "-o", str(stub_o),
    ]
    return subprocess.run(cmd, cwd=tmp_dir, check=False, capture_output=True, text=True).returncode == 0


def build(
    *,
    out_path: Path = DEFAULT_OUT,
    fa_src: Path | None = None,
    arms: tuple[str, ...] = DEFAULT_ARMS,
    dual_mode: str = "dual",
    release: bool = False,
    jobs: int = 8,
    verbose: bool = False,
    verify_load: bool = True,
) -> Path:
    import torch
    import torch_npu

    if dual_mode not in ("dual", "native"):
        raise ValueError(f"dual_mode must be 'dual' or 'native', got {dual_mode!r}")
    for name in arms:
        if name not in ARMS:
            raise ValueError(f"Unknown arm {name!r}; available: {list(ARMS)}")

    dual_dispatch = 1 if dual_mode == "dual" else 0
    enable_test_cores = 0 if release else 1
    src_dir = resolve_fa_src_dir(fa_src)
    compiler = find_bisheng()
    cann_root = find_cann_root(compiler)
    arch_dir = cann_root / f"{platform.machine()}-linux"
    if not arch_dir.is_dir():
        arch_dir = cann_root / "aarch64-linux"
    torch_root = Path(torch.__file__).resolve().parent
    npu_root = Path(torch_npu.__file__).resolve().parent
    abi = 1 if torch.compiled_with_cxx11_abi() else 0

    dev_inc = [
        f"-I{src_dir}",
        f"-I{arch_dir / 'tikcpp/tikcfw'}",
        f"-I{arch_dir / 'tikcpp/tikcfw/impl'}",
        f"-I{arch_dir / 'tikcpp/tikcfw/interface'}",
        f"-I{arch_dir / 'ascendc/include/basic_api/impl'}",
        f"-I{arch_dir / 'ascendc/include/basic_api/interface'}",
        f"-I{arch_dir / 'ascendc/include/high_level_api'}",
        f"-I{arch_dir / 'ascendc/include/high_level_api/impl'}",
        f"-I{arch_dir / 'ascendc/include/high_level_api/interface'}",
        f"-I{cann_root / 'include'}",
        f"-I{arch_dir / 'include'}",
    ]
    host_inc = [
        f"-I{src_dir}",
        f"-I{sysconfig.get_path('include')}",
        f"-I{torch_root / 'include'}",
        f"-I{torch_root / 'include/torch/csrc/api/include'}",
        f"-I{npu_root / 'include'}",
        f"-I{cann_root / 'include'}",
        f"-I{arch_dir / 'include'}",
    ]

    dev_template = (src_dir / "v15_laser_l1d_dev.cpp").read_text(encoding="utf-8")
    api_template = (src_dir / "v15_laser_l1d_api.cpp").read_text(encoding="utf-8")

    out_path = out_path.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_root = out_path.parent / f".v134_fa_build_{os.getpid()}"
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)

    try:
        if any(ARMS[n].bt_mode == 3 for n in arms):
            if not probe_bt3(compiler, tmp_root, dev_inc, abi):
                raise RuntimeError("STRICT_BT3: V108_BT_MODE=3 failed probe on this toolchain!")
            print("PROBED_BT3=OK (STRICT ZERO FALLBACK)", flush=True)

        tasks: list[tuple[str, list[str], Path]] = []
        for name in arms:
            arm = ARMS[name]
            dev_nat = tmp_root / f"{name}_dev.cpp"
            dev_nat_o = tmp_root / f"{name}_dev.o"
            dev_nat.write_text(specialize_dev_source(dev_template, name), encoding="utf-8")
            tasks.append((
                f"{name}[native]",
                [
                    str(compiler), "--npu-arch=dav-2201", "--cce-auto-infer-kernel-type=false",
                    "-x", "asc", "-O2", "-std=c++17", "-fPIC",
                    *FLAG_DCCI, *FLAG_NO_OVF, f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
                    *arm.compile_flags(phase20_mode=0, dual_dispatch=dual_dispatch, enable_test_cores=enable_test_cores),
                    *dev_inc, "-c", str(dev_nat), "-o", str(dev_nat_o),
                ],
                dev_nat_o,
            ))
            if dual_dispatch:
                p_targets = ((24, "p20_24c"),) if release else ((24, "p20_24c"), (16, "p20_16c"))
                for pmode, sfx in p_targets:
                    sym = f"{name}_{sfx}"
                    dev_p = tmp_root / f"{sym}_dev.cpp"
                    dev_p_o = tmp_root / f"{sym}_dev.o"
                    dev_p.write_text(specialize_dev_source(dev_template, sym), encoding="utf-8")
                    tasks.append((
                        f"{name}[{sfx}]",
                        [
                            str(compiler), "--npu-arch=dav-2201", "--cce-auto-infer-kernel-type=false",
                            "-x", "asc", "-O2", "-std=c++17", "-fPIC",
                            *FLAG_DCCI, *FLAG_NO_OVF, f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
                            *arm.compile_flags(phase20_mode=pmode, dual_dispatch=1, enable_test_cores=enable_test_cores),
                            *dev_inc, "-c", str(dev_p), "-o", str(dev_p_o),
                        ],
                        dev_p_o,
                    ))
            api_cpp = tmp_root / f"{name}_api.cpp"
            api_o = tmp_root / f"{name}_api.o"
            api_cpp.write_text(specialize_api_source(api_template, name), encoding="utf-8")
            tasks.append((
                f"{name}[api]",
                [
                    str(compiler), "-O2", "-std=c++17", "-fPIC",
                    f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
                    *arm.compile_flags(phase20_mode=0, dual_dispatch=dual_dispatch, enable_test_cores=enable_test_cores),
                    *host_inc, "-c", str(api_cpp), "-o", str(api_o),
                ],
                api_o,
            ))

        def _exec(item: tuple[str, list[str], Path]) -> Path:
            lbl, cmd, out_o = item
            _run(cmd, cwd=tmp_root, verbose=verbose)
            print(f"  [OK] {lbl}", flush=True)
            return out_o

        with ThreadPoolExecutor(max_workers=max(1, min(int(jobs), len(tasks)))) as ex:
            objs = list(ex.map(_exec, tasks))

        link_cmd = [
            str(compiler), "--npu-arch=dav-2201", "-shared", "-Wl,--as-needed",
            *[str(o) for o in objs],
            f"-L{torch_root / 'lib'}", f"-L{npu_root / 'lib'}", f"-L{arch_dir / 'lib64'}",
            "-ltorch", "-ltorch_cpu", "-lc10", "-ltorch_npu", "-lruntime", "-lascendcl",
            "-o", str(out_path),
        ]
        _run(link_cmd, cwd=tmp_root, verbose=verbose)

        rd = subprocess.run(["readelf", "-d", str(out_path)], capture_output=True, text=True, check=False)
        if rd.returncode == 0 and ("RPATH" in rd.stdout or "RUNPATH" in rd.stdout):
            raise RuntimeError(f"RPATH/RUNPATH detected in {out_path}:\n{rd.stdout}")
        print(f"ZERO_RPATH_OK {out_path} ({out_path.stat().st_size:,} B, dual_mode={dual_mode})", flush=True)

        sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
        manifest = {
            "so": str(out_path),
            "sha256": sha,
            "size": out_path.stat().st_size,
            "dual_mode": dual_mode,
            "arms": {k: ARMS[k].flag_dict(phase20_mode=0, dual_dispatch=dual_dispatch) for k in arms},
        }
        (out_path.parent / f"{out_path.stem}_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    if verify_load:
        npu_lib = Path(torch_npu.__file__).resolve().parent / "lib" / "libtorch_npu.so"
        if npu_lib.is_file():
            ctypes.CDLL(str(npu_lib), mode=ctypes.RTLD_GLOBAL)
        torch.ops.load_library(str(out_path))
        for name in arms:
            ns = getattr(torch.ops, name, None)
            if ns is None or not hasattr(ns, "run_bt") or not hasattr(ns, "ws_bytes"):
                raise RuntimeError(f"Loaded .so missing torch.ops.{name}.run_bt / ws_bytes")
        print(f"LOAD_VERIFIED {len(arms)}/{len(arms)} arms OK!", flush=True)

    return out_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--fa-src", "--src-dir", dest="fa_src", type=Path, default=None)
    ap.add_argument("--arms", type=str, default=",".join(DEFAULT_ARMS))
    ap.add_argument("--dual-mode", choices=("dual", "native"), default="dual")
    ap.add_argument("--release", action="store_true", help="Compile out V132_TEST_CORES and 16c test kernel for final submission seal")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--verify-load", action="store_true", default=True)
    args = ap.parse_args()
    arms = tuple(x.strip() for x in args.arms.split(",") if x.strip())
    build(
        out_path=args.out,
        fa_src=args.fa_src,
        arms=arms,
        dual_mode=args.dual_mode,
        release=args.release,
        jobs=args.jobs,
        verbose=args.verbose,
        verify_load=args.verify_load,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
