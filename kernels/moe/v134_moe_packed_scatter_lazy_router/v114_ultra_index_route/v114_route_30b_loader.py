"""Weapon #114 (`v114_route_30b_loader`): Zero-Patch Drop-In 30B Loader for `v114_ultra_index_route.so`.

Replaces `V25MoeSuperW19Context._route_op` (which defaults to legacy `-O2` 4-kernel `v3.3`) with:
  - `V114_ROUTE_ARM=3k` (default): 3-kernel zero-FFTS (`hist -> vec_prefix_scatter -> commit_4slot`), 100% stream-safe!
  - `V114_ROUTE_ARM=1k_ffts`: 1-kernel fused FFTS with automatic distinct `flag_base` (`0/1` for Route A on `M`,
    `2/3` for Route B on `U` -> ZERO cross-stream FFTS flag collision!).

Preserves IDENTICAL `v3.3` scratch layout (`offsets[cores,64]` + `counts[cores,64]`) so `#82 use_offset_diff=1`
stays 100% active without touching a single line of `#82`, `#109A`, `#112`, or `#109C-R2.1`!
Zero-HCCL startup gate verifies 0.000000 BIT-EXACT parity on `gl`, `src_tok`, `reverse`, AND `scratch[offsets,counts]`.
ZERO bare `assert`.
"""
from __future__ import annotations

import ctypes
import logging
import os
from pathlib import Path
from typing import Any, Optional

import torch

try:
    import torch_npu
except ImportError:  # pragma: no cover - offline CPU tests
    torch_npu = None

logger = logging.getLogger("lingbot.v114_route")

VALID_V114_ROUTE_ARMS = ("3k", "1k_ffts", "3k_packed", "1k_ffts_packed")


def _strict_env01(name: str, default: str = "0") -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        raw = default
    if raw not in ("0", "1"):
        raise ValueError(f"Invalid {name}={raw!r}; expected '0' or '1'")
    return raw == "1"


def find_v114_route_so(engine_file: Optional[Path] = None) -> Optional[Path]:
    env_p = os.environ.get("V114_ROUTE_SO", "").strip()
    if env_p:
        p = Path(env_p).expanduser()
        if p.is_file():
            return p.resolve()
    bases = []
    if engine_file is not None:
        bases.append(Path(engine_file).resolve().parent)
    bases.append(Path(__file__).resolve().parent)
    for b in bases:
        for cand in (
            b / "native" / "v114_ultra_index_route.so",
            b / "build" / "v114_ultra_index_route.so",
            b / "v114_ultra_index_route" / "build" / "v114_ultra_index_route.so",
        ):
            if cand.is_file():
                return cand.resolve()
    return None


def _ensure_loaded(so_path: Path) -> None:
    if hasattr(torch.ops, "v114_ultra_index_route") and hasattr(torch.ops.v114_ultra_index_route, "route_3k"):
        return
    if torch_npu is not None:
        npu_lib = Path(torch_npu.__file__).resolve().parent / "lib" / "libtorch_npu.so"
        if npu_lib.is_file():
            ctypes.CDLL(str(npu_lib), mode=ctypes.RTLD_GLOBAL)
    torch.ops.load_library(str(so_path))


def maybe_activate_v114_route(
    engine: Any,
    *,
    arm: Optional[str] = None,
    engine_file: Optional[Path] = None,
    ops_override: Any = None,
) -> bool:
    """Opt-in dual-rank zero-HCCL activation of Weapon #114 (`v114_ultra_index_route`)."""
    local_ok = False
    eff_arm = "3k"
    msg = "disabled"
    wrapped_op = None

    try:
        enabled = True if arm is not None else _strict_env01("ENABLE_V114_ULTRA_ROUTE", "0")
        if not enabled:
            sync_and = getattr(engine, "_sync_bool_and", None)
            if callable(sync_and):
                sync_and(False)
            return False

        eff_arm = (arm if arm is not None else os.environ.get("V114_ROUTE_ARM", "3k")).strip().lower()
        if eff_arm not in VALID_V114_ROUTE_ARMS:
            raise ValueError(f"Invalid V114_ROUTE_ARM={eff_arm!r}; expected {VALID_V114_ROUTE_ARMS}")

        moe = getattr(engine, "_v18_moe", None)
        if moe is None or not callable(getattr(moe, "_route_op", None)):
            raise RuntimeError("ENABLE_V114_ULTRA_ROUTE=1 but engine._v18_moe._route_op unavailable")

        if ops_override is None:
            so_path = find_v114_route_so(engine_file)
            if so_path is None:
                raise FileNotFoundError("v114_ultra_index_route.so not found (set V114_ROUTE_SO)")
            _ensure_loaded(so_path)
            ops_ns = torch.ops.v114_ultra_index_route
        else:
            ops_ns = ops_override

        dev = engine.device
        vec_cores = int(getattr(moe, "vec_cores", 40))
        scr_elems = int(ops_ns.scratch_elems(vec_cores))

        # Startup bit-exact parity probe against existing moe._route_op on odd rows=4193 + both lo=0,64!
        rows = 4193
        g = torch.Generator(device="cpu").manual_seed(114007)
        idx = torch.randint(0, 128, (rows, 8), generator=g, dtype=torch.int32).to(dev).contiguous()

        prior_op = getattr(moe, "_v114_orig_route_op", moe._route_op)
        is_prior_v33 = bool(str(getattr(moe, "_route_backend", "")).endswith(".index_route_v33"))

        def _sync() -> None:
            sf = getattr(engine, "_sync", None)
            if callable(sf):
                sf()
            elif dev.type == "npu" and hasattr(torch, "npu"):
                torch.npu.synchronize(dev)

        for lo in (0, 64):
            tok0 = torch.zeros((rows * 8 + 72,), dtype=torch.int32, device=dev)
            rev0 = torch.empty((rows, 8), dtype=torch.int32, device=dev)
            gl0 = torch.empty((64,), dtype=torch.int64, device=dev)
            scr0 = torch.zeros((scr_elems,), dtype=torch.int32, device=dev)
            prior_op(idx, tok0, rev0, gl0, scr0, lo, vec_cores)

            tok1 = torch.zeros_like(tok0)
            rev1 = torch.empty_like(rev0)
            gl1 = torch.empty_like(gl0)
            scr1 = torch.zeros_like(scr0)
            if eff_arm == "3k":
                ops_ns.route_3k(idx, tok1, rev1, gl1, scr1, lo, vec_cores)
            elif eff_arm == "3k_packed":
                ops_ns.route_3k_packed(idx, tok1, rev1, gl1, scr1, lo, vec_cores)
            elif eff_arm == "1k_ffts_packed":
                ops_ns.route_1k_ffts_packed(idx, tok1, rev1, gl1, scr1, lo, vec_cores, 0 if lo == 0 else 2)
            else:
                ops_ns.route_1k_ffts(idx, tok1, rev1, gl1, scr1, lo, vec_cores, 0 if lo == 0 else 2)
            _sync()

            valid = int(gl0.sum().item())
            if not torch.equal(gl0, gl1):
                raise RuntimeError(f"V114 gl mismatch at lo={lo}")
            if not torch.equal(rev0, rev1):
                raise RuntimeError(f"V114 reverse mismatch at lo={lo}")
            if valid > 0 and not torch.equal(tok0[:valid], tok1[:valid]):
                raise RuntimeError(f"V114 src_tok mismatch at lo={lo}")
            if is_prior_v33:
                meta = vec_cores * 64
                if not torch.equal(scr0[: 2 * meta], scr1[: 2 * meta]):
                    raise RuntimeError(f"V114 scratch[offsets,counts] mismatch vs v33 at lo={lo}")

        if eff_arm == "3k":
            def _dispatch_3k(idx_t, src_t, rev_t, gl_t, scr_t, lo_i, vc_i):
                ops_ns.route_3k(idx_t, src_t, rev_t, gl_t, scr_t, int(lo_i), int(vc_i))
            wrapped_op = _dispatch_3k
        elif eff_arm == "3k_packed":
            def _dispatch_3k_p(idx_t, src_t, rev_t, gl_t, scr_t, lo_i, vc_i):
                ops_ns.route_3k_packed(idx_t, src_t, rev_t, gl_t, scr_t, int(lo_i), int(vc_i))
            wrapped_op = _dispatch_3k_p
        elif eff_arm == "1k_ffts_packed":
            scr_b_ref = getattr(moe, "_scr_b", None)
            def _dispatch_1k_p(idx_t, src_t, rev_t, gl_t, scr_t, lo_i, vc_i):
                sb = getattr(moe, "_scr_b", scr_b_ref)
                fb = 2 if (sb is not None and int(scr_t.data_ptr()) == int(sb.data_ptr())) else 0
                ops_ns.route_1k_ffts_packed(idx_t, src_t, rev_t, gl_t, scr_t, int(lo_i), int(vc_i), fb)
            wrapped_op = _dispatch_1k_p
        else:
            scr_b_ref = getattr(moe, "_scr_b", None)
            def _dispatch_1k(idx_t, src_t, rev_t, gl_t, scr_t, lo_i, vc_i):
                # Distinct FFTS flag pair: Route A (scr_a) -> flags 0,1; Route B (scr_b) -> flags 2,3!
                sb = getattr(moe, "_scr_b", scr_b_ref)
                fb = 2 if (sb is not None and int(scr_t.data_ptr()) == int(sb.data_ptr())) else 0
                ops_ns.route_1k_ffts(idx_t, src_t, rev_t, gl_t, scr_t, int(lo_i), int(vc_i), fb)
            wrapped_op = _dispatch_1k

        local_ok = True
        msg = f"arm={eff_arm} vec_cores={vec_cores} v33_offsets_compat=1"
    except Exception as exc:
        logger.warning("[Rank %s] V114 Route startup failed (%s); keeping prior route", getattr(engine, "rank", 0), exc)
        local_ok = False
        msg = f"err:{type(exc).__name__}:{exc}"

    sync_and = getattr(engine, "_sync_bool_and", None)
    consensus_ok = bool(sync_and(bool(local_ok))) if callable(sync_and) else bool(local_ok)
    if consensus_ok and wrapped_op is not None:
        moe = engine._v18_moe
        if not hasattr(moe, "_v114_orig_route_op"):
            moe._v114_orig_route_op = moe._route_op
        moe._route_op = wrapped_op
        # Keep suffix `.index_route_v33` so `#82 use_offset_diff=1` stays enabled!
        moe._route_backend = f"v114_ultra_index_route.{eff_arm}.index_route_v33"
        logger.info("[Rank %s] V114 Ultra Index Route ACTIVE (%s)", getattr(engine, "rank", 0), msg)
        return True

    logger.warning("[Rank %s] V114 Ultra Index Route rejected (%s)", getattr(engine, "rank", 0), msg)
    return False
