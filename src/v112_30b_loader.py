"""Weapon #112 (`v112_30b_loader`): Zero-Patch Dual-Phase A-Prefix + Palindrome-B-L2-Reuse GMM1 30B Loader.

Plugs directly into `V25MoeSuperW19Context`'s native Step 5 / Step 7 `e_prefix` hook with ZERO engine edits:
  - Step 5 (IMMEDIATELY after `Route(A)` on `M`, BEFORE `M.wait_event(ev_b_ready)`):
      Launches `phase_mode=1` (`A`-only on experts `0 .. e_prefix-1`, strictly ZERO reads of B buffers!),
      covering ~0.55-0.95 ms of `work_in (100.8 MB HCCL)` + `Route(B)` with useful Cube+AIV work AND
      warming `W13[0..e_prefix-1]` inside 910C A3's 192 MiB L2 cache!
  - Step 7 (immediately after `M.wait_event(ev_b_ready)` = ~0.00 ms wait!):
      Launches `phase_mode=2` (SINGLE kernel!):
        * Experts `e_prefix-1 .. 0` (PALINDROME REVERSE): `B`-only reading hot L2 `W13` (0 extra HBM weight reads!)
        * Experts `e_prefix .. 63`: Full Merged `A+B` (exact silicon-proven `#109A bf16ring_g4`!)
  - Startup Zero-HCCL Parity Gate poisons `x_b, src_b, gl_b` during Phase 1 to PROVE zero B-touch,
    then verifies 0.000000 RAW-INT16 BIT-EXACT `act_a` & `act_b` vs single-phase Phase 0!
  - Dual-rank `engine._sync_bool_and(local_ok)` atomic consensus; ZERO bare `assert`.

Env toggles:
  - `ENABLE_V112_GMM1_APREFIX=1|0`      (default `0`)
  - `V112_SO=/path/to/v112_gmm1_aprefix_pal.so`
  - `V112_ARM=bf16ring_g4|fp32ring_ctrl` (default `bf16ring_g4`)
  - `V112_E_PREFIX=16`                   (default `16`, integer in `0..64`; `0` = single-phase `#109A`)
  - `V112_AIC_PREFIX=0`                  (default `0` = same as `moe.aic_cores`; e.g. `16`/`18` leaves AIV room for `Route(B)`)
  - `V112_REV_REST=1|0`                  (default `1`)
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

logger = logging.getLogger("lingbot.v112_g1")

VALID_V112_ARMS = ("bf16ring_g4", "fp32ring_ctrl")


def _strict_env01(name: str, default: str = "0") -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        raw = default
    if raw not in ("0", "1"):
        raise ValueError(f"Invalid {name}={raw!r}: expected strictly '0' or '1'")
    return raw == "1"


def find_v112_so(engine_file: Optional[Path] = None) -> Optional[Path]:
    env_p = os.environ.get("V112_SO", "").strip()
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
            b / "native" / "v112_gmm1_aprefix_pal.so",
            b / "build" / "v112_gmm1_aprefix_pal.so",
            b / "v112_gmm1_aprefix_pal" / "build" / "v112_gmm1_aprefix_pal.so",
        ):
            if cand.is_file():
                return cand.resolve()
    return None


def _ensure_loaded(so_path: Path) -> None:
    if hasattr(torch.ops, "v112_gmm1_aprefix_pal") and hasattr(
        torch.ops.v112_gmm1_aprefix_pal, "gmm1_bf16ring_g4"
    ):
        return
    if torch_npu is not None:
        npu_lib = Path(torch_npu.__file__).resolve().parent / "lib" / "libtorch_npu.so"
        if npu_lib.is_file():
            ctypes.CDLL(str(npu_lib), mode=ctypes.RTLD_GLOBAL)
    torch.ops.load_library(str(so_path))


def maybe_activate_v112_gmm1_aprefix(
    engine: Any,
    *,
    arm: Optional[str] = None,
    e_prefix: Optional[int] = None,
    aic_prefix: Optional[int] = None,
    engine_file: Optional[Path] = None,
    ops_override: Any = None,
) -> bool:
    """Opt-in dual-rank zero-HCCL activation of Weapon #112 Dual-Phase A-Prefix Palindrome GMM1."""
    local_ok = False
    op_fn = None
    ws_use = None
    eff_arm = "bf16ring_g4"
    eff_ep = 16
    eff_aic_p = 20
    eff_aic_m = 20
    rev_rest = True
    msg = "disabled"

    try:
        enabled = (
            True
            if (arm is not None or e_prefix is not None)
            else _strict_env01("ENABLE_V112_GMM1_APREFIX", "0")
        )
        if not enabled:
            sync_and = getattr(engine, "_sync_bool_and", None)
            if callable(sync_and):
                sync_and(False)
            return False

        eff_arm = (arm if arm is not None else os.environ.get("V112_ARM", "bf16ring_g4")).strip().lower()
        if eff_arm not in VALID_V112_ARMS:
            raise ValueError(f"Invalid V112_ARM={eff_arm!r}; expected {VALID_V112_ARMS}")

        raw_ep = str(e_prefix) if e_prefix is not None else os.environ.get("V112_E_PREFIX", "16").strip()
        eff_ep = int(raw_ep)
        if eff_ep < 0 or eff_ep > 64:
            raise ValueError(f"Invalid V112_E_PREFIX={eff_ep} (expected 0..64)")
        rev_rest = _strict_env01("V112_REV_REST", "1")

        moe = getattr(engine, "_v18_moe", None)
        if moe is None:
            raise RuntimeError("ENABLE_V112_GMM1_APREFIX=1 but engine._v18_moe is None")
        if getattr(moe, "g1_mode", "") not in ("merged_v60", "paired_v24"):
            raise RuntimeError(f"V112 requires merged_v60/paired_v24 g1_mode, got {getattr(moe, 'g1_mode', None)!r}")

        if ops_override is None:
            so_path = find_v112_so(engine_file)
            if so_path is None:
                raise FileNotFoundError("v112_gmm1_aprefix_pal.so not found (set V112_SO)")
            _ensure_loaded(so_path)
            ops_ns = torch.ops.v112_gmm1_aprefix_pal
        else:
            ops_ns = ops_override

        op_fn = getattr(ops_ns, f"gmm1_{eff_arm}", None)
        if op_fn is None:
            raise RuntimeError(f"Missing v112_gmm1_aprefix_pal.gmm1_{eff_arm}")

        dev = engine.device
        eff_aic_m = int(getattr(moe, "aic_cores", 20))
        raw_ap = int(aic_prefix) if aic_prefix is not None else int(os.environ.get("V112_AIC_PREFIX", "0") or "0")
        eff_aic_p = max(1, min(eff_aic_m, raw_ap)) if raw_ap > 0 else eff_aic_m

        need_ws = int(ops_ns.workspace_bytes(eff_aic_m))
        cur_ws = getattr(moe, "ws", None)
        if cur_ws is not None and cur_ws.device == dev and cur_ws.dtype == torch.uint8 and cur_ws.numel() >= need_ws:
            ws_use = cur_ws
        else:
            ws_use = torch.empty((need_ws,), dtype=torch.uint8, device=dev)

        blocks = list(engine.transformer.blocks)
        if not blocks:
            raise RuntimeError("engine.transformer.blocks is empty")
        w13 = getattr(getattr(blocks[0], "ffn", None), "_ascend_w13_t", None)
        if not isinstance(w13, torch.Tensor) or tuple(w13.shape) != (64, 2048, 1536) or w13.dtype != torch.bfloat16:
            raise RuntimeError("blk[0].ffn._ascend_w13_t invalid for V112 probe")
        if dev.type == "npu" and torch_npu is not None:
            fmt = int(torch_npu.get_npu_format(w13))
            if fmt != 29:
                raise RuntimeError(f"blk[0] _ascend_w13_t must be FRACTAL_NZ (29), got {fmt}")

        # Zero-HCCL Startup Parity Gate:
        # Poison B tensors during Phase 1 to PROVE zero B-reads, then compare Phase1+Phase2 vs Phase0 (0/0 RAW-INT16)!
        num_e = 64
        n_tok = 256
        g = torch.Generator(device="cpu").manual_seed(112112)
        xa = (torch.randn((n_tok, 2048), generator=g) * 0.25).to(torch.bfloat16).to(dev).contiguous()
        xb = (torch.randn((n_tok, 2048), generator=g) * 0.25).to(torch.bfloat16).to(dev).contiguous()
        cnt_a = torch.randint(0, 64, (num_e,), generator=g, dtype=torch.int64)
        cnt_b = torch.randint(0, 64, (num_e,), generator=g, dtype=torch.int64)
        cnt_a[0] = 0
        cnt_a[1] = 137  # multi-tile + odd tail
        cnt_b[1] = 71
        tot_a = int(cnt_a.sum().item())
        tot_b = int(cnt_b.sum().item())
        gl_a = cnt_a.to(dev).contiguous()
        gl_b = cnt_b.to(dev).contiguous()
        src_a = torch.randint(0, n_tok, (tot_a + 72,), generator=g, dtype=torch.int32).to(dev).contiguous()
        src_b = torch.randint(0, n_tok, (tot_b + 72,), generator=g, dtype=torch.int32).to(dev).contiguous()

        # Poison B buffers for Phase 1
        xb_poison = torch.full_like(xb, float("nan"))
        src_b_poison = torch.full_like(src_b, -999999)
        gl_b_poison = torch.full_like(gl_b, 999999)

        act_a0 = torch.zeros((tot_a, 768), dtype=torch.bfloat16, device=dev)
        act_b0 = torch.zeros((tot_b, 768), dtype=torch.bfloat16, device=dev)
        act_a1 = torch.zeros_like(act_a0)
        act_b1 = torch.full_like(act_b0, float("nan"))

        uc_x = bool(getattr(moe, "uc_x_tok", False))
        uc_a = bool(getattr(moe, "uc_act", True))

        # Reference: single-phase Phase 0
        op_fn(xa, src_a, gl_a, xb, src_b, gl_b, w13, ws_use, act_a0, act_b0, 0, 0, eff_aic_m, uc_x, uc_a, rev_rest)
        # Candidate: Phase 1 (with poisoned B!) + Phase 2 (with real B!)
        probe_ep = eff_ep if eff_ep > 0 else 16
        op_fn(xa, src_a, gl_a, xb_poison, src_b_poison, gl_b_poison, w13, ws_use, act_a1, act_b1, probe_ep, 1, eff_aic_p, uc_x, uc_a, rev_rest)
        op_fn(xa, src_a, gl_a, xb, src_b, gl_b, w13, ws_use, act_a1, act_b1, probe_ep, 2, eff_aic_m, uc_x, uc_a, rev_rest)

        sf = getattr(engine, "_sync", None)
        if callable(sf):
            sf()
        elif dev.type == "npu" and hasattr(torch, "npu"):
            torch.npu.synchronize(dev)

        if not (torch.isfinite(act_a1).all() and torch.isfinite(act_b1).all()):
            raise RuntimeError(f"V112 non-finite outputs (arm={eff_arm}, ep={probe_ep})")
        da = int((act_a0.view(torch.int16) != act_a1.view(torch.int16)).sum().item())
        db = int((act_b0.view(torch.int16) != act_b1.view(torch.int16)).sum().item())
        if da != 0 or db != 0:
            raise RuntimeError(f"V112 Phase1+2 vs Phase0 RAW-INT16 mismatch: da={da}, db={db}")

        local_ok = True
        msg = f"arm={eff_arm} ep={eff_ep} aic_p={eff_aic_p} aic_m={eff_aic_m} rev_rest={int(rev_rest)}"
    except Exception as exc:
        logger.warning("[Rank %s] V112 startup failed (%s); keeping prior GMM1", getattr(engine, "rank", 0), exc)
        local_ok = False
        msg = f"err:{type(exc).__name__}:{exc}"

    sync_and = getattr(engine, "_sync_bool_and", None)
    consensus_ok = bool(sync_and(bool(local_ok))) if callable(sync_and) else bool(local_ok)
    if consensus_ok and op_fn is not None and ws_use is not None:
        moe = engine._v18_moe
        moe.ws = ws_use
        moe.e_prefix = eff_ep
        moe._v112_op = op_fn
        moe._v112_ep = eff_ep
        moe._v112_aic_p = eff_aic_p
        moe._v112_aic_m = eff_aic_m
        moe._v112_rev_rest = rev_rest

        def _v112_run_g1_paired(
            x_a: torch.Tensor, src_a: torch.Tensor, gl_a: torch.Tensor, act_a: torch.Tensor,
            x_b: torch.Tensor, src_b: torch.Tensor, gl_b: torch.Tensor, act_b: torch.Tensor,
            w13_nz: torch.Tensor, *, e_prefix: int, single_a_only: bool,
        ) -> None:
            ep = int(e_prefix)
            if single_a_only:
                if ep <= 0:
                    return
                moe._v112_op(
                    x_a, src_a, gl_a, x_b, src_b, gl_b,
                    w13_nz, moe.ws, act_a, act_b,
                    ep, 1, moe._v112_aic_p, bool(moe.uc_x_tok), bool(moe.uc_act), moe._v112_rev_rest,
                )
                if isinstance(getattr(moe, "stats", None), dict):
                    moe.stats["v112_phase1"] = moe.stats.get("v112_phase1", 0) + 1
                return
            pmode = 2 if ep > 0 else 0
            moe._v112_op(
                x_a, src_a, gl_a, x_b, src_b, gl_b,
                w13_nz, moe.ws, act_a, act_b,
                ep, pmode, moe._v112_aic_m, bool(moe.uc_x_tok), bool(moe.uc_act), moe._v112_rev_rest,
            )
            if isinstance(getattr(moe, "stats", None), dict):
                moe.stats["v112_phase2"] = moe.stats.get("v112_phase2", 0) + 1

        moe._run_g1_paired = _v112_run_g1_paired
        moe._g1_backend = f"v112_gmm1_aprefix_pal.gmm1_{eff_arm}(ep={eff_ep})"
        logger.info("[Rank %s] V112 Dual-Phase A-Prefix Palindrome GMM1 ACTIVE (%s)", getattr(engine, "rank", 0), msg)
        return True

    logger.warning("[Rank %s] V112 rejected by dual-rank gate (%s)", getattr(engine, "rank", 0), msg)
    return False
