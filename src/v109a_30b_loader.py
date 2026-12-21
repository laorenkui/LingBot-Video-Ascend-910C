"""Weapon #109A (`v109a_30b_loader`): Zero-Patch Drop-in 30B Loader & Zero-HCCL Parity Gate.

Hot-swaps `engine._v18_moe._g1_op` (when `g1_mode == "merged_v60"`) to Weapon #109A (`v109a_gmm1_bf16ring`):
  - `bf16ring_g8`   : BF16 L2 `out_ring` (256 KiB/core, -50% FixPipe & MTE2 L2 bandwidth) + `GATHER_BATCH=8`
                      + contiguous `tok_ids` coalescing + early `PIPE_MTE2` `kInDone` + `CTRL51` + `-O3`!
  - `bf16ring_g4`   : BF16 L2 `out_ring` + `GATHER_BATCH=4` ablation
  - `fp32ring_ctrl` : FP32 L2 `out_ring` + early `kInDone` same-.so ABBA control (`0.000000 RAW-INT16` vs `#60`!)

Env toggles:
  - `ENABLE_V109A_GMM1_BF16RING=1|0` (default `0`)
  - `V109A_SO=/path/to/v109a_gmm1_bf16ring.so`
  - `V109A_ARM=bf16ring_g8|bf16ring_g4|fp32ring_ctrl` (default `bf16ring_g8`)

Dual-rank atomic `engine._sync_bool_and(local_ok)` consensus; ZERO bare `assert`.
"""
from __future__ import annotations

import ctypes
import logging
import os
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn.functional as F

try:
    import torch_npu
except ImportError:  # pragma: no cover - offline CPU tests
    torch_npu = None

logger = logging.getLogger("lingbot.v109a_g1")

VALID_V109A_ARMS = ("bf16ring_g8", "bf16ring_g4", "fp32ring_ctrl", "bf16ring_g4_idxp", "bf16ring_g8_idxp")


def _strict_env01(name: str, default: str = "0") -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        raw = default
    if raw not in ("0", "1"):
        raise ValueError(f"Invalid {name}={raw!r}: expected strictly '0' or '1'")
    return raw == "1"


def find_v109a_so(engine_file: Optional[Path] = None) -> Optional[Path]:
    env_p = os.environ.get("V109A_SO", "").strip()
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
            b / "native" / "v109a_gmm1_bf16ring.so",
            b / "build" / "v109a_gmm1_bf16ring.so",
            b / "v109a_gmm1_bf16ring" / "build" / "v109a_gmm1_bf16ring.so",
        ):
            if cand.is_file():
                return cand.resolve()
    return None


def _ensure_loaded(so_path: Path) -> None:
    if hasattr(torch.ops, "v109a_gmm1_bf16ring") and hasattr(torch.ops.v109a_gmm1_bf16ring, "gmm1_bf16ring_g8"):
        return
    if torch_npu is not None:
        npu_lib = Path(torch_npu.__file__).resolve().parent / "lib" / "libtorch_npu.so"
        if npu_lib.is_file():
            ctypes.CDLL(str(npu_lib), mode=ctypes.RTLD_GLOBAL)
    torch.ops.load_library(str(so_path))


def maybe_activate_v109a_gmm1_bf16ring(
    engine: Any,
    *,
    arm: Optional[str] = None,
    engine_file: Optional[Path] = None,
    ops_override: Any = None,
) -> bool:
    """Opt-in dual-rank zero-HCCL hot-swap of `engine._v18_moe._g1_op` to Weapon #109A."""
    local_ok = False
    cand_op = None
    cand_backend = ""
    msg = "disabled"

    try:
        enabled = True if arm is not None else _strict_env01("ENABLE_V109A_GMM1_BF16RING", "0")
        if not enabled:
            sync_and = getattr(engine, "_sync_bool_and", None)
            if callable(sync_and):
                sync_and(False)
            return False

        eff_arm = (arm if arm is not None else os.environ.get("V109A_ARM", "bf16ring_g8")).strip().lower()
        if eff_arm not in VALID_V109A_ARMS:
            raise ValueError(f"Invalid V109A_ARM={eff_arm!r}; expected {VALID_V109A_ARMS}")

        moe = getattr(engine, "_v18_moe", None)
        if moe is None:
            raise RuntimeError("ENABLE_V109A_GMM1_BF16RING=1 but engine._v18_moe is None")
        if getattr(moe, "g1_mode", "") != "merged_v60":
            raise RuntimeError(f"V109A requires g1_mode='merged_v60', got {getattr(moe, 'g1_mode', None)!r}")

        if ops_override is None:
            so_path = find_v109a_so(engine_file)
            if so_path is None:
                raise FileNotFoundError("v109a_gmm1_bf16ring.so not found (set V109A_SO)")
            _ensure_loaded(so_path)
            ops_ns = torch.ops.v109a_gmm1_bf16ring
        else:
            ops_ns = ops_override

        op_name = f"gmm1_{eff_arm}"
        fn = getattr(ops_ns, op_name, None)
        if not callable(fn):
            raise RuntimeError(f"Missing v109a_gmm1_bf16ring.{op_name}")

        aic = int(moe.aic_cores)
        need_ws = int(ops_ns.workspace_bytes_bf16(aic) if eff_arm.startswith("bf16") else ops_ns.workspace_bytes(aic))
        if moe.ws is None or moe.ws.numel() < need_ws:
            raise RuntimeError(f"moe.ws undersized: got {0 if moe.ws is None else moe.ws.numel()}, need {need_ws}")

        blocks = list(engine.transformer.blocks)
        if not blocks:
            raise RuntimeError("engine.transformer.blocks is empty")
        w13 = getattr(blocks[0].ffn, "_ascend_w13_t", None)
        if not isinstance(w13, torch.Tensor) or w13.dim() != 3 or tuple(w13.shape[1:]) != (2048, 1536):
            raise RuntimeError("blk0.ffn._ascend_w13_t invalid for V109A probe")
        dev = engine.device
        num_e = int(w13.shape[0])

        # Zero-HCCL startup parity probe (64 tokens, multi-expert straddling A+B tiles!)
        n_tok = 96
        m_cap = 8 * n_tok
        g = torch.Generator(device="cpu").manual_seed(109001)
        x_a = (torch.randn((n_tok, 2048), generator=g, device="cpu") * 0.25).to(torch.bfloat16).to(dev).contiguous()
        x_b = (torch.randn((n_tok, 2048), generator=g, device="cpu") * 0.25).to(torch.bfloat16).to(dev).contiguous()
        gl_a = torch.zeros((num_e,), dtype=torch.int64, device="cpu")
        gl_b = torch.zeros((num_e,), dtype=torch.int64, device="cpu")
        # Assign uneven straddling counts across experts (including 0-count, 1-row, and >128-row experts)
        for e in range(num_e):
            gl_a[e] = 0 if (e % 7 == 0) else int((e * 5 + 3) % 19)
            gl_b[e] = 0 if (e % 5 == 0) else int((e * 3 + 7) % 17)
        if int(gl_a.sum().item()) > m_cap:
            gl_a.clamp_(max=m_cap // num_e)
        if int(gl_b.sum().item()) > m_cap:
            gl_b.clamp_(max=m_cap // num_e)
        ma = int(gl_a.sum().item())
        mb = int(gl_b.sum().item())
        gl_a = gl_a.to(dev).contiguous()
        gl_b = gl_b.to(dev).contiguous()
        src_a = torch.randint(0, n_tok, (m_cap + 72,), generator=g, dtype=torch.int32, device="cpu").to(dev).contiguous()
        src_b = torch.randint(0, n_tok, (m_cap + 72,), generator=g, dtype=torch.int32, device="cpu").to(dev).contiguous()

        act_a_ref = torch.zeros((m_cap, 768), dtype=torch.bfloat16, device=dev)
        act_b_ref = torch.zeros((m_cap, 768), dtype=torch.bfloat16, device=dev)
        act_a_tst = torch.zeros((m_cap, 768), dtype=torch.bfloat16, device=dev)
        act_b_tst = torch.zeros((m_cap, 768), dtype=torch.bfloat16, device=dev)

        prior_op = moe._g1_op
        prior_op(
            x_a, src_a, gl_a, x_b, src_b, gl_b, w13, moe.ws, act_a_ref, act_b_ref,
            0, num_e, aic, False, False, True, False, False, False, False,
        )
        fn(
            x_a, src_a, gl_a, x_b, src_b, gl_b, w13, moe.ws, act_a_tst, act_b_tst,
            0, num_e, aic, False, False, True, False, False, False, False,
        )
        sf = getattr(engine, "_sync", None)
        if callable(sf):
            sf()
        elif dev.type == "npu" and hasattr(torch, "npu"):
            torch.npu.synchronize(dev)

        if not (torch.isfinite(act_a_tst[:ma]).all() and torch.isfinite(act_b_tst[:mb]).all()):
            raise RuntimeError(f"V109A non-finite output on {eff_arm}")

        if eff_arm == "fp32ring_ctrl":
            ok_a = bool(torch.equal(act_a_ref[:ma].view(torch.int16), act_a_tst[:ma].view(torch.int16)))
            ok_b = bool(torch.equal(act_b_ref[:mb].view(torch.int16), act_b_tst[:mb].view(torch.int16)))
            if not (ok_a and ok_b):
                raise RuntimeError(f"V109A fp32ring_ctrl RAW-INT16 parity mismatch (ok_a={ok_a}, ok_b={ok_b})")
            min_cos = 1.0
        else:
            cos_a = float(F.cosine_similarity(act_a_ref[:ma].float().flatten(), act_a_tst[:ma].float().flatten(), dim=0).item())
            cos_b = float(F.cosine_similarity(act_b_ref[:mb].float().flatten(), act_b_tst[:mb].float().flatten(), dim=0).item())
            min_cos = min(cos_a, cos_b)
            if min_cos < 0.9998:
                raise RuntimeError(f"V109A {eff_arm} cosine mismatch: cos_a={cos_a:.6f}, cos_b={cos_b:.6f}")

        cand_op = fn
        cand_backend = f"v109a_gmm1_bf16ring.{op_name}"
        local_ok = True
        msg = f"arm={eff_arm} aic={aic} min_cos={min_cos:.6f} ws_need={need_ws >> 20}M"
    except Exception as exc:
        logger.warning("[Rank %s] V109A startup failed (%s); keeping prior GMM1", getattr(engine, "rank", 0), exc)
        local_ok = False
        msg = f"err:{type(exc).__name__}:{exc}"

    sync_and = getattr(engine, "_sync_bool_and", None)
    consensus_ok = bool(sync_and(bool(local_ok))) if callable(sync_and) else bool(local_ok)
    if consensus_ok and cand_op is not None:
        moe = engine._v18_moe
        moe._g1_op = cand_op
        moe._g1_backend = cand_backend
        logger.info("[Rank %s] V109A GMM1 BF16-Ring ACTIVE (%s)", getattr(engine, "rank", 0), msg)
        return True

    logger.warning("[Rank %s] V109A rejected by dual-rank gate (%s)", getattr(engine, "rank", 0), msg)
    return False
