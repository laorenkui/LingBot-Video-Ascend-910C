"""Atomic scale resolution from the package B handoff, shared by all FA layouts."""
import math
from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class FaScaleBundle:
    """Indivisible FA configuration resolved BEFORE HalfRoPE generates Q, K, and V."""

    backend: str          # "v15_direct_2d" | "v15_bnsd" | "mindiesd_h2" | "mindiesd"
    qk_mode: str          # "legacy" | "native" | "scale1"
    qk_factor: float      # Multiplier folded into FP32 Q/K norm weights inside HalfRoPE
    v_dtype: torch.dtype  # torch.float16 (lean) or torch.bfloat16 (bf16pv)
    v_inv_scale: float    # Multiplier applied to V inside HalfRoPE (0.25 for FP16 V, 1.0 for BF16 V)
    score_scale: float    # Scale passed to FA kernel
    out_scale: float      # Output scale multiplier passed to FA kernel (4.0 for FP16 V, 1.0 for BF16 V)
    direct_2d: bool


def resolve_fa_scale_bundle(
    *,
    head_dim: int,
    num_heads: int,
    in_sc: float,
    requested_qk_mode: str,
    bf16_v: bool,
    v15_laser_ok: bool,
    v15_laser_op_present: bool,
    v15_laser_out_2d: bool,
    use_p2p_out: bool,
    enable_split_p2p_out: bool,
    has_laser_ws: bool,
    has_out2d_full: bool,
    has_o_la_buf: bool,
    enable_laser_h2: bool,
    s_fa: int = 0,
) -> FaScaleBundle:
    """Resolve FA backend and all Q/K/V/score/output scale factors atomically before HalfRoPE.

    Prevents the Turn 8 fallback bug where Q/K were pre-scaled by ``128**(-0.25)`` for
    ``scale1`` direct-2D L1d, but a fallback branch (BNSD or MindIE LaserAttention) still
    passed ``scale * (in_sc ** 2)``, silently corrupting attention logits by 16x.
    """
    base_scale = 1.0 / math.sqrt(float(head_dim))
    inv_sc = 1.0 / float(in_sc)

    can_v15 = bool(
        v15_laser_ok
        and v15_laser_op_present
        and num_heads == 8
        and head_dim == 128
        and has_laser_ws
        and (int(s_fa) <= 0 or int(s_fa) <= 53248)
    )
    if can_v15 and v15_laser_out_2d and use_p2p_out and enable_split_p2p_out and has_out2d_full:
        backend = "v15_direct_2d"
        direct_2d = True
    elif can_v15 and not v15_laser_out_2d and has_o_la_buf:
        backend = "v15_bnsd"
        direct_2d = False
    elif enable_laser_h2 and num_heads == 8:
        backend = "mindiesd_h2"
        direct_2d = False
    else:
        backend = "mindiesd"
        direct_2d = False

    # MindIE LaserAttention only accepts FP16 V with legacy 1/in_sc scaling; never feed scale1 or BF16 V into it.
    if backend.startswith("mindiesd"):
        return FaScaleBundle(
            backend=backend,
            qk_mode="legacy",
            qk_factor=inv_sc,
            v_dtype=torch.float16,
            v_inv_scale=inv_sc,
            score_scale=base_scale * (float(in_sc) ** 2),
            out_scale=float(in_sc),
            direct_2d=False,
        )

    # Custom v15 L1d backends (both direct_2d and bnsd) support legacy, native, and scale1 consistently!
    qk_mode = requested_qk_mode if requested_qk_mode in ("legacy", "native", "scale1") else "legacy"
    if qk_mode == "scale1":
        qk_factor = float(head_dim) ** (-0.25)
        score_scale = 1.0
    elif qk_mode == "native":
        qk_factor = 1.0
        score_scale = base_scale
    else:
        qk_factor = inv_sc
        score_scale = base_scale * (float(in_sc) ** 2)

    if bf16_v:
        v_dtype = torch.bfloat16
        v_inv_scale = 1.0
        out_scale = 1.0
    else:
        v_dtype = torch.float16
        v_inv_scale = inv_sc
        out_scale = float(in_sc)

    return FaScaleBundle(
        backend=backend,
        qk_mode=qk_mode,
        qk_factor=qk_factor,
        v_dtype=v_dtype,
        v_inv_scale=v_inv_scale,
        score_scale=score_scale,
        out_scale=out_scale,
        direct_2d=direct_2d,
    )
