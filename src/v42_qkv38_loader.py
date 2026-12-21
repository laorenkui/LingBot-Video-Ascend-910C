"""Weapon #42: Production 30B Loader & Zero-HCCL Startup Parity Gate for Weapon #38 R2 (`V38QkvTailNMixContext`).

Fixes GPT-6.3 Turn 13 Condition P0-03:
  1. Auto-discovers `v38_qkv_tail_n_split.so` via `V38_QKV_TAIL_N_SO` or standard native sibling paths.
  2. Validates ALL transformer blocks have `_v20_w_qkv_{nz|cm}`, `_v20_norm_q_f32`, `_v20_norm_k_f32`
     (preparing norm FP32 caches automatically if absent).
  3. Runs a ZERO-HCCL local startup parity gate (`tailn` vs `base`) across:
       - local segment (`s_offset=0, zero_tail=0`),
       - odd peer tail segment (`s_offset=256, s_part=257, zero_tail=640`),
       - non-zero raw-bit sentinel guard (`0x3A55` outside written region, `0x0000` in zero tail,
         `0.0 RAW-INT16 EXACT` + `isfinite` on valid rows!).
  4. Joins BOTH ranks via `engine._sync_bool_and(local_ok)` BEFORE atomically binding `engine._v18_qkv = candidate`.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Callable, Optional, Tuple

import torch

logger = logging.getLogger("lingbot.v42_qkv38")


def find_v38_qkv_so(engine_file: Optional[Path] = None) -> Optional[Path]:
    env_p = os.environ.get("V38_QKV_TAIL_N_SO", "").strip()
    if env_p:
        p = Path(env_p).expanduser()
        if p.is_file():
            return p.resolve()
    bases = []
    if engine_file is not None:
        bases.append(Path(engine_file).resolve().parent)
    bases.append(Path(__file__).resolve().parent)
    cands = []
    for b in bases:
        cands.extend([
            b / "native" / "v38_qkv_tail_n_split.so",
            b / "v38_qkv_tail_n_split" / "build" / "v38_qkv_tail_n_split.so",
            b.parent / "v38_qkv_tail_n_split" / "build" / "v38_qkv_tail_n_split.so",
        ])
    for c in cands:
        if c.is_file():
            return c.resolve()
    return None


def validate_v20_qkv_weights_for_all_blocks(transformer: Any, mode: str = "nz") -> int:
    blocks = getattr(transformer, "blocks", None)
    if not blocks:
        raise RuntimeError("Transformer has no .blocks for V38 QKV validation")
    w_attr = "_v20_w_qkv_nz" if mode == "nz" else "_v20_w_qkv_cm"
    count = 0
    for idx, blk in enumerate(blocks):
        attn = getattr(blk, "attn", None)
        if attn is None:
            raise RuntimeError(f"Block {idx} missing .attn")
        if getattr(attn, w_attr, None) is None:
            raise RuntimeError(f"Block {idx} missing attn.{w_attr} (prepare V20 QKV NZ/CM weights before V38!)")
        for n_attr, w_src in (("_v20_norm_q_f32", attn.norm_q.weight), ("_v20_norm_k_f32", attn.norm_k.weight)):
            cur = getattr(attn, n_attr, None)
            if cur is None or cur.device != w_src.device or cur.dtype != torch.float32 or not cur.is_contiguous():
                setattr(attn, n_attr, w_src.float().contiguous())
        count += 1
    return count


def probe_local_qkv38_exact(
    ctx: Any,
    attn0: Any,
    device: torch.device,
    *,
    sync_fn: Optional[Callable[[], None]] = None,
) -> Tuple[bool, str]:
    """Zero-HCCL local RAW-INT16 + sentinel-guard + zero-tail parity probe (`tailn` vs `base`)."""
    sentinel = 0x3A55
    s_fa = 768
    g = torch.Generator(device="cpu").manual_seed(42038)
    cos_h = torch.cos(torch.randn((s_fa, 64), generator=g, dtype=torch.float32, device="cpu")).to(torch.bfloat16).to(device).contiguous()
    sin_h = torch.sin(torch.randn((s_fa, 64), generator=g, dtype=torch.float32, device="cpu")).to(torch.bfloat16).to(device).contiguous()

    cases = (
        ("local_even", 256, 0, 0),
        ("peer_odd_tail", 257, 256, 640),
    )
    saved_flag = bool(getattr(ctx, "tail_n_split", True))
    try:
        for label, s_part, s_off, z_end in cases:
            x = (torch.randn((s_part, 2048), generator=g, dtype=torch.float32, device="cpu") * 0.25).to(torch.bfloat16).to(device).contiguous()
            q_ref = torch.empty((1, 8, s_fa, 128), dtype=torch.bfloat16, device=device)
            k_ref = torch.empty_like(q_ref)
            v_ref = torch.empty((1, 8, s_fa, 128), dtype=torch.float16, device=device)
            q_tst = torch.empty_like(q_ref)
            k_tst = torch.empty_like(k_ref)
            v_tst = torch.empty_like(v_ref)

            for t in (q_ref, k_ref, v_ref):
                t.view(torch.int16).fill_(0x2B44)
            for t in (q_tst, k_tst, v_tst):
                t.view(torch.int16).fill_(sentinel)

            ctx.tail_n_split = False
            ctx._run_part(x, attn0, cos_h, sin_h, q_ref, k_ref, v_ref, s_offset=s_off, zero_tail_end=z_end, inv_sc=0.25, qk_factor=128.0 ** -0.25)
            ctx.tail_n_split = True
            ctx._run_part(x, attn0, cos_h, sin_h, q_tst, k_tst, v_tst, s_offset=s_off, zero_tail_end=z_end, inv_sc=0.25, qk_factor=128.0 ** -0.25)
            if sync_fn is not None:
                sync_fn()
            elif device.type == "npu" and hasattr(torch, "npu"):
                torch.npu.synchronize(device)

            end_valid = s_off + s_part
            end_write = max(end_valid, z_end)
            for nm, ref_t, tst_t in (("Q", q_ref, q_tst), ("K", k_ref, k_tst), ("V", v_ref, v_tst)):
                if not torch.isfinite(tst_t[:, :, s_off:end_valid, :]).all().item():
                    return False, f"{label}:{nm}:non_finite"
                if not torch.equal(ref_t[:, :, s_off:end_valid, :].view(torch.int16), tst_t[:, :, s_off:end_valid, :].view(torch.int16)):
                    return False, f"{label}:{nm}:raw_bit_mismatch"
                if z_end > end_valid:
                    if not (tst_t[:, :, end_valid:z_end, :].view(torch.int16) == 0).all().item():
                        return False, f"{label}:{nm}:zero_tail_corrupt"
                if s_off > 0 and not (tst_t[:, :, :s_off, :].view(torch.int16) == sentinel).all().item():
                    return False, f"{label}:{nm}:prefix_sentinel_corrupt"
                if end_write < s_fa and not (tst_t[:, :, end_write:, :].view(torch.int16) == sentinel).all().item():
                    return False, f"{label}:{nm}:suffix_sentinel_corrupt"
        return True, "0.0_raw_int16+sentinel_ok"
    finally:
        ctx.tail_n_split = saved_flag


def maybe_activate_v38_qkv(
    engine: Any,
    *,
    resolved_aic: int = 0,
    engine_file: Optional[Path] = None,
    ctx_factory: Optional[Callable[..., Any]] = None,
) -> bool:
    """Opt-in dual-rank activation of Weapon #38 R2 (`ENABLE_V38_QKV_TAIL_N=1`)."""
    if os.environ.get("ENABLE_V38_QKV_TAIL_N", "0") != "1":
        return False

    local_ok = False
    msg = "disabled"
    candidate = None
    try:
        so_path = find_v38_qkv_so(engine_file)
        if ctx_factory is None:
            if so_path is None:
                raise FileNotFoundError("v38_qkv_tail_n_split.so not found (set V38_QKV_TAIL_N_SO)")
            try:
                from .v38_qkv_tail_n_bridge import V38QkvTailNMixContext
            except ImportError:
                from v38_qkv_tail_n_bridge import V38QkvTailNMixContext
            candidate = V38QkvTailNMixContext.create(engine.device, so_path=so_path, aic_cores=int(resolved_aic))
        else:
            candidate = ctx_factory(engine.device, so_path=so_path, aic_cores=int(resolved_aic))

        n_blk = validate_v20_qkv_weights_for_all_blocks(engine.transformer, mode=getattr(candidate, "mode", "nz"))
        attn0 = engine.transformer.blocks[0].attn
        local_ok, p_msg = probe_local_qkv38_exact(
            candidate, attn0, engine.device, sync_fn=getattr(engine, "_sync", None)
        )
        msg = f"{p_msg} blocks={n_blk} aic={getattr(candidate, 'aic_cores', 0)} tailn={getattr(candidate, 'tail_n_split', False)}"
    except Exception as exc:
        logger.warning("[Rank %s] V38 QKV Tail-N startup failed (%s); keeping prior _v18_qkv", getattr(engine, "rank", 0), exc)
        local_ok = False
        msg = f"err:{type(exc).__name__}:{exc}"

    sync_and = getattr(engine, "_sync_bool_and", None)
    consensus_ok = bool(sync_and(bool(local_ok))) if callable(sync_and) else bool(local_ok)
    if consensus_ok and candidate is not None:
        engine._v18_qkv = candidate
        logger.info("[Rank %s] V38 QKV Tail-N ACTIVE (%s)", getattr(engine, "rank", 0), msg)
        return True
    logger.warning("[Rank %s] V38 QKV Tail-N rejected by dual-rank gate (%s)", getattr(engine, "rank", 0), msg)
    return False
