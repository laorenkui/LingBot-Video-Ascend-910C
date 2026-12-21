"""P0-B3 Production Startup Long-Sequence Affine FA Probe (`S=49408, pad=195`).

Replaces `ENABLE_V25_FA_LONG_PROBE=0` for `#102-FA` (`v102_vshift_fp32l.run_affine`) by validating:
  1. Full production length `S=49408, pad=195` (`scale1`, `score_scale=1.0`, `out_scale=laser_input_scale`, `direct_2d=True`).
  2. Real affine invocation with active `(v_shift, k_shift)` vs independent unshifted baseline AND chunked FP32 dense reference on `Q[:128]`.
  3. Zero `POISON_V` tail bleed (`+100.0` vs `-100.0` in `[s_real:s_fa]` -> `0.0` exact delta on live rows!).
  4. `V = 0` affine identity check (`max|out(V=0)| < 0.02` -> immediately catches uncompensated `±(out_scale * v_shift)` bugs!).
  5. Zero bare `assert` statements (safe under `python -O`).
"""
from __future__ import annotations

from typing import Any, Callable, Optional

import torch


def probe_v102_affine_long(
    *,
    device: torch.device,
    affine_op: Any,
    plain_op: Optional[Any] = None,
    bt_op: Optional[Any] = None,
    q_shift: float = 0.0,
    v_shift: float = 0.75,
    k_shift: float = 0.0,
    beta_const: float = 0.0,
    out_scale: float = 4.0,
    s_fa: int = 49408,
    pad: int = 195,
    ws_bytes: int = 108 << 20,
    sync_fn: Optional[Callable[[], None]] = None,
    qk_dtype: torch.dtype = torch.bfloat16,
) -> tuple[bool, dict[str, Any]]:
    """Run full-length startup affine/BT3 probe. Returns `(ok, metrics)` without raising on numerical mismatch."""
    s_real = int(s_fa) - int(pad)
    inv_sc = 1.0 / float(out_scale)
    q_sh = float(q_shift)
    v_sh = float(v_shift)
    k_sh = float(k_shift)
    b_const = float(beta_const)
    use_bt = bool(bt_op is not None and (q_sh != 0.0 or b_const != 0.0))
    metrics: dict[str, Any] = {
        "s_fa": int(s_fa),
        "pad": int(pad),
        "out_scale": float(out_scale),
        "q_shift": q_sh,
        "v_shift": v_sh,
        "k_shift": k_sh,
        "beta_const": b_const,
        "bt_mode": use_bt,
    }
    try:
        gen = torch.Generator(device="cpu").manual_seed(20261214)
        # Keep host footprint tiny by expanding small realistic blocks on NPU
        q_blk = (torch.randn((1, 8, 256, 128), generator=gen, dtype=torch.float32, device="cpu") * 0.44).to(qk_dtype).to(device)
        k_blk = (torch.randn((1, 8, 256, 128), generator=gen, dtype=torch.float32, device="cpu") * 0.44).to(qk_dtype).to(device)
        v_blk = (torch.randn((1, 8, 256, 128), generator=gen, dtype=torch.float32, device="cpu") * 0.284).to(device)

        rep = int(s_fa) // 256
        q = q_blk.repeat(1, 1, rep, 1).contiguous()
        k_orig = k_blk.repeat(1, 1, rep, 1).contiguous()
        v_raw = v_blk.repeat(1, 1, rep, 1).contiguous()
        q[:, :, s_real:, :].zero_()
        k_orig[:, :, s_real:, :].zero_()

        k_run = k_orig.clone()
        if k_sh != 0.0:
            k_run[:, :, :s_real, :].copy_((k_orig[:, :, :s_real, :].float() + k_sh).to(qk_dtype))
            k_run[:, :, s_real:, :].zero_()

        if use_bt:
            q_run = q.clone()
            q_run[:, :, :s_real, :].copy_((q[:, :, :s_real, :].float() + q_sh).to(qk_dtype))
            q_run[:, :, s_real:, :].zero_()
            beta_run = (-q_sh * k_run.float().sum(dim=-1)).contiguous()
            if b_const != 0.0:
                beta_run[:, :, :s_real].add_(b_const)
            beta_run[:, :, s_real:].zero_()
        else:
            q_run = q
            beta_run = None

        v_aff = torch.empty((1, 8, int(s_fa), 128), dtype=torch.float16, device=device)
        v_aff[:, :, :s_real, :].copy_((v_raw[:, :, :s_real, :] * inv_sc + v_sh).to(torch.float16))
        v_aff[:, :, s_real:, :].fill_(100.0)

        ws = torch.empty((int(ws_bytes),), dtype=torch.uint8, device=device)
        out_aff = torch.empty((int(s_fa), 1024), dtype=torch.bfloat16, device=device)
        out_aff.view(torch.int16).fill_(0x5A5A)

        def _invoke_cand(v_in: torch.Tensor, o_out: torch.Tensor) -> None:
            if use_bt:
                bt_op(q_run, k_run, v_in, o_out, ws, int(pad), 1.0, float(out_scale), True, v_sh, beta_run)
            else:
                affine_op(q, k_run, v_in, o_out, ws, int(pad), 1.0, float(out_scale), True, v_sh)

        # 1. Run production candidate (run_bt when q_shift!=0, else run_affine) with POISON_V = +100.0
        _invoke_cand(v_aff, out_aff)
        if sync_fn is not None:
            sync_fn()
        elif device.type == "npu":
            torch.npu.synchronize()
        finite_ok = bool(torch.isfinite(out_aff[:s_real]).all().item())

        # 2. Poison-tail invariance check: flip dead tail to -100.0 -> live output MUST be 0.0 bit-identical!
        out_aff_neg = torch.empty_like(out_aff)
        v_aff[:, :, s_real:, :].fill_(-100.0)
        _invoke_cand(v_aff, out_aff_neg)
        if sync_fn is not None:
            sync_fn()
        elif device.type == "npu":
            torch.npu.synchronize()
        poison_diff = float((out_aff[:s_real].float() - out_aff_neg[:s_real].float()).abs().max().item())
        del out_aff_neg

        # 3. Independent chunked FP32 dense reference on Q[:128]
        q_sub = q[:, :, :128, :].float()
        k_live = k_orig[:, :, :s_real, :].float()
        v_live = v_raw[:, :, :s_real, :].float()
        scores = torch.matmul(q_sub, k_live.transpose(-1, -2))
        probs = torch.softmax(scores, dim=-1)
        ref_2d = torch.matmul(probs, v_live)[0].permute(1, 0, 2).reshape(128, 1024).float()
        got_128 = out_aff[:128].float()
        cos_fp32 = float(torch.nn.functional.cosine_similarity(got_128.reshape(-1), ref_2d.reshape(-1), dim=0).item())
        max_fp32 = float((got_128 - ref_2d).abs().max().item())
        del q_sub, k_live, v_live, scores, probs, ref_2d, got_128

        # 4. Full-sequence check vs independent unshifted op (plain_op or c=0)
        ref_op = plain_op if plain_op is not None else affine_op
        v_zero_sh = torch.empty_like(v_aff)
        v_zero_sh[:, :, :s_real, :].copy_((v_raw[:, :, :s_real, :] * inv_sc).to(torch.float16))
        v_zero_sh[:, :, s_real:, :].zero_()
        out_unsh = torch.empty_like(out_aff)
        ref_op(q, k_orig, v_zero_sh, out_unsh, ws, int(pad), 1.0, float(out_scale), True, 0.0)
        if sync_fn is not None:
            sync_fn()
        elif device.type == "npu":
            torch.npu.synchronize()
        # Sample first, middle, and tail windows across ALL 8 heads
        slices = (slice(0, 256), slice(s_real // 2 - 128, s_real // 2 + 128), slice(s_real - 256, s_real))
        g_cat = torch.cat([out_aff[sl].float() for sl in slices], dim=0)
        r_cat = torch.cat([out_unsh[sl].float() for sl in slices], dim=0)
        cos_unsh = float(torch.nn.functional.cosine_similarity(g_cat.reshape(-1), r_cat.reshape(-1), dim=0).item())
        max_unsh = float((g_cat - r_cat).abs().max().item())
        del v_zero_sh, out_unsh, g_cat, r_cat

        # 5. V=0 affine identity check (directly exposes any uncompensated ±(out_scale * v_shift)!)
        v_aff[:, :, :s_real, :].fill_(v_sh)
        v_aff[:, :, s_real:, :].fill_(100.0)
        out_v0 = torch.empty_like(out_aff)
        _invoke_cand(v_aff, out_v0)
        if sync_fn is not None:
            sync_fn()
        elif device.type == "npu":
            torch.npu.synchronize()
        v0_max = float(out_v0[:s_real].float().abs().max().item())
        del out_v0, out_aff, q, q_run, beta_run, k_orig, k_run, v_raw, v_aff, ws, q_blk, k_blk, v_blk
        if device.type == "npu":
            torch.npu.empty_cache()

        min_cos_fp32 = 0.9999 if (k_sh == 0.0 and not use_bt) else (0.9985 if use_bt else 0.9993)
        min_cos_unsh = 0.9998 if (k_sh == 0.0 and not use_bt) else (0.9985 if use_bt else 0.9992)
        ok = bool(
            finite_ok
            and poison_diff == 0.0
            and v0_max < 0.02
            and cos_fp32 >= min_cos_fp32
            and cos_unsh >= min_cos_unsh
        )
        metrics.update({
            "ok": ok,
            "finite": finite_ok,
            "poison_diff": poison_diff,
            "v0_max": v0_max,
            "cos_fp32": cos_fp32,
            "max_fp32": max_fp32,
            "cos_unsh": cos_unsh,
            "max_unsh": max_unsh,
        })
        return ok, metrics
    except Exception as exc:
        metrics["ok"] = False
        metrics["error"] = f"{type(exc).__name__}: {exc}"
        return False, metrics
