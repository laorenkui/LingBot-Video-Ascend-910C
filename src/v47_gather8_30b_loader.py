"""Zero-patch drop-in 30B loader for Weapon #47 R2 (`v47_ep_gather8_ultra_pipe`).

Usage (env-gated, strict opt-in, zero silent downgrade):
    ENABLE_V47_GATHER8=1 V47_GATHER8_ARM=w4_b4_pipe ...

R2 Hardening (closes GPT Turn 15 P1-47-01, P1-47-02, P1-47-03 + atomic prepare->verify->commit):
  - All 5 arms are W>=4 ultra-wide (<= 182 KiB UB), default `w4_b3_pipe` (live 1,018.6 GB/s winner).
  - Auto-detects `vec_cores` (40 vs 48) when `vec_cores <= 0`; refuses to silently skip gate when `run_startup_gate=True`.
  - Startup gate includes `n3 = 128*vec_cores + 1` (5121/6145) & `n4 = 192*vec_cores + 1` (7681/9217)
    with full/empty/1-hit/alt-0-8 chunks + final-row j=7 only, PLUS same-address odd-tail `sc` reuse test,
    finiteness/signed-zero check, and production `v24_gmm2_colsplit_gather8.gather8_cols` gold reference when loaded!
  - Freezes verified `selected_arm` inside patched closure (no post-gate env drift).
  - Provides atomic `prepare_v47_gather8()` -> dual-rank consensus -> `commit_v47_gather8()` so single-rank
    gate failure never mutates `V25MoeSuperW19Context` on the peer rank.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Any, Optional

HERE = Path(__file__).resolve().parent
VALID_ARMS = ("w4_b3_pipe", "w4_b4_pipe", "w4_b5_rb6_pipe", "w6_b2_pipe", "w4_b3_lvl", "w4_b3_full_pipe", "w4_b4_full_pipe")
_INSTALLED = False


def _strict_env01(name: str, default: str = "0") -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        raw = default
    if raw not in ("0", "1"):
        raise ValueError(f"Invalid {name}={raw!r}: expected strictly '0' or '1'")
    return raw == "1"


def _strict_arm(default: str = "w4_b3_pipe") -> str:
    raw = os.environ.get("V47_GATHER8_ARM")
    if raw is None or raw == "":
        raw = default
    if raw not in VALID_ARMS:
        raise ValueError(f"Invalid V47_GATHER8_ARM={raw!r}: expected one of {VALID_ARMS}")
    return raw


def _safe_is_file(p: Path) -> bool:
    try:
        return p.is_file()
    except OSError:
        return False


def _detect_vec_cores(explicit: int, device: Any = None) -> int:
    if explicit > 0:
        return int(explicit)
    for k in ("V20_G8P2_VEC_CORES", "TRITON_VEC_CORES"):
        v = os.environ.get(k)
        if v and v.isdigit() and int(v) > 0:
            return min(48, int(v))
    for k in ("V19_MOE_AIC_CORES", "V18_MOE_AIC_CORES", "T15_AIC_CORES", "T14_AIC_CORES"):
        v = os.environ.get(k)
        if v and v.isdigit() and int(v) > 0:
            return min(48, 2 * int(v))
    try:
        import torch_npu
        idx = device.index if (device is not None and getattr(device, "index", None) is not None) else torch_npu.npu.current_device()
        props = torch_npu.npu.get_device_properties(idx)
        vc = getattr(props, "vector_core_num", 0)
        if vc in (40, 48):
            return int(vc)
        cc = getattr(props, "cube_core_num", 0) or getattr(props, "ai_core_num", 0)
        if cc in (20, 24):
            return 2 * int(cc)
    except Exception:
        pass
    return 40


def find_v47_so(so_path: Optional[str | Path] = None) -> Path:
    cands: list[Path] = []
    if so_path:
        cands.append(Path(so_path))
    env_p = os.environ.get("V47_GATHER8_SO")
    if env_p:
        cands.append(Path(env_p))
    cands.extend([
        HERE / "build" / "v47_ep_gather8_ultra_pipe.so",
        HERE / "v47_ep_gather8_ultra_pipe.so",
        Path("/tmp/v47_ep_gather8_ultra_pipe/build/v47_ep_gather8_ultra_pipe.so"),
    ])
    for c in cands:
        if _safe_is_file(c):
            return c.resolve()
    raise FileNotFoundError(
        "v47_ep_gather8_ultra_pipe.so not found; build it with build_v47_ep_gather8_ultra_pipe.py "
        "or set V47_GATHER8_SO"
    )


def load_v47_so(so_path: Optional[str | Path] = None) -> Any:
    import torch

    ns = getattr(torch.ops, "v47_ep_gather8_ultra_pipe", None)
    if ns is not None and hasattr(ns, "gather8_w4_b3_pipe"):
        return ns

    try:
        import torch_npu  # noqa: F401
        npu_lib = Path(torch_npu.__file__).resolve().parent / "lib" / "libtorch_npu.so"
        if _safe_is_file(npu_lib):
            ctypes.CDLL(str(npu_lib), mode=ctypes.RTLD_GLOBAL)
    except Exception:
        pass

    resolved = find_v47_so(so_path)
    torch.ops.load_library(str(resolved))
    ns = getattr(torch.ops, "v47_ep_gather8_ultra_pipe", None)
    if ns is None or not hasattr(ns, "gather8_w4_b3_pipe"):
        raise RuntimeError(f"Loaded {resolved} but torch.ops.v47_ep_gather8_ultra_pipe is missing")
    return ns


def _ref_gather8_cols(dn: Any, rev: Any, sc: Any, c0: int, c1: int) -> Any:
    import torch

    n_tok = int(rev.shape[0])
    cap = int(dn.shape[0])
    acc = torch.zeros((n_tok, c1 - c0), dtype=torch.float32, device=dn.device)
    touched = torch.zeros((n_tok, 1), dtype=torch.bool, device=dn.device)
    for j in range(8):
        pos = rev[:, j].long()
        valid = (pos >= 0) & (pos < cap)
        if not bool(valid.any().item()):
            continue
        safe_pos = torch.where(valid, pos, torch.zeros_like(pos))
        prod = dn[safe_pos, c0:c1].float() * sc[:, j].float().unsqueeze(1)
        v_col = valid.unsqueeze(1)
        first = v_col & (~touched)
        acc = torch.where(first, prod, torch.where(v_col, acc + prod, acc))
        touched = touched | v_col
    return acc.to(torch.bfloat16)


def _try_get_v24_ref_op() -> Any:
    import torch

    ns = getattr(torch.ops, "v24_gmm2_colsplit_gather8", None)
    if ns is not None and hasattr(ns, "gather8_cols"):
        return ns.gather8_cols
    return None


def verify_v47_startup_gate(
    op_fn: Any,
    *,
    device: Any,
    vec_cores: int = 0,
    test_uc: bool = True,
    ref_op_fn: Any = None,
) -> dict[str, Any]:
    """Zero-HCCL local RAW-INT16 BIT-EXACT startup gate:
    Covers odd tails, chunk_idx+2 metadata wrap (128*vec+1 & 192*vec+1), full/empty/1-hit/alt chunks,
    final row j=7 only, same-address odd-tail `sc` reuse, finiteness, colsplit, and uc_dn=False/True!
    """
    import torch

    if device is None:
        raise ValueError("verify_v47_startup_gate requires an explicit device (cannot silently skip)")
    vcores = _detect_vec_cores(vec_cores, device=device)
    if ref_op_fn is None and getattr(device, "type", "") == "npu":
        ref_op_fn = _try_get_v24_ref_op()

    g = torch.Generator(device="cpu")
    g.manual_seed(47002)
    checked = 0
    n3 = 128 * vcores + 1  # 5121 @ 40 AIV, 6145 @ 48 AIV -> exercises chunk_idx+2 wrap (3+ chunks/core)
    n4 = 192 * vcores + 1  # 7681 @ 40 AIV, 9217 @ 48 AIV -> exercises 4+ chunks/core wrap!
    cases = [
        (1, 16, 0, 2048, "single_odd_row", "mixed"),
        (7, 64, 0, 2048, "sub_rb_odd", "mixed"),
        (129, 512, 0, 2048, "multi_chunk_odd", "signed_zero"),
        (513, 2048, 0, 1024, "colsplit_lo", "mixed"),
        (513, 2048, 1024, 2048, "colsplit_hi", "mixed"),
        (n3, max(4096, n3 * 2), 0, 2048, f"meta_wrap_3c_{n3}", "chunk_stress"),
        (n4, max(4096, n4 * 2), 0, 2048, f"meta_wrap_4c_{n4}", "chunk_stress"),
    ]
    uc_modes = (False, True) if test_uc else (False,)

    for n_tok, cap, c0, c1, tag, mode_kind in cases:
        dn_cpu = (torch.randn((cap, 2048), generator=g, dtype=torch.float32, device="cpu") * 0.5).to(torch.bfloat16)
        rev_cpu = torch.full((n_tok, 8), -1, dtype=torch.int32, device="cpu")
        sc_cpu = (torch.rand((n_tok, 8), generator=g, dtype=torch.float32, device="cpu") * 0.4 + 0.05).to(torch.bfloat16)

        if mode_kind == "chunk_stress":
            # Vectorized construction for 5K-9K rows:
            # chunk0=full 8 hits, chunk1=all empty, chunk2=1 hit/row, chunk3+=alt 0/8 hits, final row j=7 only!
            pairs = (n_tok + 1) // 2
            t_idx = torch.arange(n_tok, dtype=torch.int64, device="cpu")
            # Map each row to its local chunk index within its assigned AIV core (64 rows/chunk)
            local_chunk = (t_idx // 64) % 4
            m0 = local_chunk == 0
            m2 = local_chunk == 2
            m3 = (local_chunk == 3) & ((t_idx % 2) == 1)
            for j in range(8):
                pos_j = ((t_idx * 3 + j) % cap).to(torch.int32)
                rev_cpu[m0, j] = pos_j[m0]
                rev_cpu[m3, j] = pos_j[m3]
            rev_cpu[m2, 0] = ((t_idx[m2] * 5) % cap).to(torch.int32)
            # Final odd row: ONLY slot j=7 valid!
            rev_cpu[n_tok - 1, :] = -1
            rev_cpu[n_tok - 1, 7] = int((n_tok * 7) % cap)
        elif mode_kind == "signed_zero":
            for t in range(n_tok):
                if t % 5 == 0:
                    continue
                elif t % 5 == 1:
                    rev_cpu[t, 0] = t % cap
                    sc_cpu[t, 0] = torch.tensor(-0.0, dtype=torch.bfloat16)
                else:
                    for j in range(1 + (t % 7)):
                        rev_cpu[t, j] = (t * 3 + j) % cap
            rev_cpu[n_tok - 1, :] = -1
            rev_cpu[n_tok - 1, 7] = (cap - 1)
        else:
            for t in range(n_tok):
                mode = t % 17
                if mode == 0:
                    continue
                elif mode == 1:
                    for j in range(8):
                        rev_cpu[t, j] = (t * 3 + j) % cap
                else:
                    base_p = ((t // 4) * 16) % max(1, cap - 8)
                    k_hits = 1 + (t % 6)
                    for j in range(k_hits):
                        rev_cpu[t, j] = (base_p + (t % 4) + j * 4) % cap

        dn = dn_cpu.to(device)
        rev = rev_cpu.to(device)
        sc = sc_cpu.to(device)

        if ref_op_fn is not None:
            ref_out = torch.empty((n_tok, 2048), dtype=torch.bfloat16, device=device)
            ref_op_fn(dn, rev, sc, ref_out, int(vcores), False, int(c0), int(c1))
            ref_slice = ref_out[:, c0:c1].view(torch.int16)
        else:
            ref_slice = _ref_gather8_cols(dn, rev, sc, c0, c1).view(torch.int16)

        for uc_dn in uc_modes:
            sentinel = torch.full((n_tok, 2048), -7.25, dtype=torch.bfloat16, device=device)
            out = sentinel.clone()
            op_fn(dn, rev, sc, out, int(vcores), bool(uc_dn), int(c0), int(c1))
            got_slice = out[:, c0:c1]
            if not bool(torch.isfinite(got_slice).all().item()):
                raise RuntimeError(f"V47 startup gate non-finite output on {tag} (uc={uc_dn})")
            diff = int((got_slice.view(torch.int16) != ref_slice).sum().item())
            if diff != 0:
                raise RuntimeError(
                    f"V47 startup gate RAW-INT16 mismatch on {tag} (uc={uc_dn}, c={c0}:{c1}): {diff} mismatched elems"
                )
            if c0 > 0 and int((out[:, :c0].view(torch.int16) != sentinel[:, :c0].view(torch.int16)).sum().item()) != 0:
                raise RuntimeError(f"V47 startup gate clobbered prefix columns on {tag}")
            if c1 < 2048 and int((out[:, c1:].view(torch.int16) != sentinel[:, c1:].view(torch.int16)).sum().item()) != 0:
                raise RuntimeError(f"V47 startup gate clobbered suffix columns on {tag}")
            checked += 1

    # P1-47-02: Same-address odd-tail `sc` reuse test (verifies DataCopyPad 16B odd-tail has zero D-cache staleness!)
    n_odd = 129
    dn_reuse = (torch.randn((256, 2048), generator=g, dtype=torch.float32, device="cpu") * 0.5).to(torch.bfloat16).to(device)
    rev_reuse = torch.full((n_odd, 8), -1, dtype=torch.int32, device="cpu")
    for t in range(n_odd - 1):
        rev_reuse[t, 0] = t % 256
    rev_reuse[n_odd - 1, 7] = 137  # final odd row uses slot j=7!
    rev_reuse = rev_reuse.to(device)
    sc_reuse = (torch.rand((n_odd, 8), generator=g, dtype=torch.float32, device="cpu") * 0.3 + 0.1).to(torch.bfloat16).to(device)
    out_reuse = torch.empty((n_odd, 2048), dtype=torch.bfloat16, device=device)
    for round_val in (0.125, -0.75):
        sc_reuse[n_odd - 1, 7] = round_val
        op_fn(dn_reuse, rev_reuse, sc_reuse, out_reuse, int(vcores), True, 0, 2048)
        exp_last = _ref_gather8_cols(dn_reuse, rev_reuse[n_odd - 1 : n_odd], sc_reuse[n_odd - 1 : n_odd], 0, 2048).view(torch.int16)
        got_last = out_reuse[n_odd - 1 : n_odd].view(torch.int16)
        if int((got_last != exp_last).sum().item()) != 0:
            raise RuntimeError(f"V47 same-address odd-tail sc reuse mismatch (val={round_val})!")
        checked += 1

    return {
        "ok": True,
        "checked_cases": checked,
        "vec_cores": int(vcores),
        "used_v24_ref": ref_op_fn is not None,
    }


def prepare_v47_gather8(
    *,
    arm: Optional[str] = None,
    so_path: Optional[str | Path] = None,
    run_startup_gate: bool = True,
    device: Any = None,
    vec_cores: int = 0,
    ref_op_fn: Any = None,
) -> dict[str, Any]:
    """Phase 1 of atomic prepare->verify->commit: parses env, loads SO, runs local gate WITHOUT mutating V25."""
    enabled = _strict_env01("ENABLE_V47_GATHER8", "0")
    selected_arm = _strict_arm(arm or "w4_b3_pipe") if arm is None else arm
    if selected_arm not in VALID_ARMS:
        raise ValueError(f"Invalid arm={selected_arm!r}: expected one of {VALID_ARMS}")
    if not enabled:
        return {"enabled": False, "arm": selected_arm, "prepared": False}

    ns = load_v47_so(so_path)
    op_name = f"gather8_{selected_arm}"
    op_fn = getattr(ns, op_name, None)
    if op_fn is None:
        raise RuntimeError(f"torch.ops.v47_ep_gather8_ultra_pipe.{op_name} not found")

    if run_startup_gate:
        if device is None:
            raise ValueError("prepare_v47_gather8(run_startup_gate=True) requires explicit device")
        gate_info = verify_v47_startup_gate(op_fn, device=device, vec_cores=vec_cores, ref_op_fn=ref_op_fn)
    else:
        gate_info = {"skipped": True}

    return {
        "enabled": True,
        "prepared": True,
        "arm": selected_arm,
        "op_name": op_name,
        "op_fn": op_fn,
        "backend": f"v47_ep_gather8_ultra_pipe.{op_name}",
        "startup_gate": gate_info,
    }


def commit_v47_gather8(v25_module: Any, prepared: dict[str, Any], *, ctx: Any = None) -> dict[str, Any]:
    """Phase 2 of atomic prepare->verify->commit: binds the verified arm (frozen closure) into V25."""
    global _INSTALLED
    if not prepared.get("enabled", False):
        return {"enabled": False, "arm": prepared.get("arm")}
    if not prepared.get("prepared", False):
        raise RuntimeError("commit_v47_gather8 called with unprepared state")

    frozen_op_name = str(prepared["op_name"])
    frozen_op_fn = prepared["op_fn"]
    frozen_backend = str(prepared["backend"])

    ctx_cls = getattr(v25_module, "V25MoeSuperW19Context")
    orig_resolve = getattr(ctx_cls, "_v47_orig_resolve_g8_op", ctx_cls._resolve_g8_op)

    def _v47_resolve_g8_op(self, g2_mode: str):
        if _strict_env01("ENABLE_V47_GATHER8", "0"):
            return frozen_op_fn, True, frozen_backend
        return orig_resolve(self, g2_mode)

    ctx_cls._v47_orig_resolve_g8_op = orig_resolve
    ctx_cls._resolve_g8_op = _v47_resolve_g8_op
    ctx_cls._v47_g8_patched = True
    ctx_cls._v47_frozen_op = frozen_op_name

    if ctx is not None:
        ctx._g8_op = frozen_op_fn
        ctx._g8_is_cols = True
        ctx._g8_backend = frozen_backend

    _INSTALLED = True
    return {
        "enabled": True,
        "arm": prepared["arm"],
        "backend": frozen_backend,
        "startup_gate": prepared["startup_gate"],
    }


def install_v47_gather8_into_v25(
    v25_module: Any,
    *,
    arm: Optional[str] = None,
    so_path: Optional[str | Path] = None,
    run_startup_gate: bool = True,
    device: Any = None,
    vec_cores: int = 0,
    ctx: Any = None,
    ref_op_fn: Any = None,
) -> dict[str, Any]:
    """Convenience single-rank wrapper: prepare -> verify -> commit."""
    prep = prepare_v47_gather8(
        arm=arm,
        so_path=so_path,
        run_startup_gate=run_startup_gate,
        device=device,
        vec_cores=vec_cores,
        ref_op_fn=ref_op_fn,
    )
    if not prep.get("enabled", False):
        return {"enabled": False, "arm": prep["arm"]}
    return commit_v47_gather8(v25_module, prep, ctx=ctx)
