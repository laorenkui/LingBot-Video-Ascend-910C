"""Zero-patch drop-in 30B loader for Weapon #49A (`v49a_moe_gmm1_palindrome`).

Usage (env-gated, strict opt-in, zero silent downgrade):
    ENABLE_V49A_GMM1=1 V49A_GMM1_MODE=pal_b ...

Modes (`V49A_GMM1_MODE`):
  - `pal_b`    : G1(A) forward 0->63 (preserves HCCL overlap!), G1(B) reverse 63->0 (hits 192 MiB hot W13[32..63]!)
  - `pal_a`    : G1(A) reverse 63->0, G1(B) forward 0->63
  - `both_fwd` : Diagnostic forward control (both 0->63)

Hardening:
  - Stateless strict A vs B check via `gl.data_ptr()` MUST match `self._gl_a.data_ptr()` or `self._gl_b.data_ptr()`.
  - Independent production `v24_gmm1_partial_a_l1.gmm1_idx_preload_ord` (or `v19_moe_index_gmm1`) gold ref + `>=3*aic+1`
    multi-M-tile stress + finiteness + `allow_internal_format` restore in `finally`.
  - Atomic `prepare_v49a_gmm1()` -> dual-rank consensus -> `commit_v49a_gmm1()` with frozen closure + `_g1_backend` sync!
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Any, Optional

HERE = Path(__file__).resolve().parent
VALID_MODES = ("pal_b", "pal_a", "both_fwd")
_MODE_SPEC = {
    "pal_b":    (False, True),
    "pal_a":    (True,  False),
    "both_fwd": (False, False),
}


def _strict_env01(name: str, default: str = "0") -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        raw = default
    if raw not in ("0", "1"):
        raise ValueError(f"Invalid {name}={raw!r}: expected strictly '0' or '1'")
    return raw == "1"


def _strict_opt_env01(name: str) -> Optional[bool]:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return None
    if raw not in ("0", "1"):
        raise ValueError(f"Invalid {name}={raw!r}: expected strictly '0' or '1'")
    return raw == "1"


def _strict_mode(default: str = "pal_b") -> str:
    raw = os.environ.get("V49A_GMM1_MODE")
    if raw is None or raw == "":
        raw = default
    if raw not in VALID_MODES:
        raise ValueError(f"Invalid V49A_GMM1_MODE={raw!r}: expected one of {VALID_MODES}")
    return raw


def _safe_is_file(p: Path) -> bool:
    try:
        return p.is_file()
    except OSError:
        return False


def _detect_aic_cores(explicit: int, device: Any = None) -> int:
    if explicit > 0:
        return int(explicit)
    for k in ("V19_MOE_AIC_CORES", "V18_MOE_AIC_CORES", "T15_AIC_CORES", "T14_AIC_CORES"):
        v = os.environ.get(k)
        if v and v.isdigit() and int(v) > 0:
            return min(48, int(v))
    try:
        import torch_npu
        idx = device.index if (device is not None and getattr(device, "index", None) is not None) else torch_npu.npu.current_device()
        props = torch_npu.npu.get_device_properties(idx)
        cc = getattr(props, "cube_core_num", 0) or getattr(props, "ai_core_num", 0)
        if cc in (20, 24):
            return int(cc)
    except Exception:
        pass
    return 20


def find_v49a_so(so_path: Optional[str | Path] = None) -> Path:
    cands: list[Path] = []
    if so_path:
        cands.append(Path(so_path))
    env_p = os.environ.get("V49A_GMM1_SO")
    if env_p:
        cands.append(Path(env_p))
    cands.extend([
        HERE / "build" / "v49a_moe_gmm1_palindrome.so",
        HERE / "v49a_moe_gmm1_palindrome.so",
        Path("/tmp/v49a_moe_gmm1_palindrome/build/v49a_moe_gmm1_palindrome.so"),
    ])
    for c in cands:
        if _safe_is_file(c):
            return c.resolve()
    raise FileNotFoundError("v49a_moe_gmm1_palindrome.so not found; set V49A_GMM1_SO")


def load_v49a_so(so_path: Optional[str | Path] = None) -> Any:
    import torch

    ns = getattr(torch.ops, "v49a_moe_gmm1_palindrome", None)
    if ns is not None and hasattr(ns, "gmm1_idx_preload_ord_dir"):
        return ns
    try:
        import torch_npu  # noqa: F401
        npu_lib = Path(torch_npu.__file__).resolve().parent / "lib" / "libtorch_npu.so"
        if _safe_is_file(npu_lib):
            ctypes.CDLL(str(npu_lib), mode=ctypes.RTLD_GLOBAL)
    except Exception:
        pass
    resolved = find_v49a_so(so_path)
    torch.ops.load_library(str(resolved))
    ns = getattr(torch.ops, "v49a_moe_gmm1_palindrome", None)
    if ns is None or not hasattr(ns, "gmm1_idx_preload_ord_dir"):
        raise RuntimeError(f"Loaded {resolved} but torch.ops.v49a_moe_gmm1_palindrome is missing")
    return ns


def _try_get_prod_gmm1_ref() -> Any:
    import torch

    for ns_name in ("v24_gmm1_partial_a_l1", "v19_moe_index_gmm1"):
        ns = getattr(torch.ops, ns_name, None)
        if ns is not None and hasattr(ns, "gmm1_idx_preload_ord"):
            return ns.gmm1_idx_preload_ord
    return None


def verify_v49a_startup_gate(
    op_fn: Any,
    *,
    device: Any,
    aic_cores: int = 0,
    ref_op_fn: Any = None,
    require_npu_ref: bool = True,
) -> dict[str, Any]:
    """Zero-HCCL local 0.0 RAW-INT16 startup gate (rev=False/True, reset_act_off=0/1, >=3*aic+1 M-tiles)."""
    import torch
    import torch.nn.functional as F

    if device is None:
        raise ValueError("verify_v49a_startup_gate requires explicit device")
    aic = _detect_aic_cores(aic_cores, device=device)
    is_npu = getattr(device, "type", "") == "npu"

    if ref_op_fn is None and is_npu:
        ref_op_fn = _try_get_prod_gmm1_ref()
    if is_npu and require_npu_ref and ref_op_fn is None:
        raise RuntimeError(
            "V49A NPU startup gate requires independent production gmm1_idx_preload_ord reference!"
        )

    g = torch.Generator(device="cpu")
    g.manual_seed(49001)
    n_exp = 16
    target_tiles = 3 * aic + 5
    tiles_per_exp = max(1, (target_tiles + n_exp - 1) // n_exp)
    counts_list = [0 if e in (0, 7) else (tiles_per_exp * 128 + ((e * 17) % 127)) for e in range(n_exp)]
    counts = torch.tensor(counts_list, dtype=torch.int64, device="cpu")
    m_tot = int(counts.sum().item())
    n_tok = max(128, (m_tot + 7) // 8 + 16)
    total_m_tiles = sum((c + 127) // 128 for c in counts_list)
    assert total_m_tiles >= 3 * aic + 1

    x_tok = (torch.randn((n_tok, 2048), generator=g, dtype=torch.float32, device="cpu") * 0.2).to(torch.bfloat16).to(device)
    src_tok = torch.randint(0, n_tok, (n_tok * 8 + 72,), generator=g, dtype=torch.int32, device="cpu").to(device)
    w13_nd = (torch.randn((n_exp, 2048, 1536), generator=g, dtype=torch.float32, device="cpu") * 0.05).to(torch.bfloat16).to(device)
    gl = counts.to(device)
    ws = torch.empty((aic * 1572864,), dtype=torch.uint8, device=device)

    old_fmt = None
    if is_npu:
        import torch_npu
        # torch_npu 2.10 allow_internal_format is write-only; default True matches DiT runtime state.
        old_fmt = getattr(torch_npu.npu.config, "allow_internal_format", True)

    checked = 0
    try:
        if is_npu:
            import torch_npu
            torch_npu.npu.config.allow_internal_format = True
            w13_nz = torch_npu.npu_format_cast(w13_nd.contiguous(), 29)
        else:
            w13_nz = w13_nd

        act_ref = torch.empty((n_tok * 8, 768), dtype=torch.bfloat16, device=device)
        if ref_op_fn is not None:
            ref_op_fn(x_tok, src_tok, w13_nz, gl, ws, act_ref, 0, n_exp, int(aic), False, False, False)
        else:
            off = 0
            for e in range(n_exp):
                c = int(counts[e].item())
                if c > 0:
                    idx_e = src_tok[off : off + c].long()
                    mm = torch.matmul(x_tok[idx_e].float(), w13_nd[e].float())
                    act_ref[off : off + c] = (F.silu(mm[:, :768]) * mm[:, 768:]).to(torch.bfloat16)
                    off += c
        if not bool(torch.isfinite(act_ref[:m_tot]).all().item()):
            raise RuntimeError("V49A startup gate ref non-finite")
        ref_i16 = act_ref[:m_tot].view(torch.int16)

        for rev in (False, True):
            for uc_x, uc_a in ((False, False), (False, True)):
                act_got = torch.full((n_tok * 8, 768), -3.5, dtype=torch.bfloat16, device=device)
                op_fn(x_tok, src_tok, w13_nz, gl, ws, act_got, 0, n_exp, int(aic), False, rev, uc_x, uc_a)
                got_slice = act_got[:m_tot]
                if not bool(torch.isfinite(got_slice).all().item()):
                    raise RuntimeError(f"V49A startup gate non-finite (rev={rev}, uc=({uc_x},{uc_a}))")
                diff = int((got_slice.view(torch.int16) != ref_i16).sum().item())
                if diff != 0:
                    raise RuntimeError(f"V49A startup gate RAW-INT16 mismatch (rev={rev}, uc=({uc_x},{uc_a})): {diff} elems")
                checked += 1

        # Sub-range reset_act_off=True + rev=True check (proves start_row_off fix!)
        e0, e1 = 3, 12
        r0 = int(counts[:e0].sum().item())
        r1 = int(counts[:e1].sum().item())
        act_sub = torch.full((r1 - r0 + 16, 768), -2.25, dtype=torch.bfloat16, device=device)
        op_fn(x_tok, src_tok, w13_nz, gl, ws, act_sub, e0, e1, int(aic), True, True, False, False)
        diff_sub = int((act_sub[: r1 - r0].view(torch.int16) != ref_i16[r0:r1]).sum().item())
        if diff_sub != 0:
            raise RuntimeError(f"V49A startup gate subrange reset_act_off+rev mismatch: {diff_sub} elems")
        checked += 1
    finally:
        if is_npu and old_fmt is not None:
            import torch_npu
            torch_npu.npu.config.allow_internal_format = old_fmt

    return {
        "ok": True,
        "checked_cases": checked,
        "aic_cores": int(aic),
        "multi_m_tiles": int(total_m_tiles),
        "used_prod_ref": ref_op_fn is not None,
    }


def prepare_v49a_gmm1(
    *,
    mode: Optional[str] = None,
    so_path: Optional[str | Path] = None,
    run_startup_gate: bool = True,
    device: Any = None,
    aic_cores: int = 0,
    ref_op_fn: Any = None,
    require_npu_ref: bool = True,
) -> dict[str, Any]:
    """Phase 1 of atomic prepare->verify->commit without mutating V25."""
    enabled = _strict_env01("ENABLE_V49A_GMM1", "0")
    selected_mode = _strict_mode(mode or "pal_b") if mode is None else mode
    if selected_mode not in VALID_MODES:
        raise ValueError(f"Invalid mode={selected_mode!r}: expected one of {VALID_MODES}")
    uc_act_ov = _strict_opt_env01("V49A_GMM1_UC_ACT")
    if not enabled:
        return {"enabled": False, "mode": selected_mode, "prepared": False}

    ns = load_v49a_so(so_path)
    op_fn = getattr(ns, "gmm1_idx_preload_ord_dir", None)
    if op_fn is None:
        raise RuntimeError("torch.ops.v49a_moe_gmm1_palindrome.gmm1_idx_preload_ord_dir not found")

    if run_startup_gate:
        if device is None:
            raise ValueError("prepare_v49a_gmm1(run_startup_gate=True) requires explicit device")
        gate_info = verify_v49a_startup_gate(
            op_fn, device=device, aic_cores=aic_cores, ref_op_fn=ref_op_fn, require_npu_ref=require_npu_ref
        )
    else:
        gate_info = {"skipped": True}

    rev_a, rev_b = _MODE_SPEC[selected_mode]
    return {
        "enabled": True,
        "prepared": True,
        "mode": selected_mode,
        "op_fn": op_fn,
        "rev_a": bool(rev_a),
        "rev_b": bool(rev_b),
        "uc_act_override": uc_act_ov,
        "backend": f"v49a_moe_gmm1_palindrome.gmm1_idx_preload_ord_dir({selected_mode})",
        "startup_gate": gate_info,
    }


def commit_v49a_gmm1(v25_module: Any, prepared: dict[str, Any], *, ctx: Any = None) -> dict[str, Any]:
    """Phase 2 of atomic prepare->verify->commit: patches V25 `_run_g1_sep` with frozen mode."""
    if not prepared.get("enabled", False):
        return {"enabled": False, "mode": prepared.get("mode")}
    if not prepared.get("prepared", False):
        raise RuntimeError("commit_v49a_gmm1 called with unprepared state")

    frozen_fn = prepared["op_fn"]
    frozen_rev_a = bool(prepared["rev_a"])
    frozen_rev_b = bool(prepared["rev_b"])
    frozen_uc_ov = prepared["uc_act_override"]
    frozen_backend = str(prepared["backend"])

    ctx_cls = getattr(v25_module, "V25MoeSuperW19Context")
    orig_run_g1 = getattr(ctx_cls, "_v49a_orig_run_g1_sep", ctx_cls._run_g1_sep)

    def _v49a_run_g1_sep(self, x_tok, src_tok, w13_nz, gl, act_out) -> None:
        if not _strict_env01("ENABLE_V49A_GMM1", "0"):
            return orig_run_g1(self, x_tok, src_tok, w13_nz, gl, act_out)
        gl_ptr = int(gl.data_ptr())
        ptr_a = int(self._gl_a.data_ptr()) if getattr(self, "_gl_a", None) is not None else -1
        ptr_b = int(self._gl_b.data_ptr()) if getattr(self, "_gl_b", None) is not None else -1
        if gl_ptr == ptr_a:
            rev_experts = frozen_rev_a
        elif gl_ptr == ptr_b:
            rev_experts = frozen_rev_b
        else:
            raise RuntimeError(
                f"V49A GMM1 received unknown gl buffer ptr=0x{gl_ptr:x} (expected _gl_a=0x{ptr_a:x} or _gl_b=0x{ptr_b:x})"
            )
        uc_act = bool(self.uc_act if frozen_uc_ov is None else frozen_uc_ov)
        frozen_fn(
            x_tok, src_tok, w13_nz, gl, self.ws, act_out,
            0, int(gl.numel()), self.aic_cores, False, rev_experts, self.uc_x_tok, uc_act,
        )
        self.stats["g1_sep_v16"] += 1
        self._g1_backend = frozen_backend

    ctx_cls._v49a_orig_run_g1_sep = orig_run_g1
    ctx_cls._run_g1_sep = _v49a_run_g1_sep
    ctx_cls._v49a_g1_patched = True

    if ctx is not None:
        ctx._g1_backend = frozen_backend

    return {
        "enabled": True,
        "mode": prepared["mode"],
        "backend": frozen_backend,
        "uc_act_override": frozen_uc_ov,
        "startup_gate": prepared["startup_gate"],
    }
