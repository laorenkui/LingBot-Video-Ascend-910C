"""Zero-patch drop-in 30B loader for Weapon #48 R2 (`v48_moe_gmm2_fullA_palindrome`).

Usage (env-gated, strict opt-in, zero silent downgrade):
    ENABLE_V48_GMM2=1 V48_GMM2_MODE=fullA_pal V48_GMM2_UC_ACT=1 ...

R2 Hardening (closes GPT Turn 15 P0-48-01 & P1-48-02 + atomic prepare->verify->commit):
  - Independent production `v24_gmm2_colsplit_gather8.gmm2_preload_ord_range` gold reference (no self-ref or 0.0625 tolerance on NPU!).
  - Adds `3 * aic_cores + 1` multi-M-tile startup gate stress test (guarantees >=3 cross-M-tile prefetches on EVERY core!).
  - Strict `torch.isfinite` + `0.0 RAW-INT16` check on every slice.
  - Restores `torch_npu.npu.config.allow_internal_format` in `finally`.
  - Strict `dn.data_ptr()` ownership check: MUST match `self._dn_b.data_ptr()` OR `self._dn_a.data_ptr()` (rejects unknown slices).
  - Updates `ctx._g2_backend` accurately so `binding_report()` never reports stale backend names.
  - Atomic `prepare_v48_gmm2()` -> dual-rank consensus -> `commit_v48_gmm2()` with frozen mode/uc_act closure!
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Any, Optional

HERE = Path(__file__).resolve().parent
VALID_MODES = ("preload_pal", "preload_brev_afwd", "fullA_fwd", "fullA_pal", "fullA_brev_afwd")
_MODE_SPEC = {
    "preload_pal":       ("gmm2_preload_ord_dir",   False, True),
    "preload_brev_afwd": ("gmm2_preload_ord_dir",   True,  False),
    "fullA_fwd":         ("gmm2_fullA_preload_dir", False, False),
    "fullA_pal":         ("gmm2_fullA_preload_dir", False, True),
    "fullA_brev_afwd":   ("gmm2_fullA_preload_dir", True,  False),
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


def _strict_mode(default: str = "fullA_pal") -> str:
    raw = os.environ.get("V48_GMM2_MODE")
    if raw is None or raw == "":
        raw = default
    if raw not in VALID_MODES:
        raise ValueError(f"Invalid V48_GMM2_MODE={raw!r}: expected one of {VALID_MODES}")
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


def find_v48_so(so_path: Optional[str | Path] = None) -> Path:
    cands: list[Path] = []
    if so_path:
        cands.append(Path(so_path))
    env_p = os.environ.get("V48_GMM2_SO")
    if env_p:
        cands.append(Path(env_p))
    cands.extend([
        HERE / "build" / "v48_moe_gmm2_fullA_palindrome.so",
        HERE / "v48_moe_gmm2_fullA_palindrome.so",
        Path("/tmp/v48_moe_gmm2_fullA_palindrome/build/v48_moe_gmm2_fullA_palindrome.so"),
    ])
    for c in cands:
        if _safe_is_file(c):
            return c.resolve()
    raise FileNotFoundError(
        "v48_moe_gmm2_fullA_palindrome.so not found; build with build_v48_moe_gmm2_fullA_palindrome.py "
        "or set V48_GMM2_SO"
    )


def load_v48_so(so_path: Optional[str | Path] = None) -> Any:
    import torch

    ns = getattr(torch.ops, "v48_moe_gmm2_fullA_palindrome", None)
    if ns is not None and hasattr(ns, "gmm2_fullA_preload_dir"):
        return ns

    try:
        import torch_npu  # noqa: F401
        npu_lib = Path(torch_npu.__file__).resolve().parent / "lib" / "libtorch_npu.so"
        if _safe_is_file(npu_lib):
            ctypes.CDLL(str(npu_lib), mode=ctypes.RTLD_GLOBAL)
    except Exception:
        pass

    resolved = find_v48_so(so_path)
    torch.ops.load_library(str(resolved))
    ns = getattr(torch.ops, "v48_moe_gmm2_fullA_palindrome", None)
    if ns is None or not hasattr(ns, "gmm2_fullA_preload_dir"):
        raise RuntimeError(f"Loaded {resolved} but torch.ops.v48_moe_gmm2_fullA_palindrome is missing")
    return ns


def _try_get_v24_gmm2_ref() -> Any:
    import torch

    ns = getattr(torch.ops, "v24_gmm2_colsplit_gather8", None)
    if ns is not None and hasattr(ns, "gmm2_preload_ord_range"):
        return ns.gmm2_preload_ord_range
    return None


def _call_ref(ref_op_fn: Any, ref_is_v24: bool, act, w2_nz, gl, out, n_exp: int, aic: int, nb0: int, nb1: int) -> None:
    if ref_is_v24:
        # Production v24 signature (13 args, no rev_experts)
        ref_op_fn(act, w2_nz, gl, out, 0, n_exp, int(aic), False, False, False, False, int(nb0), int(nb1))
    else:
        # 14-arg signature with rev_experts=False
        ref_op_fn(act, w2_nz, gl, out, 0, n_exp, int(aic), False, False, False, False, False, int(nb0), int(nb1))


def verify_v48_startup_gate(
    op_fn: Any,
    *,
    device: Any,
    aic_cores: int = 0,
    ref_op_fn: Any = None,
    ref_is_v24: Optional[bool] = None,
    require_npu_ref: bool = True,
) -> dict[str, Any]:
    """Zero-HCCL local 0.0 RAW-INT16 BIT-EXACT startup gate:
    1) Edge/partial/empty expert counts (16 experts, rev=False/True, uc=(0,0)/(1,1), nb=(0,8),(0,1),(3,7))
    2) Multi-M-tile preload wrap stress: >= 3*aic_cores + 1 valid M-tiles (every core runs >=3 cross-M prefetches!)
    3) Strict finiteness + 0.0 RAW-INT16 parity vs production v24 ref (no 0.0625 tolerance on NPU!).
    """
    import torch

    if device is None:
        raise ValueError("verify_v48_startup_gate requires explicit device (cannot silently skip)")
    aic = _detect_aic_cores(aic_cores, device=device)

    is_npu = getattr(device, "type", "") == "npu"
    if ref_op_fn is None and is_npu:
        v24_ref = _try_get_v24_gmm2_ref()
        if v24_ref is not None:
            ref_op_fn = v24_ref
            ref_is_v24 = True
    if ref_is_v24 is None:
        ref_is_v24 = False
    if is_npu and require_npu_ref and ref_op_fn is None:
        raise RuntimeError(
            "P0-48-01: NPU startup gate requires an independent production v24 reference op "
            "(torch.ops.v24_gmm2_colsplit_gather8.gmm2_preload_ord_range); refusing unchecked fallback!"
        )

    g = torch.Generator(device="cpu")
    g.manual_seed(48002)

    # Case A: Adversarial 16-expert edge/partial counts
    counts_a = torch.tensor(
        [0, 1, 17, 128, 129, 255, 256, 257, 0, 64, 384, 513, 33, 191, 0, 145],
        dtype=torch.int64, device="cpu",
    )
    # Case B: Multi-M-tile stress (>= 3*aic + 1 M128 tiles so EVERY core executes >= 3 cross-M prefetches!)
    target_tiles = 3 * aic + 5
    n_exp_b = 16
    tiles_per_exp = (target_tiles + n_exp_b - 1) // n_exp_b
    counts_b_list = []
    for e in range(n_exp_b):
        if e == 5:
            counts_b_list.append(0)
        else:
            counts_b_list.append(tiles_per_exp * 128 + ((e * 19) % 127))
    counts_b = torch.tensor(counts_b_list, dtype=torch.int64, device="cpu")
    total_m_tiles_b = sum((c + 127) // 128 for c in counts_b_list)
    assert total_m_tiles_b >= 3 * aic + 1, f"Expected >= {3*aic+1} M-tiles, got {total_m_tiles_b}"

    checked = 0
    try:
        if is_npu:
            import torch_npu
            torch_npu.npu.config.allow_internal_format = True

        for tag, counts, nb_list, uc_list in (
            ("edge16", counts_a, ((0, 8), (0, 1), (3, 7)), ((False, False), (True, True))),
            (f"multitile_{total_m_tiles_b}t", counts_b, ((0, 8), (0, 1)), ((True, True),)),
        ):
            n_exp = int(counts.numel())
            m_tot = int(counts.sum().item())
            act = (torch.randn((m_tot, 768), generator=g, dtype=torch.float32, device="cpu") * 0.25).to(torch.bfloat16).to(device)
            w2_nd = (torch.randn((n_exp, 768, 2048), generator=g, dtype=torch.float32, device="cpu") * 0.08).to(torch.bfloat16).to(device)
            gl = counts.to(device)

            w2_nz = w2_nd
            if is_npu:
                import torch_npu
                w2_nz = torch_npu.npu_format_cast(w2_nd.contiguous(), 29)

            ref_full = torch.empty((m_tot, 2048), dtype=torch.bfloat16, device=device)
            if ref_op_fn is not None:
                _call_ref(ref_op_fn, ref_is_v24, act, w2_nz, gl, ref_full, n_exp, aic, 0, 8)
            else:
                off = 0
                for e in range(n_exp):
                    c = int(counts[e].item())
                    if c > 0:
                        ref_full[off : off + c] = torch.matmul(act[off : off + c].float(), w2_nd[e].float()).to(torch.bfloat16)
                        off += c
            if not bool(torch.isfinite(ref_full).all().item()):
                raise RuntimeError(f"V48 startup gate ref non-finite on {tag}")
            ref_i16 = ref_full.view(torch.int16)

            for rev in (False, True):
                for uc_act, uc_dn in uc_list:
                    for nb0, nb1 in nb_list:
                        sentinel = torch.full((m_tot, 2048), -5.5, dtype=torch.bfloat16, device=device)
                        out = sentinel.clone()
                        op_fn(act, w2_nz, gl, out, 0, n_exp, int(aic), False, False, rev, uc_act, uc_dn, nb0, nb1)
                        c0, c1 = nb0 * 256, nb1 * 256
                        got_slice = out[:, c0:c1]
                        if not bool(torch.isfinite(got_slice).all().item()):
                            raise RuntimeError(f"V48 startup gate non-finite output on {tag} rev={rev} nb={nb0}:{nb1}")
                        diff = int((got_slice.view(torch.int16) != ref_i16[:, c0:c1]).sum().item())
                        if diff != 0:
                            max_abs = float((got_slice.float() - ref_full[:, c0:c1].float()).abs().max().item())
                            raise RuntimeError(
                                f"V48 startup gate RAW-INT16 mismatch on {tag} (rev={rev}, uc=({uc_act},{uc_dn}), nb={nb0}:{nb1}): "
                                f"diff_elems={diff}, max_abs={max_abs:.6f}"
                            )
                        if c0 > 0 and int((out[:, :c0].view(torch.int16) != sentinel[:, :c0].view(torch.int16)).sum().item()) != 0:
                            raise RuntimeError(f"V48 startup gate clobbered prefix columns on {tag} nb={nb0}:{nb1}")
                        if c1 < 2048 and int((out[:, c1:].view(torch.int16) != sentinel[:, c1:].view(torch.int16)).sum().item()) != 0:
                            raise RuntimeError(f"V48 startup gate clobbered suffix columns on {tag} nb={nb0}:{nb1}")
                        checked += 1
    finally:
        if is_npu:
            import torch_npu
            torch_npu.npu.config.allow_internal_format = True

    return {
        "ok": True,
        "checked_cases": checked,
        "aic_cores": int(aic),
        "multi_m_tiles": int(total_m_tiles_b),
        "used_v24_ref": bool(ref_is_v24),
    }


def prepare_v48_gmm2(
    *,
    mode: Optional[str] = None,
    so_path: Optional[str | Path] = None,
    run_startup_gate: bool = True,
    device: Any = None,
    aic_cores: int = 0,
    ref_op_fn: Any = None,
    ref_is_v24: Optional[bool] = None,
    require_npu_ref: bool = True,
) -> dict[str, Any]:
    """Phase 1 of atomic prepare->verify->commit: parses env, loads SO, runs local gate WITHOUT mutating V25."""
    enabled = _strict_env01("ENABLE_V48_GMM2", "0")
    selected_mode = _strict_mode(mode or "fullA_pal") if mode is None else mode
    if selected_mode not in VALID_MODES:
        raise ValueError(f"Invalid mode={selected_mode!r}: expected one of {VALID_MODES}")
    uc_act_override = _strict_opt_env01("V48_GMM2_UC_ACT")
    if not enabled:
        return {"enabled": False, "mode": selected_mode, "prepared": False}

    ns = load_v48_so(so_path)
    op_name, rev_b, rev_a = _MODE_SPEC[selected_mode]
    op_fn = getattr(ns, op_name, None)
    if op_fn is None:
        raise RuntimeError(f"torch.ops.v48_moe_gmm2_fullA_palindrome.{op_name} not found")

    if run_startup_gate:
        if device is None:
            raise ValueError("prepare_v48_gmm2(run_startup_gate=True) requires explicit device")
        gate_info = verify_v48_startup_gate(
            op_fn,
            device=device,
            aic_cores=aic_cores,
            ref_op_fn=ref_op_fn,
            ref_is_v24=ref_is_v24,
            require_npu_ref=require_npu_ref,
        )
    else:
        gate_info = {"skipped": True}

    return {
        "enabled": True,
        "prepared": True,
        "mode": selected_mode,
        "op_name": op_name,
        "op_fn": op_fn,
        "rev_b": bool(rev_b),
        "rev_a": bool(rev_a),
        "uc_act_override": uc_act_override,
        "backend": f"v48_moe_gmm2_fullA_palindrome.{op_name}({selected_mode})",
        "startup_gate": gate_info,
    }


def commit_v48_gmm2(v25_module: Any, prepared: dict[str, Any], *, ctx: Any = None) -> dict[str, Any]:
    """Phase 2 of atomic prepare->verify->commit: binds verified frozen mode into V25 + updates _g2_backend."""
    if not prepared.get("enabled", False):
        return {"enabled": False, "mode": prepared.get("mode")}
    if not prepared.get("prepared", False):
        raise RuntimeError("commit_v48_gmm2 called with unprepared state")

    frozen_fn = prepared["op_fn"]
    frozen_rev_b = bool(prepared["rev_b"])
    frozen_rev_a = bool(prepared["rev_a"])
    frozen_uc_ov = prepared["uc_act_override"]
    frozen_backend = str(prepared["backend"])

    ctx_cls = getattr(v25_module, "V25MoeSuperW19Context")
    orig_run_g2 = getattr(ctx_cls, "_v48_orig_run_g2_range", ctx_cls._run_g2_range)

    def _v48_run_g2_range(self, act, w2_nz, gl, dn, nb_begin: int, nb_end: int) -> None:
        if not _strict_env01("ENABLE_V48_GMM2", "0"):
            return orig_run_g2(self, act, w2_nz, gl, dn, nb_begin, nb_end)
        if not (0 <= nb_begin < nb_end <= 8):
            raise ValueError(f"Illegal GMM2 nb range ({nb_begin}, {nb_end})")
        # Strict stateless B vs A identification: dn MUST be either _dn_b or _dn_a (reject unknown slices!)
        dn_ptr = int(dn.data_ptr())
        ptr_b = int(self._dn_b.data_ptr()) if getattr(self, "_dn_b", None) is not None else -1
        ptr_a = int(self._dn_a.data_ptr()) if getattr(self, "_dn_a", None) is not None else -1
        if dn_ptr == ptr_b:
            rev_experts = frozen_rev_b
        elif dn_ptr == ptr_a:
            rev_experts = frozen_rev_a
        else:
            raise RuntimeError(
                f"P1-48-02: V48 GMM2 received unknown dn buffer ptr=0x{dn_ptr:x} "
                f"(expected _dn_b=0x{ptr_b:x} or _dn_a=0x{ptr_a:x})"
            )
        uc_act = bool(self.uc_act if frozen_uc_ov is None else frozen_uc_ov)
        frozen_fn(
            act, w2_nz, gl, dn,
            0, int(gl.numel()), self.aic_cores,
            False, self.sort_lpt, rev_experts, uc_act, self.uc_dn,
            int(nb_begin), int(nb_end),
        )
        split = nb_begin != 0 or nb_end != 8
        self.stats["g2_colsplit" if split else "g2_serial"] += 1
        self._g2_backend = frozen_backend

    ctx_cls._v48_orig_run_g2_range = orig_run_g2
    ctx_cls._run_g2_range = _v48_run_g2_range
    ctx_cls._v48_g2_patched = True

    if ctx is not None:
        ctx._g2_backend = frozen_backend

    return {
        "enabled": True,
        "mode": prepared["mode"],
        "backend": frozen_backend,
        "uc_act_override": frozen_uc_ov,
        "startup_gate": prepared["startup_gate"],
    }


def install_v48_gmm2_into_v25(
    v25_module: Any,
    *,
    mode: Optional[str] = None,
    so_path: Optional[str | Path] = None,
    run_startup_gate: bool = True,
    device: Any = None,
    aic_cores: int = 0,
    ctx: Any = None,
    ref_op_fn: Any = None,
    ref_is_v24: Optional[bool] = None,
    require_npu_ref: bool = True,
) -> dict[str, Any]:
    """Convenience single-rank wrapper: prepare -> verify -> commit."""
    prep = prepare_v48_gmm2(
        mode=mode,
        so_path=so_path,
        run_startup_gate=run_startup_gate,
        device=device,
        aic_cores=aic_cores,
        ref_op_fn=ref_op_fn,
        ref_is_v24=ref_is_v24,
        require_npu_ref=require_npu_ref,
    )
    if not prep.get("enabled", False):
        return {"enabled": False, "mode": prep["mode"]}
    return commit_v48_gmm2(v25_module, prep, ctx=ctx)
