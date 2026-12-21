"""Weapon `#94A-R2`: Hardware L2-Coherence Fixed Drop-in Loader for `v94_moe_ultra_trinity.so` (ZERO C++ Recompile!).

Root Cause Fixed (Wave 91A Hardware L2 Stale-Read Bug):
  - `v94_moe_30b_loader.py` L164 passed `uc_act=True` to `sh_gu_swiglu`, writing `sh_act` (37.8 MiB) via UC
    (bypassing L2 cache) into the reused `sh_act_cache[n_tok]` buffer across all 48 layers.
  - Meanwhile, `#86 ShDn+Post2` (`v86_dense_host.cpp:334`) ALWAYS reads `sh_act` through CACHED L2!
    On Layers 1..47, `#86 ShDn+Post2` silently read stale Layer `L-1` L2 cache lines!
  - `w90a_v94_and_bf16_abba.log:37-39` already proved `V94A_sh_gu_swiglu_uc0 = 0.6279 ms/L` vs
    `F.linear + npu_swiglu = 0.7892 ms/L` (`+61.9 ms/vid` identical to `uc1 = 0.6274 ms/L`!), ZERO C++ recompile,
    eliminates `151.2 MiB/L (58.1 GB/vid)` HBM traffic, and leaves `sh_act` warm in L2 for `#86 ShDn+Post2`!

Hardening in R2:
  1. `V94_SH_UC_ACT` defaults to `"0"` (`uc_act=False`, strict L2 coherence with `#86 ShDn+Post2`!).
  2. `V94_SH_UC_X` defaults to `"0"` (`uc_x=False`, reads warm L2 `ffn_in_local`).
  3. Startup **4-iteration reused-buffer parity gate** (`run_v94a_reused_buf_parity_gate`): writes 4 distinct
     random inputs into the EXACT SAME `sh_act` buffer and verifies `cos >= 0.9999` + finite on EVERY iteration
     (would immediately catch any L2 stale-read hazard before serving a single video!).
  4. Zero bare `assert` statements (safe under `python -O`).
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def _env01(name: str, default: str = "0") -> bool:
    raw = os.environ.get(name, default).strip()
    if raw == "":
        raw = default
    _require(raw in ("0", "1"), f"Invalid {name}={raw!r}: expected '0' or '1'")
    return raw == "1"


def load_v94_so(so_path: Optional[str | Path] = None) -> Any:
    ns = getattr(torch.ops, "v94_moe_ultra_trinity", None)
    if ns is not None and hasattr(ns, "sh_gu_swiglu"):
        return ns
    try:
        import torch_npu
        npu_lib = Path(torch_npu.__file__).resolve().parent / "lib" / "libtorch_npu.so"
        if npu_lib.is_file():
            ctypes.CDLL(str(npu_lib), mode=ctypes.RTLD_GLOBAL)
    except Exception:
        pass
    cands: list[Path] = []
    if so_path is not None:
        cands.append(Path(so_path))
    env_p = os.environ.get("V94_MOE_SO", "").strip()
    if env_p:
        cands.append(Path(env_p))
    cands.extend([
        HERE / "native" / "v94_moe_ultra_trinity.so",
        HERE / "build" / "v94_moe_ultra_trinity.so",
        HERE / "v94_moe_ultra_trinity.so",
        Path("/mnt/workspace/lingbot_video_comp/v24_champ/LingBot-Video/src/native/v94_moe_ultra_trinity.so"),
        Path("/mnt/workspace/lingbot_video_comp/v23_champ/LingBot-Video/src/native/v94_moe_ultra_trinity.so"),
        Path("/mnt/workspace/lingbot_video_comp/v22_champ/LingBot-Video/src/native/v94_moe_ultra_trinity.so"),
        Path("/tmp/v94_moe_ultra_trinity/build/v94_moe_ultra_trinity.so"),
    ])
    for c in cands:
        if c.is_file():
            torch.ops.load_library(str(c.resolve()))
            ns = getattr(torch.ops, "v94_moe_ultra_trinity", None)
            if ns is not None and hasattr(ns, "sh_gu_swiglu"):
                return ns
    raise FileNotFoundError(
        "v94_moe_ultra_trinity.so not found; build with build_v94_moe_ultra_trinity.py or set V94_MOE_SO"
    )


def ensure_shared_w_gu_nz(transformer: Any) -> int:
    """Offline-convert each block's `shared_experts._ascend_w_gu` [1536, 2048] -> [2048, 1536] FRACTAL_NZ (29).
    Zero weight-value changes (pure memory layout permutation)."""
    import torch_npu

    converted = 0
    old_fmt = getattr(torch_npu.npu.config, "allow_internal_format", True)
    torch_npu.npu.config.allow_internal_format = True
    try:
        for blk in getattr(transformer, "blocks", ()):
            ffn = getattr(blk, "ffn", None)
            sh = getattr(ffn, "shared_experts", None) if ffn is not None else None
            if sh is None or not hasattr(sh, "_ascend_w_gu"):
                continue
            if not hasattr(sh, "_v94_w_gu_t_nz"):
                w = sh._ascend_w_gu
                sh._v94_w_gu_t_nz = torch_npu.npu_format_cast(w.t().contiguous(), 29)
                converted += 1
    finally:
        torch_npu.npu.config.allow_internal_format = old_fmt
    return converted


def _find_first_shared_weights(transformer: Any) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    for blk in getattr(transformer, "blocks", ()):
        ffn = getattr(blk, "ffn", None)
        sh = getattr(ffn, "shared_experts", None) if ffn is not None else None
        if sh is not None and hasattr(sh, "_ascend_w_gu") and hasattr(sh, "_v94_w_gu_t_nz"):
            return sh._ascend_w_gu, sh._v94_w_gu_t_nz
    return None, None


def run_v94a_reused_buf_parity_gate(
    *,
    op_sh: Any,
    w_gu_raw: torch.Tensor,
    w_gu_t_nz: torch.Tensor,
    sh_ws: torch.Tensor,
    device: torch.device,
    aic_cores: int,
    uc_x: bool = False,
    uc_act: bool = False,
    n_iters: int = 4,
    n_tok: int = 256,
    min_cos: float = 0.9999,
) -> float:
    """4-iteration reused-buffer L2-coherence & FP32-SwiGLU parity gate.

    Writes 4 distinct random inputs into the EXACT SAME `out_reuse` buffer and reads it back via cached
    L2 memory (matching `#86 ShDn+Post2` consumer). Any UC/L2 stale-cache bug immediately fails iter >= 1!
    """
    out_reuse = torch.empty((int(n_tok), 768), device=device, dtype=torch.bfloat16)
    out_reuse.view(torch.int16).fill_(0x5A5A)
    w_f32 = w_gu_raw.float()  # [1536, 2048]
    min_seen_cos = 1.0
    gen = torch.Generator(device="cpu").manual_seed(20260942)
    for it in range(int(n_iters)):
        # Distinct mean & scale per iteration so reading stale iter-(it-1) cache lines destroys cosine!
        x_cpu = (torch.randn((int(n_tok), 2048), generator=gen, dtype=torch.float32) * (0.25 + 0.1 * it) + (0.3 * ((-1) ** it)))
        x = x_cpu.to(device=device, dtype=torch.bfloat16).contiguous()
        op_sh(x, w_gu_t_nz, sh_ws, out_reuse, int(aic_cores), bool(uc_x), bool(uc_act))
        if device.type == "npu" and hasattr(torch, "npu"):
            torch.npu.synchronize()
        # Cached read + matmul-like reduction (simulates #86 ShDn+Post2 cached reader!)
        got_f32 = out_reuse.float()
        _require(bool(torch.isfinite(got_f32).all().item()), f"v94A-R2 parity gate non-finite at iter={it}")
        gu_ref = F.linear(x.float(), w_f32)
        ref_f32 = F.silu(gu_ref[:, :768]) * gu_ref[:, 768:]
        cos = float(F.cosine_similarity(got_f32.reshape(-1), ref_f32.reshape(-1), dim=0).item())
        min_seen_cos = min(min_seen_cos, cos)
        _require(
            cos >= float(min_cos),
            f"v94A-R2 reused-buffer coherence gate FAILED at iter={it}: cos={cos:.6f} < {min_cos} (uc_x={uc_x}, uc_act={uc_act})",
        )
    return min_seen_cos


def install_v94_into_v25(
    v25_ctx: Any,
    transformer: Any,
    *,
    so_path: Optional[str | Path] = None,
    enable_sh_gu: Optional[bool] = None,
    enable_gmm2: Optional[bool] = None,
    enable_gmm1: Optional[bool] = None,
    gmm1_arm: Optional[str] = None,
    run_parity_gate: Optional[bool] = None,
) -> dict[str, Any]:
    """Install requested `#94-MoE Ultra-Trinity` upgrades cleanly into a live `V25MoeSuperW19Context`."""
    do_sh = _env01("ENABLE_V94_SH_GU", "0") if enable_sh_gu is None else bool(enable_sh_gu)
    do_g2 = _env01("ENABLE_V94_GMM2", "0") if enable_gmm2 is None else bool(enable_gmm2)
    do_g1 = _env01("ENABLE_V94_GMM1", "0") if enable_gmm1 is None else bool(enable_gmm1)
    if not (do_sh or do_g2 or do_g1):
        return {"enabled": False}

    ns = load_v94_so(so_path)
    report: dict[str, Any] = {"enabled": True, "sh_gu": False, "gmm2": False, "gmm1": False}

    if do_g1:
        arm = (gmm1_arm or os.environ.get("V94_GMM1_ARM", "3slot_b8")).strip()
        _require(arm in ("3slot_b8", "3slot_b8_tailpair"), f"Invalid V94_GMM1_ARM={arm!r}")
        need_ws = int(ns.g1_workspace_bytes(int(v25_ctx.aic_cores)))
        if int(v25_ctx.ws.numel()) < need_ws:
            v25_ctx.ws = torch.empty((need_ws,), device=v25_ctx.device, dtype=torch.uint8)
            v25_ctx.ws_bytes = need_ws
        op_g1 = ns.gmm1_dualsrc_3slot_b8 if arm == "3slot_b8" else ns.gmm1_dualsrc_3slot_b8_tailpair
        v25_ctx._g1_op = op_g1
        v25_ctx._g1_backend = f"v94_moe_ultra_trinity.gmm1_dualsrc_{arm}"
        report["gmm1"] = arm

    if do_g2:
        op_g2 = ns.gmm2_fullA_tailn_dir
        uc_act_ov = _env01("V48_GMM2_UC_ACT", "1")
        orig_g2_range = v25_ctx._run_g2_range

        def _v94_run_g2_range(act: torch.Tensor, w2_nz: torch.Tensor, gl: torch.Tensor, dn: torch.Tensor, nb_begin: int, nb_end: int) -> None:
            is_b = (v25_ctx._dn_b is not None and dn.data_ptr() == v25_ctx._dn_b.data_ptr())
            is_a = (v25_ctx._dn_a is not None and dn.data_ptr() == v25_ctx._dn_a.data_ptr())
            if not (is_b or is_a):
                return orig_g2_range(act, w2_nz, gl, dn, nb_begin, nb_end)
            rev = is_a  # fullA_pal: B forward (0..63), A reverse (63..0)
            op_g2(
                act, w2_nz, gl, dn,
                0, int(gl.numel()), int(v25_ctx.aic_cores),
                False, bool(v25_ctx.sort_lpt), bool(rev),
                bool(uc_act_ov), bool(v25_ctx.uc_dn),
                int(nb_begin), int(nb_end),
            )
            v25_ctx.stats["g2_colsplit" if (nb_begin != 0 or nb_end != 8) else "g2_serial"] += 1

        v25_ctx._run_g2_range = _v94_run_g2_range
        v25_ctx._g2_backend = "v94_moe_ultra_trinity.gmm2_fullA_tailn_dir(fullA_pal)"
        report["gmm2"] = "tailn_pal"

    if do_sh:
        # CRITICAL R2 FIX: default uc_act=False (cached L2) so #86 ShDn+Post2 NEVER reads stale Layer L-1 lines!
        sh_uc_x = _env01("V94_SH_UC_X", "0")
        sh_uc_act = _env01("V94_SH_UC_ACT", "0")
        do_gate = _env01("V94_SH_PARITY_GATE", "1") if run_parity_gate is None else bool(run_parity_gate)

        n_conv = ensure_shared_w_gu_nz(transformer)
        sh_ws_bytes = int(ns.sh_workspace_bytes(int(v25_ctx.aic_cores)))
        sh_ws = torch.empty((sh_ws_bytes,), device=v25_ctx.device, dtype=torch.uint8)
        op_sh = ns.sh_gu_swiglu
        aic = int(v25_ctx.aic_cores)

        gate_cos = None
        if do_gate:
            w_raw, w_nz = _find_first_shared_weights(transformer)
            _require(w_raw is not None and w_nz is not None, "v94A-R2: no shared_experts._v94_w_gu_t_nz found")
            gate_cos = run_v94a_reused_buf_parity_gate(
                op_sh=op_sh,
                w_gu_raw=w_raw,
                w_gu_t_nz=w_nz,
                sh_ws=sh_ws,
                device=v25_ctx.device,
                aic_cores=aic,
                uc_x=sh_uc_x,
                uc_act=sh_uc_act,
                n_iters=4,
            )

        sh_act_cache: dict[int, torch.Tensor] = {}
        pre_activated_ptrs: set[int] = set()
        rt = v25_ctx._rt
        orig_linear_sh = rt.linear_sh
        orig_swiglu = rt.swiglu

        def _v94_linear_sh(x: torch.Tensor, owner: Any, attr_w: str, attr_wt: str, use_mm_nd: bool, *, tag: str = "") -> torch.Tensor:
            if tag == "sh_gu" and hasattr(owner, "_v94_w_gu_t_nz"):
                n_tok = int(x.shape[0])
                out = sh_act_cache.get(n_tok)
                if out is None or out.device != x.device:
                    out = torch.empty((n_tok, 768), device=x.device, dtype=torch.bfloat16)
                    sh_act_cache[n_tok] = out
                    pre_activated_ptrs.add(int(out.data_ptr()))
                op_sh(x, owner._v94_w_gu_t_nz, sh_ws, out, aic, sh_uc_x, sh_uc_act)
                return out
            return orig_linear_sh(x, owner, attr_w, attr_wt, use_mm_nd, tag=tag)

        def _v94_swiglu(x: torch.Tensor) -> torch.Tensor:
            if int(x.data_ptr()) in pre_activated_ptrs and x.ndim == 2 and int(x.shape[1]) == 768:
                return x
            return orig_swiglu(x)

        rt.linear_sh = _v94_linear_sh
        rt.swiglu = _v94_swiglu
        orig_clear = getattr(v25_ctx, "clear_transient_bufs", None)
        if callable(orig_clear):
            def _v94_clear() -> None:
                sh_act_cache.clear()
                pre_activated_ptrs.clear()
                orig_clear()
            v25_ctx.clear_transient_bufs = _v94_clear
        cos_str = f",gate_cos={gate_cos:.6f}" if gate_cos is not None else ""
        report["sh_gu"] = f"r2_fused_nz(converted={n_conv},ws={sh_ws_bytes>>20}MiB,uc_x={int(sh_uc_x)},uc_act={int(sh_uc_act)}{cos_str})"

    return report
