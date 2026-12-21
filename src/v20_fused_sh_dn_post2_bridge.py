"""Drop-in Bridge Upgrade for `v20_fused_sh_dn_post2_v2.so` (backward-compatible with v1 `.so`!).

Upgrades `src/v20_fused_sh_dn_post2_bridge.py` in-place with ZERO engine re-patching required:
  - Auto-loads `v20_fused_sh_dn_post2_v2.so` (`kChunk=4` split-lifecycle AIV + immediate `out_x` MTE3
    + `FullLoadA` Cube + `uc_inputs=1` on dead `sub1/sub2/x_local` reads), falling back to v1 if needed.
  - 100% compatible with `apply_v20_sh_dn_post2_30b_patch.py` AND `v20_moe_1mb_w19_bridge.py` (`run_pipelined_post2`)!

Live toggles:
  - `ENABLE_V20_SHDN_POST2=1|0`
  - `V20_SHDN_V2_SO=/path/to/v20_fused_sh_dn_post2_v2.so`
  - `V20_SHDN_VARIANT=nz_fla|nz_po|cm_po` (default `nz_po`; test `nz_fla` in ABBA!)
  - `V20_SHDN_UC_IN=1|0`                  (default `1`: bypass L2 on dead 302.4 MiB sub1+sub2+x_local reads!)
  - `V20_SHDN_UC_X_DST2=1|0`              (default `1`: keep next attn_in_local L2-hot!)
  - `V20_SHDN_UC_IN_BUF=0|1`              (default `0`: keep next attn_in_local L2-hot!)
  - `V20_SHDN_MODE=nz|cm`                 (legacy alias respected if V20_SHDN_VARIANT unset)
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional

import torch
import torch_npu


def _detect_aic_cores(explicit: int = 0) -> int:
    hw_aic = 0
    try:
        props = torch.npu.get_device_properties(torch.npu.current_device())
        for attr, factor in (("cube_core_num", 1), ("ai_core_num", 1), ("vector_core_num", 2)):
            v = getattr(props, attr, 0)
            if isinstance(v, int) and v in (20 * factor, 24 * factor):
                hw_aic = v // factor
                break
    except Exception:
        pass
    req = explicit if explicit in (20, 24) else 0
    if req == 0:
        for k in ("V20_SHDN_AIC_CORES", "V19_MOE_AIC_CORES", "V18_MOE_AIC_CORES", "T15_AIC_CORES"):
            v = os.environ.get(k, "")
            if v.isdigit() and int(v) in (20, 24):
                req = int(v)
                break
    if req > 0:
        return min(req, hw_aic) if hw_aic > 0 else req
    return hw_aic if hw_aic > 0 else 20


def _as_f32_2048(t: torch.Tensor) -> torch.Tensor:
    if t.dtype == torch.float32 and t.is_contiguous() and t.dim() == 1 and t.numel() == 2048:
        return t
    return t.float().reshape(-1).contiguous()


class V20FusedShDnPost2Context:
    """Drop-in fused sh_dn + Post2 v2 (kChunk=4 + FullLoadA + uc_inputs) context for DualDieLingBotEngine."""

    def __init__(
        self,
        device: torch.device,
        aic_cores: int,
        *,
        mode: Optional[str] = None,
        variant: Optional[str] = None,
        uc_inputs: Optional[bool] = None,
        uc_x_dst2: Optional[bool] = None,
        uc_in_buf: Optional[bool] = None,
        shared_ws: Optional[torch.Tensor] = None,
        use_v2: Optional[bool] = None,
    ) -> None:
        self.device = device
        self.aic_cores = int(aic_cores)
        self.use_v2: bool = bool(use_v2) if use_v2 is not None else self.has_v2()

        self.mode: str = (mode if mode is not None else os.environ.get("V20_SHDN_MODE", "nz")).strip().lower()
        if self.mode not in ("nz", "cm"):
            self.mode = "nz"

        default_var = "cm_po" if self.mode == "cm" else "nz_po"
        self.variant: str = (
            variant if variant is not None else os.environ.get("V20_SHDN_VARIANT", default_var)
        ).strip().lower()
        if self.variant not in ("nz_po", "nz_fla", "cm_po"):
            self.variant = default_var

        self.uc_inputs: bool = bool(uc_inputs) if uc_inputs is not None else os.environ.get("V20_SHDN_UC_IN", "1") == "1"
        self.uc_x_dst2: bool = bool(uc_x_dst2) if uc_x_dst2 is not None else os.environ.get("V20_SHDN_UC_X_DST2", "1") == "1"
        self.uc_in_buf: bool = bool(uc_in_buf) if uc_in_buf is not None else os.environ.get("V20_SHDN_UC_IN_BUF", "0") == "1"

        if self.use_v2 and self.has_v2():
            self.ws_bytes = int(torch.ops.v20_fused_sh_dn_post2_v2.workspace_bytes(self.aic_cores))
        else:
            self.ws_bytes = int(torch.ops.v20_fused_sh_dn_post2.workspace_bytes(self.aic_cores))

        if shared_ws is not None and shared_ws.device == device and shared_ws.dtype == torch.uint8 and shared_ws.numel() >= self.ws_bytes:
            self.ws = shared_ws
        else:
            self.ws = torch.empty((self.ws_bytes,), device=device, dtype=torch.uint8)
        self.calls: int = 0

    @staticmethod
    def has_v2() -> bool:
        return (
            hasattr(torch.ops, "v20_fused_sh_dn_post2_v2")
            and hasattr(torch.ops.v20_fused_sh_dn_post2_v2, "run_nz_po")
        )

    @staticmethod
    def has_v1() -> bool:
        return (
            hasattr(torch.ops, "v20_fused_sh_dn_post2")
            and hasattr(torch.ops.v20_fused_sh_dn_post2, "run_nz")
        )

    @classmethod
    def create(
        cls,
        device: torch.device,
        *,
        so_path: str | Path,
        aic_cores: int = 0,
        mode: Optional[str] = None,
        variant: Optional[str] = None,
        uc_inputs: Optional[bool] = None,
        uc_x_dst2: Optional[bool] = None,
        uc_in_buf: Optional[bool] = None,
        shared_ws: Optional[torch.Tensor] = None,
    ) -> "V20FusedShDnPost2Context":
        npu_lib = Path(torch_npu.__file__).resolve().parent / "lib" / "libtorch_npu.so"
        if npu_lib.is_file():
            ctypes.CDLL(str(npu_lib), mode=ctypes.RTLD_GLOBAL)

        # Auto-discover v2 first (explicit V20_SHDN_V2_SO -> so_path if v2 -> native/ -> /tmp/)
        if not cls.has_v2():
            v2_cands: list[Path] = []
            env_v2 = os.environ.get("V20_SHDN_V2_SO", "").strip()
            if env_v2:
                v2_cands.append(Path(env_v2))
            p_in = Path(so_path)
            if "v2" in p_in.name and p_in.is_file():
                v2_cands.append(p_in)
            v2_cands.extend([
                Path(__file__).resolve().parent / "native" / "v20_fused_sh_dn_post2_v2.so",
                p_in.resolve().parent / "v20_fused_sh_dn_post2_v2.so",
                Path("/tmp/v20_fused_sh_dn_post2_v2/build/v20_fused_sh_dn_post2_v2.so"),
            ])
            for c in v2_cands:
                if c.is_file():
                    try:
                        torch.ops.load_library(str(c))
                        if cls.has_v2():
                            break
                    except Exception:
                        pass

        # Load provided so_path (may be v1 or v2)
        if not cls.has_v2() and not cls.has_v1():
            torch.ops.load_library(str(so_path))

        cores = _detect_aic_cores(aic_cores)
        return cls(
            device=device,
            aic_cores=cores,
            mode=mode,
            variant=variant,
            uc_inputs=uc_inputs,
            uc_x_dst2=uc_x_dst2,
            uc_in_buf=uc_in_buf,
            shared_ws=shared_ws,
            use_v2=cls.has_v2(),
        )

    def run(
        self,
        *,
        sh_act: torch.Tensor,
        w_dn_t_nz: Optional[torch.Tensor],
        sub1: torch.Tensor,
        sub2: torch.Tensor,
        x_local: torch.Tensor,
        norm_post_ffn_w: torch.Tensor,
        gt_m: torch.Tensor,
        eps: float,
        x_dst2: torch.Tensor,
        next_norm1_w: Optional[torch.Tensor] = None,
        n_sc_a: Optional[torch.Tensor] = None,
        n_sh_a: Optional[torch.Tensor] = None,
        in_buf: Optional[torch.Tensor] = None,
        w_dn_cm: Optional[torch.Tensor] = None,
        ws: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        work = ws if (ws is not None and ws.dtype == torch.uint8 and ws.numel() >= self.ws_bytes) else self.ws
        wp = _as_f32_2048(norm_post_ffn_w)
        gt = _as_f32_2048(gt_m)

        has_next = next_norm1_w is not None and n_sc_a is not None and n_sh_a is not None and in_buf is not None
        wn = _as_f32_2048(next_norm1_w) if has_next else None
        sc = _as_f32_2048(n_sc_a) if has_next else None
        sh = _as_f32_2048(n_sh_a) if has_next else None
        ib = in_buf if has_next else None

        use_cm = (self.variant == "cm_po" or self.mode == "cm") and w_dn_cm is not None
        if w_dn_t_nz is None and w_dn_cm is not None:
            use_cm = True

        if self.use_v2 and self.has_v2():
            if use_cm:
                torch.ops.v20_fused_sh_dn_post2_v2.run_cm_po(
                    sh_act, w_dn_cm, sub1, sub2, x_local, wp, gt, wn, sc, sh,
                    work, x_dst2, ib, float(eps), self.aic_cores,
                    self.uc_inputs, self.uc_x_dst2, self.uc_in_buf,
                )
            else:
                assert w_dn_t_nz is not None
                if w_dn_t_nz.shape == (2048, 768):
                    torch.ops.v20_fused_sh_dn_post2_v2.run_cm_po(
                        sh_act, w_dn_t_nz, sub1, sub2, x_local, wp, gt, wn, sc, sh,
                        work, x_dst2, ib, float(eps), self.aic_cores,
                        self.uc_inputs, self.uc_x_dst2, self.uc_in_buf,
                    )
                elif self.variant == "nz_fla":
                    torch.ops.v20_fused_sh_dn_post2_v2.run_nz_fla(
                        sh_act, w_dn_t_nz, sub1, sub2, x_local, wp, gt, wn, sc, sh,
                        work, x_dst2, ib, float(eps), self.aic_cores,
                        self.uc_inputs, self.uc_x_dst2, self.uc_in_buf,
                    )
                else:
                    torch.ops.v20_fused_sh_dn_post2_v2.run_nz_po(
                        sh_act, w_dn_t_nz, sub1, sub2, x_local, wp, gt, wn, sc, sh,
                        work, x_dst2, ib, float(eps), self.aic_cores,
                        self.uc_inputs, self.uc_x_dst2, self.uc_in_buf,
                    )
        else:
            if use_cm:
                torch.ops.v20_fused_sh_dn_post2.run_cm(
                    sh_act, w_dn_cm, sub1, sub2, x_local, wp, gt, wn, sc, sh,
                    work, x_dst2, ib, float(eps), self.aic_cores, self.uc_x_dst2, self.uc_in_buf,
                )
            else:
                assert w_dn_t_nz is not None
                if w_dn_t_nz.shape == (2048, 768):
                    torch.ops.v20_fused_sh_dn_post2.run_cm(
                        sh_act, w_dn_t_nz, sub1, sub2, x_local, wp, gt, wn, sc, sh,
                        work, x_dst2, ib, float(eps), self.aic_cores, self.uc_x_dst2, self.uc_in_buf,
                    )
                else:
                    torch.ops.v20_fused_sh_dn_post2.run_nz(
                        sh_act, w_dn_t_nz, sub1, sub2, x_local, wp, gt, wn, sc, sh,
                        work, x_dst2, ib, float(eps), self.aic_cores, self.uc_x_dst2, self.uc_in_buf,
                    )
        self.calls += 1
        return x_dst2, ib
