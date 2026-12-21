"""Drop-in Bridge Upgrade for `v20_fused_outproj_post1_v2.so` (backward-compatible with v1 `.so`!).

Upgrades `src/v20_fused_outproj_post1_bridge.py` in-place with ZERO engine re-patching required:
  - Keeps OutProj_local || all_to_all_single (ZERO exposed communication!)
  - Auto-loads `v20_fused_outproj_post1_v2.so` (`kChunk=4` split-lifecycle AIV + immediate `out_x` MTE3
    + `FullLoadA` Cube [128x1024=256KiB L1A] + granular UC controls), falling back to v1 if needed.
  - 100% drop-in compatible with `apply_v20_outp_30b_patch.py` and `distributed_tp2_engine.py`!

Live toggles:
  - `ENABLE_V20_OUTP_MIX=1|0`
  - `V20_OUTP_V2_SO=/path/to/v20_fused_outproj_post1_v2.so`
  - `V20_OUTP_VARIANT=nz_fla|nz_po|cm_po` (default `nz_po`; test `nz_fla` in ABBA!)
  - `V20_OUTP_UC_XL=1|0`                  (default `1`: bypass L2 on 100% cold dead 100.8 MiB x_local read!)
  - `V20_OUTP_UC_SUB1=0|1`                (default `0`: attn_sub1 just written by OutProj_local!)
  - `V20_OUTP_UC_PEER=0|1`                (default `0`: peer_recv from a2a)
  - `V20_OUTP_UC_X_DST=1|0`               (default `1`: keep ffn_in_local L2-hot!)
  - `V20_OUTP_UC_IN_BUF=0|1`              (default `0`: keep ffn_in_local L2-hot!)
  - `V20_OUTP_UC_RTR=1|0`                 (default `1`)
  - `V20_OUTP_MODE=nz|cm`                 (legacy alias respected if V20_OUTP_VARIANT unset)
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
        for k in ("V20_OUTP_AIC_CORES", "V19_MOE_AIC_CORES", "V18_MOE_AIC_CORES", "T15_AIC_CORES"):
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


class V20FusedOutProjPost1Context:
    """Exact drop-in for `distributed_tp2_engine.py` `self._v18_outp` hook (v2 turbo with v1 fallback)."""

    def __init__(
        self,
        device: torch.device,
        aic_cores: int,
        *,
        mode: Optional[str] = None,
        variant: Optional[str] = None,
        uc_peer: Optional[bool] = None,
        uc_sub1: Optional[bool] = None,
        uc_x_local: Optional[bool] = None,
        uc_x_dst: Optional[bool] = None,
        uc_in_buf: Optional[bool] = None,
        uc_rtr_f32: Optional[bool] = None,
        shared_ws: Optional[torch.Tensor] = None,
        use_v2: Optional[bool] = None,
    ) -> None:
        self.device = device
        self.aic_cores = int(aic_cores)
        self.use_v2: bool = bool(use_v2) if use_v2 is not None else self.has_v2()

        self.mode: str = (mode if mode is not None else os.environ.get("V20_OUTP_MODE", "nz")).strip().lower()
        if self.mode not in ("nz", "cm"):
            self.mode = "nz"

        default_var = "cm_po" if self.mode == "cm" else "nz_po"
        self.variant: str = (
            variant if variant is not None else os.environ.get("V20_OUTP_VARIANT", default_var)
        ).strip().lower()
        if self.variant not in ("nz_po", "nz_fla", "cm_po"):
            self.variant = default_var

        self.uc_peer: bool = bool(uc_peer) if uc_peer is not None else os.environ.get("V20_OUTP_UC_PEER", "0") == "1"
        self.uc_sub1: bool = bool(uc_sub1) if uc_sub1 is not None else os.environ.get("V20_OUTP_UC_SUB1", "0") == "1"
        self.uc_x_local: bool = bool(uc_x_local) if uc_x_local is not None else os.environ.get("V20_OUTP_UC_XL", "1") == "1"
        self.uc_x_dst: bool = bool(uc_x_dst) if uc_x_dst is not None else os.environ.get("V20_OUTP_UC_X_DST", "1") == "1"
        self.uc_in_buf: bool = bool(uc_in_buf) if uc_in_buf is not None else os.environ.get("V20_OUTP_UC_IN_BUF", "0") == "1"
        self.uc_rtr_f32: bool = bool(uc_rtr_f32) if uc_rtr_f32 is not None else os.environ.get("V20_OUTP_UC_RTR", "1") == "1"

        if self.use_v2 and self.has_v2():
            self.ws_bytes = int(torch.ops.v20_fused_outproj_post1_v2.workspace_bytes(self.aic_cores))
        else:
            self.ws_bytes = int(torch.ops.v20_fused_outproj_post1.workspace_bytes(self.aic_cores))

        if shared_ws is not None and shared_ws.device == device and shared_ws.dtype == torch.uint8 and shared_ws.numel() >= self.ws_bytes:
            self.ws = shared_ws
        else:
            self.ws = torch.empty((self.ws_bytes,), device=device, dtype=torch.uint8)
        self.calls: int = 0

    @staticmethod
    def has_v2() -> bool:
        return (
            hasattr(torch.ops, "v20_fused_outproj_post1_v2")
            and hasattr(torch.ops.v20_fused_outproj_post1_v2, "run_nz_po")
        )

    @staticmethod
    def has_v1() -> bool:
        return (
            hasattr(torch.ops, "v20_fused_outproj_post1")
            and hasattr(torch.ops.v20_fused_outproj_post1, "run_nz")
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
        uc_peer: Optional[bool] = None,
        uc_sub1: Optional[bool] = None,
        uc_x_local: Optional[bool] = None,
        uc_x_dst: Optional[bool] = None,
        uc_in_buf: Optional[bool] = None,
        uc_rtr_f32: Optional[bool] = None,
        shared_ws: Optional[torch.Tensor] = None,
    ) -> "V20FusedOutProjPost1Context":
        npu_lib = Path(torch_npu.__file__).resolve().parent / "lib" / "libtorch_npu.so"
        if npu_lib.is_file():
            ctypes.CDLL(str(npu_lib), mode=ctypes.RTLD_GLOBAL)

        # Auto-discover v2 first (explicit V20_OUTP_V2_SO -> so_path if v2 -> native/ -> /tmp/)
        if not cls.has_v2():
            v2_cands: list[Path] = []
            env_v2 = os.environ.get("V20_OUTP_V2_SO", "").strip()
            if env_v2:
                v2_cands.append(Path(env_v2))
            p_in = Path(so_path)
            if "v2" in p_in.name and p_in.is_file():
                v2_cands.append(p_in)
            v2_cands.extend([
                Path(__file__).resolve().parent / "native" / "v20_fused_outproj_post1_v2.so",
                p_in.resolve().parent / "v20_fused_outproj_post1_v2.so",
                Path("/tmp/v20_fused_outproj_post1_v2/build/v20_fused_outproj_post1_v2.so"),
            ])
            for c in v2_cands:
                if c.is_file():
                    try:
                        torch.ops.load_library(str(c))
                        if cls.has_v2():
                            break
                    except Exception:
                        pass

        # Fallback load provided so_path (may be v1 or v2)
        if not cls.has_v2() and not cls.has_v1():
            torch.ops.load_library(str(so_path))

        cores = _detect_aic_cores(aic_cores)
        return cls(
            device=device,
            aic_cores=cores,
            mode=mode,
            variant=variant,
            uc_peer=uc_peer,
            uc_sub1=uc_sub1,
            uc_x_local=uc_x_local,
            uc_x_dst=uc_x_dst,
            uc_in_buf=uc_in_buf,
            uc_rtr_f32=uc_rtr_f32,
            shared_ws=shared_ws,
            use_v2=cls.has_v2(),
        )

    def run(
        self,
        *,
        peer_recv: torch.Tensor,
        w_out_peer_t_nz: Optional[torch.Tensor],
        attn_sub1: torch.Tensor,
        x_local: torch.Tensor,
        norm_post_attn_w: torch.Tensor,
        gt_a: torch.Tensor,
        norm2_w: torch.Tensor,
        sc_m: torch.Tensor,
        sh_m: torch.Tensor,
        eps: float,
        x_dst: torch.Tensor,
        in_buf: torch.Tensor,
        router_f32_buf: Optional[torch.Tensor] = None,
        w_out_peer_cm: Optional[torch.Tensor] = None,
        ws: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        work = ws if (ws is not None and ws.dtype == torch.uint8 and ws.numel() >= self.ws_bytes) else self.ws
        wp = _as_f32_2048(norm_post_attn_w)
        gt = _as_f32_2048(gt_a)
        wn = _as_f32_2048(norm2_w)
        sc = _as_f32_2048(sc_m)
        sh = _as_f32_2048(sh_m)

        use_cm = (self.variant == "cm_po" or self.mode == "cm") and w_out_peer_cm is not None
        if w_out_peer_t_nz is None and w_out_peer_cm is not None:
            use_cm = True

        if self.use_v2 and self.has_v2():
            if use_cm:
                torch.ops.v20_fused_outproj_post1_v2.run_cm_po(
                    peer_recv, w_out_peer_cm, attn_sub1, x_local, wp, gt, wn, sc, sh,
                    work, x_dst, in_buf, router_f32_buf, float(eps), self.aic_cores,
                    self.uc_peer, self.uc_sub1, self.uc_x_local, self.uc_x_dst, self.uc_in_buf, self.uc_rtr_f32,
                )
            else:
                assert w_out_peer_t_nz is not None
                if w_out_peer_t_nz.shape == (2048, 1024):
                    torch.ops.v20_fused_outproj_post1_v2.run_cm_po(
                        peer_recv, w_out_peer_t_nz, attn_sub1, x_local, wp, gt, wn, sc, sh,
                        work, x_dst, in_buf, router_f32_buf, float(eps), self.aic_cores,
                        self.uc_peer, self.uc_sub1, self.uc_x_local, self.uc_x_dst, self.uc_in_buf, self.uc_rtr_f32,
                    )
                elif self.variant == "nz_fla":
                    torch.ops.v20_fused_outproj_post1_v2.run_nz_fla(
                        peer_recv, w_out_peer_t_nz, attn_sub1, x_local, wp, gt, wn, sc, sh,
                        work, x_dst, in_buf, router_f32_buf, float(eps), self.aic_cores,
                        self.uc_peer, self.uc_sub1, self.uc_x_local, self.uc_x_dst, self.uc_in_buf, self.uc_rtr_f32,
                    )
                else:
                    torch.ops.v20_fused_outproj_post1_v2.run_nz_po(
                        peer_recv, w_out_peer_t_nz, attn_sub1, x_local, wp, gt, wn, sc, sh,
                        work, x_dst, in_buf, router_f32_buf, float(eps), self.aic_cores,
                        self.uc_peer, self.uc_sub1, self.uc_x_local, self.uc_x_dst, self.uc_in_buf, self.uc_rtr_f32,
                    )
        else:
            if use_cm:
                torch.ops.v20_fused_outproj_post1.run_cm(
                    peer_recv, w_out_peer_cm, attn_sub1, x_local, wp, gt, wn, sc, sh,
                    work, x_dst, in_buf, router_f32_buf, float(eps), self.aic_cores,
                    self.uc_x_dst, self.uc_in_buf, self.uc_rtr_f32,
                )
            else:
                assert w_out_peer_t_nz is not None
                if w_out_peer_t_nz.shape == (2048, 1024):
                    torch.ops.v20_fused_outproj_post1.run_cm(
                        peer_recv, w_out_peer_t_nz, attn_sub1, x_local, wp, gt, wn, sc, sh,
                        work, x_dst, in_buf, router_f32_buf, float(eps), self.aic_cores,
                        self.uc_x_dst, self.uc_in_buf, self.uc_rtr_f32,
                    )
                else:
                    torch.ops.v20_fused_outproj_post1.run_nz(
                        peer_recv, w_out_peer_t_nz, attn_sub1, x_local, wp, gt, wn, sc, sh,
                        work, x_dst, in_buf, router_f32_buf, float(eps), self.aic_cores,
                        self.uc_x_dst, self.uc_in_buf, self.uc_rtr_f32,
                    )
        self.calls += 1
        return x_dst, in_buf
