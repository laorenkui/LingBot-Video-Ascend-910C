"""Turnkey Zero-Invasive Integration Loader R3 (#119-VAE Dual-Pointer Causal Prefix):
  - Weapon #119-C96      (`v84_vae_conv3d_c96_mix.so` with `cache_in`, `in_pad_t`)
  - Weapon #119-C192     (`v84_vae_conv3d_c192_mix.so` with `cache_in`, `in_pad_t`)
  - Weapon #119-C384     (`v84_vae_c384_vec6144.so` with `_dma24` + `cache_in`, `in_pad_t`)
  - Weapon #87-Up1       (`v87_vae_up1_2x_mix.so`)
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Any, Optional

import torch
try:
    import torch_npu
except ImportError:
    torch_npu = None

ACL_FORMAT_NDC1HWC0 = 32
ACL_FORMAT_FRACTAL_Z_3D = 33


def _load_so(so_path: Optional[str | Path]) -> bool:
    if so_path is None:
        return False
    p = Path(so_path).expanduser().resolve()
    if not p.is_file():
        return False
    if torch_npu is not None:
        npu_lib = Path(torch_npu.__file__).resolve().parent / "lib" / "libtorch_npu.so"
        if npu_lib.is_file():
            ctypes.CDLL(str(npu_lib), mode=ctypes.RTLD_GLOBAL)
    torch.ops.load_library(str(p))
    return True


def _detect_aic_cores(dev: torch.device, explicit: int = 0) -> int:
    if explicit in (20, 24):
        return int(explicit)
    for k in ("V84_VAE_AIC_CORES", "V87_UP1_AIC_CORES", "T14_AIC_CORES"):
        v = os.environ.get(k, "")
        if v in ("20", "24"):
            return int(v)
    if torch_npu is not None:
        try:
            props = torch.npu.get_device_properties(dev)
            for attr in ("cube_core_num", "ai_core_num"):
                v = int(getattr(props, attr, 0) or 0)
                if v in (20, 24):
                    return v
        except Exception:
            pass
    return 20


def _op_supports_dualptr(op_fn: Any) -> bool:
    try:
        schema = getattr(op_fn, "_schema", None)
        if schema is None:
            default_ov = getattr(op_fn, "default", None)
            schema = getattr(default_ov, "_schema", None) if default_ov is not None else None
        if schema is not None:
            names = [a.name for a in schema.arguments]
            return ("cache_in" in names and "in_pad_t" in names) or len(names) >= 16
    except Exception:
        pass
    return False


class V84Conv3dTriadContext:
    """Unified drop-in runner for `#119/#84-C96`, `#119/#84-C192`, and `#119/#84-C384` (Dual-Pointer + `_dma24` + `_ctrl51`)."""

    def __init__(
        self,
        *,
        c96_ns: Any = None,
        c192_ns: Any = None,
        c384_ns: Any = None,
        use_ctrl51: bool = False,
        use_dma24: bool = False,
        enable_fused_cache_out: bool = True,
        enable_dualptr: bool = True,
        aic_cores: int = 0,
    ) -> None:
        self.c96_ns = c96_ns
        self.c192_ns = c192_ns
        self.c384_ns = c384_ns
        self.use_ctrl51 = bool(use_ctrl51)
        self.use_dma24 = bool(use_dma24)
        self.enable_fused_cache_out = bool(enable_fused_cache_out)
        self.enable_dualptr = bool(enable_dualptr)
        self.explicit_aic = int(aic_cores) if int(aic_cores) in (20, 24) else 0
        self._ws_cache: dict[tuple[str, int, int], torch.Tensor] = {}
        self._dualptr_cap: dict[str, bool] = {}

    @classmethod
    def try_create(
        cls,
        *,
        c96_so: Optional[str | Path] = None,
        c192_so: Optional[str | Path] = None,
        c384_so: Optional[str | Path] = None,
        use_ctrl51: Optional[bool] = None,
        use_dma24: Optional[bool] = None,
        enable_fused_cache_out: Optional[bool] = None,
        enable_dualptr: Optional[bool] = None,
        aic_cores: int = 0,
    ) -> "V84Conv3dTriadContext":
        if torch_npu is not None:
            torch.npu.config.allow_internal_format = True
        for p in (c96_so, c192_so, c384_so):
            if p is not None:
                _load_so(p)
        c96_ns = getattr(torch.ops, "v84_vae_conv3d_c96_mix", None)
        c192_ns = getattr(torch.ops, "v84_vae_conv3d_c192_mix", None)
        c384_ns = getattr(torch.ops, "v84_vae_c384_vec6144", None)
        if c96_ns is not None and not hasattr(c96_ns, "workspace_bytes"):
            c96_ns = None
        if c192_ns is not None and not hasattr(c192_ns, "workspace_bytes"):
            c192_ns = None
        if c384_ns is not None and not hasattr(c384_ns, "workspace_bytes"):
            c384_ns = None
        c51 = bool(use_ctrl51) if use_ctrl51 is not None else (os.environ.get("V84_VAE_CTRL51", "0") == "1")
        dma24 = bool(use_dma24) if use_dma24 is not None else (os.environ.get("V84_C384_DMA24", "1") == "1")
        fco = bool(enable_fused_cache_out) if enable_fused_cache_out is not None else (os.environ.get("V84_VAE_FUSED_CACHE_OUT", "1") == "1")
        dptr = bool(enable_dualptr) if enable_dualptr is not None else (os.environ.get("V84_VAE_DUALPTR", "1") == "1")
        return cls(
            c96_ns=c96_ns,
            c192_ns=c192_ns,
            c384_ns=c384_ns,
            use_ctrl51=c51,
            use_dma24=dma24,
            enable_fused_cache_out=fco,
            enable_dualptr=dptr,
            aic_cores=aic_cores,
        )

    def _ns_for(self, tag: str) -> Any:
        if tag == "c96":
            return self.c96_ns
        if tag == "c192":
            return self.c192_ns
        if tag == "c384":
            return self.c384_ns
        raise ValueError(f"Unknown V84 tag: {tag}")

    def has_tag(self, tag: str) -> bool:
        return self._ns_for(tag) is not None

    def supports_dualptr(self, tag: str) -> bool:
        if not self.enable_dualptr or not self.has_tag(tag):
            return False
        cap = self._dualptr_cap.get(tag)
        if cap is None:
            try:
                ns = self._ns_for(tag)
                fn_rms = getattr(ns, self.resolve_op_name(tag, "rmsnorm_silu"))
                fn_add = getattr(ns, self.resolve_op_name(tag, "add_only"))
                cap = _op_supports_dualptr(fn_rms) and _op_supports_dualptr(fn_add)
            except Exception:
                cap = False
            self._dualptr_cap[tag] = cap
        return cap

    def resolve_op_name(self, tag: str, mode: str) -> str:
        ns = self._ns_for(tag)
        if ns is None:
            raise RuntimeError(f"V84 namespace for {tag} is not loaded")
        cands: list[str] = []
        if tag == "c384" and self.use_dma24:
            if self.use_ctrl51:
                cands.append(f"conv3d_{tag}_{mode}_dma24_ctrl51")
            cands.append(f"conv3d_{tag}_{mode}_dma24")
        if self.use_ctrl51:
            cands.append(f"conv3d_{tag}_{mode}_ctrl51")
        cands.append(f"conv3d_{tag}_{mode}")
        for name in cands:
            if hasattr(ns, name):
                return name
        raise RuntimeError(f"V84 op not found for tag={tag} mode={mode} (tried {cands})")

    def resolved_summary(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for tag in ("c96", "c192", "c384"):
            if self.has_tag(tag):
                dp = "dualptr" if self.supports_dualptr(tag) else "pad"
                out[tag] = f"{self.resolve_op_name(tag, 'rmsnorm_silu')}[{dp}]"
        return out

    def get_ws(self, tag: str, dev: torch.device, aic: int) -> torch.Tensor:
        key = (tag, int(dev.index or 0), int(aic))
        ws = self._ws_cache.get(key)
        if ws is None:
            ns = self._ns_for(tag)
            nbytes = int(ns.workspace_bytes(int(aic)))
            ws = torch.empty((nbytes,), dtype=torch.uint8, device=dev)
            self._ws_cache[key] = ws
        return ws

    def run_fused(
        self,
        tag: str,
        mode: str,
        x_in: torch.Tensor,
        w_fz3d: torch.Tensor,
        bias_f32: Optional[torch.Tensor],
        residual: Optional[torch.Tensor],
        gamma_f32: Optional[torch.Tensor],
        out_pad: Optional[torch.Tensor],
        sum_out: Optional[torch.Tensor],
        *,
        pad_t_left: int = 0,
        norm_scale: float = 0.0,
        aic_cores: int = 0,
        uc_out: bool = True,
        cache_out: Optional[torch.Tensor] = None,
        save_t: int = 0,
        cache_in: Optional[torch.Tensor] = None,
        in_pad_t: int = 0,
    ) -> bool:
        ns = self._ns_for(tag)
        if ns is None:
            raise RuntimeError(f"V84 namespace for {tag} is not loaded")
        dev = x_in.device
        aic = _detect_aic_cores(dev, aic_cores or self.explicit_aic)
        ws = self.get_ws(tag, dev, aic)
        in_pt = int(in_pad_t)
        if in_pt > 0 and not self.supports_dualptr(tag):
            raise RuntimeError(f"V84 tag={tag} called with in_pad_t={in_pt} but loaded .so lacks Dual-Pointer ABI")
        d_out = int(x_in.shape[2]) + in_pt - 2
        can_fuse_cache = (
            self.enable_fused_cache_out
            and mode != "add_only"
            and cache_out is not None
            and 1 <= int(save_t) <= 2
            and int(save_t) <= d_out
        )
        op_name = self.resolve_op_name(tag, mode)
        fn = getattr(ns, op_name)
        co_arg = cache_out if can_fuse_cache else None
        st_arg = int(save_t) if can_fuse_cache else 0
        if in_pt > 0 or cache_in is not None:
            ci_arg = cache_in if (cache_in is not None and cache_in.numel() > 0) else None
            fn(
                x_in, w_fz3d, bias_f32, residual, gamma_f32, ws, out_pad, sum_out,
                int(pad_t_left), float(norm_scale), int(aic), bool(uc_out),
                co_arg, st_arg, ci_arg, in_pt,
            )
            return can_fuse_cache
        if can_fuse_cache:
            fn(
                x_in, w_fz3d, bias_f32, residual, gamma_f32, ws, out_pad, sum_out,
                int(pad_t_left), float(norm_scale), int(aic), bool(uc_out),
                co_arg, st_arg,
            )
            return True
        fn(
            x_in, w_fz3d, bias_f32, residual, gamma_f32, ws, out_pad, sum_out,
            int(pad_t_left), float(norm_scale), int(aic), bool(uc_out),
        )
        return False


class V87Up1TurboContext:
    """Zero-allocation runtime context for `#87-VAE-Up1` (`up_blocks[0]` & `up_blocks[1]` upsamplers)."""

    def __init__(
        self,
        op_ns: Any,
        run_fn: Any,
        ws_fn: Any,
        *,
        op_label: str,
        uc_out: bool = True,
        aic_cores: int = 0,
    ) -> None:
        self._op_ns = op_ns
        self._run_fn = run_fn
        self._ws_fn = ws_fn
        self.op_label = op_label
        self.uc_out = bool(uc_out)
        self._explicit_aic = int(aic_cores) if int(aic_cores) in (20, 24) else 0
        self._ws_cache: dict[tuple[int, int], torch.Tensor] = {}

    @classmethod
    def try_create(
        cls,
        *,
        so_path: Optional[str | Path] = None,
        op_arm: Optional[str] = None,
        uc_out: Optional[bool] = None,
        aic_cores: int = 0,
    ) -> Optional["V87Up1TurboContext"]:
        if torch_npu is not None:
            torch.npu.config.allow_internal_format = True
        ns = getattr(torch.ops, "v87_vae_up1_2x_mix", None)
        if (ns is None or not hasattr(ns, "workspace_bytes")) and so_path is not None:
            _load_so(so_path)
            ns = getattr(torch.ops, "v87_vae_up1_2x_mix", None)
        if ns is None or not hasattr(ns, "workspace_bytes"):
            return None
        arm = (op_arm or os.environ.get("V87_UP1_ARM", "run_frame")).strip()
        fn = getattr(ns, arm, None)
        if fn is None:
            arm = "run_d8"
            fn = getattr(ns, arm, None)
        if fn is None:
            return None
        use_uc = bool(uc_out) if uc_out is not None else (os.environ.get("V87_UP1_UC_OUT", "1") == "1")
        return cls(ns, fn, ns.workspace_bytes, op_label=f"v87_vae_up1_2x_mix.{arm}", uc_out=use_uc, aic_cores=aic_cores)

    @staticmethod
    def prepare_upsampler(up_m: Any) -> bool:
        c2 = getattr(up_m, "_w5d_c2", None)
        w_fz = getattr(up_m, "_v51a_w_fz3d", None)
        if c2 is None or w_fz is None:
            return False
        if tuple(w_fz.shape) != (192, 384, 1, 3, 3):
            return False
        if getattr(c2, "bias", None) is not None:
            up_m._v87_bias_f32 = c2.bias.detach().float().contiguous()
        else:
            up_m._v87_bias_f32 = None
        up_m._v87_ready = True
        return True

    @staticmethod
    def can_run(up_m: Any, x: torch.Tensor, *, did_time_conv: bool, h_add: Optional[torch.Tensor] = None) -> bool:
        if h_add is not None or not getattr(up_m, "_v87_ready", False):
            return False
        exp_c = 768 if did_time_conv else 384
        if x.ndim != 5 or x.shape[0] != 1 or x.shape[1] != exp_c or x.shape[2] < 1 or x.shape[3] < 1 or x.shape[4] < 1:
            return False
        if x.dtype != torch.bfloat16 or x.device.type != "npu" or torch_npu is None:
            return False
        if int(torch_npu.get_npu_format(x)) != ACL_FORMAT_NDC1HWC0:
            return False
        if tuple(getattr(up_m, "_w5d_pad", ())) != (0, 1, 1):
            return False
        w_fz = getattr(up_m, "_v51a_w_fz3d", None)
        if w_fz is None or int(torch_npu.get_npu_format(w_fz)) != ACL_FORMAT_FRACTAL_Z_3D:
            return False
        return True

    def _get_ring_ws(self, dev: torch.device, cores: int) -> torch.Tensor:
        key = (int(dev.index or 0), int(cores))
        ws = self._ws_cache.get(key)
        if ws is None:
            nbytes = int(self._ws_fn(int(cores)))
            ws = torch.empty((nbytes,), dtype=torch.uint8, device=dev)
            self._ws_cache[key] = ws
        return ws

    def run_up1(self, up_m: Any, x: torch.Tensor, *, did_time_conv: bool) -> torch.Tensor:
        if torch_npu is None:
            raise RuntimeError("torch_npu is required")
        dev = x.device
        cores = _detect_aic_cores(dev, self._explicit_aic)
        ring_ws = self._get_ring_ws(dev, cores)
        t_in, h_in, w_in = int(x.shape[2]), int(x.shape[3]), int(x.shape[4])
        t_out = (2 * t_in) if did_time_conv else t_in
        out = torch_npu.empty_with_format(
            (1, 192, t_out, h_in * 2, w_in * 2),
            dtype=torch.bfloat16,
            device=dev,
            acl_format=ACL_FORMAT_NDC1HWC0,
        )
        bias_f32 = getattr(up_m, "_v87_bias_f32", None)
        self._run_fn(
            x,
            up_m._v51a_w_fz3d,
            bias_f32,
            ring_ws,
            out,
            bool(did_time_conv),
            int(cores),
            bool(self.uc_out),
        )
        return out
