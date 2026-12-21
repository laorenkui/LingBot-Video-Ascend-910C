"""Clean Zero-External-API-Change Integration Helper for Weapon `#75` / `#75-R4` into `vae_ndc1hwc0_turbo.py`."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Any, Optional

import torch
import torch_npu

ACL_FORMAT_NDC1HWC0 = 32
ACL_FORMAT_FRACTAL_Z_3D = 33


def _detect_aic_cores(dev: torch.device) -> int:
    env = os.environ.get("V75_UP2_AIC_CORES", os.environ.get("T14_AIC_CORES", ""))
    if env in ("20", "24"):
        return int(env)
    try:
        props = torch.npu.get_device_properties(dev)
        for attr in ("cube_core_num", "ai_core_num"):
            v = int(getattr(props, attr, 0) or 0)
            if v in (20, 24):
                return v
    except Exception:
        pass
    return 20


class V75Up2TurboContext:
    """Zero-allocation runtime context for `#75` / `#75-R4` inside `vae_ndc1hwc0_turbo.py`."""

    def __init__(self, op_ns: Any, run_fn: Any, ws_fn: Any, *, op_label: str, aic_cores: int = 0) -> None:
        self._op_ns = op_ns
        self._run_fn = run_fn
        self._ws_fn = ws_fn
        self.op_label = op_label
        self._explicit_aic = int(aic_cores) if int(aic_cores) in (20, 24) else 0
        self._ws_cache: dict[tuple[int, int], torch.Tensor] = {}

    @classmethod
    def try_create(
        cls,
        *,
        so_path: Optional[str | Path] = None,
        op_arm: str = "run_wide_or_db",
        aic_cores: int = 0,
    ) -> Optional["V75Up2TurboContext"]:
        torch.npu.config.allow_internal_format = True
        already = hasattr(torch.ops.v75_r5_vae_up2_2x_mix, "workspace_bytes") or hasattr(torch.ops.v75_r4_vae_up2_2x_mix, "workspace_bytes") or hasattr(
            torch.ops.v75_vae_up2_2x_mix, "workspace_bytes"
        )
        if so_path is not None and not already:
            p = Path(so_path).expanduser().resolve()
            if not p.is_file():
                return None
            npu_lib = Path(torch_npu.__file__).resolve().parent / "lib" / "libtorch_npu.so"
            if npu_lib.is_file():
                ctypes.CDLL(str(npu_lib), mode=ctypes.RTLD_GLOBAL)
            torch.ops.load_library(str(p))

        for ns_name in ("v75_r5_vae_up2_2x_mix", "v75_r4_vae_up2_2x_mix", "v75_vae_up2_2x_mix"):
            ns = getattr(torch.ops, ns_name, None)
            if ns is None or not hasattr(ns, "workspace_bytes"):
                continue
            fn = getattr(ns, op_arm, None) if hasattr(ns, op_arm) else getattr(ns, "run", None)
            ws_fn = getattr(ns, "workspace_bytes", None)
            if fn is not None and ws_fn is not None:
                return cls(ns, fn, ws_fn, op_label=f"{ns_name}.{op_arm if hasattr(ns, op_arm) else 'run'}", aic_cores=aic_cores)
        return None

    @staticmethod
    def prepare_upsampler(up_m: Any) -> bool:
        c2 = getattr(up_m, "_w5d_c2", None)
        w_fz = getattr(up_m, "_v51a_w_fz3d", None)
        if c2 is None or w_fz is None:
            return False
        if tuple(w_fz.shape) != (96, 192, 1, 3, 3):
            return False
        if getattr(c2, "bias", None) is not None:
            up_m._v75_bias_f32 = c2.bias.detach().float().contiguous()
        else:
            up_m._v75_bias_f32 = None
        up_m._v75_ready = True
        return True

    @staticmethod
    def can_run(
        up_m: Any,
        x: torch.Tensor,
        *,
        did_time_conv: bool,
        h_add: Optional[torch.Tensor] = None,
        crop_ws: int = 0,
        crop_wc: Optional[int] = None,
    ) -> bool:
        if did_time_conv or not getattr(up_m, "_v75_ready", False):
            return False
        if x.ndim != 5 or x.shape[0] != 1 or x.shape[1] != 192 or x.shape[2] < 2 or x.shape[3] < 1 or x.shape[4] < 1:
            return False
        if x.dtype != torch.bfloat16 or x.device.type != "npu":
            return False
        if int(torch_npu.get_npu_format(x)) != ACL_FORMAT_NDC1HWC0:
            return False
        if h_add is not None:
            if h_add.shape != x.shape or h_add.dtype != torch.bfloat16 or h_add.device != x.device:
                return False
            if int(torch_npu.get_npu_format(h_add)) != ACL_FORMAT_NDC1HWC0:
                return False
        if crop_wc is not None:
            w_in = int(x.shape[4])
            if crop_ws < 0 or crop_wc < 1 or (crop_ws + crop_wc) > w_in:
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

    def run_up2(
        self,
        up_m: Any,
        x: torch.Tensor,
        *,
        h_add: Optional[torch.Tensor],
        crop_ws: int,
        crop_wc: int,
    ) -> torch.Tensor:
        dev = x.device
        cores = self._explicit_aic if self._explicit_aic in (20, 24) else _detect_aic_cores(dev)
        ring_ws = self._get_ring_ws(dev, cores)
        t_len, h_in = int(x.shape[2]), int(x.shape[3])
        out = torch_npu.empty_with_format(
            (1, 96, t_len, h_in * 2, int(crop_wc) * 2),
            dtype=torch.bfloat16,
            device=dev,
            acl_format=ACL_FORMAT_NDC1HWC0,
        )
        bias_f32 = getattr(up_m, "_v75_bias_f32", None)
        self._run_fn(
            x,
            h_add,
            up_m._v51a_w_fz3d,
            bias_f32,
            ring_ws,
            out,
            int(crop_ws),
            int(crop_wc),
            int(cores),
        )
        return out
