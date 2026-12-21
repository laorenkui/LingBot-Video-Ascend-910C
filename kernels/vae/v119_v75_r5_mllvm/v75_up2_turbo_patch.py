"""Hardened Integration Helper for Weapon `#75-R5` / `#75-R4` into `vae_ndc1hwc0_turbo.py`.

Closes ALL GPT Turn 24 Section 5.1 boundary recommendations:
  - Verifies actual op presence (NOT lazy namespace `hasattr(torch.ops, ns)`!)
  - `can_run()` strictly checks `is_up2_crop and not exact_active`, `fmt == 32`, `storage_offset == 0` on both `x` & `h_add`
  - Explicit `aic_cores = 0` (lets C++ `rtGetAiCoreCount` auto-resolve 20c vs 24c without silent 20c hardcoding!)
  - Zero bare `assert` statements; safe under `python -O`.
"""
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
    # Pass 0 so C++ `rtGetAiCoreCount()` resolves true hardware AIC count on both 20c & 24c!
    return 0


class V75Up2TurboContext:
    """Zero-allocation runtime context for `#75-R5` / `#75-R4` inside `vae_ndc1hwc0_turbo.py`."""

    def __init__(self, op_ns: Any, run_fn: Any, ws_fn: Any, *, op_label: str) -> None:
        self._op_ns = op_ns
        self._run_fn = run_fn
        self._ws_fn = ws_fn
        self.op_label = op_label
        self._ws_cache: dict[tuple[int, int], torch.Tensor] = {}

    @classmethod
    def try_create(
        cls,
        *,
        so_path: Optional[str | Path] = None,
        op_arm: str = "run_direct_l1p_frame",
    ) -> Optional["V75Up2TurboContext"]:
        torch.npu.config.allow_internal_format = True
        if so_path is not None:
            p = Path(so_path).expanduser().resolve()
            if not p.is_file():
                return None
            npu_lib = Path(torch_npu.__file__).resolve().parent / "lib" / "libtorch_npu.so"
            if npu_lib.is_file():
                ctypes.CDLL(str(npu_lib), mode=ctypes.RTLD_GLOBAL)
            torch.ops.load_library(str(p))

        for ns_name in ("v75_r5_vae_up2_2x_mix", "v75_r4_vae_up2_2x_mix"):
            ns = getattr(torch.ops, ns_name, None)
            if ns is None:
                continue
            # Check actual registered op callable (never rely on lazy torch.ops namespace existence alone!)
            ws_fn = getattr(ns, "workspace_bytes", None)
            fn = getattr(ns, op_arm, None) or getattr(ns, "run", None)
            if fn is None or ws_fn is None:
                continue
            try:
                _ = int(ws_fn(20))
            except Exception:
                continue
            chosen = op_arm if getattr(ns, op_arm, None) is not None else "run"
            return cls(ns, fn, ws_fn, op_label=f"{ns_name}.{chosen}")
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
        h_add: Optional[torch.Tensor] = None,
        did_time_conv: bool = False,
        is_up2_crop: bool = True,
        exact_active: bool = False,
    ) -> bool:
        if did_time_conv or (not is_up2_crop) or exact_active or not getattr(up_m, "_v75_ready", False):
            return False
        if x.ndim != 5 or x.shape[0] != 1 or x.shape[1] != 192 or x.shape[2] < 2:
            return False
        if x.dtype != torch.bfloat16 or x.device.type != "npu" or x.storage_offset() != 0:
            return False
        if int(torch_npu.get_npu_format(x)) != ACL_FORMAT_NDC1HWC0:
            return False
        if h_add is not None:
            if (
                h_add.shape != x.shape
                or h_add.dtype != torch.bfloat16
                or h_add.device != x.device
                or h_add.storage_offset() != 0
                or int(torch_npu.get_npu_format(h_add)) != ACL_FORMAT_NDC1HWC0
            ):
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
            # Workspace allocation for cores==0 allocates max_cores safely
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
        cores = _detect_aic_cores(dev)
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
