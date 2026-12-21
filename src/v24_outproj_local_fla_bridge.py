"""Drop-in Zero-Allocation Runtime Bridge for Weapon #20 (`v24_outproj_local_fla.so`).

Replaces eager `attn_sub1 = F.linear(out2d_pad[my_s], attn.to_out.weight, attn._ascend_b_out_full)`
during `attn_post` (`OutProj_local || work_out`) with a pure-AIC Streaming FullLoadA + Hardware-BT
FP32 Bias CATLASS kernel writing directly into a static pre-allocated `attn_sub1_buf`.

Live toggles:
  - `ENABLE_V24_OUTPROJ_LOCAL=1|0`        (default `0` unless explicitly enabled)
  - `V24_OUTPROJ_LOCAL_SO=/path/to/so`    (auto-discovers `src/native/v24_outproj_local_fla.so`)
  - `V24_OUTPROJ_LOCAL_VARIANT=fla_b2|fla_b3|po_bias` (default `fla_b2`)
  - `V24_OUTPROJ_LOCAL_REV_M=0|1`         (default `0`; test `1` for LIFO L2-hot handoff to Post1!)
  - `V24_OUTPROJ_LOCAL_UC_A=1|0`          (default `1`: bypass L2 on dead 50.4 MiB out2d_pad[my_s] read!)
  - `V24_OUTPROJ_LOCAL_UC_W=0|1`          (default `0`)
  - `V24_OUTPROJ_LOCAL_UC_C=0|1`          (default `0`: keep attn_sub1 L2-hot for v20_outp_post1_v2!)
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
        for k in ("V24_OUTPROJ_LOCAL_AIC_CORES", "V20_OUTP_AIC_CORES", "V19_MOE_AIC_CORES", "T15_AIC_CORES"):
            v = os.environ.get(k, "")
            if v.isdigit() and int(v) in (20, 24):
                req = int(v)
                break
    if req > 0:
        return min(req, hw_aic) if hw_aic > 0 else req
    return hw_aic if hw_aic > 0 else 20


class V24OutProjLocalContext:
    """Zero-allocation runtime state for Weapon #20 (`v24_outproj_local_fla`)."""

    def __init__(
        self,
        device: torch.device,
        aic_cores: int,
        *,
        variant: Optional[str] = None,
        rev_m: Optional[bool] = None,
        uc_a: Optional[bool] = None,
        uc_w: Optional[bool] = None,
        uc_c: Optional[bool] = None,
    ) -> None:
        self.device = device
        self.aic_cores = int(aic_cores)
        self.variant = (variant if variant is not None else os.environ.get("V24_OUTPROJ_LOCAL_VARIANT", "fla_b2")).strip().lower()
        if self.variant not in ("fla_b2", "fla_b3", "po_bias"):
            self.variant = "fla_b2"
        self.rev_m = bool(rev_m) if rev_m is not None else os.environ.get("V24_OUTPROJ_LOCAL_REV_M", "0") == "1"
        self.uc_a = bool(uc_a) if uc_a is not None else os.environ.get("V24_OUTPROJ_LOCAL_UC_A", "1") == "1"
        self.uc_w = bool(uc_w) if uc_w is not None else os.environ.get("V24_OUTPROJ_LOCAL_UC_W", "0") == "1"
        self.uc_c = bool(uc_c) if uc_c is not None else os.environ.get("V24_OUTPROJ_LOCAL_UC_C", "0") == "1"
        self._out_buf: Optional[torch.Tensor] = None
        self.calls: int = 0

    @staticmethod
    def has_op() -> bool:
        return (
            hasattr(torch.ops, "v24_outproj_local_fla")
            and hasattr(torch.ops.v24_outproj_local_fla, "run_fla_b2")
        )

    @classmethod
    def create(
        cls,
        device: torch.device,
        *,
        so_path: str | Path | None = None,
        aic_cores: int = 0,
        variant: Optional[str] = None,
        rev_m: Optional[bool] = None,
        uc_a: Optional[bool] = None,
        uc_w: Optional[bool] = None,
        uc_c: Optional[bool] = None,
    ) -> "V24OutProjLocalContext":
        npu_lib = Path(torch_npu.__file__).resolve().parent / "lib" / "libtorch_npu.so"
        if npu_lib.is_file():
            ctypes.CDLL(str(npu_lib), mode=ctypes.RTLD_GLOBAL)
        if not cls.has_op():
            cands: list[Path] = []
            env_so = os.environ.get("V24_OUTPROJ_LOCAL_SO", "").strip()
            if env_so:
                cands.append(Path(env_so))
            if so_path is not None:
                cands.append(Path(so_path))
            cands.extend([
                Path(__file__).resolve().parent / "native" / "v24_outproj_local_fla.so",
                Path("/tmp/v24_outproj_local_fla/build/v24_outproj_local_fla.so"),
            ])
            loaded = False
            for c in cands:
                if c.is_file():
                    torch.ops.load_library(str(c))
                    loaded = cls.has_op()
                    if loaded:
                        break
            if not loaded:
                raise FileNotFoundError(f"v24_outproj_local_fla.so not found in {[str(p) for p in cands]}")
        return cls(
            device=device,
            aic_cores=_detect_aic_cores(aic_cores),
            variant=variant,
            rev_m=rev_m,
            uc_a=uc_a,
            uc_w=uc_w,
            uc_c=uc_c,
        )

    def _get_out_buf(self, m_rows: int, n_cols: int) -> torch.Tensor:
        if (
            self._out_buf is None
            or self._out_buf.shape[0] < m_rows
            or self._out_buf.shape[1] != n_cols
        ):
            self._out_buf = torch.empty((m_rows, n_cols), device=self.device, dtype=torch.bfloat16)
        return self._out_buf[:m_rows]

    def run(
        self,
        a_bf16: torch.Tensor,
        w_t_nz: torch.Tensor,
        bias_f32: Optional[torch.Tensor] = None,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        a_in = a_bf16 if a_bf16.is_contiguous() else a_bf16.contiguous()
        m_rows = int(a_in.shape[0])
        n_cols = int(w_t_nz.shape[1])
        c_out = out if out is not None else self._get_out_buf(m_rows, n_cols)
        op_ns = torch.ops.v24_outproj_local_fla
        if self.variant == "fla_b3":
            op_ns.run_fla_b3(a_in, w_t_nz, bias_f32, c_out, self.aic_cores, self.rev_m, self.uc_a, self.uc_w, self.uc_c)
        elif self.variant == "po_bias":
            op_ns.run_po_bias(a_in, w_t_nz, bias_f32, c_out, self.aic_cores, self.rev_m, self.uc_a, self.uc_w, self.uc_c)
        else:
            op_ns.run_fla_b2(a_in, w_t_nz, bias_f32, c_out, self.aic_cores, self.rev_m, self.uc_a, self.uc_w, self.uc_c)
        self.calls += 1
        return c_out
