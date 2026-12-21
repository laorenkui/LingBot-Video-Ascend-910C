"""Weapon #111 (`v111_qkv_bt_resa_bridge`): Drop-in 30B Engine Upgrade over `V108QkvBtMixContext`.

Features:
  - Selectable arm via `V111_QKV_ARM=resa10_k128|resa2_k256|ctrl_k256` (default `resa10_k128`).
  - Strict 64B-aligned `beta_tmp` allocator.
  - GPT-6.3 Section 4.1 Stage 1 direct-write optimization: on Rank 0 (`s_offset == 0` executing BEFORE Part 1),
    allows direct 64B-aligned write of Part 0 (`[0, ceil16(S_local))`) into `beta_fa` (zero `beta_tmp` copy for
    Part 0!) since Part 1 subsequently overwrites any single trailing seam element on the same stream!
  - ZERO bare `assert`.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Any, Optional

import torch
import torch.distributed as dist

try:
    import torch_npu
except ImportError:  # pragma: no cover - offline CPU tests
    torch_npu = None

VALID_V111_ARMS = ("resa10_k128", "resa2_k256", "ctrl_k256", "ctrl_k256_c1")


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
        for k in ("V111_QKV_AIC_CORES", "V108_QKV_AIC_CORES", "V65_QKV_AIC_CORES", "T14_AIC_CORES"):
            v = os.environ.get(k, "")
            if v.isdigit() and int(v) in (20, 24):
                req = int(v)
                break
    if req > 0:
        return min(req, hw_aic) if hw_aic > 0 else req
    return hw_aic if hw_aic > 0 else 20


def _resolve_peer_rank(rank: int, tp_group: Any) -> int:
    peer_local = 1 - int(rank)
    if tp_group is not None and hasattr(dist, "get_global_rank"):
        try:
            return int(dist.get_global_rank(tp_group, peer_local))
        except Exception:
            pass
    return peer_local


def _launch_cross_tp2(src: torch.Tensor, dst: torch.Tensor, *, rank: int, tp_group: Any, use_p2p: bool):
    n = int(src.shape[0])
    if use_p2p:
        peer = _resolve_peer_rank(rank, tp_group)
        tx = dist.P2POp(dist.isend, src, peer, group=tp_group)
        rx = dist.P2POp(dist.irecv, dst, peer, group=tp_group)
        return dist.batch_isend_irecv([tx, rx] if int(rank) == 0 else [rx, tx])
    splits = [0, n] if int(rank) == 0 else [n, 0]
    return [
        dist.all_to_all_single(
            dst, src, output_split_sizes=splits, input_split_sizes=splits, group=tp_group, async_op=True
        )
    ]


class V111QkvBtResAContext:
    """Drop-in `self._v18_qkv` implementation using `v111_qkv_bt_resa.so`."""

    def __init__(
        self,
        device: torch.device,
        aic_cores: int,
        *,
        arm: Optional[str] = None,
        comm_mode: Optional[str] = None,
        uc_x: Optional[bool] = None,
        uc_q: Optional[bool] = None,
        uc_kv: Optional[bool] = None,
        kv_cached_heads: Optional[int] = None,
        v_shift: Optional[float] = None,
        k_shift: Optional[float] = None,
        q_shift: Optional[float] = None,
        k_sign_split: Optional[bool] = None,
        shared_ws: Optional[torch.Tensor] = None,
        ops_ns: Any = None,
    ) -> None:
        eff_arm = (arm if arm is not None else os.environ.get("V111_QKV_ARM", "resa10_k128")).strip().lower()
        if eff_arm not in VALID_V111_ARMS:
            raise ValueError(f"Unsupported V111_QKV_ARM={eff_arm!r}; expected {VALID_V111_ARMS}")
        self.device = device
        self.aic_cores = int(aic_cores)
        self.arm = eff_arm
        self.mode = "nz"
        self.comm_mode = (
            comm_mode if comm_mode is not None else os.environ.get("V20_QKV_COMM_MODE", "p2p1")
        ).strip().lower()
        if self.comm_mode not in ("a2a1", "p2p1", "ag"):
            self.comm_mode = "p2p1"
        self.uc_x = bool(uc_x) if uc_x is not None else os.environ.get("V20_QKV_UC_X", "0") == "1"
        self.uc_q = bool(uc_q) if uc_q is not None else os.environ.get("V20_QKV_UC_Q", "1") == "1"
        self.uc_kv = bool(uc_kv) if uc_kv is not None else os.environ.get("V20_QKV_UC_KV", "0") == "1"
        self.kv_cached_heads = (
            int(kv_cached_heads)
            if kv_cached_heads is not None
            else int(os.environ.get("V65_QKV_KV_CACHED_HEADS", "-1") or "-1")
        )
        self.v_shift = float(v_shift) if v_shift is not None else float(os.environ.get("V65_QKV_V_SHIFT", "0.0") or "0.0")
        self.k_shift = float(k_shift) if k_shift is not None else float(os.environ.get("V108_K_SHIFT", "0.0") or "0.0")
        self.q_shift = float(q_shift) if q_shift is not None else float(os.environ.get("V108_Q_SHIFT", "0.0") or "0.0")
        self.k_sign_split = (
            bool(k_sign_split) if k_sign_split is not None else os.environ.get("V108_K_SIGN_SPLIT", "0") == "1"
        )
        self._ops = ops_ns if ops_ns is not None else torch.ops.v111_qkv_bt_resa
        need_ws = int(self._ops.workspace_bytes(self.aic_cores))
        if shared_ws is not None and shared_ws.device == device and shared_ws.dtype == torch.uint8 and shared_ws.numel() >= need_ws:
            self.ws = shared_ws
        else:
            self.ws = torch.empty((need_ws,), device=device, dtype=torch.uint8)
        self._beta_raw: Optional[torch.Tensor] = None
        self._beta_tmp: Optional[torch.Tensor] = None
        self.calls: int = 0
        self.direct_beta_writes: int = 0
        self.copy_beta_writes: int = 0

    @classmethod
    def create(cls, device: torch.device, *, so_path: str | Path, aic_cores: int = 0, **kwargs) -> "V111QkvBtResAContext":
        if torch_npu is not None:
            npu_lib = Path(torch_npu.__file__).resolve().parent / "lib" / "libtorch_npu.so"
            if npu_lib.is_file():
                ctypes.CDLL(str(npu_lib), mode=ctypes.RTLD_GLOBAL)
        eff_arm = str(kwargs.get("arm", os.environ.get("V111_QKV_ARM", "resa10_k128")) or "resa10_k128").strip().lower()
        if eff_arm == "ctrl_k256_c1":
            so118 = Path(so_path).with_name("v118_qkv_bt_turbo.so")
            if not (hasattr(torch.ops, "v118_qkv_bt_turbo") and hasattr(torch.ops.v118_qkv_bt_turbo, "run_ctrl_k256_c1")):
                torch.ops.load_library(str(so118))
            kwargs = dict(kwargs, ops_ns=torch.ops.v118_qkv_bt_turbo)
        else:
            if not (hasattr(torch.ops, "v111_qkv_bt_resa") and hasattr(torch.ops.v111_qkv_bt_resa, "run_resa10_k128")):
                torch.ops.load_library(str(so_path))
        return cls(device=device, aic_cores=_detect_aic_cores(aic_cores), **kwargs)

    def _get_beta_tmp(self, s_part: int) -> torch.Tensor:
        need = ((int(s_part) + 15) // 16) * 16
        if self._beta_tmp is None or self._beta_tmp.shape[2] < need:
            alloc = ((need + 255) // 256) * 256
            raw = torch.empty((8 * alloc + 16,), device=self.device, dtype=torch.float32)
            rem = int(raw.data_ptr()) % 64
            off = 0 if rem == 0 else (64 - rem) // 4
            self._beta_raw = raw
            self._beta_tmp = raw[off : off + 8 * alloc].view(1, 8, alloc)
        return self._beta_tmp

    def _get_norm_f32(self, attn: Any) -> tuple[torch.Tensor, torch.Tensor]:
        wq = getattr(attn, "_v20_norm_q_f32", None)
        if wq is None or wq.device != attn.norm_q.weight.device:
            raw = attn.norm_q.weight
            wq = raw.float().contiguous() if (raw.dtype != torch.float32 or not raw.is_contiguous()) else raw
            attn._v20_norm_q_f32 = wq
        wk = getattr(attn, "_v20_norm_k_f32", None)
        if wk is None or wk.device != attn.norm_k.weight.device:
            raw = attn.norm_k.weight
            wk = raw.float().contiguous() if (raw.dtype != torch.float32 or not raw.is_contiguous()) else raw
            attn._v20_norm_k_f32 = wk
        return wq, wk

    def _run_part(
        self,
        x_2d: torch.Tensor,
        attn: Any,
        cos_h_fa: torch.Tensor,
        sin_h_fa: torch.Tensor,
        q_fa: torch.Tensor,
        k_fa: torch.Tensor,
        v_fa: torch.Tensor,
        *,
        s_offset: int,
        zero_tail_end: int,
        inv_sc: float,
        qk_factor: float,
        v_shift: Optional[float] = None,
        k_shift: Optional[float] = None,
        q_shift: Optional[float] = None,
        k_sign_split: Optional[bool] = None,
        beta_fa: Optional[torch.Tensor] = None,
        allow_seam_overrun: bool = False,
    ) -> None:
        wq, wk = self._get_norm_f32(attn)
        eps = float(getattr(attn, "_norm_eps", 1e-6))
        w = getattr(attn, "_v20_w_qkv_nz", None)
        if w is None:
            raise RuntimeError("Missing attn._v20_w_qkv_nz (FRACTAL_NZ)")
        eff_v_shift = float(self.v_shift if v_shift is None else v_shift)
        eff_k_shift = float(self.k_shift if k_shift is None else k_shift)
        eff_q_shift = float(self.q_shift if q_shift is None else q_shift)
        eff_ksplit = bool(self.k_sign_split if k_sign_split is None else k_sign_split)
        s_part = int(x_2d.shape[0])

        emit_beta = (beta_fa is not None) and (eff_q_shift != 0.0)
        beta_target: Optional[torch.Tensor] = None
        beta_soff = 0
        need_beta_copy = False
        if emit_beta and beta_fa is not None:
            s_ceil16 = ((s_part + 15) // 16) * 16
            base_aligned64 = (int(beta_fa.data_ptr()) % 64) == 0
            direct_ok = (
                base_aligned64
                and (s_offset % 16 == 0)
                and (s_offset + s_ceil16 <= int(beta_fa.shape[2]))
                and ((s_part % 16 == 0) or allow_seam_overrun or (zero_tail_end >= s_offset + s_ceil16))
            )
            if direct_ok:
                beta_target = beta_fa
                beta_soff = int(s_offset)
                self.direct_beta_writes += 1
            else:
                beta_target = self._get_beta_tmp(s_part)
                beta_soff = 0
                need_beta_copy = True
                self.copy_beta_writes += 1

        fn = getattr(self._ops, f"run_{self.arm}")
        fn(
            x_2d, w, wq, wk, cos_h_fa, sin_h_fa, self.ws, q_fa, k_fa, v_fa,
            int(s_offset), int(zero_tail_end), eps, float(inv_sc), float(qk_factor),
            self.aic_cores, self.uc_x, self.uc_q, self.uc_kv, int(self.kv_cached_heads),
            eff_v_shift, eff_k_shift, eff_q_shift, eff_ksplit,
            beta_target, int(beta_soff),
        )
        if need_beta_copy and beta_fa is not None and beta_target is not None:
            beta_fa[:, :, s_offset : s_offset + s_part].copy_(beta_target[:, :, :s_part])
        self.calls += 1

    def run_attn_pre_tp2(
        self,
        *,
        attn: Any,
        attn_in_local: torch.Tensor,
        ag_buf: torch.Tensor,
        cos_h_fa: torch.Tensor,
        sin_h_fa: torch.Tensor,
        q_fa: torch.Tensor,
        k_fa: torch.Tensor,
        v_fa: torch.Tensor,
        rank: int,
        S_local: int,
        S_real: int,
        S_fa: int,
        inv_sc: float,
        qk_factor: float,
        tp_group: Any,
        v_shift: Optional[float] = None,
        k_shift: Optional[float] = None,
        q_shift: Optional[float] = None,
        k_sign_split: Optional[bool] = None,
        beta_fa: Optional[torch.Tensor] = None,
        **_ignored,
    ) -> None:
        eff_q_shift = float(self.q_shift if q_shift is None else q_shift)
        loc_len = S_local if rank == 0 else (S_real - S_local)
        loc_off = 0 if rank == 0 else S_local
        peer_len = (S_real - S_local) if rank == 0 else S_local
        peer_off = S_local if rank == 0 else 0

        part_kw = dict(
            inv_sc=inv_sc,
            qk_factor=qk_factor,
            v_shift=self.v_shift if v_shift is None else float(v_shift),
            k_shift=self.k_shift if k_shift is None else float(k_shift),
            q_shift=eff_q_shift,
            k_sign_split=self.k_sign_split if k_sign_split is None else bool(k_sign_split),
            beta_fa=beta_fa,
        )

        # Rank 0 executes Part 0 (loc_off=0) FIRST -> allow direct beta_fa write (seam overwritten by Part 1!).
        # Rank 1 executes Part 0 (loc_off=S_local) FIRST -> Part 1 (peer_off=0) executes SECOND so CANNOT overrun!
        if self.comm_mode in ("a2a1", "p2p1"):
            peer_dst = ag_buf[peer_off : peer_off + S_local]
            work_p = _launch_cross_tp2(
                attn_in_local[:S_local], peer_dst, rank=rank, tp_group=tp_group, use_p2p=(self.comm_mode == "p2p1")
            )
            self._run_part(
                attn_in_local[:loc_len], attn, cos_h_fa, sin_h_fa, q_fa, k_fa, v_fa,
                s_offset=loc_off, zero_tail_end=S_fa if (loc_off + loc_len == S_real) else 0,
                allow_seam_overrun=(rank == 0), **part_kw,
            )
            for w in work_p:
                w.wait()
            self._run_part(
                peer_dst[:peer_len], attn, cos_h_fa, sin_h_fa, q_fa, k_fa, v_fa,
                s_offset=peer_off, zero_tail_end=S_fa if (peer_off + peer_len == S_real) else 0,
                allow_seam_overrun=False, **part_kw,
            )
        else:
            work_ag = dist.all_gather_into_tensor(ag_buf, attn_in_local, group=tp_group, async_op=True)
            self._run_part(
                attn_in_local[:loc_len], attn, cos_h_fa, sin_h_fa, q_fa, k_fa, v_fa,
                s_offset=loc_off, zero_tail_end=S_fa if (loc_off + loc_len == S_real) else 0,
                allow_seam_overrun=(rank == 0), **part_kw,
            )
            work_ag.wait()
            self._run_part(
                ag_buf[peer_off : peer_off + peer_len], attn, cos_h_fa, sin_h_fa, q_fa, k_fa, v_fa,
                s_offset=peer_off, zero_tail_end=S_fa if (peer_off + peer_len == S_real) else 0,
                allow_seam_overrun=False, **part_kw,
            )

        if beta_fa is not None and eff_q_shift != 0.0 and S_fa > S_real:
            beta_fa[:, :, S_real:S_fa].zero_()
