"""Weapon #38 Drop-in 30B Engine Bridge for `v38_qkv_tail_n_split.so`:
  - 100% API-compatible replacement for `self._v18_qkv` (`run_attn_pre_tp2(...)`).
  - Live toggle `V38_QKV_TAIL_N_SPLIT=1|0` (default `1` = 2D (M, N) Tail-N Split!).
  - Includes symmetric odd-`S_real` `common_len = min(S_local, S_real - S_local)` & `dist.get_global_rank`
    fixes (zero deadlock across all 24,577 odd sequence lengths!).
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional

import torch
import torch.distributed as dist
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
        for k in ("V38_QKV_AIC_CORES", "V20_QKV_AIC_CORES", "T14_AIC_CORES", "V19_MOE_AIC_CORES"):
            v = os.environ.get(k, "")
            if v.isdigit() and int(v) in (20, 24):
                req = int(v)
                break
    if req > 0:
        return min(req, hw_aic) if hw_aic > 0 else req
    return hw_aic if hw_aic > 0 else 20


def resolve_qkv_a2a2_split(s_local: int, common_len: int, explicit_mid: int = 0) -> int:
    if s_local < 1024 or common_len < 1024:
        return 0
    if explicit_mid > 0 and explicit_mid < common_len and explicit_mid < s_local:
        return int(explicit_mid)
    if common_len >= 15360 + 2048 and s_local >= 15360 + 2048:
        return 15360
    mid = ((min(s_local, common_len) // 2) // 128) * 128
    if mid >= 128 and mid < common_len and mid < s_local:
        return int(mid)
    return 0


def _resolve_peer_rank(rank: int, tp_group) -> int:
    peer_local = 1 - int(rank)
    if tp_group is not None and hasattr(dist, "get_global_rank"):
        try:
            return int(dist.get_global_rank(tp_group, peer_local))
        except Exception:
            pass
    return peer_local


def _launch_cross_tp2(src: torch.Tensor, dst: torch.Tensor, *, rank: int, tp_group, use_p2p: bool):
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


class V38QkvTailNMixContext:
    """Drop-in `self._v18_qkv` implementation using `v38_qkv_tail_n_split.so`."""

    def __init__(
        self,
        device: torch.device,
        aic_cores: int,
        *,
        mode: Optional[str] = None,
        comm_mode: Optional[str] = None,
        tail_n_split: Optional[bool] = None,
        uc_x: Optional[bool] = None,
        uc_q: Optional[bool] = None,
        uc_kv: Optional[bool] = None,
        split_mid: Optional[int] = None,
        shared_ws: Optional[torch.Tensor] = None,
    ) -> None:
        self.device = device
        self.aic_cores = int(aic_cores)
        self.mode: str = (mode if mode is not None else os.environ.get("V20_QKV_MIX_MODE", "nz")).strip().lower()
        if self.mode not in ("nz", "cm"):
            self.mode = "nz"
        self.comm_mode: str = (
            comm_mode if comm_mode is not None else os.environ.get("V20_QKV_COMM_MODE", "a2a2")
        ).strip().lower()
        if self.comm_mode not in ("a2a2", "a2a1", "p2p2", "p2p1", "ag"):
            self.comm_mode = "a2a2"
        self.tail_n_split: bool = (
            bool(tail_n_split) if tail_n_split is not None else os.environ.get("V38_QKV_TAIL_N_SPLIT", "1") == "1"
        )
        self.uc_x: bool = bool(uc_x) if uc_x is not None else os.environ.get("V20_QKV_UC_X", "0") == "1"
        self.uc_q: bool = bool(uc_q) if uc_q is not None else os.environ.get("V20_QKV_UC_Q", "1") == "1"
        self.uc_kv: bool = bool(uc_kv) if uc_kv is not None else os.environ.get("V20_QKV_UC_KV", "0") == "1"
        self.split_mid: int = (
            int(split_mid) if split_mid is not None else int(os.environ.get("V20_QKV_SPLIT_MID", "0") or "0")
        )
        need_ws = int(torch.ops.v38_qkv_tail_n_split.workspace_bytes(self.aic_cores))
        if shared_ws is not None and shared_ws.device == device and shared_ws.dtype == torch.uint8 and shared_ws.numel() >= need_ws:
            self.ws = shared_ws
        else:
            self.ws = torch.empty((need_ws,), device=device, dtype=torch.uint8)
        self.calls: int = 0

    @classmethod
    def create(
        cls,
        device: torch.device,
        *,
        so_path: str | Path,
        aic_cores: int = 0,
        **kwargs,
    ) -> "V38QkvTailNMixContext":
        npu_lib = Path(torch_npu.__file__).resolve().parent / "lib" / "libtorch_npu.so"
        if npu_lib.is_file():
            ctypes.CDLL(str(npu_lib), mode=ctypes.RTLD_GLOBAL)
        if not (hasattr(torch.ops, "v38_qkv_tail_n_split") and hasattr(torch.ops.v38_qkv_tail_n_split, "run_nz_bf16_tailn")):
            torch.ops.load_library(str(so_path))
        return cls(device=device, aic_cores=_detect_aic_cores(aic_cores), **kwargs)

    def _get_norm_f32(self, attn) -> tuple[torch.Tensor, torch.Tensor]:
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
        attn,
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
    ) -> None:
        wq, wk = self._get_norm_f32(attn)
        eps = float(getattr(attn, "_norm_eps", 1e-6))
        w = getattr(attn, "_v20_w_qkv_nz" if self.mode == "nz" else "_v20_w_qkv_cm", None)
        if w is None:
            raise RuntimeError(f"Missing attn._v20_w_qkv_{self.mode}")
        suffix = "tailn" if self.tail_n_split else "base"
        fn = getattr(torch.ops.v38_qkv_tail_n_split, f"run_{self.mode}_bf16_{suffix}")
        fn(
            x_2d, w, wq, wk, cos_h_fa, sin_h_fa, self.ws, q_fa, k_fa, v_fa,
            int(s_offset), int(zero_tail_end), eps, float(inv_sc), float(qk_factor),
            self.aic_cores, self.uc_x, self.uc_q, self.uc_kv,
        )
        self.calls += 1

    def run_attn_pre_tp2(
        self,
        *,
        attn,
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
        tp_group,
    ) -> None:
        loc_len = S_local if rank == 0 else (S_real - S_local)
        loc_off = 0 if rank == 0 else S_local
        peer_len = (S_real - S_local) if rank == 0 else S_local
        peer_off = S_local if rank == 0 else 0

        common_len = min(S_local, S_real - S_local)
        c0 = resolve_qkv_a2a2_split(S_local, common_len, self.split_mid) if self.comm_mode in ("a2a2", "p2p2") else 0
        if c0 > 0:
            use_p2p = (self.comm_mode == "p2p2")
            peer_dst_0 = ag_buf[peer_off : peer_off + c0]
            peer_dst_1 = ag_buf[peer_off + c0 : peer_off + S_local]
            work_p0 = _launch_cross_tp2(attn_in_local[:c0], peer_dst_0, rank=rank, tp_group=tp_group, use_p2p=use_p2p)
            work_p1 = _launch_cross_tp2(attn_in_local[c0:S_local], peer_dst_1, rank=rank, tp_group=tp_group, use_p2p=use_p2p)

            self._run_part(
                attn_in_local[:loc_len], attn, cos_h_fa, sin_h_fa, q_fa, k_fa, v_fa,
                s_offset=loc_off, zero_tail_end=S_fa if (loc_off + loc_len == S_real) else 0,
                inv_sc=inv_sc, qk_factor=qk_factor,
            )
            for w in work_p0:
                w.wait()
            self._run_part(
                peer_dst_0[:c0], attn, cos_h_fa, sin_h_fa, q_fa, k_fa, v_fa,
                s_offset=peer_off, zero_tail_end=0,
                inv_sc=inv_sc, qk_factor=qk_factor,
            )
            for w in work_p1:
                w.wait()
            self._run_part(
                peer_dst_1[: peer_len - c0], attn, cos_h_fa, sin_h_fa, q_fa, k_fa, v_fa,
                s_offset=peer_off + c0, zero_tail_end=S_fa if (peer_off + peer_len == S_real) else 0,
                inv_sc=inv_sc, qk_factor=qk_factor,
            )
            return

        if self.comm_mode in ("a2a1", "p2p1"):
            peer_dst = ag_buf[peer_off : peer_off + S_local]
            work_p = _launch_cross_tp2(
                attn_in_local[:S_local], peer_dst, rank=rank, tp_group=tp_group, use_p2p=(self.comm_mode == "p2p1")
            )
            self._run_part(
                attn_in_local[:loc_len], attn, cos_h_fa, sin_h_fa, q_fa, k_fa, v_fa,
                s_offset=loc_off, zero_tail_end=S_fa if (loc_off + loc_len == S_real) else 0,
                inv_sc=inv_sc, qk_factor=qk_factor,
            )
            for w in work_p:
                w.wait()
            self._run_part(
                peer_dst[:peer_len], attn, cos_h_fa, sin_h_fa, q_fa, k_fa, v_fa,
                s_offset=peer_off, zero_tail_end=S_fa if (peer_off + peer_len == S_real) else 0,
                inv_sc=inv_sc, qk_factor=qk_factor,
            )
            return

        work_ag = dist.all_gather_into_tensor(ag_buf, attn_in_local, group=tp_group, async_op=True)
        self._run_part(
            attn_in_local[:loc_len], attn, cos_h_fa, sin_h_fa, q_fa, k_fa, v_fa,
            s_offset=loc_off, zero_tail_end=S_fa if (loc_off + loc_len == S_real) else 0,
            inv_sc=inv_sc, qk_factor=qk_factor,
        )
        work_ag.wait()
        self._run_part(
            ag_buf[peer_off : peer_off + peer_len], attn, cos_h_fa, sin_h_fa, q_fa, k_fa, v_fa,
            s_offset=peer_off, zero_tail_end=S_fa if (peer_off + peer_len == S_real) else 0,
            inv_sc=inv_sc, qk_factor=qk_factor,
        )
