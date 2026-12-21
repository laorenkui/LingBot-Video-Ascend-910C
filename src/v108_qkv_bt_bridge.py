"""Weapon `#108A-BT QKV` Drop-in 30B Engine Bridge (`v108_qkv_bt.so`):
  - 100% API-compatible upgrade over `V65QkvDualHeadMixContext`.
  - Adds independent `q_shift`, `k_shift`, `k_sign_split` (AllPos vs ZeroDC), `v_bf16r`, and
    64B-cacheline race-free exact quantized-K FP32 `beta_fa [1, 8, S_fa]` emission!
  - Handles odd `S_local` (e.g., `ex1: S_local=24607`) with ZERO DataCopyPad races:
      * Aligned parts (`s_offset % 16 == 0` and `s_offset + ceil16(s_part) <= S_fa`) write DIRECTLY into `beta_fa`!
      * Odd-offset parts (`s_offset % 16 != 0`) write 64B-aligned into `self.beta_tmp` (`<=0.76 MiB`) and slice-copy in ~0.5 us!
      * Dead tail `[S_real, S_fa)` is zeroed cleanly on `beta_fa` so dead K keys have `b_j = 0.0f`.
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
        for k in ("V108_QKV_AIC_CORES", "V65_QKV_AIC_CORES", "V38_QKV_AIC_CORES", "T14_AIC_CORES"):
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


class V108QkvBtMixContext:
    """Drop-in `self._v18_qkv` implementation using `v108_qkv_bt.so`."""

    def __init__(
        self,
        device: torch.device,
        aic_cores: int,
        *,
        mode: Optional[str] = None,
        comm_mode: Optional[str] = None,
        dual_head: Optional[bool] = None,
        shuffle_k: Optional[bool] = None,
        uc_x: Optional[bool] = None,
        uc_q: Optional[bool] = None,
        uc_kv: Optional[bool] = None,
        kv_cached_heads: Optional[int] = None,
        v_shift: Optional[float] = None,
        k_shift: Optional[float] = None,
        q_shift: Optional[float] = None,
        k_sign_split: Optional[bool] = None,
        v_bf16r: Optional[bool] = None,
        split_mid: Optional[int] = None,
        shared_ws: Optional[torch.Tensor] = None,
    ) -> None:
        self.device = device
        self.aic_cores = int(aic_cores)
        self.mode: str = (mode if mode is not None else os.environ.get("V20_QKV_MIX_MODE", "nz")).strip().lower()
        if self.mode not in ("nz", "cm"):
            self.mode = "nz"
        self.comm_mode: str = (
            comm_mode if comm_mode is not None else os.environ.get("V20_QKV_COMM_MODE", "p2p1")
        ).strip().lower()
        if self.comm_mode not in ("a2a2", "a2a1", "p2p2", "p2p1", "ag"):
            self.comm_mode = "p2p1"
        self.dual_head: bool = (
            bool(dual_head) if dual_head is not None else os.environ.get("V65_QKV_DUAL_HEAD", "1") == "1"
        )
        self.shuffle_k: bool = (
            bool(shuffle_k) if shuffle_k is not None else os.environ.get("V65_QKV_SHUFFLE_K", "0") == "1"
        )
        self.uc_x: bool = bool(uc_x) if uc_x is not None else os.environ.get("V20_QKV_UC_X", "0") == "1"
        self.uc_q: bool = bool(uc_q) if uc_q is not None else os.environ.get("V20_QKV_UC_Q", "1") == "1"
        self.uc_kv: bool = bool(uc_kv) if uc_kv is not None else os.environ.get("V20_QKV_UC_KV", "0") == "1"
        self.kv_cached_heads: int = (
            int(kv_cached_heads)
            if kv_cached_heads is not None
            else int(os.environ.get("V65_QKV_KV_CACHED_HEADS", "-1") or "-1")
        )
        self.v_shift: float = (
            float(v_shift)
            if v_shift is not None
            else float(os.environ.get("V65_QKV_V_SHIFT", "0.0") or "0.0")
        )
        self.k_shift: float = (
            float(k_shift)
            if k_shift is not None
            else float(os.environ.get("V108_K_SHIFT", os.environ.get("V105_K_SHIFT", "0.0")) or "0.0")
        )
        self.q_shift: float = (
            float(q_shift)
            if q_shift is not None
            else float(os.environ.get("V108_Q_SHIFT", "0.0") or "0.0")
        )
        self.k_sign_split: bool = (
            bool(k_sign_split)
            if k_sign_split is not None
            else os.environ.get("V108_K_SIGN_SPLIT", "0") == "1"
        )
        self.v_bf16r: bool = (
            bool(v_bf16r)
            if v_bf16r is not None
            else os.environ.get("V108_V_BF16R", "0") == "1"
        )
        self.split_mid: int = (
            int(split_mid) if split_mid is not None else int(os.environ.get("V20_QKV_SPLIT_MID", "0") or "0")
        )
        need_ws = int(torch.ops.v108_qkv_bt.workspace_bytes(self.aic_cores))
        if shared_ws is not None and shared_ws.device == device and shared_ws.dtype == torch.uint8 and shared_ws.numel() >= need_ws:
            self.ws = shared_ws
        else:
            self.ws = torch.empty((need_ws,), device=device, dtype=torch.uint8)
        self._beta_tmp: Optional[torch.Tensor] = None
        self.calls: int = 0

    @classmethod
    def create(
        cls,
        device: torch.device,
        *,
        so_path: str | Path,
        aic_cores: int = 0,
        **kwargs,
    ) -> "V108QkvBtMixContext":
        npu_lib = Path(torch_npu.__file__).resolve().parent / "lib" / "libtorch_npu.so"
        if npu_lib.is_file():
            ctypes.CDLL(str(npu_lib), mode=ctypes.RTLD_GLOBAL)
        if not (hasattr(torch.ops, "v108_qkv_bt") and hasattr(torch.ops.v108_qkv_bt, "run_nz_bf16_tailn_dual")):
            torch.ops.load_library(str(so_path))
        return cls(device=device, aic_cores=_detect_aic_cores(aic_cores), **kwargs)

    def _get_beta_tmp(self, s_part: int) -> torch.Tensor:
        need = ((int(s_part) + 15) // 16) * 16
        if self._beta_tmp is None or self._beta_tmp.shape[2] < need:
            alloc = ((need + 255) // 256) * 256
            self._beta_tmp = torch.empty((1, 8, alloc), device=self.device, dtype=torch.float32)
        return self._beta_tmp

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

    def _select_op(self):
        ns = torch.ops.v108_qkv_bt
        if self.mode == "cm":
            return ns.run_cm_bf16_tailn_dual
        if not self.dual_head:
            return ns.run_nz_bf16_tailn_base
        if self.shuffle_k:
            return ns.run_nz_bf16_tailn_dual_shufk
        return ns.run_nz_bf16_tailn_dual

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
        v_shift: Optional[float] = None,
        k_shift: Optional[float] = None,
        q_shift: Optional[float] = None,
        k_sign_split: Optional[bool] = None,
        v_bf16r: Optional[bool] = None,
        beta_fa: Optional[torch.Tensor] = None,
    ) -> None:
        wq, wk = self._get_norm_f32(attn)
        eps = float(getattr(attn, "_norm_eps", 1e-6))
        w = getattr(attn, "_v20_w_qkv_nz" if self.mode == "nz" else "_v20_w_qkv_cm", None)
        if w is None:
            raise RuntimeError(f"Missing attn._v20_w_qkv_{self.mode}")
        eff_v_shift = float(self.v_shift if v_shift is None else v_shift)
        eff_k_shift = float(self.k_shift if k_shift is None else k_shift)
        eff_q_shift = float(self.q_shift if q_shift is None else q_shift)
        eff_ksplit = bool(self.k_sign_split if k_sign_split is None else k_sign_split)
        eff_vbf16r = bool(self.v_bf16r if v_bf16r is None else v_bf16r)
        s_part = int(x_2d.shape[0])

        if eff_q_shift != 0.0 and beta_fa is None:
            raise RuntimeError(f"V108QkvBtMixContext: q_shift={eff_q_shift} requires a live FP32 beta_fa buffer (zero half-transform guard)")
        emit_beta = (beta_fa is not None) and (eff_q_shift != 0.0)
        beta_target: Optional[torch.Tensor] = None
        beta_soff = 0
        need_beta_copy = False
        if emit_beta:
            s_ceil16 = ((s_part + 15) // 16) * 16
            # Direct 64B-aligned write into beta_fa ONLY when both s_offset and [s_offset, s_offset+ceil16) are safe
            # AND s_part is a multiple of 16 (or we are at the tail [s_real..s_fa) where overwriting padded tail is safe).
            direct_ok = (
                (s_offset % 16 == 0)
                and (s_offset + s_ceil16 <= int(beta_fa.shape[2]))
                and ((s_part % 16 == 0) or (zero_tail_end >= s_offset + s_ceil16))
            )
            if direct_ok:
                beta_target = beta_fa
                beta_soff = int(s_offset)
            else:
                beta_target = self._get_beta_tmp(s_part)
                beta_soff = 0
                need_beta_copy = True

        fn = self._select_op()
        fn(
            x_2d, w, wq, wk, cos_h_fa, sin_h_fa, self.ws, q_fa, k_fa, v_fa,
            int(s_offset), int(zero_tail_end), eps, float(inv_sc), float(qk_factor),
            self.aic_cores, self.uc_x, self.uc_q, self.uc_kv, int(self.kv_cached_heads),
            eff_v_shift, eff_k_shift, eff_q_shift, eff_ksplit, eff_vbf16r,
            beta_target, int(beta_soff),
        )
        if need_beta_copy and beta_fa is not None and beta_target is not None:
            beta_fa[:, :, s_offset : s_offset + s_part].copy_(beta_target[:, :, :s_part])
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
        v_shift: Optional[float] = None,
        k_shift: Optional[float] = None,
        q_shift: Optional[float] = None,
        k_sign_split: Optional[bool] = None,
        v_bf16r: Optional[bool] = None,
        beta_fa: Optional[torch.Tensor] = None,
    ) -> None:
        eff_v_shift = float(self.v_shift if v_shift is None else v_shift)
        eff_k_shift = float(self.k_shift if k_shift is None else k_shift)
        eff_q_shift = float(self.q_shift if q_shift is None else q_shift)
        eff_ksplit = bool(self.k_sign_split if k_sign_split is None else k_sign_split)
        eff_vbf16r = bool(self.v_bf16r if v_bf16r is None else v_bf16r)

        loc_len = S_local if rank == 0 else (S_real - S_local)
        loc_off = 0 if rank == 0 else S_local
        peer_len = (S_real - S_local) if rank == 0 else S_local
        peer_off = S_local if rank == 0 else 0

        part_kw = dict(
            inv_sc=inv_sc,
            qk_factor=qk_factor,
            v_shift=eff_v_shift,
            k_shift=eff_k_shift,
            q_shift=eff_q_shift,
            k_sign_split=eff_ksplit,
            v_bf16r=eff_vbf16r,
            beta_fa=beta_fa,
        )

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
                s_offset=loc_off, zero_tail_end=S_fa if (loc_off + loc_len == S_real) else 0, **part_kw,
            )
            for w in work_p0:
                w.wait()
            self._run_part(
                peer_dst_0[:c0], attn, cos_h_fa, sin_h_fa, q_fa, k_fa, v_fa,
                s_offset=peer_off, zero_tail_end=0, **part_kw,
            )
            for w in work_p1:
                w.wait()
            self._run_part(
                peer_dst_1[: peer_len - c0], attn, cos_h_fa, sin_h_fa, q_fa, k_fa, v_fa,
                s_offset=peer_off + c0, zero_tail_end=S_fa if (peer_off + peer_len == S_real) else 0, **part_kw,
            )
        elif self.comm_mode in ("a2a1", "p2p1"):
            peer_dst = ag_buf[peer_off : peer_off + S_local]
            work_p = _launch_cross_tp2(
                attn_in_local[:S_local], peer_dst, rank=rank, tp_group=tp_group, use_p2p=(self.comm_mode == "p2p1")
            )
            self._run_part(
                attn_in_local[:loc_len], attn, cos_h_fa, sin_h_fa, q_fa, k_fa, v_fa,
                s_offset=loc_off, zero_tail_end=S_fa if (loc_off + loc_len == S_real) else 0, **part_kw,
            )
            for w in work_p:
                w.wait()
            self._run_part(
                peer_dst[:peer_len], attn, cos_h_fa, sin_h_fa, q_fa, k_fa, v_fa,
                s_offset=peer_off, zero_tail_end=S_fa if (peer_off + peer_len == S_real) else 0, **part_kw,
            )
        else:
            work_ag = dist.all_gather_into_tensor(ag_buf, attn_in_local, group=tp_group, async_op=True)
            self._run_part(
                attn_in_local[:loc_len], attn, cos_h_fa, sin_h_fa, q_fa, k_fa, v_fa,
                s_offset=loc_off, zero_tail_end=S_fa if (loc_off + loc_len == S_real) else 0, **part_kw,
            )
            work_ag.wait()
            self._run_part(
                ag_buf[peer_off : peer_off + peer_len], attn, cos_h_fa, sin_h_fa, q_fa, k_fa, v_fa,
                s_offset=peer_off, zero_tail_end=S_fa if (peer_off + peer_len == S_real) else 0, **part_kw,
            )

        if beta_fa is not None and eff_q_shift != 0.0 and S_fa > S_real:
            beta_fa[:, :, S_real:S_fa].zero_()
