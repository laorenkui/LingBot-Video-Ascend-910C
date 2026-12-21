"""Weapon #124 (`v124_qkv_bt_apex_bridge`): Zero-BetaCopy, Zero-BetaZero, Zero-Alloc Drop-In QKV Bridge!

Drop-in replacement for `engine._v18_qkv`:
  - ZERO `beta_tmp`, ZERO `beta_fa.copy_()` (eliminates 2/L on rank 1 + 1/L on rank 0!),
    ZERO `beta_fa[:, :, S_real:S_fa].zero_()` (fused directly into QKV `ZeroTailRows()`!).
  - Zero per-layer Python object allocations (pre-bound `_run_fn`, cached `_peer_rank` & pow2 multipliers).
  - Supports ALL 3 `#124` arms (`ctrl_k256_c1_bs`, `ctrl_k256_c1_bs_addr`, `ctrl_k256_c1_ref`) + `#121` pow2 scaling.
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
except ImportError:
    torch_npu = None

VALID_POW2 = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
VALID_V124_ARMS = ("ctrl_k256_c1_bs", "ctrl_k256_c1_bs_addr", "ctrl_k256_c1_ref")


def _parse_pow2_env(name: str, default: float = 1.0) -> float:
    raw = os.environ.get(name, "").strip()
    val = float(raw) if raw else float(default)
    if val not in VALID_POW2:
        raise ValueError(f"Invalid {name}={val!r}; must be in {VALID_POW2}")
    return val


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
        for k in ("V124_QKV_AIC_CORES", "V121_QKV_AIC_CORES", "V118_QKV_AIC_CORES", "T14_AIC_CORES"):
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


class V124QkvBtApexContext:
    """Zero-BetaCopy, Zero-BetaZero, Zero-Alloc drop-in `engine._v18_qkv` context."""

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
        uc_x_local: Optional[bool] = None,
        kv_cached_heads_local: Optional[int] = None,
        uc_x_peer: Optional[bool] = None,
        kv_cached_heads_peer: Optional[int] = None,
        v_shift: Optional[float] = None,
        k_shift: Optional[float] = None,
        q_shift: Optional[float] = None,
        beta_const: Optional[float] = None,
        qk_recip_pow2: Optional[float] = None,
        v_pow2: Optional[float] = None,
        shared_ws: Optional[torch.Tensor] = None,
        ops_ns: Any = None,
    ) -> None:
        eff_arm = (arm if arm is not None else os.environ.get("V124_QKV_ARM", "ctrl_k256_c1_bs")).strip().lower()
        if eff_arm not in VALID_V124_ARMS:
            raise ValueError(f"Unsupported V124_QKV_ARM={eff_arm!r}; expected {VALID_V124_ARMS}")
        self.device = device
        self.aic_cores = int(aic_cores)
        self.arm = eff_arm
        self.mode = "nz"
        self.comm_mode = (comm_mode if comm_mode is not None else os.environ.get("V20_QKV_COMM_MODE", "p2p1")).strip().lower()
        if self.comm_mode not in ("a2a1", "p2p1", "ag"):
            self.comm_mode = "p2p1"
        self.uc_x = bool(uc_x) if uc_x is not None else os.environ.get("V20_QKV_UC_X", "0") == "1"
        self.uc_q = bool(uc_q) if uc_q is not None else os.environ.get("V20_QKV_UC_Q", "1") == "1"
        self.uc_kv = bool(uc_kv) if uc_kv is not None else os.environ.get("V20_QKV_UC_KV", "0") == "1"
        if kv_cached_heads is not None:
            self.kv_cached_heads = int(kv_cached_heads)
        else:
            raw_kvc = os.environ.get("V65_QKV_KV_CACHED_HEADS", "").strip() or os.environ.get("V65_QKV_KVC", "").strip() or "-1"
            self.kv_cached_heads = int(raw_kvc)

        def _v156_bool(arg_v: Optional[bool], env_name: str, fallback: bool) -> bool:
            if arg_v is not None:
                return bool(arg_v)
            raw_b = os.environ.get(env_name, "").strip().lower()
            if not raw_b or raw_b in ("inherit", "default", "none"):
                return bool(fallback)
            if raw_b in ("1", "true"):
                return True
            if raw_b in ("0", "false"):
                return False
            raise ValueError(f"Invalid {env_name}={raw_b!r}: expected '', '0', or '1'")

        def _v156_kvc(arg_v: Optional[int], env_name: str, fallback: int) -> int:
            if arg_v is not None:
                val_i = int(arg_v)
            else:
                raw_i = os.environ.get(env_name, "").strip().lower()
                if not raw_i or raw_i in ("inherit", "default", "none"):
                    return int(fallback)
                val_i = int(raw_i)
            if val_i < -1 or val_i > 8:
                raise ValueError(f"Invalid {env_name}={val_i!r}: expected integer in [-1, 8]")
            return val_i

        self.uc_x_local: bool = _v156_bool(uc_x_local, "V156_QKV_UC_X_LOCAL", self.uc_x)
        self.kv_cached_heads_local: int = _v156_kvc(kv_cached_heads_local, "V156_QKV_KVC_LOCAL", self.kv_cached_heads)
        self.uc_x_peer: bool = _v156_bool(uc_x_peer, "V156_QKV_UC_X_PEER", self.uc_x)
        self.kv_cached_heads_peer: int = _v156_kvc(kv_cached_heads_peer, "V156_QKV_KVC_PEER", self.kv_cached_heads)
        self.v_shift = float(v_shift) if v_shift is not None else float(os.environ.get("V65_QKV_V_SHIFT", "2.35") or "2.35")
        self.k_shift = float(k_shift) if k_shift is not None else float(os.environ.get("V108_K_SHIFT", "3.0") or "3.0")
        self.q_shift = float(q_shift) if q_shift is not None else float(os.environ.get("V108_Q_SHIFT", "3.0") or "3.0")
        self.beta_const = float(beta_const) if beta_const is not None else float(os.environ.get("V140_BETA_CONST", "0.0") or "0.0")
        self.qk_recip_pow2 = float(qk_recip_pow2) if qk_recip_pow2 is not None else _parse_pow2_env("V121_QK_RECIP_POW2", 1.0)
        self.k_recip_pow2 = 1.0 / self.qk_recip_pow2
        self.v_pow2 = float(v_pow2) if v_pow2 is not None else _parse_pow2_env("V121_V_POW2", 1.0)
        self._ops = ops_ns if ops_ns is not None else torch.ops.v124_qkv_bt_apex
        self._run_fn = getattr(self._ops, f"run_{self.arm}")
        need_ws = int(self._ops.workspace_bytes(self.aic_cores))
        if shared_ws is not None and shared_ws.device == device and shared_ws.dtype == torch.uint8 and shared_ws.numel() >= need_ws:
            self.ws = shared_ws
        else:
            self.ws = torch.empty((need_ws,), device=device, dtype=torch.uint8)
        self._peer_cache: dict[tuple[int, int], int] = {}
        self._supports_v93_and_shift: bool = True
        self.calls: int = 0
        self.direct_beta_writes: int = 0
        self.copy_beta_writes: int = 0
        self.zero_tail_beta_calls: int = 0
        self.early_p2p_hits: int = 0

    @classmethod
    def create(cls, device: torch.device, *, so_path: str | Path, aic_cores: int = 0, **kwargs) -> "V124QkvBtApexContext":
        if torch_npu is not None:
            npu_lib = Path(torch_npu.__file__).resolve().parent / "lib" / "libtorch_npu.so"
            if npu_lib.is_file():
                ctypes.CDLL(str(npu_lib), mode=ctypes.RTLD_GLOBAL)
        torch.ops.load_library(str(so_path))
        return cls(device=device, aic_cores=_detect_aic_cores(aic_cores), **kwargs)

    def cache_policy_summary(self) -> str:
        return (
            f"loc(uc_x={int(self.uc_x_local)},kvc={self.kv_cached_heads_local})|"
            f"peer(uc_x={int(self.uc_x_peer)},kvc={self.kv_cached_heads_peer})"
        )

    def _get_peer(self, rank: int, tp_group: Any) -> int:
        key = (int(rank), id(tp_group))
        peer = self._peer_cache.get(key)
        if peer is None:
            peer = _resolve_peer_rank(rank, tp_group)
            self._peer_cache[key] = peer
        return peer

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
        v_shift: float,
        k_shift: float,
        q_shift: float,
        beta_const: float,
        beta_fa: Optional[torch.Tensor],
        uc_x_part: Optional[bool] = None,
        kv_cached_heads_part: Optional[int] = None,
    ) -> None:
        wq, wk = self._get_norm_f32(attn)
        eps = float(getattr(attn, "_norm_eps", 1e-6))
        w = getattr(attn, "_v20_w_qkv_nz", None)
        if w is None:
            raise RuntimeError("Missing attn._v20_w_qkv_nz (FRACTAL_NZ)")

        qp = self.qk_recip_pow2
        kp = self.k_recip_pow2
        vp = self.v_pow2
        eff_q_factor = float(qk_factor) * qp
        eff_k_factor = float(qk_factor) * kp
        eff_q_shift = float(q_shift) * qp
        eff_k_shift = float(k_shift) * kp
        eff_v_inv = float(inv_sc) * vp
        eff_v_shift = float(v_shift) * vp
        eff_beta_const = float(beta_const)

        if (eff_q_shift != 0.0 or eff_beta_const != 0.0) and beta_fa is None:
            raise RuntimeError(f"P0 Guard: q_shift={eff_q_shift}/beta_const={eff_beta_const} requires non-None beta_fa!")

        beta_target = beta_fa if (beta_fa is not None and (eff_q_shift != 0.0 or eff_beta_const != 0.0)) else None
        if beta_target is not None:
            self.direct_beta_writes += 1

        eff_uc_x = self.uc_x if uc_x_part is None else bool(uc_x_part)
        eff_kvc = self.kv_cached_heads if kv_cached_heads_part is None else int(kv_cached_heads_part)
        self._run_fn(
            x_2d, w, wq, wk, cos_h_fa, sin_h_fa, self.ws, q_fa, k_fa, v_fa,
            int(s_offset), int(zero_tail_end), eps, eff_v_inv, eff_q_factor,
            self.aic_cores, eff_uc_x, self.uc_q, self.uc_kv, int(eff_kvc),
            eff_v_shift, eff_k_shift, eff_q_shift, False,
            beta_target, int(s_offset), eff_k_factor, eff_beta_const,
        )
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
        beta_const: Optional[float] = None,
        beta_fa: Optional[torch.Tensor] = None,
        early_p2p: Optional[tuple[Any, ...]] = None,
        **_ignored,
    ) -> None:
        vsh = self.v_shift if v_shift is None else float(v_shift)
        ksh = self.k_shift if k_shift is None else float(k_shift)
        qsh = self.q_shift if q_shift is None else float(q_shift)
        bc = self.beta_const if beta_const is None else float(beta_const)
        if (qsh != 0.0 or bc != 0.0) and beta_fa is None:
            raise RuntimeError(f"P0 Guard: q_shift={qsh}/beta_const={bc} requires non-None beta_fa!")

        if rank == 0:
            loc_len, loc_off = S_local, 0
            peer_len, peer_off = S_real - S_local, S_local
        else:
            loc_len, loc_off = S_real - S_local, S_local
            peer_len, peer_off = S_local, 0

        zt_loc = S_fa if (loc_off + loc_len == S_real) else 0
        zt_peer = S_fa if (peer_off + peer_len == S_real) else 0

        if self.comm_mode in ("a2a1", "p2p1"):
            peer_dst = ag_buf[peer_off : peer_off + S_local]
            src_send = attn_in_local[:S_local]
            _use_ep = False
            _ep_works: list[Any] = []
            _ep_cut = 0
            if early_p2p is not None and len(early_p2p) >= 5:
                _ep_cut_c, _ep_w_c, _ep_sptr, _ep_aptr, _ep_p2p = early_p2p[:5]
                if (
                    0 < int(_ep_cut_c) < int(S_local)
                    and int(src_send.data_ptr()) == int(_ep_sptr)
                    and int(ag_buf.data_ptr()) == int(_ep_aptr)
                    and bool(_ep_p2p) == (self.comm_mode == "p2p1")
                ):
                    _use_ep = True
                    _ep_cut = int(_ep_cut_c)
                    _ep_works = list(_ep_w_c) if isinstance(_ep_w_c, (list, tuple)) else ([_ep_w_c] if _ep_w_c is not None else [])
                elif _ep_w_c is not None:
                    for _w_drop in (_ep_w_c if isinstance(_ep_w_c, (list, tuple)) else [_ep_w_c]):
                        _w_drop.wait()
            if _use_ep:
                _suf_src = src_send[_ep_cut:S_local]
                _suf_dst = peer_dst[_ep_cut:S_local]
                if self.comm_mode == "p2p1":
                    peer = self._get_peer(rank, tp_group)
                    tx = dist.P2POp(dist.isend, _suf_src, peer, group=tp_group)
                    rx = dist.P2POp(dist.irecv, _suf_dst, peer, group=tp_group)
                    work_p = dist.batch_isend_irecv([tx, rx] if rank == 0 else [rx, tx])
                else:
                    rem = int(S_local) - _ep_cut
                    splits = [0, rem] if rank == 0 else [rem, 0]
                    work_p = [dist.all_to_all_single(_suf_dst, _suf_src, output_split_sizes=splits, input_split_sizes=splits, group=tp_group, async_op=True)]
                self.early_p2p_hits += 1
            elif self.comm_mode == "p2p1":
                peer = self._get_peer(rank, tp_group)
                tx = dist.P2POp(dist.isend, src_send, peer, group=tp_group)
                rx = dist.P2POp(dist.irecv, peer_dst, peer, group=tp_group)
                work_p = dist.batch_isend_irecv([tx, rx] if rank == 0 else [rx, tx])
            else:
                splits = [0, S_local] if rank == 0 else [S_local, 0]
                work_p = [dist.all_to_all_single(peer_dst, src_send, output_split_sizes=splits, input_split_sizes=splits, group=tp_group, async_op=True)]
            self._run_part(
                attn_in_local[:loc_len], attn, cos_h_fa, sin_h_fa, q_fa, k_fa, v_fa,
                s_offset=loc_off, zero_tail_end=zt_loc, inv_sc=inv_sc, qk_factor=qk_factor,
                v_shift=vsh, k_shift=ksh, q_shift=qsh, beta_const=bc, beta_fa=beta_fa,
                uc_x_part=self.uc_x_local, kv_cached_heads_part=self.kv_cached_heads_local,
            )
            for w in _ep_works:
                w.wait()
            for w in work_p:
                w.wait()
            self._run_part(
                peer_dst[:peer_len], attn, cos_h_fa, sin_h_fa, q_fa, k_fa, v_fa,
                s_offset=peer_off, zero_tail_end=zt_peer, inv_sc=inv_sc, qk_factor=qk_factor,
                v_shift=vsh, k_shift=ksh, q_shift=qsh, beta_const=bc, beta_fa=beta_fa,
                uc_x_part=self.uc_x_peer, kv_cached_heads_part=self.kv_cached_heads_peer,
            )
        else:
            if early_p2p is not None and len(early_p2p) > 1 and early_p2p[1] is not None:
                for _w_drop in (early_p2p[1] if isinstance(early_p2p[1], (list, tuple)) else [early_p2p[1]]):
                    _w_drop.wait()
            work_ag = dist.all_gather_into_tensor(ag_buf, attn_in_local, group=tp_group, async_op=True)
            self._run_part(
                attn_in_local[:loc_len], attn, cos_h_fa, sin_h_fa, q_fa, k_fa, v_fa,
                s_offset=loc_off, zero_tail_end=zt_loc, inv_sc=inv_sc, qk_factor=qk_factor,
                v_shift=vsh, k_shift=ksh, q_shift=qsh, beta_const=bc, beta_fa=beta_fa,
                uc_x_part=self.uc_x_local, kv_cached_heads_part=self.kv_cached_heads_local,
            )
            work_ag.wait()
            self._run_part(
                ag_buf[peer_off : peer_off + peer_len], attn, cos_h_fa, sin_h_fa, q_fa, k_fa, v_fa,
                s_offset=peer_off, zero_tail_end=zt_peer, inv_sc=inv_sc, qk_factor=qk_factor,
                v_shift=vsh, k_shift=ksh, q_shift=qsh, beta_const=bc, beta_fa=beta_fa,
                uc_x_part=self.uc_x_peer, kv_cached_heads_part=self.kv_cached_heads_peer,
            )
        # ZERO beta_fa[:, :, S_real:S_fa].zero_() needed — fused inside ZeroTailRows()!
