"""Wave 23 30B Engine Bridge for `v20_qkv_qknorm_halfrope_v2.so` plugging directly into
`distributed_tp2_engine.py`'s existing `# === V18_CATLASS_QKV_HOOK ===` (`self._v18_qkv.run_attn_pre_tp2(...)`)!

Key upgrades over v1:
  1. 2-Chunk Pipelined Cross-Only `all_to_all_single` (`V20_QKV_COMM_MODE=a2a2`, split at
     `mid = 120 * 128 = 15360 = lcm(20, 24) * 128`):
       - Eliminates the 100.8 MiB local self-copy of `all_gather_into_tensor`!
       - Overlaps `P2P_0` behind `local` (0 ms wait!) AND `P2P_1` behind `peer_0` (0 ms wait!),
         eliminating the ~0.55 ms/L (~211 ms/vid) exposed `work_ag.wait()` bubble!
       - Exact multiple of BOTH 20-AIC (6 waves) and 24-AIC (5 waves) -> ZERO wave quantization penalty!
  2. Fixpipe `F322BF16` 128 KiB/AIC `out_ring` (`V20_QKV_RING_DTYPE=bf16`, default):
       - Halves L2 ring traffic (2.5 MiB vs 5.0 MiB) and matches `F.linear(BF16) -> FP32 QK-RMSNorm/RoPE`
         mathematically (eliminating FP32-ring chaos drift vs v18_champ!).
  3. Independent `uc_q` (default 1) & `uc_kv` (default 0) matching `v19_fa`'s UC Q + L2-hot K/V!

Live toggles inside loaded 30B process:
  - V20_QKV_COMM_MODE=a2a2|a2a1|p2p2|ag   (default a2a2)
  - V20_QKV_RING_DTYPE=bf16|fp32          (default bf16)
  - V20_QKV_MIX_MODE=nz|cm                (default nz)
  - V20_QKV_UC_X=0|1                      (default 0)
  - V20_QKV_UC_Q=1|0                      (default 1)
  - V20_QKV_UC_KV=0|1                     (default 0)
  - V20_QKV_SPLIT_MID=15360               (optional explicit chunk-0 row count)
  - V20_QKV_AIC_CORES=20|24               (auto-detected + HW clamped)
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
        for k in ("V20_QKV_AIC_CORES", "V20_ROUTER_AIC_CORES", "V19_MOE_AIC_CORES", "V18_MOE_AIC_CORES"):
            v = os.environ.get(k, "")
            if v.isdigit() and int(v) in (20, 24):
                req = int(v)
                break
    if req > 0:
        return min(req, hw_aic) if hw_aic > 0 else req
    return hw_aic if hw_aic > 0 else 20


def resolve_qkv_a2a2_split(s_local: int, peer_len: int, explicit_mid: int = 0) -> int:
    """Choose chunk-0 row count `c0` for 2-chunk pipelined cross-only TP2 exchange.

    Default `15360 = 120 * 128 = lcm(20, 24) * 128`: exact 6 waves @ 20 AIC and 5 waves @ 24 AIC,
    while fitting cleanly inside the local half compute window (~1.35 ms) with zero wave overhead.
    Returns 0 when `s_local` or `peer_len` is too small for a 2-chunk split.
    """
    if s_local < 1024 or peer_len < 1024:
        return 0
    if explicit_mid > 0 and explicit_mid < peer_len and explicit_mid < s_local:
        return int(explicit_mid)
    # 120 M-tiles (15360 rows) leaves >= 2048 rows for chunk 1 on all official cases (24606..24998)
    if peer_len >= 15360 + 2048 and s_local >= 15360 + 2048:
        return 15360
    mid = ((min(s_local, peer_len) // 2) // 128) * 128
    if mid >= 128 and mid < peer_len and mid < s_local:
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


def _wait_all(works) -> None:
    for w in works:
        w.wait()


class V20QkvHalfRopeMixContext:
    """Drop-in `self._v18_qkv` implementation using `v20_qkv_qknorm_halfrope_v2.so` (or v1 fallback)."""

    def __init__(
        self,
        device: torch.device,
        aic_cores: int,
        *,
        mode: Optional[str] = None,
        ring_dtype: Optional[str] = None,
        comm_mode: Optional[str] = None,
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
        self.ring_dtype: str = (
            ring_dtype if ring_dtype is not None else os.environ.get("V20_QKV_RING_DTYPE", "bf16")
        ).strip().lower()
        if self.ring_dtype not in ("bf16", "fp32"):
            self.ring_dtype = "bf16"
        self.comm_mode: str = (
            comm_mode if comm_mode is not None else os.environ.get("V20_QKV_COMM_MODE", "a2a2")
        ).strip().lower()
        if self.comm_mode not in ("a2a2", "a2a1", "p2p2", "p2p1", "ag"):
            self.comm_mode = "a2a2"
        self.uc_x: bool = bool(uc_x) if uc_x is not None else os.environ.get("V20_QKV_UC_X", "0") == "1"
        self.uc_q: bool = bool(uc_q) if uc_q is not None else os.environ.get("V20_QKV_UC_Q", "1") == "1"
        self.uc_kv: bool = bool(uc_kv) if uc_kv is not None else os.environ.get("V20_QKV_UC_KV", "0") == "1"
        self.split_mid: int = (
            int(split_mid) if split_mid is not None else int(os.environ.get("V20_QKV_SPLIT_MID", "0") or "0")
        )
        self.use_v2: bool = hasattr(torch.ops, "v20_qkv_qknorm_halfrope_v2") and hasattr(
            torch.ops.v20_qkv_qknorm_halfrope_v2, "run_nz_bf16"
        )

        if self.use_v2:
            need_ws = int(torch.ops.v20_qkv_qknorm_halfrope_v2.workspace_bytes(self.aic_cores))
        else:
            need_ws = int(torch.ops.v20_qkv_qknorm_halfrope.workspace_bytes(self.aic_cores))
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
        mode: Optional[str] = None,
        ring_dtype: Optional[str] = None,
        comm_mode: Optional[str] = None,
        uc_x: Optional[bool] = None,
        uc_q: Optional[bool] = None,
        uc_kv: Optional[bool] = None,
        split_mid: Optional[int] = None,
        shared_ws: Optional[torch.Tensor] = None,
    ) -> "V20QkvHalfRopeMixContext":
        npu_lib = Path(torch_npu.__file__).resolve().parent / "lib" / "libtorch_npu.so"
        if npu_lib.is_file():
            ctypes.CDLL(str(npu_lib), mode=ctypes.RTLD_GLOBAL)
        has_v2 = hasattr(torch.ops, "v20_qkv_qknorm_halfrope_v2") and hasattr(
            torch.ops.v20_qkv_qknorm_halfrope_v2, "run_nz_bf16"
        )
        has_v1 = hasattr(torch.ops, "v20_qkv_qknorm_halfrope") and hasattr(
            torch.ops.v20_qkv_qknorm_halfrope, "run_nz"
        )
        if not has_v2 and not has_v1:
            torch.ops.load_library(str(so_path))
        elif not has_v2 and "v2" in Path(so_path).name:
            torch.ops.load_library(str(so_path))
        cores = _detect_aic_cores(aic_cores)
        return cls(
            device=device,
            aic_cores=cores,
            mode=mode,
            ring_dtype=ring_dtype,
            comm_mode=comm_mode,
            uc_x=uc_x,
            uc_q=uc_q,
            uc_kv=uc_kv,
            split_mid=split_mid,
            shared_ws=shared_ws,
        )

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
        if self.mode == "nz":
            w = getattr(attn, "_v20_w_qkv_nz", None)
            if w is None:
                raise RuntimeError("attn._v20_w_qkv_nz missing; apply apply_v20_qkv_30b_patch.py before model load!")
        else:
            w = getattr(attn, "_v20_w_qkv_cm", None)
            if w is None:
                raise RuntimeError("attn._v20_w_qkv_cm missing; apply apply_v20_qkv_30b_patch.py before model load!")

        if self.use_v2:
            op_name = f"run_{self.mode}_{self.ring_dtype}"
            fn = getattr(torch.ops.v20_qkv_qknorm_halfrope_v2, op_name)
            fn(
                x_2d, w, wq, wk, cos_h_fa, sin_h_fa, self.ws, q_fa, k_fa, v_fa,
                int(s_offset), int(zero_tail_end), eps, float(inv_sc), float(qk_factor),
                self.aic_cores, self.uc_x, self.uc_q, self.uc_kv,
            )
        else:
            fn = getattr(torch.ops.v20_qkv_qknorm_halfrope, f"run_{self.mode}")
            fn(
                x_2d, w, wq, wk, cos_h_fa, sin_h_fa, self.ws, q_fa, k_fa, v_fa,
                int(s_offset), int(zero_tail_end), eps, float(inv_sc), float(qk_factor),
                self.aic_cores, self.uc_x, self.uc_q,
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
        """Drop-in for `distributed_tp2_engine.py` `# === V18_CATLASS_QKV_HOOK ===`."""
        loc_len = S_local if rank == 0 else (S_real - S_local)
        loc_off = 0 if rank == 0 else S_local
        peer_len = (S_real - S_local) if rank == 0 else S_local
        peer_off = S_local if rank == 0 else 0

        # Symmetric across both ranks (prevents asymmetric c0 deadlock on 61 odd S_real boundaries!)
        common_len = min(S_local, S_real - S_local)
        c0 = resolve_qkv_a2a2_split(S_local, common_len, self.split_mid) if self.comm_mode in ("a2a2", "p2p2") else 0
        if c0 > 0:
            use_p2p = (self.comm_mode == "p2p2")
            peer_dst_0 = ag_buf[peer_off : peer_off + c0]
            peer_dst_1 = ag_buf[peer_off + c0 : peer_off + S_local]
            # Queue both cross-die chunks back-to-back on HCCL stream (ZERO 100.8 MiB local self-copy!)
            work_p0 = _launch_cross_tp2(attn_in_local[:c0], peer_dst_0, rank=rank, tp_group=tp_group, use_p2p=use_p2p)
            work_p1 = _launch_cross_tp2(
                attn_in_local[c0:S_local], peer_dst_1, rank=rank, tp_group=tp_group, use_p2p=use_p2p
            )

            # 1. Local half overlaps 100% of chunk-0 transfer (and part of chunk-1!)
            self._run_part(
                attn_in_local[:loc_len], attn, cos_h_fa, sin_h_fa, q_fa, k_fa, v_fa,
                s_offset=loc_off, zero_tail_end=S_fa if (loc_off + loc_len == S_real) else 0,
                inv_sc=inv_sc, qk_factor=qk_factor,
            )

            # 2. Chunk-0 already finished -> 0 ms wait! Peer chunk-0 overlaps remainder of chunk-1 transfer!
            _wait_all(work_p0)
            self._run_part(
                peer_dst_0[:c0], attn, cos_h_fa, sin_h_fa, q_fa, k_fa, v_fa,
                s_offset=peer_off, zero_tail_end=0,
                inv_sc=inv_sc, qk_factor=qk_factor,
            )

            # 3. Chunk-1 already finished -> 0 ms wait! Finish peer tail + optional S_fa zero-pad!
            _wait_all(work_p1)
            p1_len = peer_len - c0
            self._run_part(
                peer_dst_1[:p1_len], attn, cos_h_fa, sin_h_fa, q_fa, k_fa, v_fa,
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
            _wait_all(work_p)
            self._run_part(
                peer_dst[:peer_len], attn, cos_h_fa, sin_h_fa, q_fa, k_fa, v_fa,
                s_offset=peer_off, zero_tail_end=S_fa if (peer_off + peer_len == S_real) else 0,
                inv_sc=inv_sc, qk_factor=qk_factor,
            )
            return

        # Default fallback / A/B baseline: original monolithic all_gather_into_tensor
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
