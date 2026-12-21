"""Drop-in 30B Bridge Upgrade for Weapon #19 (`v24_qkv_partial_a.so`) + `v20_qkv_qknorm_halfrope_v2.so` fallback.

Plugs directly into `distributed_tp2_engine.py`'s `# === V18_CATLASS_QKV_HOOK ===` (`self._v18_qkv.run_attn_pre_tp2(...)`):
  - Binds `self._qkv_fn` once at init (ZERO per-layer `getattr` overhead across 384 layers/vid!).
  - Supports `V24_QKV_VARIANT=po|po128|pa6|pa8|pa10` (default `po128` when `v24_qkv_partial_a.so` is loaded).
  - Preserves all TP2 comm modes (`p2p1`, `p2p2`, `a2a1`, `a2a2`, `ag`), default `p2p1` (silicon optimal!).
  - Sizes workspace dynamically via `max(v24_ws, v20_ws)`.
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
except ImportError:  # pragma: no cover
    torch_npu = None


VARIANT_MAP = {
    "po": "run_nz_bf16_po",
    "po128": "run_nz_bf16_po128",
    "pa6": "run_nz_bf16_pa6",
    "pa8": "run_nz_bf16_pa8",
    "pa10": "run_nz_bf16_pa10",
}


def _detect_aic_cores(explicit: int = 0) -> int:
    hw_aic = 0
    if torch_npu is not None and hasattr(torch, "npu"):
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
        for k in ("V24_QKV_AIC_CORES", "V20_QKV_AIC_CORES", "V20_ROUTER_AIC_CORES", "V19_MOE_AIC_CORES", "V18_MOE_AIC_CORES"):
            v = os.environ.get(k, "")
            if v.isdigit() and int(v) in (20, 24):
                req = int(v)
                break
    if req > 0:
        return min(req, hw_aic) if hw_aic > 0 else req
    return hw_aic if hw_aic > 0 else 20


def resolve_qkv_a2a2_split(s_local: int, peer_len: int, explicit_mid: int = 0) -> int:
    if s_local < 1024 or peer_len < 1024:
        return 0
    if explicit_mid > 0 and explicit_mid < peer_len and explicit_mid < s_local:
        return int(explicit_mid)
    if peer_len >= 15360 + 2048 and s_local >= 15360 + 2048:
        return 15360
    mid = ((min(s_local, peer_len) // 2) // 128) * 128
    if mid >= 128 and mid < peer_len and mid < s_local:
        return int(mid)
    return 0


def _resolve_peer_rank(rank: int, tp_group) -> int:
    local_peer = 1 - int(rank)
    if tp_group is not None and dist.is_available() and dist.is_initialized():
        try:
            return int(dist.get_global_rank(tp_group, local_peer))
        except Exception:
            pass
    return local_peer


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


class V24QkvPartialAMixContext:
    """Drop-in `self._v18_qkv` context with Weapon #19 (`v24_qkv_partial_a`) + `v20` fallback."""

    def __init__(
        self,
        device: torch.device,
        aic_cores: int,
        *,
        variant: Optional[str] = None,
        mode: Optional[str] = None,
        ring_dtype: Optional[str] = None,
        comm_mode: Optional[str] = None,
        uc_x: Optional[bool] = None,
        uc_q: Optional[bool] = None,
        uc_kv: Optional[bool] = None,
        split_mid: Optional[int] = None,
        shared_ws: Optional[torch.Tensor] = None,
        ops_override: Optional[dict[str, Any]] = None,
    ) -> None:
        self.device = device
        self.aic_cores = int(aic_cores)
        self._ops = ops_override

        self.mode: str = (mode if mode is not None else os.environ.get("V20_QKV_MIX_MODE", "nz")).strip().lower()
        if self.mode not in ("nz", "cm"):
            self.mode = "nz"
        self.ring_dtype: str = (ring_dtype if ring_dtype is not None else os.environ.get("V20_QKV_RING_DTYPE", "bf16")).strip().lower()
        if self.ring_dtype not in ("bf16", "fp32"):
            self.ring_dtype = "bf16"
        self.comm_mode: str = (comm_mode if comm_mode is not None else os.environ.get("V20_QKV_COMM_MODE", "p2p1")).strip().lower()
        if self.comm_mode not in ("a2a2", "a2a1", "p2p2", "p2p1", "ag"):
            self.comm_mode = "p2p1"

        self.uc_x: bool = bool(uc_x) if uc_x is not None else os.environ.get("V20_QKV_UC_X", "0") == "1"
        self.uc_q: bool = bool(uc_q) if uc_q is not None else os.environ.get("V20_QKV_UC_Q", "1") == "1"
        self.uc_kv: bool = bool(uc_kv) if uc_kv is not None else os.environ.get("V20_QKV_UC_KV", "0") == "1"
        self.split_mid: int = int(split_mid) if split_mid is not None else int(os.environ.get("V20_QKV_SPLIT_MID", "0") or "0")

        req_var = (variant if variant is not None else os.environ.get("V24_QKV_VARIANT", "po128")).strip().lower()
        if req_var not in VARIANT_MAP:
            req_var = "po128"
        self.variant: str = req_var

        fn24 = self._get_op("v24_qkv_partial_a", VARIANT_MAP[self.variant])
        op20_name = f"run_{self.mode}_{self.ring_dtype}"
        fn20 = self._get_op("v20_qkv_qknorm_halfrope_v2", op20_name)
        self.use_v24: bool = (self.mode == "nz" and self.ring_dtype == "bf16" and fn24 is not None)
        self.use_v20: bool = fn20 is not None

        ws_cands = [self.aic_cores * 262144]
        if self.use_v24:
            self._qkv_fn = fn24
            self._backend_name = f"v24_qkv_partial_a.{VARIANT_MAP[self.variant]}"
            ws24 = self._get_op("v24_qkv_partial_a", "workspace_bytes")
            if ws24 is not None:
                ws_cands.append(int(ws24(self.aic_cores)))
        elif self.use_v20:
            self._qkv_fn = fn20
            self._backend_name = f"v20_qkv_qknorm_halfrope_v2.{op20_name}"
            ws20 = self._get_op("v20_qkv_qknorm_halfrope_v2", "workspace_bytes")
            if ws20 is not None:
                ws_cands.append(int(ws20(self.aic_cores)))
        else:
            raise RuntimeError("Neither v24_qkv_partial_a nor v20_qkv_qknorm_halfrope_v2 is loaded!")

        self.ws_bytes = max(ws_cands)
        if shared_ws is not None and shared_ws.device == device and shared_ws.dtype == torch.uint8 and shared_ws.numel() >= self.ws_bytes:
            self.ws = shared_ws
        else:
            self.ws = torch.empty((self.ws_bytes,), device=device, dtype=torch.uint8)
        self.calls: int = 0

    def _ns(self, name: str) -> Any:
        if self._ops is not None:
            return self._ops.get(name)
        return getattr(torch.ops, name, None)

    def _get_op(self, ns_name: str, op_name: str) -> Any:
        ns = self._ns(ns_name)
        if ns is None:
            return None
        try:
            fn = getattr(ns, op_name, None)
        except Exception:
            return None
        return fn if callable(fn) else None

    def validate_model_weights(self, transformer) -> int:
        """P0-S2: Validate ALL blocks' QKV weights BEFORE any P2P launch!"""
        attr = "_v20_w_qkv_nz" if self.mode == "nz" else "_v20_w_qkv_cm"
        expected_shape = (2048, 3072) if self.mode == "nz" else (3072, 2048)
        checked = 0
        for idx, blk in enumerate(getattr(transformer, "blocks", ())):
            attn = getattr(blk, "attn", None)
            if attn is None:
                continue
            w = getattr(attn, attr, None)
            if w is None:
                raise RuntimeError(f"Block {idx} missing attn.{attr} (required by {self._backend_name})")
            if w.dtype != torch.bfloat16 or tuple(w.shape) != expected_shape or w.device != self.device:
                raise RuntimeError(
                    f"Block {idx} attn.{attr} bad spec: shape={tuple(w.shape)} dtype={w.dtype} dev={w.device}"
                )
            if int(w.storage_offset()) != 0:
                raise RuntimeError(f"Block {idx} attn.{attr} non-zero storage_offset={w.storage_offset()}")
            if self.mode == "nz" and torch_npu is not None and self.device.type == "npu":
                fmt = int(torch_npu.get_npu_format(w))
                if fmt != 29:
                    raise RuntimeError(f"Block {idx} attn.{attr} expected FRACTAL_NZ(29), got format={fmt}")
            for nm in ("norm_q", "norm_k"):
                mod = getattr(attn, nm, None)
                if mod is None or mod.weight.dtype != torch.float32:
                    raise RuntimeError(f"Block {idx} attn.{nm}.weight must stay strict FP32!")
            checked += 1
        if checked == 0:
            raise RuntimeError("No attention blocks validated for QKV Partial-A")
        return checked

    @classmethod
    def create(
        cls,
        device: torch.device,
        *,
        v24_so_path: Optional[str | Path] = None,
        v20_so_path: Optional[str | Path] = None,
        aic_cores: int = 0,
        **kwargs,
    ) -> "V24QkvPartialAMixContext":
        if torch_npu is not None:
            npu_lib = Path(torch_npu.__file__).resolve().parent / "lib" / "libtorch_npu.so"
            if npu_lib.is_file():
                ctypes.CDLL(str(npu_lib), mode=ctypes.RTLD_GLOBAL)

        for env_k, explicit, fname, tmp_p, check in (
            (
                "V24_QKV_PARTIAL_A_SO", v24_so_path, "v24_qkv_partial_a.so",
                "/tmp/v24_qkv_partial_a_l1/build/v24_qkv_partial_a.so",
                lambda: hasattr(torch.ops, "v24_qkv_partial_a") and hasattr(torch.ops.v24_qkv_partial_a, "run_nz_bf16_po128"),
            ),
            (
                "V20_QKV_V2_SO", v20_so_path, "v20_qkv_qknorm_halfrope_v2.so",
                "/tmp/v20_qkv_qknorm_halfrope_v2/build/v20_qkv_qknorm_halfrope_v2.so",
                lambda: hasattr(torch.ops, "v20_qkv_qknorm_halfrope_v2") and hasattr(torch.ops.v20_qkv_qknorm_halfrope_v2, "run_nz_bf16"),
            ),
        ):
            if check():
                continue
            cands: list[Path] = []
            if explicit is not None:
                cands.append(Path(explicit))
            ev = os.environ.get(env_k, "").strip()
            if ev:
                cands.append(Path(ev))
            cands.extend([
                Path(__file__).resolve().parent / "native" / fname,
                Path(tmp_p),
            ])
            for p in cands:
                if p.is_file():
                    try:
                        torch.ops.load_library(str(p.resolve()))
                        if check():
                            break
                    except Exception:
                        pass

        cores = _detect_aic_cores(aic_cores)
        return cls(device=device, aic_cores=cores, **kwargs)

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
            raise RuntimeError(f"Missing attn.{'_v20_w_qkv_nz' if self.mode == 'nz' else '_v20_w_qkv_cm'}")
        self._qkv_fn(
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

        # P0-S2b: Use symmetric common_len = S_real - S_local so both ranks agree 100% on c0 split!
        common_len = S_real - S_local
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
            _wait_all(work_p0)
            self._run_part(
                peer_dst_0[:c0], attn, cos_h_fa, sin_h_fa, q_fa, k_fa, v_fa,
                s_offset=peer_off, zero_tail_end=0, inv_sc=inv_sc, qk_factor=qk_factor,
            )
            _wait_all(work_p1)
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
            _wait_all(work_p)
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


V20QkvHalfRopeMixContext = V24QkvPartialAMixContext
