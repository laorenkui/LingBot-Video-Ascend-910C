"""Unified 30B Production MoE Super-Bridge (`v25_moe_super_w19_bridge`):
Orchestrates ALL compliant MoE weapons through ONE strictly verified 2/3-stream event DAG:
  - Router      : `V25_MOE_ROUTER=v20_k128|v20_k64|v20_k256|ops9` (strict IEEE FP32, `allow_hf32=False`)
  - Index Route : `V25_MOE_ROUTE=v33|v34` (shares #16's unified `index_route_v33` / `index_route` across #16 & #24!)
  - GMM1+SwiGLU : `V25_MOE_G1_MODE=paired_v24|sep_v16` x `V25_MOE_G1_VARIANT=preload_ord|part_a_6|part_a_8|part_a_10`
                  x `V25_MOE_E_PREFIX=0|8|12|16|64` (#16 Partial-A & #24 Paired-G1 L2 W13 reuse!)
  - GMM2+Gather8: `V25_MOE_G2_MODE=serial|colsplit` x `V25_MOE_G2_VARIANT=preload_ord|fullloadA`
                  x `V25_MOE_NB_SPLIT=4|5|6` x `V25_MOE_G8_STREAMS=3|2` (#17 ColSplit + Gather8Cols!)
  - Shared Exp  : `V25_MOE_SH_GU_SLOT=after_router|after_g2a` x `V25_MOE_SH_DN_MODE=defer_post2|explicit`
                  (full `sp_ctx['_v20_defer_sh_dn']` / `sp_ctx['_v20_sh_act_deferred']` protocol for layers 0..46 & 47!)
  - UC & Sorting: `V25_MOE_UC_G8=1|0`, `V25_MOE_UC_X=0|1`, `V25_MOE_UC_ACT=0|1`, `V25_MOE_UC_DN=0|1`,
                  `V25_MOE_UC_ROUTER_X=0|1`, `V25_MOE_SORT_LPT=0|1`, `V20_MM_ND=0|1` (default 0: retired in 30B!)

Strict Buffer & Alignment Invariants:
  - Independent 64B-aligned A/B metadata & output buffers (`src_a/b`, `rev_a/b`, `gl_a/b`, `scr_a/b`, `dn_a/b`, `out_a/b`):
    NEVER slices `ridx_c_b`/`probs_m_b` from odd `N=24607`!
  - Host-overlap-safe launch order: launches `G1A` / `G1A_prefix(single_a_only=True)` on main stream `M` BEFORE
    waiting `work_idx`/`work_in` on aux stream `U`!
  - Full `clear_transient_bufs()` compatibility with `idle_empty_cache()`.
"""
from __future__ import annotations

import ctypes
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F
try:
    import torch_npu
except ImportError:  # pragma: no cover - CPU offline verifier
    torch_npu = None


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
        for k in ("V25_MOE_AIC_CORES", "V20_ROUTER_AIC_CORES", "V19_MOE_AIC_CORES", "V18_MOE_AIC_CORES", "T15_AIC_CORES"):
            v = os.environ.get(k, "")
            if v.isdigit() and int(v) in (20, 24):
                req = int(v)
                break
    if req > 0:
        return min(req, hw_aic) if hw_aic > 0 else req
    return hw_aic if hw_aic > 0 else 20


def _resolve_peer_rank(rank: int, tp_group) -> int:
    local_peer = 1 - int(rank)
    if tp_group is not None and dist.is_available() and dist.is_initialized():
        try:
            return int(dist.get_global_rank(tp_group, local_peer))
        except Exception:
            pass
    return local_peer


def _exchange_2die(src: torch.Tensor, dst: torch.Tensor, *, rank: int, tp_group, splits, use_p2p: bool):
    if use_p2p:
        peer = _resolve_peer_rank(rank, tp_group)
        tx = dist.P2POp(dist.isend, src, peer, group=tp_group)
        rx = dist.P2POp(dist.irecv, dst, peer, group=tp_group)
        return dist.batch_isend_irecv([tx, rx] if int(rank) == 0 else [rx, tx])
    return [
        dist.all_to_all_single(
            dst, src, output_split_sizes=splits, input_split_sizes=splits, group=tp_group, async_op=True
        )
    ]


def _wait_works(works) -> None:
    for w in works:
        w.wait()


def _get_router_f32_params(rtr) -> tuple[torch.Tensor, torch.Tensor, float]:
    w = getattr(rtr, "_v20_rtr_w_f32", None)
    if w is None or w.device != rtr.weight.device:
        w = rtr.weight.float().contiguous() if (rtr.weight.dtype != torch.float32 or not rtr.weight.is_contiguous()) else rtr.weight
        rtr._v20_rtr_w_f32 = w
    b = getattr(rtr, "_v20_rtr_b_f32", None)
    if b is None or b.device != rtr.e_score_correction_bias.device:
        raw_b = rtr.e_score_correction_bias
        b = raw_b.float().contiguous() if (raw_b.dtype != torch.float32 or not raw_b.is_contiguous()) else raw_b
        rtr._v20_rtr_b_f32 = b
    scale = float(rtr.route_scale)
    return w, b, scale


def _linear_mm_nd(x: torch.Tensor, owner, attr_w: str, attr_wt: str, use_mm_nd: bool) -> torch.Tensor:
    w = getattr(owner, attr_w)
    if not use_mm_nd:
        return F.linear(x, w)
    wt = getattr(owner, attr_wt, None)
    if wt is None or wt.device != w.device:
        wt = w.t().contiguous()
        setattr(owner, attr_wt, wt)
    return torch.matmul(x, wt)


def _swiglu_bf16(x: torch.Tensor) -> torch.Tensor:
    if torch_npu is not None and x.device.type == "npu":
        return torch_npu.npu_swiglu(x, dim=-1)
    h = int(x.shape[-1]) // 2
    g = x[..., :h].float()
    u = x[..., h:].float()
    return (F.silu(g) * u).to(x.dtype)


class _DefaultNpuRuntime:
    """Thin default runtime adapter using real torch.npu streams/events & HCCL."""

    def current_stream(self):
        return torch.npu.current_stream()

    def create_stream(self, device: torch.device):
        return torch.npu.Stream(device=device)

    def create_event(self, tag: str = ""):
        _ = tag
        return torch.npu.Event()

    def stream_ctx(self, stream):
        return torch.npu.stream(stream)

    def record_stream(self, tensor: torch.Tensor, stream) -> None:
        if tensor.device.type == "npu":
            tensor.record_stream(stream)

    def exchange(self, src: torch.Tensor, dst: torch.Tensor, *, rank: int, tp_group, splits, use_p2p: bool, tag: str = ""):
        _ = tag
        return _exchange_2die(src, dst, rank=rank, tp_group=tp_group, splits=splits, use_p2p=use_p2p)

    def wait_works(self, works, *, stream=None, tag: str = "") -> None:
        _ = stream, tag
        _wait_works(works)

    def linear_sh(self, x: torch.Tensor, owner, attr_w: str, attr_wt: str, use_mm_nd: bool, *, tag: str = "") -> torch.Tensor:
        _ = tag
        return _linear_mm_nd(x, owner, attr_w, attr_wt, use_mm_nd)

    def swiglu(self, x: torch.Tensor) -> torch.Tensor:
        return _swiglu_bf16(x)


class V25MoeSuperW19Context:
    """Unified 30B W19 MoE Super-Bridge combining Router + #16 + #24 + #17 + Post2-defer."""

    VALID_G1_VARIANTS = ("preload_ord", "part_a_6", "part_a_8", "part_a_10", "k256_r1", "k256_r2", "k256_r3", "lpt")
    VALID_G2_VARIANTS = ("preload_ord", "fullloadA", "lpt_tailn")

    def __init__(
        self,
        device: torch.device,
        aic_cores: int,
        *,
        router_mode: Optional[str] = None,
        route_mode: Optional[str] = None,
        g1_mode: Optional[str] = None,
        g1_variant: Optional[str] = None,
        e_prefix: Optional[int] = None,
        g2_mode: Optional[str] = None,
        g2_variant: Optional[str] = None,
        nb_split: Optional[int] = None,
        sh_gu_slot: Optional[str] = None,
        sh_dn_mode: Optional[str] = None,
        g8_streams: Optional[int] = None,
        uc_g8: Optional[bool] = None,
        uc_x_tok: Optional[bool] = None,
        uc_act: Optional[bool] = None,
        uc_dn: Optional[bool] = None,
        uc_router_x: Optional[bool] = None,
        sort_lpt: Optional[bool] = None,
        use_mm_nd: Optional[bool] = None,
        strict_bind: Optional[bool] = None,
        moe_out_chunks: Optional[int] = None,
        moe_post2_pipe: Optional[bool] = None,
        sh_decouple: Optional[bool] = None,
        shared_ws: Optional[torch.Tensor] = None,
        ops_override: Optional[dict[str, Any]] = None,
        runtime_adapter: Optional[Any] = None,
    ) -> None:
        self.device = device
        self.aic_cores = int(aic_cores)
        self.vec_cores = 2 * self.aic_cores
        self._ops = ops_override
        self._rt = runtime_adapter if runtime_adapter is not None else _DefaultNpuRuntime()
        self.strict_bind = (
            bool(strict_bind)
            if strict_bind is not None
            else os.environ.get("V25_MOE_STRICT_BIND", "1") == "1"
        )

        # Resolve orthogonal environment knobs with strict validation (no silent downgrade under strict_bind!)
        default_router = "v58_k128" if self.has_v58_router() else ("v20_k128" if self.has_v20_router() else "ops9")
        req_router = (router_mode if router_mode is not None else os.environ.get("V25_MOE_ROUTER", default_router)).strip().lower()
        if req_router not in ("ops9", "v20_k64", "v20_k128", "v20_k256", "v58_k128", "v88_k128_resb4"):
            if self.strict_bind:
                raise ValueError(f"Unsupported V25_MOE_ROUTER={req_router!r}")
            req_router = default_router
        if req_router == "v88_k128_resb4":
            if self._get_op("v88_fp32_router_v3", "run_k128_resb4") is None:
                if self.strict_bind:
                    raise RuntimeError("Requested router v88_k128_resb4 missing v88_fp32_router_v3.run_k128_resb4")
                req_router = default_router
        if req_router == "v58_k128":
            if self._get_op("v58_fp32_router_v2", "run_k128_m16_reg64") is None:
                if self.strict_bind:
                    raise RuntimeError("Requested router v58_k128 missing v58_fp32_router_v2.run_k128_m16_reg64")
                req_router = "v20_k128" if self.has_v20_router() else "ops9"
        elif req_router.startswith("v20_"):
            r_op_name = f"run_{req_router[4:]}"
            if self._get_op("v20_fp32_router_gating", r_op_name) is None:
                if self.strict_bind:
                    raise RuntimeError(f"Requested router {req_router} missing v20_fp32_router_gating.{r_op_name}")
                req_router = "v20_k128" if self.has_v20_router() else "ops9"
        self.router_mode = req_router

        req_route = (route_mode if route_mode is not None else os.environ.get("V25_MOE_ROUTE", "v33")).strip().lower()
        if req_route not in ("v33", "v34"):
            if self.strict_bind:
                raise ValueError(f"Unsupported V25_MOE_ROUTE={req_route!r}")
            req_route = "v33"
        self.route_mode = req_route
        self._route_op, self._route_backend = self._resolve_route_op(self.route_mode)

        # Default strictly to live 910C A3 silicon winner (`merged_v60` or `sep_v16`)
        default_g1_mode = "merged_v60" if self.has_v60_merged_g1() else ("sep_v16" if self.has_v16_gmm1() else "sep_v16")
        req_g1_mode = (g1_mode if g1_mode is not None else os.environ.get("V25_MOE_G1_MODE", default_g1_mode)).strip().lower()
        if req_g1_mode not in ("sep_v16", "paired_v24", "merged_v60"):
            if self.strict_bind:
                raise ValueError(f"Unsupported V25_MOE_G1_MODE={req_g1_mode!r}")
            req_g1_mode = default_g1_mode
        if req_g1_mode == "merged_v60" and not self.has_v60_merged_g1():
            if self.strict_bind:
                raise RuntimeError("Requested g1_mode='merged_v60' without v60_gmm1_dualsrc_merged_m loaded")
            req_g1_mode = "sep_v16"
        if req_g1_mode == "paired_v24" and not self.has_v24_paired_g1():
            if self.strict_bind:
                raise RuntimeError("Requested g1_mode='paired_v24' without v25_moe_paired_g1 loaded")
            req_g1_mode = "sep_v16"
        self.g1_mode = req_g1_mode

        req_g1_var = (g1_variant if g1_variant is not None else os.environ.get("V25_MOE_G1_VARIANT", "preload_ord")).strip().lower()
        if req_g1_var not in self.VALID_G1_VARIANTS:
            if self.strict_bind:
                raise ValueError(f"Unsupported V25_MOE_G1_VARIANT={req_g1_var!r}")
            req_g1_var = "preload_ord"
        self.g1_variant = req_g1_var
        self._g1_op, self._g1_backend = self._resolve_g1_op(self.g1_mode, self.g1_variant)

        if self.g1_mode == "merged_v60":
            # Wave 68 silicon law: #60 merged-M MUST lock e_prefix=0, rev_experts=True (e_prefix>0 regresses!)
            self.e_prefix = 0
        else:
            ep_raw = int(e_prefix) if e_prefix is not None else int(os.environ.get("V25_MOE_E_PREFIX", "0") or "0")
            self.e_prefix = max(0, min(64, ep_raw))

        default_g2_mode = "serial"
        req_g2_mode = (g2_mode if g2_mode is not None else os.environ.get("V25_MOE_G2_MODE", default_g2_mode)).strip().lower()
        if req_g2_mode not in ("serial", "colsplit"):
            if self.strict_bind:
                raise ValueError(f"Unsupported V25_MOE_G2_MODE={req_g2_mode!r}")
            req_g2_mode = "serial"
        if req_g2_mode == "colsplit" and not self.has_v17_colsplit():
            if self.strict_bind:
                raise RuntimeError("Requested g2_mode='colsplit' without v24_gmm2_colsplit_gather8 loaded")
            req_g2_mode = "serial"
        self.g2_mode = req_g2_mode

        raw_g2v = g2_variant if g2_variant is not None else os.environ.get("V25_MOE_G2_VARIANT", "preload_ord")
        raw_g2v_s = raw_g2v.strip().lower()
        if raw_g2v_s not in ("preload_ord", "fullloada", "lpt_tailn"):
            if self.strict_bind:
                raise ValueError(f"Unsupported V25_MOE_G2_VARIANT={raw_g2v!r}")
            raw_g2v_s = "preload_ord"
        self.g2_variant = "fullloadA" if raw_g2v_s == "fullloada" else ("lpt_tailn" if raw_g2v_s == "lpt_tailn" else "preload_ord")
        self._g2_op, self._g2_is_range, self._g2_backend = self._resolve_g2_op(self.g2_mode, self.g2_variant)
        self._g8_op, self._g8_is_cols, self._g8_backend = self._resolve_g8_op(self.g2_mode)
        self._v82_prefix = None
        if os.environ.get("ENABLE_V82_MOE_PREFIX", "0") == "1":
            try:
                from .v82_moe_prefix_bridge import V82Gmm2PrefixExecutor, V82PrefixConfig
            except ImportError:
                from v82_moe_prefix_bridge import V82Gmm2PrefixExecutor, V82PrefixConfig
            _v82_cfg = V82PrefixConfig(
                arm=os.environ.get("V82_MOE_PREFIX_ARM", "ab").strip().lower(),
                split_ratio=float(os.environ.get("V82_MOE_SPLIT_RATIO", "0.65") or "0.65"),
                palindrome=(os.environ.get("V82_MOE_PALINDROME", "1") == "1"),
                use_preload_fallback=(os.environ.get("V82_MOE_PRELOAD_FALLBACK", "0") == "1"),
                use_offset_diff=(os.environ.get("V82_MOE_OFFSET_DIFF", "1") == "1"),
            )
            self._v82_prefix = V82Gmm2PrefixExecutor.try_create(
                cfg=_v82_cfg,
                aic_cores=self.aic_cores,
                vec_cores=self.vec_cores,
                is_route_v33=self._route_backend.endswith(".index_route_v33"),
            )
            if self._v82_prefix is None and self.strict_bind:
                raise RuntimeError("ENABLE_V82_MOE_PREFIX=1 but v82_moe_gmm2_token_prefix op missing")

        nb_raw = int(nb_split) if nb_split is not None else int(os.environ.get("V25_MOE_NB_SPLIT", "5") or "5")
        self.nb_split = max(1, min(7, nb_raw))

        # Turn 9: Default S4-aligned shared slot ('after_g2a') and 2-stream Gather8 ('2'); 3-stream opt-in!
        req_sh_slot = (sh_gu_slot if sh_gu_slot is not None else os.environ.get("V25_MOE_SH_GU_SLOT", "after_g2a")).strip().lower()
        if req_sh_slot not in ("after_router", "after_g2a"):
            if self.strict_bind:
                raise ValueError(f"Unsupported V25_MOE_SH_GU_SLOT={req_sh_slot!r}")
            req_sh_slot = "after_g2a"
        self.sh_gu_slot = req_sh_slot

        req_sh_dn = (sh_dn_mode if sh_dn_mode is not None else os.environ.get("V25_MOE_SH_DN_MODE", "defer_post2")).strip().lower()
        if req_sh_dn not in ("explicit", "defer_post2"):
            if self.strict_bind:
                raise ValueError(f"Unsupported V25_MOE_SH_DN_MODE={req_sh_dn!r}")
            req_sh_dn = "defer_post2"
        self.sh_dn_mode = req_sh_dn

        gs_raw = int(g8_streams) if g8_streams is not None else int(os.environ.get("V25_MOE_G8_STREAMS", "2") or "2")
        self.g8_streams = 3 if gs_raw >= 3 else 2

        self.uc_g8 = bool(uc_g8) if uc_g8 is not None else os.environ.get("V25_MOE_UC_G8", "1") == "1"
        self.uc_x_tok = bool(uc_x_tok) if uc_x_tok is not None else os.environ.get("V25_MOE_UC_X", "0") == "1"
        self.uc_act = bool(uc_act) if uc_act is not None else os.environ.get("V25_MOE_UC_ACT", "0") == "1"
        self.uc_dn = bool(uc_dn) if uc_dn is not None else os.environ.get("V25_MOE_UC_DN", "0") == "1"
        self.uc_router_x = bool(uc_router_x) if uc_router_x is not None else os.environ.get("V25_MOE_UC_ROUTER_X", "0") == "1"
        self.sort_lpt = bool(sort_lpt) if sort_lpt is not None else os.environ.get("V25_MOE_SORT_LPT", "0") == "1"
        # Turn 8: V20_MM_ND defaults to 0 (retired in 30B; opt-in only)
        self.use_mm_nd = bool(use_mm_nd) if use_mm_nd is not None else os.environ.get("V20_MM_ND", "0") == "1"

        # Weapon #30-B knobs (row-pipelined Gather8(B)+work_out, optional Post2 pipe, 3-stream after_router decouple)
        moc_raw = int(moe_out_chunks) if moe_out_chunks is not None else int(os.environ.get("V30_MOE_OUT_CHUNKS", "1") or "1")
        self.moe_out_chunks = max(1, min(8, moc_raw))
        self.moe_post2_pipe = bool(moe_post2_pipe) if moe_post2_pipe is not None else os.environ.get("V30_MOE_POST2_PIPE", "0") == "1"
        self.sh_decouple = bool(sh_decouple) if sh_decouple is not None else os.environ.get("V30_SH_DECOUPLE", "0") == "1"

        # Dedicated third stream for Gather8(A) low columns in 3-stream ColSplit mode, plus optional decoupled Shared stream
        self._s_g8a = self._rt.create_stream(device) if self.g8_streams == 3 else None
        self._s_sh = self._rt.create_stream(device) if (self.sh_decouple and self.sh_gu_slot == "after_router") else None

        # Shared sequential L2-resident dual-ring workspace (Router -> G1 on main stream M)
        ws_sizes = [self.aic_cores * 1572864]
        for ns_name in (
            "v58_fp32_router_v2",
            "v88_fp32_router_v3",
            "v60_gmm1_dualsrc_merged_m",
            "v20_fp32_router_gating",
            "v43_moe_lpt_tailn_preload",
            "v39_gmm1_k256_r2",
            "v24_gmm1_partial_a_l1",
            "v25_moe_paired_g1",
            "v19_moe_index_gmm1",
        ):
            ws_fn = self._get_op(ns_name, "workspace_bytes")
            if ws_fn is not None:
                ws_sizes.append(int(ws_fn(self.aic_cores)))
        self.ws_bytes = max(ws_sizes)
        if shared_ws is not None and shared_ws.device == device and shared_ws.dtype == torch.uint8 and shared_ws.numel() >= self.ws_bytes:
            self.ws = shared_ws
        else:
            self.ws = torch.empty((self.ws_bytes,), device=device, dtype=torch.uint8)

        # Transient per-request buffers (allocated independently so odd N=24607 is ALWAYS 64B aligned!)
        self._cap_n: int = 0
        self._src_tok_a: Optional[torch.Tensor] = None
        self._src_tok_b: Optional[torch.Tensor] = None
        self._rev_a: Optional[torch.Tensor] = None
        self._rev_b: Optional[torch.Tensor] = None
        self._gl_a: Optional[torch.Tensor] = None
        self._gl_b: Optional[torch.Tensor] = None
        self._scr_a: Optional[torch.Tensor] = None
        self._scr_b: Optional[torch.Tensor] = None
        self._dn_a: Optional[torch.Tensor] = None
        self._dn_b: Optional[torch.Tensor] = None
        self._out_a: Optional[torch.Tensor] = None
        self._out_b: Optional[torch.Tensor] = None

        self.stats: dict[str, int] = {
            "layers": 0,
            "router_v58": 0,
            "router_v20": 0,
            "router_ops9": 0,
            "route_v33": 0,
            "route_v34": 0,
            "g1_sep_v16": 0,
            "g1_merged_v60": 0,
            "g1_paired_prefix": 0,
            "g1_paired_main": 0,
            "g2_colsplit": 0,
            "g2_serial": 0,
            "g8_cols": 0,
            "g8_full": 0,
            "sh_dn_deferred": 0,
            "sh_dn_explicit": 0,
        }

    def _ns(self, name: str) -> Any:
        if self._ops is not None:
            return self._ops.get(name)
        return getattr(torch.ops, name, None)

    def _get_op(self, ns_name: str, op_name: str) -> Any:
        """Safe op lookup immune to PyTorch's dynamic `_OpNamespace` creation for unloaded namespaces (P0-S1)."""
        ns = self._ns(ns_name)
        if ns is None:
            return None
        try:
            fn = getattr(ns, op_name, None)
        except Exception:
            return None
        return fn if callable(fn) else None

    def has_v58_router(self) -> bool:
        return self._get_op("v58_fp32_router_v2", "run_k128_m16_reg64") is not None

    def has_v20_router(self) -> bool:
        return self._get_op("v20_fp32_router_gating", "run_k128") is not None

    def has_v60_merged_g1(self) -> bool:
        return self._get_op("v60_gmm1_dualsrc_merged_m", "gmm1_dualsrc_merged") is not None

    def has_v16_gmm1(self) -> bool:
        return (
            self._get_op("v43_moe_lpt_tailn_preload", "gmm1_idx_lpt") is not None
            or self._get_op("v39_gmm1_k256_r2", "gmm1_idx_preload_ord") is not None
            or self._get_op("v24_gmm1_partial_a_l1", "gmm1_idx_preload_ord") is not None
        )

    def has_v24_paired_g1(self) -> bool:
        return self._get_op("v25_moe_paired_g1", "gmm1_paired_preload_ord") is not None

    def has_v17_colsplit(self) -> bool:
        return (
            self._get_op("v24_gmm2_colsplit_gather8", "gmm2_preload_ord_range") is not None
            and self._get_op("v24_gmm2_colsplit_gather8", "gather8_cols") is not None
        )

    def has_v20_g8(self) -> bool:
        return self._get_op("v20_ep_gather8_post2", "gather8_only") is not None

    def _resolve_route_op(self, mode: str) -> tuple[Any, str]:
        if mode == "v33":
            for ns_name in ("v24_gmm1_partial_a_l1", "v39_gmm1_k256_r2", "v19_moe_index_gmm1"):
                fn = self._get_op(ns_name, "index_route_v33")
                if fn is not None:
                    return fn, f"{ns_name}.index_route_v33"
            if self.strict_bind:
                raise RuntimeError("Requested V25_MOE_ROUTE=v33 but no index_route_v33 op is loaded")
        for ns_name in ("v24_gmm1_partial_a_l1", "v39_gmm1_k256_r2", "v25_moe_paired_g1", "v19_moe_index_gmm1"):
            fn = self._get_op(ns_name, "index_route")
            if fn is not None:
                return fn, f"{ns_name}.index_route"
        raise RuntimeError("No index_route native op loaded")

    def _resolve_g1_op(self, mode: str, variant: str) -> tuple[Any, str]:
        if mode == "merged_v60":
            fn60 = self._get_op("v60_gmm1_dualsrc_merged_m", "gmm1_dualsrc_merged")
            if fn60 is None:
                raise RuntimeError("Requested g1_mode='merged_v60' missing v60_gmm1_dualsrc_merged_m.gmm1_dualsrc_merged")
            return fn60, "v60_gmm1_dualsrc_merged_m.gmm1_dualsrc_merged"
        if mode == "paired_v24":
            op_name = f"gmm1_paired_{variant}"
            fn = self._get_op("v25_moe_paired_g1", op_name)
            if fn is None:
                raise RuntimeError(f"Requested paired_v24 variant {variant!r} missing v25_moe_paired_g1.{op_name}")
            return fn, f"v25_moe_paired_g1.{op_name}"
        op_name = f"gmm1_idx_{variant}"
        if variant == "lpt":
            fn43 = self._get_op("v43_moe_lpt_tailn_preload", op_name)
            if fn43 is not None:
                return fn43, f"v43_moe_lpt_tailn_preload.{op_name}"
            if self.strict_bind:
                raise RuntimeError(f"Requested sep_v16 variant {variant!r} missing v43_moe_lpt_tailn_preload.{op_name}")
        if variant in ("k256_r1", "k256_r2", "k256_r3"):
            fn39 = self._get_op("v39_gmm1_k256_r2", op_name)
            if fn39 is not None:
                return fn39, f"v39_gmm1_k256_r2.{op_name}"
            if self.strict_bind:
                raise RuntimeError(f"Requested sep_v16 variant {variant!r} missing v39_gmm1_k256_r2.{op_name}")
        fn16 = self._get_op("v24_gmm1_partial_a_l1", op_name)
        if fn16 is not None:
            return fn16, f"v24_gmm1_partial_a_l1.{op_name}"
        fn39_po = self._get_op("v39_gmm1_k256_r2", op_name)
        if fn39_po is not None:
            return fn39_po, f"v39_gmm1_k256_r2.{op_name}"
        if self.strict_bind and variant != "preload_ord":
            raise RuntimeError(f"Requested sep_v16 variant {variant!r} missing v24_gmm1_partial_a_l1.{op_name}")
        fn19 = self._get_op("v19_moe_index_gmm1", "gmm1_idx_preload_ord")
        if fn19 is not None:
            return fn19, "v19_moe_index_gmm1.gmm1_idx_preload_ord"
        raise RuntimeError(f"Neither v24_gmm1_partial_a_l1.{op_name}, v39_gmm1_k256_r2.{op_name}, nor v19_moe_index_gmm1.gmm1_idx_preload_ord is loaded")

    def _resolve_g2_op(self, g2_mode: str, g2_variant: str) -> tuple[Any, bool, str]:
        if g2_variant == "lpt_tailn":
            if g2_mode == "colsplit":
                raise RuntimeError("g2_variant='lpt_tailn' requires g2_mode='serial'")
            fn43 = self._get_op("v43_moe_lpt_tailn_preload", "gmm2_lpt_tailn")
            if fn43 is not None:
                return fn43, False, "v43_moe_lpt_tailn_preload.gmm2_lpt_tailn"
            if self.strict_bind:
                raise RuntimeError("Missing #43 operator v43_moe_lpt_tailn_preload.gmm2_lpt_tailn")
        # Unify full-width and range GMM2 onto #17 whenever #17 is loaded (P0-S1: avoids real torch.ops trap + clean ABBA!)
        op17_name = "gmm2_fullloadA_range" if g2_variant == "fullloadA" else "gmm2_preload_ord_range"
        fn17 = self._get_op("v24_gmm2_colsplit_gather8", op17_name)
        if fn17 is not None:
            return fn17, True, f"v24_gmm2_colsplit_gather8.{op17_name}"
        if g2_mode == "colsplit" or g2_variant == "fullloadA":
            raise RuntimeError(f"Missing #17 operator v24_gmm2_colsplit_gather8.{op17_name}")
        fn19 = self._get_op("v19_catlass_moe_v3", "gmm2_preload_ord")
        if fn19 is not None:
            return fn19, False, "v19_catlass_moe_v3.gmm2_preload_ord"
        raise RuntimeError("No GMM2 native op loaded")

    def _resolve_g8_op(self, g2_mode: str) -> tuple[Any, bool, str]:
        # Unify Gather8 onto #17 gather8_cols when #17 is present so serial vs colsplit ABBA uses identical backend!
        fn17 = self._get_op("v24_gmm2_colsplit_gather8", "gather8_cols")
        if fn17 is not None:
            return fn17, True, "v24_gmm2_colsplit_gather8.gather8_cols"
        if g2_mode == "colsplit":
            raise RuntimeError("ColSplit Gather8 requested without v24_gmm2_colsplit_gather8.gather8_cols loaded!")
        fn20 = self._get_op("v20_ep_gather8_post2", "gather8_only")
        if fn20 is not None:
            return fn20, False, "v20_ep_gather8_post2.gather8_only"
        fn14 = self._get_op("t14_ep_gather8", "run")
        if fn14 is not None:
            return fn14, False, "t14_ep_gather8.run"
        raise RuntimeError("No Gather8 native op loaded")

    def binding_report(self) -> dict[str, Any]:
        if self.router_mode == "v88_k128_resb4":
            rtr_rep = "v88_fp32_router_v3.run_k128_resb4"
        elif self.router_mode == "v58_k128":
            rtr_rep = "v58_fp32_router_v2.run_k128_m16_reg64"
        elif self.router_mode.startswith("v20_"):
            rtr_rep = f"v20_fp32_router_gating.run_{self.router_mode[4:]}"
        else:
            rtr_rep = "ops9"
        return {
            "router": rtr_rep,
            "route": self._route_backend,
            "g1": self._g1_backend,
            "g2": self._g2_backend,
            "g8": self._g8_backend,
            "aic_cores": self.aic_cores,
            "ws_bytes": self.ws_bytes,
            "strict_bind": self.strict_bind,
        }

    def config_summary(self) -> str:
        return (
            f"router={self.router_mode} route={self._route_backend} "
            f"g1={self.g1_mode}:{self._g1_backend}(ep={self.e_prefix}) "
            f"g2={self.g2_mode}:{self._g2_backend}(nb={self.nb_split},s={self.g8_streams}) "
            f"g8={self._g8_backend} sh={self.sh_gu_slot}/{self.sh_dn_mode}(dec={int(self.sh_decouple)}) "
            f"out_c={self.moe_out_chunks}(p2={int(self.moe_post2_pipe)}) "
            f"uc_g8={int(self.uc_g8)} lpt={int(self.sort_lpt)} "
            f"aic={self.aic_cores} ws={self.ws_bytes >> 20}M strict={int(self.strict_bind)}"
        )

    def clear_transient_bufs(self) -> None:
        """Reset all per-request pools (called by engine `idle_empty_cache()`)."""
        self._cap_n = 0
        self._src_tok_a = None
        self._src_tok_b = None
        self._rev_a = None
        self._rev_b = None
        self._gl_a = None
        self._gl_b = None
        self._scr_a = None
        self._scr_b = None
        self._dn_a = None
        self._dn_b = None
        self._out_a = None
        self._out_b = None

    @staticmethod
    def _try_load_so(so_cands: list[Path], check_fn: Callable[[], bool]) -> bool:
        if check_fn():
            return True
        for p in so_cands:
            if p and p.is_file():
                try:
                    torch.ops.load_library(str(p.resolve()))
                    if check_fn():
                        return True
                except Exception:
                    pass
        return check_fn()

    @classmethod
    def create(
        cls,
        device: torch.device,
        *,
        native_dir: Optional[str | Path] = None,
        gmm1_v16_so: Optional[str | Path] = None,
        paired_g1_so: Optional[str | Path] = None,
        colsplit_so: Optional[str | Path] = None,
        router_so: Optional[str | Path] = None,
        g8p2_so: Optional[str | Path] = None,
        v19_idx_so: Optional[str | Path] = None,
        v19_v3_so: Optional[str | Path] = None,
        aic_cores: int = 0,
        **kwargs,
    ) -> "V25MoeSuperW19Context":
        if torch_npu is not None:
            npu_lib = Path(torch_npu.__file__).resolve().parent / "lib" / "libtorch_npu.so"
            if npu_lib.is_file():
                ctypes.CDLL(str(npu_lib), mode=ctypes.RTLD_GLOBAL)

        base_dirs: list[Path] = []
        if native_dir is not None:
            base_dirs.append(Path(native_dir))
        base_dirs.append(Path(__file__).resolve().parent / "native")

        def _cands(explicit: Optional[str | Path], env_key: str, filename: str, tmp_rel: str) -> list[Path]:
            out: list[Path] = []
            if explicit is not None:
                out.append(Path(explicit))
            ev = os.environ.get(env_key, "").strip()
            if ev:
                out.append(Path(ev))
            for d in base_dirs:
                out.append(d / filename)
            out.append(Path(tmp_rel))
            return out

        # P0-S1b: Fix #16 canonical filename (`v24_gmm1_partial_a_l1.so`), keeping legacy alias as fallback!
        g16_cands = _cands(gmm1_v16_so, "V24_GMM1_PARTIAL_A_SO", "v24_gmm1_partial_a_l1.so", "/tmp/v24_gmm1_partial_a_l1/build/v24_gmm1_partial_a_l1.so")
        g16_cands.extend(_cands(None, "V24_GMM1_PARTIAL_A_SO", "v24_gmm1_partial_a.so", "/tmp/v24_gmm1_partial_a_l1/build/v24_gmm1_partial_a.so"))
        cls._try_load_so(
            g16_cands,
            lambda: hasattr(torch.ops, "v24_gmm1_partial_a_l1") and hasattr(torch.ops.v24_gmm1_partial_a_l1, "gmm1_idx_preload_ord"),
        )
        cls._try_load_so(
            _cands(None, "V43_MOE_LPT_TAILN_SO", "v43_moe_lpt_tailn_preload.so", "/tmp/v43_moe_lpt_tailn_preload/build/v43_moe_lpt_tailn_preload.so"),
            lambda: hasattr(torch.ops, "v43_moe_lpt_tailn_preload") and hasattr(torch.ops.v43_moe_lpt_tailn_preload, "gmm1_idx_lpt"),
        )
        cls._try_load_so(
            _cands(None, "V39_GMM1_K256_R2_SO", "v39_gmm1_k256_r2.so", "/tmp/v39_gmm1_k256_r2/build/v39_gmm1_k256_r2.so"),
            lambda: hasattr(torch.ops, "v39_gmm1_k256_r2") and hasattr(torch.ops.v39_gmm1_k256_r2, "gmm1_idx_k256_r2"),
        )
        cls._try_load_so(
            _cands(paired_g1_so, "V25_MOE_PAIRED_G1_SO", "v25_moe_paired_g1.so", "/tmp/v25_moe_paired_g1/build/v25_moe_paired_g1.so"),
            lambda: hasattr(torch.ops, "v25_moe_paired_g1") and hasattr(torch.ops.v25_moe_paired_g1, "gmm1_paired_preload_ord"),
        )
        cls._try_load_so(
            _cands(colsplit_so, "V24_GMM2_COLSPLIT_SO", "v24_gmm2_colsplit_gather8.so", "/tmp/v24_gmm2_colsplit_gather8/build/v24_gmm2_colsplit_gather8.so"),
            lambda: hasattr(torch.ops, "v24_gmm2_colsplit_gather8") and hasattr(torch.ops.v24_gmm2_colsplit_gather8, "gmm2_preload_ord_range"),
        )
        cls._try_load_so(
            _cands(None, "V58_FP32_ROUTER_V2_SO", "v58_fp32_router_v2.so", "/tmp/v58_fp32_router_v2/build/v58_fp32_router_v2.so"),
            lambda: hasattr(torch.ops, "v58_fp32_router_v2") and hasattr(torch.ops.v58_fp32_router_v2, "run_k128_m16_reg64"),
        )
        cls._try_load_so(
            _cands(None, "V88_FP32_ROUTER_V3_SO", "v88_fp32_router_v3.so", "/tmp/v88_fp32_router_v3/build/v88_fp32_router_v3.so"),
            lambda: hasattr(torch.ops, "v88_fp32_router_v3") and hasattr(torch.ops.v88_fp32_router_v3, "run_k128_resb4"),
        )
        cls._try_load_so(
            _cands(None, "V82_MOE_GMM2_PREFIX_SO", "v82_moe_gmm2_token_prefix.so", "/tmp/v82_moe_gmm2_token_prefix/build/v82_moe_gmm2_token_prefix.so"),
            lambda: hasattr(torch.ops, "v82_moe_gmm2_token_prefix") and hasattr(torch.ops.v82_moe_gmm2_token_prefix, "gmm2_fullA_prefix"),
        )
        cls._try_load_so(
            _cands(None, "V60_GMM1_DUALSRC_SO", "v60_gmm1_dualsrc_merged_m.so", "/tmp/v60_gmm1_dualsrc_merged_m/build/v60_gmm1_dualsrc_merged_m.so"),
            lambda: hasattr(torch.ops, "v60_gmm1_dualsrc_merged_m") and hasattr(torch.ops.v60_gmm1_dualsrc_merged_m, "gmm1_dualsrc_merged"),
        )
        cls._try_load_so(
            _cands(router_so, "V20_FP32_ROUTER_GATING_SO", "v20_fp32_router_gating.so", "/tmp/v20_fp32_router_gating/build/v20_fp32_router_gating.so"),
            lambda: hasattr(torch.ops, "v20_fp32_router_gating") and hasattr(torch.ops.v20_fp32_router_gating, "run_k128"),
        )
        cls._try_load_so(
            _cands(g8p2_so, "V20_EP_GATHER8_POST2_SO", "v20_ep_gather8_post2.so", "/tmp/v20_ep_gather8_post2/build/v20_ep_gather8_post2.so"),
            lambda: hasattr(torch.ops, "v20_ep_gather8_post2") and hasattr(torch.ops.v20_ep_gather8_post2, "gather8_only"),
        )
        cls._try_load_so(
            _cands(v19_idx_so, "V19_MOE_INDEX_GMM1_SO", "v19_moe_index_gmm1.so", "/tmp/v19_moe_index_gmm1/build/v19_moe_index_gmm1.so"),
            lambda: hasattr(torch.ops, "v19_moe_index_gmm1") and hasattr(torch.ops.v19_moe_index_gmm1, "gmm1_idx_preload_ord"),
        )
        cls._try_load_so(
            _cands(v19_v3_so, "V19_CATLASS_MOE_V3_SO", "v19_catlass_moe_v3.so", "/tmp/v19_catlass_moe_v3/build/v19_catlass_moe_v3.so"),
            lambda: hasattr(torch.ops, "v19_catlass_moe_v3") and hasattr(torch.ops.v19_catlass_moe_v3, "gmm2_preload_ord"),
        )

        cores = _detect_aic_cores(aic_cores)
        return cls(device=device, aic_cores=cores, **kwargs)

    def _scratch_elems(self) -> int:
        v = max(self.vec_cores, 48)
        for name in ("v24_gmm1_partial_a_l1", "v39_gmm1_k256_r2", "v19_moe_index_gmm1", "v25_moe_paired_g1"):
            fn = self._get_op(name, "index_route_scratch_elems")
            if fn is not None:
                return max(int(fn(v)), v * 2176)
        return v * 2176

    def _ensure_bufs(self, n_tok: int) -> None:
        if self._cap_n < n_tok or self._src_tok_a is None:
            cap = int(n_tok)
            m_half = 8 * cap
            scr_elems = self._scratch_elems()
            # P1-S5: Transactional pool allocation so OOM never leaves _cap_n > allocated buffers!
            try:
                src_a = torch.zeros((m_half + 72,), device=self.device, dtype=torch.int32)
                src_b = torch.zeros((m_half + 72,), device=self.device, dtype=torch.int32)
                rev_a = torch.empty((cap, 8), device=self.device, dtype=torch.int32)
                rev_b = torch.empty((cap, 8), device=self.device, dtype=torch.int32)
                gl_a = torch.empty((64,), device=self.device, dtype=torch.int64)
                gl_b = torch.empty((64,), device=self.device, dtype=torch.int64)
                scr_a = torch.empty((scr_elems,), device=self.device, dtype=torch.int32)
                scr_b = torch.empty((scr_elems,), device=self.device, dtype=torch.int32)
                dn_a = torch.empty((m_half, 2048), device=self.device, dtype=torch.bfloat16)
                dn_b = torch.empty((m_half, 2048), device=self.device, dtype=torch.bfloat16)
                dn_a[0].zero_()
                dn_b[0].zero_()
                out_a = torch.empty((cap, 2048), device=self.device, dtype=torch.bfloat16)
                out_b = torch.empty((cap, 2048), device=self.device, dtype=torch.bfloat16)
            except BaseException:
                self.clear_transient_bufs()
                raise
            self._src_tok_a = src_a
            self._src_tok_b = src_b
            self._rev_a = rev_a
            self._rev_b = rev_b
            self._gl_a = gl_a
            self._gl_b = gl_b
            self._scr_a = scr_a
            self._scr_b = scr_b
            self._dn_a = dn_a
            self._dn_b = dn_b
            self._out_a = out_a
            self._out_b = out_b
            self._cap_n = cap

    def index_route(
        self, idx: torch.Tensor, src_tok: torch.Tensor, rev: torch.Tensor, gl: torch.Tensor, scr: torch.Tensor, lo: int
    ) -> None:
        """Unified routing entry shared across #16 and #24 (bound at init, zero silent downgrade!)."""
        self._route_op(idx, src_tok, rev, gl, scr, int(lo), self.vec_cores)
        self.stats["route_v33" if self._route_backend.endswith(".index_route_v33") else "route_v34"] += 1

    def _run_g1_sep(
        self, x_tok: torch.Tensor, src_tok: torch.Tensor, w13_nz: torch.Tensor, gl: torch.Tensor, act_out: torch.Tensor
    ) -> None:
        self._g1_op(
            x_tok, src_tok, w13_nz, gl, self.ws, act_out,
            0, int(gl.numel()), self.aic_cores, False, self.uc_x_tok, self.uc_act,
        )
        self.stats["g1_sep_v16"] += 1

    def _run_g1_paired(
        self,
        x_a: torch.Tensor, src_a: torch.Tensor, gl_a: torch.Tensor, act_a: torch.Tensor,
        x_b: torch.Tensor, src_b: torch.Tensor, gl_b: torch.Tensor, act_b: torch.Tensor,
        w13_nz: torch.Tensor, *, e_prefix: int, single_a_only: bool,
    ) -> None:
        if self.g1_mode == "merged_v60":
            if single_a_only:
                return
            num_e = int(gl_a.numel())
            uc_act = bool(self.uc_act)
            self._g1_op(
                x_a, src_a, gl_a,
                x_b, src_b, gl_b,
                w13_nz, self.ws, act_a, act_b,
                0, num_e, int(self.aic_cores),
                False, False, True,
                False, False, uc_act, uc_act,
            )
            self.stats["g1_merged_v60"] += 1
            return
        self._g1_op(
            x_a, src_a, gl_a, act_a,
            x_b, src_b, gl_b, act_b,
            w13_nz, self.ws,
            int(e_prefix), bool(single_a_only),
            self.aic_cores, self.uc_x_tok, self.uc_act,
        )
        self.stats["g1_paired_prefix" if single_a_only else "g1_paired_main"] += 1

    def _run_g2_range(
        self, act: torch.Tensor, w2_nz: torch.Tensor, gl: torch.Tensor, dn: torch.Tensor, nb_begin: int, nb_end: int
    ) -> None:
        if not (0 <= nb_begin < nb_end <= 8):
            raise ValueError(f"Illegal GMM2 nb range ({nb_begin}, {nb_end})")
        split = nb_begin != 0 or nb_end != 8
        if self._g2_is_range:
            self._g2_op(
                act, w2_nz, gl, dn,
                0, int(gl.numel()), self.aic_cores,
                False, self.sort_lpt, self.uc_act, self.uc_dn,
                int(nb_begin), int(nb_end),
            )
            self.stats["g2_colsplit" if split else "g2_serial"] += 1
            return
        if split:
            raise RuntimeError("ColSplit range requested on non-range GMM2 backend!")
        self._g2_op(
            act, w2_nz, gl, dn,
            0, int(gl.numel()), self.aic_cores, False, self.sort_lpt, self.uc_act, self.uc_dn,
        )
        self.stats["g2_serial"] += 1

    def _run_g8(
        self, dn: torch.Tensor, rev: torch.Tensor, sc: torch.Tensor, out: torch.Tensor, col_begin: int = 0, col_end: int = 2048
    ) -> None:
        if not (0 <= col_begin < col_end <= 2048):
            raise ValueError(f"Illegal Gather8 col range ({col_begin}, {col_end})")
        if self._g8_is_cols:
            self._g8_op(dn, rev, sc, out, self.vec_cores, self.uc_g8, int(col_begin), int(col_end))
            self.stats["g8_cols"] += 1
            return
        if col_begin != 0 or col_end != 2048:
            raise RuntimeError("ColSplit Gather8 requested on full-width-only Gather8 backend!")
        if self._g8_backend == "v20_ep_gather8_post2.gather8_only":
            self._g8_op(dn, rev, sc, out, self.vec_cores, self.uc_g8)
        else:
            self._g8_op(dn, rev, sc, out)
        self.stats["g8_full"] += 1

    def _run_router(
        self,
        ffn_in_local: torch.Tensor,
        router_f32_buf: Optional[torch.Tensor],
        blk_ffn,
        ops9,
        sp_ctx: dict,
        precomputed_r_logits: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.router_mode == "v88_k128_resb4" and precomputed_r_logits is None:
            fn88 = self._get_op("v88_fp32_router_v3", "run_k128_resb4")
            if fn88 is None:
                raise RuntimeError("Missing v88_fp32_router_v3.run_k128_resb4")
            w_f32, bias_f32, route_scale = _get_router_f32_params(blk_ffn.router)
            idx_out = sp_ctx["idx_loc_buf"]
            sc_out = sp_ctx["sc_loc_buf"]
            fn88(
                ffn_in_local, w_f32, bias_f32, self.ws,
                idx_out, sc_out, route_scale, True, self.aic_cores, self.uc_router_x,
            )
            self.stats["router_v88"] = self.stats.get("router_v88", 0) + 1
            return idx_out, sc_out

        if self.router_mode == "v58_k128" and precomputed_r_logits is None:
            fn58 = self._get_op("v58_fp32_router_v2", "run_k128_m16_reg64")
            if fn58 is None:
                raise RuntimeError("Missing v58_fp32_router_v2.run_k128_m16_reg64")
            w_f32, bias_f32, route_scale = _get_router_f32_params(blk_ffn.router)
            idx_out = sp_ctx["idx_loc_buf"]
            sc_out = sp_ctx["sc_loc_buf"]
            fn58(
                ffn_in_local, w_f32, bias_f32, self.ws,
                idx_out, sc_out, route_scale, True, self.aic_cores, self.uc_router_x,
            )
            self.stats["router_v58"] += 1
            return idx_out, sc_out

        can_v20 = (
            self.router_mode.startswith("v20_")
            and self.has_v20_router()
            and precomputed_r_logits is None
        )
        if can_v20:
            variant = self.router_mode[4:]  # k64 / k128 / k256
            fn = self._get_op("v20_fp32_router_gating", f"run_{variant}")
            if fn is None:
                if self.strict_bind:
                    raise RuntimeError(f"Missing v20_fp32_router_gating.run_{variant}")
                fn = self._get_op("v20_fp32_router_gating", "run_k128")
            w_f32, bias_f32, route_scale = _get_router_f32_params(blk_ffn.router)
            idx_out = sp_ctx["idx_loc_buf"]
            sc_out = sp_ctx["sc_loc_buf"]
            fn(
                ffn_in_local, w_f32, bias_f32, self.ws,
                idx_out, sc_out, route_scale, True, self.aic_cores, self.uc_router_x,
            )
            self.stats["router_v20"] += 1
            return idx_out, sc_out

        if precomputed_r_logits is not None:
            r_logits = precomputed_r_logits
        else:
            dev_type = ffn_in_local.device.type
            with torch.amp.autocast(device_type=dev_type, enabled=False):
                # P0-Conditional: default router_f32_valid=False so nortr OutP never feeds stale router_f32!
                cur_ep = sp_ctx.get("router_f32_expected_epoch", None)
                ep_ok = (cur_ep is None) or (sp_ctx.get("router_f32_epoch", None) == cur_ep)
                use_r32 = (
                    router_f32_buf is not None
                    and bool(sp_ctx.get("router_f32_valid", False))
                    and ep_ok
                    and tuple(router_f32_buf.shape) == tuple(ffn_in_local.shape)
                    and router_f32_buf.dtype == torch.float32
                )
                r_in_f32 = router_f32_buf if use_r32 else ffn_in_local.float()
                r_logits = F.linear(r_in_f32, blk_ffn.router.weight.float())
        idx_a, sc_a = ops9.prepare(r_logits, blk_ffn, sp_ctx)
        if precomputed_r_logits is None:
            del r_logits
        self.stats["router_ops9"] += 1
        return idx_a, sc_a

    def ensure_model_weights_nz(self, transformer) -> int:
        """Ensure every MoE block's W13/W2 are FRACTAL_NZ (format 29), keeping allow_internal_format=True."""
        if torch_npu is None or self.device.type != "npu":
            return 0
        converted = 0
        torch_npu.npu.config.allow_internal_format = True
        try:
            for blk in getattr(transformer, "blocks", ()):
                ffn = getattr(blk, "ffn", None)
                if ffn is None:
                    continue
                for attr in ("_ascend_w13_t", "_ascend_w2_t"):
                    w = getattr(ffn, attr, None)
                    if w is None or w.device.type != "npu":
                        continue
                    try:
                        fmt = int(torch_npu.get_npu_format(w))
                    except Exception:
                        fmt = 2
                    if fmt != 29:
                        setattr(ffn, attr, torch_npu.npu_format_cast(w.contiguous(), 29))
                        converted += 1
        finally:
            torch_npu.npu.config.allow_internal_format = True
        return converted

    def probe_startup(self, blk0) -> tuple[bool, float]:
        """Real index-route + G1 + G2 + Gather8 startup parity probe on BOTH A and B sides (NO legacy exp_x ABI!)."""
        n_tok = 64
        g = torch.Generator(device="cpu").manual_seed(20261213)
        # P0-S3: Explicit device="cpu" on every CPU-generator factory call!
        x_a = (torch.randn((n_tok, 2048), generator=g, dtype=torch.float32, device="cpu") * 0.25).to(torch.bfloat16).to(self.device).contiguous()
        x_b = (torch.randn((n_tok, 2048), generator=g, dtype=torch.float32, device="cpu") * 0.25).to(torch.bfloat16).to(self.device).contiguous()
        idx_a = torch.randint(0, 128, (n_tok, 8), generator=g, dtype=torch.int32, device="cpu").to(self.device).contiguous()
        idx_b = torch.randint(0, 128, (n_tok, 8), generator=g, dtype=torch.int32, device="cpu").to(self.device).contiguous()
        sc_a = (torch.rand((n_tok, 8), generator=g, dtype=torch.float32, device="cpu") * 0.25).to(torch.bfloat16).to(self.device).contiguous()
        sc_b = (torch.rand((n_tok, 8), generator=g, dtype=torch.float32, device="cpu") * 0.25).to(torch.bfloat16).to(self.device).contiguous()
        w13, w2 = blk0.ffn._ascend_w13_t, blk0.ffn._ascend_w2_t
        lo = int(getattr(blk0.ffn, "_ascend_ep2_rank", 0)) * 64

        self._ensure_bufs(n_tok)
        m_half = 8 * n_tok
        src_a = self._src_tok_a[: m_half + 72]
        src_b = self._src_tok_b[: m_half + 72]
        rev_a = self._rev_a[:n_tok]
        rev_b = self._rev_b[:n_tok]
        gl_a, gl_b = self._gl_a, self._gl_b
        act_a = torch.zeros((m_half, 768), device=self.device, dtype=torch.bfloat16)
        act_b = torch.zeros((m_half, 768), device=self.device, dtype=torch.bfloat16)
        dn_a = self._dn_a[:m_half]
        dn_b = self._dn_b[:m_half]
        out_a = self._out_a[:n_tok]
        out_b = self._out_b[:n_tok]

        self.index_route(idx_a, src_a, rev_a, gl_a, self._scr_a, lo)
        self.index_route(idx_b, src_b, rev_b, gl_b, self._scr_b, lo)

        if self.g1_mode in ("paired_v24", "merged_v60"):
            if self.e_prefix > 0:
                self._run_g1_paired(x_a, src_a, gl_a, act_a, x_b, src_b, gl_b, act_b, w13, e_prefix=self.e_prefix, single_a_only=True)
            self._run_g1_paired(x_a, src_a, gl_a, act_a, x_b, src_b, gl_b, act_b, w13, e_prefix=self.e_prefix, single_a_only=False)
        else:
            self._run_g1_sep(x_a, src_a, w13, gl_a, act_a)
            self._run_g1_sep(x_b, src_b, w13, gl_b, act_b)

        self._run_g2_range(act_b, w2, gl_b, dn_b, 0, 8)
        if self.g2_mode == "colsplit":
            col = self.nb_split * 256
            self._run_g2_range(act_a, w2, gl_a, dn_a, 0, self.nb_split)
            self._run_g2_range(act_a, w2, gl_a, dn_a, self.nb_split, 8)
            self._run_g8(dn_a, rev_a, sc_a, out_a, 0, col)
            self._run_g8(dn_a, rev_a, sc_a, out_a, col, 2048)
        else:
            self._run_g2_range(act_a, w2, gl_a, dn_a, 0, 8)
            self._run_g8(dn_a, rev_a, sc_a, out_a, 0, 2048)
        self._run_g8(dn_b, rev_b, sc_b, out_b, 0, 2048)

        if self.device.type == "npu":
            torch.npu.synchronize()

        # P1-S4: Enforce non-empty A & B routing coverage and verify BOTH A and B (GMM1+SwiGLU+GMM2 + Gather8)!
        ma = int(gl_a.sum().item())
        mb = int(gl_b.sum().item())
        if not (0 < ma <= m_half and 0 < mb <= m_half):
            self.clear_transient_bufs()
            return False, 0.0

        def _gather8_ref(dn_ref: torch.Tensor, rev: torch.Tensor, sc: torch.Tensor) -> torch.Tensor:
            acc = torch.zeros((n_tok, 2048), dtype=torch.float32, device=dn_ref.device)
            rev_l = rev.to(torch.long)
            sc_f = sc.float()
            for k in range(8):
                r = rev_l[:, k]
                m = r >= 0
                if bool(m.any().item()):
                    acc[m] += dn_ref[r[m]].float() * sc_f[m, k].unsqueeze(-1)
            return acc.to(torch.bfloat16)

        cos_list: list[float] = []
        if torch_npu is not None and self.device.type == "npu":
            for x_s, src_s, rev_s, sc_s, gl_s, dn_got, out_got, m_cnt in (
                (x_a, src_a, rev_a, sc_a, gl_a, dn_a, out_a, ma),
                (x_b, src_b, rev_b, sc_b, gl_b, dn_b, out_b, mb),
            ):
                exp_x = x_s.index_select(0, src_s[:m_cnt].to(torch.long))
                gu_ref = torch_npu.npu_grouped_matmul([exp_x], [w13], group_list=gl_s, split_item=3, group_type=0, group_list_type=1)[0]
                act_ref = torch_npu.npu_swiglu(gu_ref, dim=-1)
                dn_ref = torch_npu.npu_grouped_matmul([act_ref], [w2], group_list=gl_s, split_item=3, group_type=0, group_list_type=1)[0]
                out_ref = _gather8_ref(dn_ref, rev_s, sc_s)
                cos_list.append(float(F.cosine_similarity(dn_ref[:m_cnt].float().flatten(), dn_got[:m_cnt].float().flatten(), dim=0).item()))
                cos_list.append(float(F.cosine_similarity(out_ref.float().flatten(), out_got.float().flatten(), dim=0).item()))
        else:
            # Offline CPU verifier path: verify Gather8(dn_got) matches out_got
            for rev_s, sc_s, dn_got, out_got in ((rev_a, sc_a, dn_a, out_a), (rev_b, sc_b, dn_b, out_b)):
                out_ref = _gather8_ref(dn_got, rev_s, sc_s)
                cos_list.append(float(F.cosine_similarity(out_ref.float().flatten(), out_got.float().flatten(), dim=0).item()))

        min_cos = min(cos_list) if cos_list else 0.0
        ok = bool(torch.isfinite(out_a).all().item() and torch.isfinite(out_b).all().item() and min_cos > 0.9995)
        self.clear_transient_bufs()
        if self.device.type == "npu":
            torch.npu.empty_cache()
        return ok, min_cos

    def run_w19_layer(
        self,
        *,
        blk,
        ffn_in_local: torch.Tensor,
        router_f32_buf: Optional[torch.Tensor],
        peer_in_buf: torch.Tensor,
        idx_peer_buf: torch.Tensor,
        sc_peer_buf: torch.Tensor,
        rs_buf: torch.Tensor,
        act_ep_all: torch.Tensor,
        ridx_c_a: Optional[torch.Tensor] = None,
        probs_m_a: Optional[torch.Tensor] = None,
        ridx_c_b: Optional[torch.Tensor] = None,
        probs_m_b: Optional[torch.Tensor] = None,
        splits_m=None,
        e_lo_m: int = 0,
        tp_group=None,
        ops9=None,
        sp_ctx: Optional[dict] = None,
        s_aux_m=None,
        _evs=None,
        shared_mode: str = "post_g2a",
        use_p2p: bool = True,
        rank: Optional[int] = None,
        precomputed_r_logits: Optional[torch.Tensor] = None,
        defer_local_gather: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Drop-in 2/3-stream Super-Bridge `run_w19_layer` matching `distributed_tp2_engine.py` contract."""
        _ = ridx_c_a, probs_m_a, ridx_c_b, probs_m_b, shared_mode, defer_local_gather
        assert sp_ctx is not None
        r_id = (0 if int(e_lo_m) == 0 else 1) if rank is None else int(rank)
        n_tok = int(ffn_in_local.shape[0])
        m_half = 8 * n_tok
        self._ensure_bufs(n_tok)

        src_a = self._src_tok_a[: m_half + 72]
        src_b = self._src_tok_b[: m_half + 72]
        rev_a = self._rev_a[:n_tok]
        rev_b = self._rev_b[:n_tok]
        gl_a = self._gl_a
        gl_b = self._gl_b
        scr_a = self._scr_a
        scr_b = self._scr_b

        act_a = act_ep_all[:m_half]
        act_b = act_ep_all[m_half : 2 * m_half]
        dn_a = self._dn_a[:m_half]
        dn_b = self._dn_b[:m_half]
        out_a = self._out_a[:n_tok]
        out_b = self._out_b[:n_tok]

        rt = self._rt
        M = rt.current_stream()
        U = s_aux_m if s_aux_m is not None else M
        G = self._s_g8a if (self.g8_streams == 3 and self._s_g8a is not None) else U
        S_sh = self._s_sh if (self.sh_decouple and self.sh_gu_slot == "after_router" and self._s_sh is not None) else U

        # Fence entry so U/G/S_sh see any newly allocated pools and prior layer writes on M
        ev_start = rt.create_event("ev_start")
        ev_start.record(M)
        if U is not M:
            U.wait_event(ev_start)
        if G is not M and G is not U:
            G.wait_event(ev_start)
        if S_sh is not M and S_sh is not U and S_sh is not G:
            S_sh.wait_event(ev_start)

        w13 = blk.ffn._ascend_w13_t
        w2 = blk.ffn._ascend_w2_t
        sh_exp = blk.ffn.shared_experts
        sp_ctx["_v20_sh_act_deferred"] = False
        sp_ctx.pop("_v30_moe_work_outs", None)

        # 1. Input exchange: keep eager on HCCL (fixed collective order), OR defer SIO 1H_PULL until right
        #    after _run_router when V76C_DEFER_MOE_IN_AFTER_ROUTER=1 so Peer's 343.7 GB/s PULL never contends
        #    with local Router's 100.8 MiB HBM read on tx_view! (0.29 ms PULL still hides behind Route(A)+G1A!)
        _has_sio_in = bool(hasattr(rt, "has_pending_work_in") and rt.has_pending_work_in())
        _defer_sio_in = bool(_has_sio_in and os.environ.get("V76C_DEFER_MOE_IN_AFTER_ROUTER", "1") == "1")
        work_in = None
        if not _defer_sio_in:
            work_in = rt.exchange(ffn_in_local, peer_in_buf, rank=r_id, tp_group=tp_group, splits=splits_m, use_p2p=use_p2p, tag="work_in")

        # 2. Strict IEEE FP32 Router + EP=2 Gating TopK on M
        idx_a, sc_a = self._run_router(ffn_in_local, router_f32_buf, blk.ffn, ops9, sp_ctx, precomputed_r_logits)
        ev_rtr = rt.create_event("ev_rtr")
        ev_rtr.record(M)
        if _defer_sio_in:
            # Router finished reading tx_view on M; signal_tx(M) + launch_pull(issue_stream) now!
            work_in = rt.exchange(ffn_in_local, peer_in_buf, rank=r_id, tp_group=tp_group, splits=splits_m, use_p2p=use_p2p, tag="work_in")

        # 3. Optional early Shared gate_up + SwiGLU (on U or decoupled S_sh so Route(B) is never delayed!)
        sh_act: Optional[torch.Tensor] = None
        ev_sh_act = None
        if self.sh_gu_slot == "after_router":
            with rt.stream_ctx(S_sh):
                S_sh.wait_event(ev_rtr)
                sh_gu = rt.linear_sh(ffn_in_local, sh_exp, "_ascend_w_gu", "_v20_w_gu_t_nd", self.use_mm_nd, tag="sh_gu")
                sh_act = rt.swiglu(sh_gu)
                del sh_gu
                if S_sh is not U:
                    ev_sh_act = rt.create_event("ev_sh_act")
                    ev_sh_act.record(S_sh)
            rt.record_stream(ffn_in_local, S_sh)

        # 4. Metadata exchanges: issue SIO CH_META_IDX/SC on U (waiting ev_rtr) off Main stream M;
        #    keep strict M-stream rank order whenever falling back to HCCL!
        _sio_meta_aux = bool(
            U is not M
            and hasattr(rt, "sio_meta_enabled")
            and rt.sio_meta_enabled(int(idx_a.numel()) * int(idx_a.element_size()), int(sc_a.numel()) * int(sc_a.element_size()))
            and os.environ.get("V76B_META_ON_AUX_STREAM", "1") == "1"
        )
        if _sio_meta_aux:
            if _evs is not None:
                _evs[5].record()
            with rt.stream_ctx(U):
                U.wait_event(ev_rtr)
                work_idx = rt.exchange(idx_a, idx_peer_buf, rank=r_id, tp_group=tp_group, splits=splits_m, use_p2p=use_p2p, tag="work_idx")
                work_sc = rt.exchange(sc_a, sc_peer_buf, rank=r_id, tp_group=tp_group, splits=splits_m, use_p2p=use_p2p, tag="work_sc")
            rt.record_stream(idx_a, U)
            rt.record_stream(sc_a, U)
        else:
            work_idx = rt.exchange(idx_a, idx_peer_buf, rank=r_id, tp_group=tp_group, splits=splits_m, use_p2p=use_p2p, tag="work_idx")
            work_sc = rt.exchange(sc_a, sc_peer_buf, rank=r_id, tp_group=tp_group, splits=splits_m, use_p2p=use_p2p, tag="work_sc")
            if _evs is not None:
                _evs[5].record()

        # 5. Route(A) + Host-overlap-safe G1A / G1A_prefix launch on M BEFORE waiting B works on U!
        self.index_route(idx_a, src_a, rev_a, gl_a, scr_a, int(e_lo_m))
        if self.g1_mode == "sep_v16":
            self._run_g1_sep(ffn_in_local, src_a, w13, gl_a, act_a)
        elif self.e_prefix > 0:
            self._run_g1_paired(
                ffn_in_local, src_a, gl_a, act_a,
                peer_in_buf, src_b, gl_b, act_b,
                w13, e_prefix=self.e_prefix, single_a_only=True,
            )

        # 6. Concurrently on U: wait work_idx -> Route(B) -> wait work_in -> signal ev_b_ready!
        ev_b_ready = rt.create_event("ev_b_ready")
        with rt.stream_ctx(U):
            rt.wait_works(work_idx, stream=U, tag="work_idx")
            self.index_route(idx_peer_buf, src_b, rev_b, gl_b, scr_b, int(e_lo_m))
            rt.wait_works(work_in, stream=U, tag="work_in")
            ev_b_ready.record(U)

        # 7. Complete GMM1 on M once B is ready
        M.wait_event(ev_b_ready)
        if self.g1_mode == "sep_v16":
            self._run_g1_sep(peer_in_buf, src_b, w13, gl_b, act_b)
        else:
            self._run_g1_paired(
                ffn_in_local, src_a, gl_a, act_a,
                peer_in_buf, src_b, gl_b, act_b,
                w13, e_prefix=self.e_prefix, single_a_only=False,
            )

        # 7B. Weapon #95-MOE-OUT: Producer-Direct zero-copy `Gather8(B) -> CH_MOE_OUT tx_view` (1-chunk or 2-chunk #82-MoE!)
        if (
            hasattr(rt, "acquire_work_out_frame")
            and hasattr(rt, "moe_out_pull_ready")
            and (not self.moe_post2_pipe)
            and (not bool(sp_ctx.get("_v95_block_moe_out", False)))
            and rt.moe_out_pull_ready(n_tok, 2048, out_b.dtype)
        ):
            if self._v82_prefix is not None and self.g2_mode == "serial":
                _v95_exp_chunks = 2 if self._v82_prefix.will_split_b(n_tok) else 1
            elif self.moe_out_chunks <= 1:
                _v95_exp_chunks = 1
            else:
                _v95_exp_chunks = 0
            if _v95_exp_chunks in (1, 2):
                _v95_out_f = rt.acquire_work_out_frame(
                    (n_tok, 2048), out_b.dtype, producer_stream=U, expected_chunks=_v95_exp_chunks
                )
                out_b = _v95_out_f.tx_view

        # 8-10. Weapon #82-MoE Token-Prefix Full-N Wave Pipeline OR legacy B-first GMM2 + Gather8
        _used_v82_prefix = False
        if self._v82_prefix is not None and self.g2_mode == "serial":
            work_outs, ev_g2a, ev_g8lo = self._v82_prefix.execute_g2_and_gather(
                rt=rt, M=M, U=U, G=G,
                act_b=act_b, act_a=act_a, w2_nz=w2,
                gl_b=gl_b, gl_a=gl_a, scr_b=scr_b, scr_a=scr_a,
                dn_b=dn_b, dn_a=dn_a, rev_b=rev_b, rev_a=rev_a,
                sc_b=sc_peer_buf, sc_a=sc_a, out_b=out_b, out_a=out_a,
                rs_buf=rs_buf, work_sc=work_sc, r_id=r_id, tp_group=tp_group,
                splits_m=splits_m, use_p2p=use_p2p, run_g8=self._run_g8,
                sort_lpt=bool(getattr(self, "sort_lpt", False)),
                uc_act=bool(getattr(self, "uc_act", True)),
                uc_dn=True,
            )
            _used_v82_prefix = True
            self.stats["v82_prefix"] = self.stats.get("v82_prefix", 0) + 1
        else:
            # 8. B-first GMM2 on M
            self._run_g2_range(act_b, w2, gl_b, dn_b, 0, 8)
            ev_dnb = rt.create_event("ev_dnb")
            ev_dnb.record(M)

            # 9. Overlapped Gather8(B) + work_out on U (optional wave-aligned row-pipelined chunks!)
            out_chunks: tuple[tuple[int, int], ...]
            if self.moe_out_chunks >= 2 and n_tok >= 256:
                wave_rows = self.aic_cores * 128
                align = wave_rows if n_tok >= self.moe_out_chunks * wave_rows else 128
                k_c = min(self.moe_out_chunks, max(1, n_tok // align))
                if k_c >= 2:
                    edges_c = [0]
                    for ci in range(1, k_c):
                        raw_c = int(round((n_tok * ci / k_c) / align)) * align
                        lo_b = edges_c[-1] + align
                        hi_b = ((n_tok - (k_c - ci) * align) // align) * align
                        if hi_b < lo_b:
                            break
                        pos_c = max(lo_b, min(raw_c, hi_b))
                        if pos_c > edges_c[-1] and pos_c < n_tok:
                            edges_c.append(pos_c)
                    edges_c.append(n_tok)
                    out_chunks = tuple((edges_c[i], edges_c[i + 1]) for i in range(len(edges_c) - 1))
                else:
                    out_chunks = ((0, n_tok),)
            else:
                out_chunks = ((0, n_tok),)

            work_outs = []
            with rt.stream_ctx(U):
                rt.wait_works(work_sc, stream=U, tag="work_sc")
                U.wait_event(ev_dnb)
                if len(out_chunks) == 1:
                    self._run_g8(dn_b, rev_b, sc_peer_buf, out_b, 0, 2048)
                    w0 = rt.exchange(out_b, rs_buf, rank=r_id, tp_group=tp_group, splits=splits_m, use_p2p=use_p2p, tag="work_out")
                    work_outs.append((0, n_tok, w0))
                else:
                    for ci, (lo, hi) in enumerate(out_chunks):
                        self._run_g8(dn_b, rev_b[lo:hi], sc_peer_buf[lo:hi], out_b[lo:hi], 0, 2048)
                        n_c = hi - lo
                        sp_c = [0, n_c] if r_id == 0 else [n_c, 0]
                        w_c = rt.exchange(
                            out_b[lo:hi], rs_buf[lo:hi],
                            rank=r_id, tp_group=tp_group, splits=sp_c,
                            use_p2p=use_p2p, tag=f"work_out_{ci}",
                        )
                        work_outs.append((lo, hi, w_c))

            # 10. A GMM2 + optional ColSplit Gather8(A low) on G (queued BEFORE U waits ev_g2a if G is U!)
            ev_g2a = rt.create_event("ev_g2a")
            ev_g8lo = None
            col_split = self.nb_split * 256
            if self.g2_mode == "colsplit":
                self._run_g2_range(act_a, w2, gl_a, dn_a, 0, self.nb_split)
                ev_lo = rt.create_event("ev_lo")
                ev_lo.record(M)
                ev_g8lo = rt.create_event("ev_g8lo")
                with rt.stream_ctx(G):
                    G.wait_event(ev_lo)
                    self._run_g8(dn_a, rev_a, sc_a, out_a, 0, col_split)
                    ev_g8lo.record(G)
                self._run_g2_range(act_a, w2, gl_a, dn_a, self.nb_split, 8)
                ev_g2a.record(M)
            else:
                self._run_g2_range(act_a, w2, gl_a, dn_a, 0, 8)
                ev_g2a.record(M)

        # 11. Shared tail on U (respecting sp_ctx['_v20_defer_sh_dn'] for BOTH layers 0..46 and layer 47!)
        ev_shared = None
        want_defer = (self.sh_dn_mode == "defer_post2") and bool(sp_ctx.get("_v20_defer_sh_dn", False))
        if self.sh_gu_slot == "after_router" and want_defer:
            # If on U, sh_act finished before ev_b_ready; if decoupled on S_sh, M joins ev_sh_act at step 12!
            assert sh_act is not None
            assert tuple(sh_act.shape) == (n_tok, 768), f"Deferred sh_act shape mismatch: {tuple(sh_act.shape)}"
            sh_result = sh_act
            sp_ctx["_v20_sh_act_deferred"] = True
            self.stats["sh_dn_deferred"] += 1
        else:
            ev_shared = rt.create_event("ev_shared")
            with rt.stream_ctx(U):
                U.wait_event(ev_g2a)
                if ev_sh_act is not None:
                    U.wait_event(ev_sh_act)
                if self.sh_gu_slot == "after_g2a":
                    sh_gu = rt.linear_sh(ffn_in_local, sh_exp, "_ascend_w_gu", "_v20_w_gu_t_nd", self.use_mm_nd, tag="sh_gu")
                    sh_act = rt.swiglu(sh_gu)
                    del sh_gu
                    rt.record_stream(ffn_in_local, U)
                assert sh_act is not None
                if want_defer:
                    assert tuple(sh_act.shape) == (n_tok, 768), f"Deferred sh_act shape mismatch: {tuple(sh_act.shape)}"
                    sh_result = sh_act
                    sp_ctx["_v20_sh_act_deferred"] = True
                    self.stats["sh_dn_deferred"] += 1
                else:
                    sh_result = rt.linear_sh(sh_act, sh_exp, "_ascend_w_dn", "_v20_w_dn_t_nd", self.use_mm_nd, tag="sh_dn")
                    del sh_act
                    assert tuple(sh_result.shape) == (n_tok, 2048), f"Explicit sh_result shape mismatch: {tuple(sh_result.shape)}"
                    self.stats["sh_dn_explicit"] += 1
                ev_shared.record(U)

        # 12. Main stream finish: Gather8(A high or full, skipped if #82 already ran Gather8(A)) -> Join events!
        if not _used_v82_prefix:
            if self.g2_mode == "colsplit":
                self._run_g8(dn_a, rev_a, sc_a, out_a, col_split, 2048)
            else:
                self._run_g8(dn_a, rev_a, sc_a, out_a, 0, 2048)

        if _evs is not None:
            _evs[6].record()
        if ev_g8lo is not None:
            M.wait_event(ev_g8lo)
        if ev_shared is not None:
            M.wait_event(ev_shared)
        elif ev_sh_act is not None:
            # Must fence S_sh before returning so Post2 neither reads incomplete sh_act nor overwrites in_buf!
            M.wait_event(ev_sh_act)

        defer_post2_wo = (
            self.moe_post2_pipe
            and len(work_outs) >= 2
            and bool(sp_ctx.get("_v20_sh_act_deferred", False))
            and bool(sp_ctx.get("_v30_post2_can_pipe", False))
        )
        if defer_post2_wo:
            sp_ctx["_v30_moe_work_outs"] = work_outs
        else:
            for ci, (_, _, w_c) in enumerate(work_outs):
                rt.wait_works(w_c, stream=M, tag=("work_out" if len(work_outs) == 1 else f"work_out_{ci}"))
        rt.record_stream(sh_result, M)

        if _evs is not None:
            _evs[7].record()
        self.stats["layers"] += 1
        return out_a, rs_buf, sh_result


# Drop-in alias for v19/v20 patched distributed_tp2_engine.py
V19MoeIndexW19Context = V25MoeSuperW19Context
