"""Weapon #110 (`v110_30b_loader`): Zero-Patch Drop-in 30B Production Loader & Zero-HCCL Parity Gate.

Fuses Peer OutProj (`[M, 1024] @ [1024, 2048]` BF16)
+ Strict IEEE FP32 Post1 (`ResAdd + RMSNorm + AdaLN -> x_dst, in_buf` + 2-slot L2 `rtr_in_ring`)
+ Strict IEEE FP32 MoE Router (`[M, 2048] @ [2048, 128]`)
+ Vectorized Sigmoid/Bias/Sort32 Top-8 EP=2 Gating (`-> idx_out, sc_out`)
into ONE `MIX_AIC_1_2` Ascend C kernel!

Zero-Patch Wiring Architecture:
  - Maps every block's unique `blk.attn._ascend_w_out_peer_t_nz.data_ptr()` -> `(w_rtr_f32, b_rtr_f32, route_scale)`.
  - Replaces `engine._v18_outp` with `V110OutPPost1RouterContext`, which runs the fused kernel when
    `router_f32_buf is None` and `w_out_peer_t_nz.data_ptr()` is registered, writing `x_dst`, `in_buf`,
    and staging `(in_buf_ptr, m, w_rtr_ptr, idx_view, sc_view)` on the exact same Main stream `M`.
  - Wraps `engine._v18_moe._run_router` so when `precomputed_r_logits is None` and `(ffn_in_local, m, blk_ffn.router)`
    matches the staged triple, it pops and returns `(idx_a, sc_a)` in 0.00 ms with ZERO kernel launch!
  - Preserves 100% compatibility with SIO `V76C_DEFER_MOE_IN_AFTER_ROUTER=1` (`work_in` fires immediately after `#110`
    and still hides completely behind `work_idx + Route(A) + Route(B)`!) and `#109C` / `#109A`.
  - Zero-HCCL startup parity gate on `m = 128 * aic + 31` (verifies `x_dst`, `in_buf`, `idx_out`, `sc_out`!).
  - Dual-rank `engine._sync_bool_and(local_ok)` atomic consensus; ZERO bare `assert`.

Env toggles:
  - `ENABLE_V110_OUTP_POST1_ROUTER=1|0`  (default `0`)
  - `V110_SO=/path/to/v110_fused_outp_post1_router.so`
  - `V110_ARM=resa|ctrl`                 (default `resa`)
  - `V110_QUANTUM=16|32|64|0`            (default inherits `V86_DENSE_QUANTUM` / `V45_MTAIL_QUANTUM` / `16`)
"""
from __future__ import annotations

import ctypes
import logging
import os
from pathlib import Path
from typing import Any, Optional

import torch

try:
    import torch_npu
except ImportError:  # pragma: no cover - offline CPU tests
    torch_npu = None

logger = logging.getLogger("lingbot.v110_op1r")

VALID_V110_ARMS = ("resa", "ctrl")


def _strict_env01(name: str, default: str = "0") -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        raw = default
    if raw not in ("0", "1"):
        raise ValueError(f"Invalid {name}={raw!r}: expected strictly '0' or '1'")
    return raw == "1"


def _as_f32_2048(t: torch.Tensor) -> torch.Tensor:
    if t.dtype == torch.float32 and t.is_contiguous() and t.dim() == 1 and t.numel() == 2048:
        return t
    return t.float().reshape(-1).contiguous()


def _get_router_f32_params(rtr: Any) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Exact match to `v25_moe_super_w19_bridge._get_router_f32_params`."""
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


def find_v110_so(engine_file: Optional[Path] = None) -> Optional[Path]:
    env_p = os.environ.get("V110_SO", "").strip()
    if env_p:
        p = Path(env_p).expanduser()
        if p.is_file():
            return p.resolve()
    bases = []
    if engine_file is not None:
        bases.append(Path(engine_file).resolve().parent)
    bases.append(Path(__file__).resolve().parent)
    for b in bases:
        for cand in (
            b / "native" / "v110_fused_outp_post1_router.so",
            b / "build" / "v110_fused_outp_post1_router.so",
            b / "v110_fused_outp_post1_router" / "build" / "v110_fused_outp_post1_router.so",
        ):
            if cand.is_file():
                return cand.resolve()
    return None


def _ensure_loaded(so_path: Path) -> None:
    if hasattr(torch.ops, "v110_fused_outp_post1_router") and hasattr(
        torch.ops.v110_fused_outp_post1_router, "run_resa"
    ):
        return
    if torch_npu is not None:
        npu_lib = Path(torch_npu.__file__).resolve().parent / "lib" / "libtorch_npu.so"
        if npu_lib.is_file():
            ctypes.CDLL(str(npu_lib), mode=ctypes.RTLD_GLOBAL)
    torch.ops.load_library(str(so_path))


def _ref_router_gating_f32(
    x_bf16: torch.Tensor,
    w_rtr_f32: torch.Tensor,
    b_rtr_f32: torch.Tensor,
    route_scale: float,
    ep2_interleave: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Strict IEEE FP32 reference for MoE Router + 4-group Top-2 + Top-8 EP=2 Gating."""
    x_f32 = x_bf16.float()
    logits = torch.matmul(x_f32, w_rtr_f32.t())
    probs = torch.sigmoid(logits)
    scores = probs + b_rtr_f32.unsqueeze(0)
    m = int(x_f32.shape[0])
    s4 = scores.view(m, 4, 32)
    top2_vals, _ = torch.topk(s4, k=2, dim=-1)
    grp_scores = top2_vals.sum(dim=-1)
    _, top2_grp = torch.topk(grp_scores, k=2, dim=-1)
    mask = torch.zeros((m, 4), dtype=torch.bool, device=x_f32.device)
    mask.scatter_(1, top2_grp, True)
    masked_scores = scores.masked_fill(~mask.repeat_interleave(32, dim=-1), float("-inf"))
    _, top8_idx = torch.topk(masked_scores, k=8, dim=-1)
    top8_probs = torch.gather(probs, 1, top8_idx)
    norm_probs = (top8_probs / (top8_probs.sum(dim=-1, keepdim=True) + 1e-20)) * float(route_scale)
    idx_i32 = top8_idx.to(torch.int32)
    if ep2_interleave:
        idx_i32 = ((idx_i32 & 1) << 6) | (idx_i32 >> 1)
    return idx_i32.contiguous(), norm_probs.to(torch.bfloat16).contiguous()


class V110OutPPost1RouterContext:
    """Drop-in replacement for `engine._v18_outp` fusing Peer OutProj + Post1 + FP32 MoE Router."""

    def __init__(
        self,
        prior: Any,
        *,
        router_by_woutp_ptr: dict[int, tuple[torch.Tensor, torch.Tensor, float]],
        tail_quantum: int,
        arm: str = "resa",
        ep2_interleave: bool = True,
        ops_ns: Any = None,
    ) -> None:
        eff_arm = arm.strip().lower()
        if eff_arm not in VALID_V110_ARMS:
            raise ValueError(f"Unsupported V110 arm={eff_arm!r}; expected {VALID_V110_ARMS}")
        self._fallback = prior
        self._router_map = dict(router_by_woutp_ptr)
        self.device = prior.device
        self.aic_cores = int(prior.aic_cores)
        self.mode = "nz"
        self.arm = eff_arm
        self.variant = f"v110_{eff_arm}"
        self.tail_quantum = int(tail_quantum)
        self.ep2_interleave = bool(ep2_interleave)
        self.uc_peer = bool(getattr(prior, "uc_peer", False))
        self.uc_sub1 = bool(getattr(prior, "uc_sub1", False))
        self.uc_x_local = bool(getattr(prior, "uc_x_local", True))
        self.uc_x_dst = bool(getattr(prior, "uc_x_dst", True))
        self.uc_in_buf = bool(getattr(prior, "uc_in_buf", False))
        self._ops = ops_ns if ops_ns is not None else torch.ops.v110_fused_outp_post1_router
        self.ws_bytes = int(self._ops.workspace_bytes(self.aic_cores))
        prior_ws = getattr(prior, "ws", None)
        if (
            prior_ws is not None
            and prior_ws.device == self.device
            and prior_ws.dtype == torch.uint8
            and prior_ws.numel() >= self.ws_bytes
        ):
            self.ws = prior_ws
        else:
            self.ws = torch.empty((self.ws_bytes,), device=self.device, dtype=torch.uint8)

        self._out_cap: int = 0
        self._idx_buf: Optional[torch.Tensor] = None
        self._sc_buf: Optional[torch.Tensor] = None
        self._staged_router: Optional[tuple[int, int, int, torch.Tensor, torch.Tensor]] = None

        self.calls: int = 0
        self.fused_calls: int = 0
        self.fallback_calls: int = 0
        self.router_hits: int = 0
        self.router_misses: int = 0

    def _ensure_router_out(self, m_rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self._idx_buf is None or self._sc_buf is None or m_rows > self._out_cap:
            cap = max(int(m_rows), 25600)
            self._idx_buf = torch.empty((cap, 8), dtype=torch.int32, device=self.device)
            self._sc_buf = torch.empty((cap, 8), dtype=torch.bfloat16, device=self.device)
            self._out_cap = cap
        return self._idx_buf[:m_rows], self._sc_buf[:m_rows]

    def clear_staged_router(self) -> None:
        self._staged_router = None

    def pop_staged_router(self) -> Optional[tuple[int, int, int, torch.Tensor, torch.Tensor]]:
        staged = self._staged_router
        self._staged_router = None
        return staged

    def run_fused(
        self,
        *,
        peer_recv: torch.Tensor,
        w_out_peer_t_nz: torch.Tensor,
        attn_sub1: torch.Tensor,
        x_local: torch.Tensor,
        norm_post_attn_w: torch.Tensor,
        gt_a: torch.Tensor,
        norm2_w: torch.Tensor,
        sc_m: torch.Tensor,
        sh_m: torch.Tensor,
        w_rtr_f32: torch.Tensor,
        b_rtr_f32: torch.Tensor,
        eps: float,
        route_scale: float,
        x_dst: torch.Tensor,
        in_buf: torch.Tensor,
        idx_out: torch.Tensor,
        sc_out: torch.Tensor,
        ws: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        work = (
            ws
            if (ws is not None and ws.device == self.device and ws.dtype == torch.uint8 and ws.numel() >= self.ws_bytes)
            else self.ws
        )
        fn = getattr(self._ops, f"run_{self.arm}")
        fn(
            peer_recv,
            w_out_peer_t_nz,
            attn_sub1,
            x_local,
            _as_f32_2048(norm_post_attn_w),
            _as_f32_2048(gt_a),
            _as_f32_2048(norm2_w),
            _as_f32_2048(sc_m),
            _as_f32_2048(sh_m),
            w_rtr_f32,
            b_rtr_f32,
            work,
            x_dst,
            in_buf,
            idx_out,
            sc_out,
            float(eps),
            float(route_scale),
            self.ep2_interleave,
            self.aic_cores,
            self.tail_quantum,
            self.uc_peer,
            self.uc_sub1,
            self.uc_x_local,
            self.uc_x_dst,
            self.uc_in_buf,
        )
        self.calls += 1
        self.fused_calls += 1
        return x_dst, in_buf, idx_out, sc_out

    def run(
        self,
        *,
        peer_recv: torch.Tensor,
        w_out_peer_t_nz: Optional[torch.Tensor],
        attn_sub1: torch.Tensor,
        x_local: torch.Tensor,
        norm_post_attn_w: torch.Tensor,
        gt_a: torch.Tensor,
        norm2_w: torch.Tensor,
        sc_m: torch.Tensor,
        sh_m: torch.Tensor,
        eps: float,
        x_dst: torch.Tensor,
        in_buf: torch.Tensor,
        router_f32_buf: Optional[torch.Tensor] = None,
        w_out_peer_cm: Optional[torch.Tensor] = None,
        ws: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self._staged_router = None
        if router_f32_buf is None and w_out_peer_t_nz is not None:
            rtr_entry = self._router_map.get(int(w_out_peer_t_nz.data_ptr()))
            if rtr_entry is not None:
                w_rtr_f32, b_rtr_f32, route_scale = rtr_entry
                m_rows = int(peer_recv.shape[0])
                idx_view, sc_view = self._ensure_router_out(m_rows)
                self.run_fused(
                    peer_recv=peer_recv,
                    w_out_peer_t_nz=w_out_peer_t_nz,
                    attn_sub1=attn_sub1,
                    x_local=x_local,
                    norm_post_attn_w=norm_post_attn_w,
                    gt_a=gt_a,
                    norm2_w=norm2_w,
                    sc_m=sc_m,
                    sh_m=sh_m,
                    w_rtr_f32=w_rtr_f32,
                    b_rtr_f32=b_rtr_f32,
                    eps=eps,
                    route_scale=route_scale,
                    x_dst=x_dst,
                    in_buf=in_buf,
                    idx_out=idx_view,
                    sc_out=sc_view,
                    ws=ws,
                )
                self._staged_router = (
                    int(in_buf.data_ptr()),
                    m_rows,
                    int(w_rtr_f32.data_ptr()),
                    idx_view,
                    sc_view,
                )
                return x_dst, in_buf

        self.calls += 1
        self.fallback_calls += 1
        return self._fallback.run(
            peer_recv=peer_recv,
            w_out_peer_t_nz=w_out_peer_t_nz,
            attn_sub1=attn_sub1,
            x_local=x_local,
            norm_post_attn_w=norm_post_attn_w,
            gt_a=gt_a,
            norm2_w=norm2_w,
            sc_m=sc_m,
            sh_m=sh_m,
            eps=eps,
            x_dst=x_dst,
            in_buf=in_buf,
            router_f32_buf=router_f32_buf,
            w_out_peer_cm=w_out_peer_cm,
            ws=ws,
        )


def _attach_moe_router_consume_hook(moe: Any, v110_ctx: V110OutPPost1RouterContext) -> None:
    """Attach zero-patch consumer wrapper onto `V25MoeSuperW19Context._run_router`."""
    if getattr(moe, "_v110_router_hook_installed", False):
        moe._v110_outp_ctx = v110_ctx
        return

    orig_run_router = moe._run_router
    moe._v110_outp_ctx = v110_ctx

    def _wrapped_run_router(
        ffn_in_local: torch.Tensor,
        router_f32_buf: Optional[torch.Tensor],
        blk_ffn: Any,
        ops9: Any,
        sp_ctx: dict,
        precomputed_r_logits: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx: Optional[V110OutPPost1RouterContext] = getattr(moe, "_v110_outp_ctx", None)
        staged = ctx.pop_staged_router() if ctx is not None else None
        if staged is not None and precomputed_r_logits is None:
            staged_in_ptr, staged_m, staged_wrtr_ptr, idx_a, sc_a = staged
            rtr = getattr(blk_ffn, "router", None)
            if rtr is not None:
                cur_w_f32, _, _ = _get_router_f32_params(rtr)
                if (
                    int(ffn_in_local.data_ptr()) == staged_in_ptr
                    and int(ffn_in_local.shape[0]) == staged_m
                    and int(cur_w_f32.data_ptr()) == staged_wrtr_ptr
                ):
                    ctx.router_hits += 1
                    if hasattr(moe, "stats") and isinstance(moe.stats, dict):
                        moe.stats["router_v110"] = moe.stats.get("router_v110", 0) + 1
                    return idx_a, sc_a
        if ctx is not None:
            ctx.router_misses += 1
        return orig_run_router(ffn_in_local, router_f32_buf, blk_ffn, ops9, sp_ctx, precomputed_r_logits)

    moe._run_router = _wrapped_run_router
    moe._v110_router_hook_installed = True


def _run_hw_router_ref(
    moe: Any,
    in_buf: torch.Tensor,
    w_rtr_f32: torch.Tensor,
    b_rtr_f32: torch.Tensor,
    route_scale: float,
    aic_cores: int,
) -> Optional[tuple[torch.Tensor, torch.Tensor, str]]:
    """Run existing standalone Ascend C router (`v88`/`v58`/`v20`) if loaded for bit-exact NPU parity."""
    m = int(in_buf.shape[0])
    dev = in_buf.device
    idx_ref = torch.empty((m, 8), dtype=torch.int32, device=dev)
    sc_ref = torch.empty((m, 8), dtype=torch.bfloat16, device=dev)
    candidates = (
        ("v88_fp32_router_v3", "run_k128_resb4"),
        ("v58_fp32_router_v2", "run_k128_m16_reg64"),
        ("v20_fp32_router_gating", "run_k128"),
    )
    ws = getattr(moe, "ws", None)
    uc_x = bool(getattr(moe, "uc_router_x", True))
    for ns_name, fn_name in candidates:
        ns = getattr(torch.ops, ns_name, None)
        fn = getattr(ns, fn_name, None) if ns is not None else None
        if fn is None:
            continue
        ws_use = ws
        if ws_use is None or ws_use.device != dev or ws_use.dtype != torch.uint8:
            ws_fn = getattr(ns, "workspace_bytes", None)
            need = int(ws_fn(aic_cores)) if callable(ws_fn) else (aic_cores * 3 * 1024 * 1024)
            ws_use = torch.empty((need,), dtype=torch.uint8, device=dev)
        fn(in_buf, w_rtr_f32, b_rtr_f32, ws_use, idx_ref, sc_ref, float(route_scale), True, int(aic_cores), uc_x)
        return idx_ref, sc_ref, f"{ns_name}.{fn_name}"
    return None


def maybe_activate_v110_outp_post1_router(
    engine: Any,
    *,
    arm: Optional[str] = None,
    quantum: Optional[int] = None,
    engine_file: Optional[Path] = None,
    ops_override: Any = None,
) -> bool:
    """Opt-in dual-rank zero-HCCL activation of Weapon #110 Fused OutP_peer + Post1 + FP32 Router."""
    local_ok = False
    cand_v110: Optional[V110OutPPost1RouterContext] = None
    msg = "disabled"

    try:
        enabled = (
            True
            if (arm is not None or quantum is not None)
            else _strict_env01("ENABLE_V110_OUTP_POST1_ROUTER", "0")
        )
        if not enabled:
            sync_and = getattr(engine, "_sync_bool_and", None)
            if callable(sync_and):
                sync_and(False)
            return False

        eff_arm = (arm if arm is not None else os.environ.get("V110_ARM", "resa")).strip().lower()
        if eff_arm not in VALID_V110_ARMS:
            raise ValueError(f"Invalid V110_ARM={eff_arm!r}; expected {VALID_V110_ARMS}")

        default_q = os.environ.get("V86_DENSE_QUANTUM", os.environ.get("V45_MTAIL_QUANTUM", "16"))
        raw_q = str(quantum) if quantum is not None else os.environ.get("V110_QUANTUM", default_q)
        if raw_q not in ("0", "16", "32", "64"):
            raise ValueError(f"Invalid V110_QUANTUM={raw_q!r} (expected 0/16/32/64)")
        q = int(raw_q)

        prior_outp = getattr(engine, "_v18_outp", None)
        if prior_outp is None:
            raise RuntimeError("ENABLE_V110_OUTP_POST1_ROUTER=1 but engine._v18_outp is None")
        if getattr(prior_outp, "mode", "nz") != "nz":
            raise RuntimeError(f"V110 requires mode='nz' prior outp context, got {getattr(prior_outp, 'mode', None)!r}")

        moe = getattr(engine, "_v18_moe", None)
        if moe is None or not callable(getattr(moe, "_run_router", None)):
            raise RuntimeError("ENABLE_V110_OUTP_POST1_ROUTER=1 but engine._v18_moe._run_router unavailable")

        if int(getattr(engine, "_v30_attn_post_chunks", 1)) >= 2:
            raise RuntimeError("V110 requires _v30_attn_post_chunks <= 1 (full-sequence Post1)")

        if ops_override is None:
            so_path = find_v110_so(engine_file)
            if so_path is None:
                raise FileNotFoundError("v110_fused_outp_post1_router.so not found (set V110_SO)")
            _ensure_loaded(so_path)
            ops_ns = torch.ops.v110_fused_outp_post1_router
        else:
            ops_ns = ops_override

        blocks = list(engine.transformer.blocks)
        if not blocks:
            raise RuntimeError("engine.transformer.blocks is empty")
        dev = engine.device

        router_map: dict[int, tuple[torch.Tensor, torch.Tensor, float]] = {}
        probe_blk = None
        for bi, blk in enumerate(blocks):
            ffn = getattr(blk, "ffn", None)
            rtr = getattr(ffn, "router", None) if ffn is not None else None
            if rtr is None:
                continue
            w_outp = getattr(getattr(blk, "attn", None), "_ascend_w_out_peer_t_nz", None)
            if not isinstance(w_outp, torch.Tensor) or tuple(w_outp.shape) != (1024, 2048) or w_outp.dtype != torch.bfloat16:
                raise RuntimeError(f"blk[{bi}].attn._ascend_w_out_peer_t_nz invalid")
            if dev.type == "npu" and torch_npu is not None:
                fmt = int(torch_npu.get_npu_format(w_outp))
                if fmt != 29:
                    raise RuntimeError(f"blk[{bi}] _ascend_w_out_peer_t_nz must be FRACTAL_NZ (29), got {fmt}")
            w_rtr_f32, b_rtr_f32, route_scale = _get_router_f32_params(rtr)
            if tuple(w_rtr_f32.shape) != (128, 2048) or w_rtr_f32.dtype != torch.float32 or not w_rtr_f32.is_contiguous():
                raise RuntimeError(f"blk[{bi}].ffn.router w_f32 invalid")
            if tuple(b_rtr_f32.shape) != (128,) or b_rtr_f32.dtype != torch.float32 or not b_rtr_f32.is_contiguous():
                raise RuntimeError(f"blk[{bi}].ffn.router b_f32 invalid")
            ptr = int(w_outp.data_ptr())
            if ptr in router_map:
                raise RuntimeError(f"Duplicate _ascend_w_out_peer_t_nz data_ptr at blk[{bi}]")
            router_map[ptr] = (w_rtr_f32, b_rtr_f32, float(route_scale))
            if probe_blk is None:
                probe_blk = (w_outp, w_rtr_f32, b_rtr_f32, float(route_scale))

        if not router_map or probe_blk is None:
            raise RuntimeError("No sparse MoE blocks with router found in engine.transformer.blocks")

        w_op0, w_rtr0, b_rtr0, scale0 = probe_blk
        aic = int(getattr(prior_outp, "aic_cores", 20))
        m_probe = 128 * aic + 31

        g = torch.Generator(device="cpu").manual_seed(110110)
        a1024 = (torch.randn((m_probe, 1024), generator=g, device="cpu") * 0.25).to(torch.bfloat16).to(dev).contiguous()
        s1 = (torch.randn((m_probe, 2048), generator=g, device="cpu") * 0.25).to(torch.bfloat16).to(dev).contiguous()
        xl = (torch.randn((m_probe, 2048), generator=g, device="cpu") * 0.25).to(torch.bfloat16).to(dev).contiguous()
        v1 = torch.ones((2048,), dtype=torch.float32, device=dev)

        cand = V110OutPPost1RouterContext(
            prior_outp,
            router_by_woutp_ptr=router_map,
            tail_quantum=q,
            arm=eff_arm,
            ep2_interleave=True,
            ops_ns=ops_ns,
        )

        xd0 = torch.empty((m_probe, 2048), dtype=torch.bfloat16, device=dev)
        ib0 = torch.empty((m_probe, 2048), dtype=torch.bfloat16, device=dev)
        xd1 = torch.zeros_like(xd0)
        ib1 = torch.zeros_like(ib0)
        idx1 = torch.empty((m_probe, 8), dtype=torch.int32, device=dev)
        sc1 = torch.empty((m_probe, 8), dtype=torch.bfloat16, device=dev)

        prior_outp.run(
            peer_recv=a1024, w_out_peer_t_nz=w_op0, attn_sub1=s1, x_local=xl,
            norm_post_attn_w=v1, gt_a=v1, norm2_w=v1, sc_m=v1, sh_m=v1, eps=1e-6,
            x_dst=xd0, in_buf=ib0, router_f32_buf=None,
        )
        hw_rtr = _run_hw_router_ref(moe, ib0, w_rtr0, b_rtr0, scale0, aic) if ops_override is None else None
        if hw_rtr is not None:
            idx0, sc0, rtr_ref_tag = hw_rtr
        else:
            idx0, sc0 = _ref_router_gating_f32(ib0, w_rtr0, b_rtr0, scale0, ep2_interleave=True)
            rtr_ref_tag = "f32_ref"

        cand.run_fused(
            peer_recv=a1024, w_out_peer_t_nz=w_op0, attn_sub1=s1, x_local=xl,
            norm_post_attn_w=v1, gt_a=v1, norm2_w=v1, sc_m=v1, sh_m=v1,
            w_rtr_f32=w_rtr0, b_rtr_f32=b_rtr0, eps=1e-6, route_scale=scale0,
            x_dst=xd1, in_buf=ib1, idx_out=idx1, sc_out=sc1,
        )

        sf = getattr(engine, "_sync", None)
        if callable(sf):
            sf()
        elif dev.type == "npu" and hasattr(torch, "npu"):
            torch.npu.synchronize(dev)

        if not (torch.isfinite(xd1).all() and torch.isfinite(ib1).all() and torch.isfinite(sc1).all()):
            raise RuntimeError(f"V110 non-finite outputs (arm={eff_arm})")
        if not (torch.equal(xd0.view(torch.int16), xd1.view(torch.int16)) and torch.equal(ib0.view(torch.int16), ib1.view(torch.int16))):
            raise RuntimeError(f"V110 Post1 RAW-INT16 parity mismatch (arm={eff_arm})")

        idx_exact = bool(torch.equal(idx0, idx1))
        sc_exact = bool(torch.equal(sc0.view(torch.int16), sc1.view(torch.int16)))
        if hw_rtr is not None:
            if not (idx_exact and sc_exact):
                idx_diff = int((idx0 != idx1).sum().item())
                sc_diff = int((sc0.view(torch.int16) != sc1.view(torch.int16)).sum().item())
                raise RuntimeError(
                    f"V110 Router RAW parity mismatch vs {rtr_ref_tag}: idx_diff={idx_diff}, sc_diff={sc_diff}"
                )
        else:
            if not (idx_exact and sc_exact):
                sc_max = float((sc0.float() - sc1.float()).abs().max().item())
                idx_match = float((idx0 == idx1).float().mean().item())
                if idx_match < 0.999 or sc_max > 0.02:
                    raise RuntimeError(
                        f"V110 Router mismatch vs f32_ref: idx_match={idx_match:.6f}, sc_max={sc_max:.6f}"
                    )

        cand.calls = 0
        cand.fused_calls = 0
        cand.fallback_calls = 0
        cand_v110 = cand
        local_ok = True
        msg = f"arm={eff_arm} Q={q} aic={aic} blocks={len(router_map)} ref={rtr_ref_tag} exact_rtr={int(idx_exact and sc_exact)}"
    except Exception as exc:
        logger.warning("[Rank %s] V110 startup failed (%s); keeping prior OutP+Router", getattr(engine, "rank", 0), exc)
        local_ok = False
        msg = f"err:{type(exc).__name__}:{exc}"

    sync_and = getattr(engine, "_sync_bool_and", None)
    consensus_ok = bool(sync_and(bool(local_ok))) if callable(sync_and) else bool(local_ok)
    if consensus_ok and cand_v110 is not None:
        engine._v18_outp = cand_v110
        _attach_moe_router_consume_hook(engine._v18_moe, cand_v110)
        logger.info("[Rank %s] V110 Fused OutP+Post1+Router ACTIVE (%s)", getattr(engine, "rank", 0), msg)
        return True

    logger.warning("[Rank %s] V110 rejected by dual-rank gate (%s)", getattr(engine, "rank", 0), msg)
    return False
