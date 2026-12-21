"""Drop-in W19 30B Engine Bridge for v18_catlass_moe (Pure-BF16 CATLASS GMM1+SwiGLU + GMM2).

Silicon-verified (CANN 9.3.0-beta.2, 20-AIC):
  - 1-MB (M=196852): 8.320 ms -> 7.576 ms (-0.744 ms/L = -286 ms isolated)
  - W19  (M=98426) : 4.321 ms -> 3.918 ms (-0.806 ms/L = -309 ms isolated; est. -450 to -650 ms on real 30B!)
  - Parity vs stock: cos = 0.9999917, max_abs = 0.00195, all-zero gl = zero deadlock.
  - Optimal flags  : G=1, uc_x=False, uc_act=False, uc_dn=False (optional uc_dn=True A/B).
  - Dynamic 20/24 AIC: workspace = cores * 524,288 bytes (10 MiB @ 20 AIC, 12 MiB @ 24 AIC).

How to integrate into `distributed_tp2_engine.py` W19 block (lines ~3050-3189):
  1. At engine init / load():
       from v18_catlass_moe_w19_bridge import V18CatlassMoeContext
       self._v18_moe = V18CatlassMoeContext.create(self.device, so_path=..., aic_cores=cores)
       self._v18_moe.ensure_model_weights_nz(self.transformer)
  2. In W19 MoE forward (replacing lines 3101-3188 when `self._v18_moe is not None`):
       out_a, rs_buf, sh_local = self._v18_moe.run_w19_layer(
           blk=blk, ffn_in_local=ffn_in_local, router_f32_buf=router_f32_buf,
           peer_in_buf=peer_in_buf, idx_peer_buf=idx_peer_buf, sc_peer_buf=sc_peer_buf,
           rs_buf=rs_buf, act_ep_all=act_ep_all,
           ridx_c_a=ridx_c_a, probs_m_a=probs_m_a, ridx_c_b=ridx_c_b, probs_m_b=probs_m_b,
           splits_m=splits_m, e_lo_m=e_lo_m, tp_group=tp_group,
           ops9=ops9, sp_ctx=sp_ctx, s_aux_m=s_aux_m, _evs=_evs,
           shared_mode="post_g2a",  # or "mid" for baseline schedule parity!
       )
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_npu


def _detect_aic_cores(explicit: int = 0) -> int:
    if explicit in (20, 24):
        return explicit
    for k in ("V18_MOE_AIC_CORES", "T15_AIC_CORES", "T14_AIC_CORES", "T13_AIC_CORES", "T12_AIC_CORES"):
        v = os.environ.get(k, "")
        if v.isdigit() and int(v) in (20, 24):
            return int(v)
    try:
        props = torch.npu.get_device_properties(torch.npu.current_device())
        for attr, factor in (("cube_core_num", 1), ("ai_core_num", 1), ("vector_core_num", 2)):
            v = getattr(props, attr, 0)
            if isinstance(v, int) and v in (20 * factor, 24 * factor):
                return v // factor
    except Exception:
        pass
    return 20


def _exchange_2die(
    src: torch.Tensor,
    dst: torch.Tensor,
    *,
    rank: int,
    tp_group,
    splits,
    use_p2p: bool,
):
    """Bidirectional 2-die exchange: P2P (batch_isend_irecv, +65..109ms silicon win) or A2A."""
    if use_p2p:
        peer = 1 - int(rank)
        tx = dist.P2POp(dist.isend, src, peer, group=tp_group)
        rx = dist.P2POp(dist.irecv, dst, peer, group=tp_group)
        return dist.batch_isend_irecv([tx, rx] if int(rank) == 0 else [rx, tx])
    return [
        dist.all_to_all_single(
            dst, src,
            output_split_sizes=splits, input_split_sizes=splits,
            group=tp_group, async_op=True,
        )
    ]


def _wait_works(works) -> None:
    for w in works:
        w.wait()


class V18CatlassMoeContext:
    """Zero-allocation runtime state for v18_catlass_moe inside DualDieLingBotEngine."""

    def __init__(self, device: torch.device, aic_cores: int, uc_dn: bool = False):
        self.device = device
        self.aic_cores = int(aic_cores)
        self.uc_dn = bool(uc_dn)
        ws_bytes = int(torch.ops.v18_catlass_moe.workspace_bytes(self.aic_cores))
        self.ws = torch.empty((ws_bytes,), device=device, dtype=torch.uint8)
        self._dn_all: Optional[torch.Tensor] = None
        # Lazy 1-MB ep_one_p2p_gatherfirst buffers (allocated only on first 1-MB call)
        self._one_n: int = 0
        self._one_x2n: Optional[torch.Tensor] = None
        self._one_idx2n: Optional[torch.Tensor] = None
        self._one_exp2n: Optional[torch.Tensor] = None
        self._one_rev2n: Optional[torch.Tensor] = None
        self._one_counts: Optional[torch.Tensor] = None
        self._one_scratch: Optional[torch.Tensor] = None
        self._one_out_peer: Optional[torch.Tensor] = None
        self._one_out_local: Optional[torch.Tensor] = None

    @classmethod
    def create(
        cls,
        device: torch.device,
        so_path: str | Path,
        *,
        aic_cores: int = 0,
        uc_dn: bool = False,
    ) -> "V18CatlassMoeContext":
        npu_lib = Path(torch_npu.__file__).resolve().parent / "lib" / "libtorch_npu.so"
        if npu_lib.is_file():
            ctypes.CDLL(str(npu_lib), mode=ctypes.RTLD_GLOBAL)
        if not hasattr(torch.ops.v18_catlass_moe, "workspace_bytes"):
            torch.ops.load_library(str(so_path))
        cores = _detect_aic_cores(aic_cores)
        return cls(device=device, aic_cores=cores, uc_dn=uc_dn)

    def ensure_model_weights_nz(self, transformer: torch.nn.Module) -> int:
        """Ensure every MoE block's _ascend_w13_t [64,2048,1536] and _ascend_w2_t [64,768,2048] are FRACTAL_NZ (29)."""
        # NOTE: torch_npu 2.10 allow_internal_format is write-only; always reset explicitly to False!
        torch_npu.npu.config.allow_internal_format = True
        converted = 0
        try:
            for blk in getattr(transformer, "blocks", []):
                ffn = getattr(blk, "ffn", None)
                if ffn is None or not hasattr(ffn, "_ascend_w13_t") or not hasattr(ffn, "_ascend_w2_t"):
                    continue
                for attr, shape in (("_ascend_w13_t", (64, 2048, 1536)), ("_ascend_w2_t", (64, 768, 2048))):
                    w = getattr(ffn, attr)
                    assert tuple(w.shape) == shape and w.dtype == torch.bfloat16, (
                        f"{attr} expected BF16 {shape}, got {w.dtype} {tuple(w.shape)}"
                    )
                    if torch_npu.get_npu_format(w) != 29:
                        setattr(ffn, attr, torch_npu.npu_format_cast(w.contiguous(), 29))
                        converted += 1
        finally:
            torch_npu.npu.config.allow_internal_format = False
        return converted

    def _get_dn_all(self, n_total_tok: int) -> torch.Tensor:
        if self._dn_all is None or self._dn_all.shape[0] < n_total_tok:
            self._dn_all = torch.empty((n_total_tok, 2048), device=self.device, dtype=torch.bfloat16)
            # Zero row 0 to prevent 0 * NaN if any expert batch has zero active rows (clamped reverse=0).
            self._dn_all[0].zero_()
            half_off = n_total_tok // 2
            if 0 < half_off < n_total_tok:
                self._dn_all[half_off].zero_()
        return self._dn_all[:n_total_tok]

    def _get_dn_bufs(self, n_half_tok: int) -> tuple[torch.Tensor, torch.Tensor]:
        dn = self._get_dn_all(2 * n_half_tok)
        return dn[:n_half_tok], dn[n_half_tok : 2 * n_half_tok]

    def get_one_x2n(self, n_tok: int) -> torch.Tensor:
        """Return preallocated [2*N, 2048] BF16 buffer so Post1 can write directly into [:N] (0-copy)."""
        self._ensure_one_bufs(n_tok)
        return self._one_x2n[: 2 * n_tok]

    def _ensure_one_bufs(self, n_tok: int) -> None:
        if self._one_n >= n_tok and self._one_x2n is not None:
            return
        self._one_n = int(n_tok)
        two_n = 2 * self._one_n
        self._one_x2n = torch.empty((two_n, 2048), device=self.device, dtype=torch.bfloat16)
        self._one_idx2n = torch.empty((two_n, 8), device=self.device, dtype=torch.int32)
        self._one_exp2n = torch.empty((8 * two_n, 2048), device=self.device, dtype=torch.bfloat16)
        self._one_rev2n = torch.empty((two_n, 8), device=self.device, dtype=torch.int32)
        self._one_counts = torch.empty((64,), device=self.device, dtype=torch.int64)
        self._one_scratch = torch.empty((48, 64), device=self.device, dtype=torch.int32)
        self._one_out_peer = torch.empty((self._one_n, 2048), device=self.device, dtype=torch.bfloat16)
        self._one_out_local = torch.empty((self._one_n, 2048), device=self.device, dtype=torch.bfloat16)

    def gmm1_swiglu(self, exp_x: torch.Tensor, w13_nz: torch.Tensor, gl: torch.Tensor, act_out: torch.Tensor) -> None:
        torch.ops.v18_catlass_moe.gmm1_swiglu(
            exp_x, w13_nz, gl, self.ws, act_out,
            0, int(gl.numel()), self.aic_cores, False, False, False,
        )

    def gmm2(self, act_in: torch.Tensor, w2_nz: torch.Tensor, gl: torch.Tensor, dn_out: torch.Tensor) -> None:
        torch.ops.v18_catlass_moe.gmm2(
            act_in, w2_nz, gl, dn_out,
            0, int(gl.numel()), self.aic_cores, False, False, self.uc_dn,
        )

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
        ridx_c_a: torch.Tensor,
        probs_m_a: torch.Tensor,
        ridx_c_b: torch.Tensor,
        probs_m_b: torch.Tensor,
        splits_m,
        e_lo_m: int,
        tp_group,
        ops9,
        sp_ctx: dict,
        s_aux_m,
        _evs=None,
        shared_mode: str = "post_g2a",
        use_p2p: bool = False,
        rank: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Drop-in replacement for W19 B-first MoE block using fused v18_catlass_moe.

        shared_mode options:
          - 'post_g2a' (recommended): Router solo (zero Cube collision!) -> gating+init_a || sh_gu+sh_swiglu ->
            G1_a+SwiGLU -> G1_b+SwiGLU -> G2_b -> G2_a -> (Unpermute_a + A2A_out || sh_dn on idle Cube!).
          - 'mid': Mirrors original mid schedule (sh_gu early, sh_dn between G1_b and G2_b).
        use_p2p:
          - True switches all 4 exchanges to batch_isend_irecv P2P (+65ms silicon win on 2-die!).
        """
        r_id = (0 if int(e_lo_m) == 0 else 1) if rank is None else int(rank)
        if getattr(ops9, 'post', None) is not None or getattr(ops9, 'peer', None) is not None:
            raise RuntimeError('run_w19_layer does not support ops9.post or ops9.peer')
        n_half_tok = int(ffn_in_local.shape[0]) * 8
        act_a_buf = act_ep_all[:n_half_tok]
        act_b_buf = act_ep_all[n_half_tok : 2 * n_half_tok]
        dn_a_buf, dn_b_buf = self._get_dn_bufs(n_half_tok)
        cur_s_m = torch.npu.current_stream()
        rtr = blk.ffn.router
        w13 = blk.ffn._ascend_w13_t
        w2 = blk.ffn._ascend_w2_t

        # 0. Start input exchange immediately on HCCL stream
        work_in = _exchange_2die(
            ffn_in_local, peer_in_buf, rank=r_id, tp_group=tp_group, splits=splits_m, use_p2p=use_p2p
        )

        # 1. Exact FP32 Router linear on main stream
        ev_rtr = torch.npu.Event()
        if shared_mode == "mid":
            ev_rtr.record()
        with torch.amp.autocast(device_type="npu", enabled=False):
            r_in_f32 = router_f32_buf if router_f32_buf is not None else ffn_in_local.float()
            r_logits = F.linear(r_in_f32, rtr.weight.float())
        if shared_mode != "mid":
            # Record AFTER Router so sh_gu never collides with FP32 Router on Cube!
            ev_rtr.record()

        pool_a, pool_b = sp_ctx["route_pool"]
        with torch.npu.stream(s_aux_m):
            s_aux_m.wait_event(ev_rtr)
            sh_gu = F.linear(ffn_in_local, blk.ffn.shared_experts._ascend_w_gu)
            sh_act = torch_npu.npu_swiglu(sh_gu, dim=-1)
            del sh_gu
        ffn_in_local.record_stream(s_aux_m)

        idx_a, sc_a = ops9.prepare(r_logits, blk.ffn, sp_ctx)
        del r_logits
        work_idx = _exchange_2die(
            idx_a, idx_peer_buf, rank=r_id, tp_group=tp_group, splits=splits_m, use_p2p=use_p2p
        )
        work_sc = _exchange_2die(
            sc_a, sc_peer_buf, rank=r_id, tp_group=tp_group, splits=splits_m, use_p2p=use_p2p
        )
        if _evs is not None:
            _evs[5].record()

        # 2. Route local half A -> Fused CATLASS GMM1+SwiGLU(A) (ZERO gu_a, ZERO cross-stream swiglu wait!)
        exp_xa, ridx_a, gl_a = ops9.route(ffn_in_local, idx_a, e_lo_m, pool_a)
        ev_a_init = torch.npu.Event()
        ev_a_init.record()
        self.gmm1_swiglu(exp_xa, w13, gl_a, act_a_buf)

        # Concurrently on s_aux: route peer half B + prepare metadata masks for A and B
        with torch.npu.stream(s_aux_m):
            _wait_works(work_in)
            _wait_works(work_idx)
            exp_xb, ridx_b, gl_b = ops9.route(peer_in_buf, idx_peer_buf, e_lo_m, pool_b)
            ev_b_ready = torch.npu.Event()
            ev_b_ready.record()
            s_aux_m.wait_event(ev_a_init)
            rc_a, pm_a = ops9.metadata(ridx_a, idx_a, sc_a, e_lo_m, ridx_c_a, probs_m_a)
            ev_meta_a = torch.npu.Event()
            ev_meta_a.record()
            _wait_works(work_sc)
            rc_b, pm_b = ops9.metadata(ridx_b, idx_peer_buf, sc_peer_buf, e_lo_m, ridx_c_b, probs_m_b)

        # 3. Fused CATLASS GMM1+SwiGLU(B) -> immediate CATLASS GMM2(B) (ZERO SwiGLU bubble!)
        cur_s_m.wait_event(ev_b_ready)
        self.gmm1_swiglu(exp_xb, w13, gl_b, act_b_buf)
        _v20_defer_sh_dn = bool(sp_ctx.get('_v20_defer_sh_dn', False))  # [V20_SHDN_POST2_V18_BRIDGE]
        if shared_mode == "mid" and not _v20_defer_sh_dn:
            sh_local = F.linear(sh_act, blk.ffn.shared_experts._ascend_w_dn)
            sh_act.record_stream(cur_s_m)
            del sh_act
        self.gmm2(act_b_buf, w2, gl_b, dn_b_buf)
        ev_dnb = torch.npu.Event()
        ev_dnb.record()

        # Launch peer Unpermute(B) + return exchange on s_aux overlapped with GMM2(A)
        with torch.npu.stream(s_aux_m):
            s_aux_m.wait_event(ev_dnb)
            out_b = ops9.peer_out(dn_b_buf, rc_b, pm_b, idx_peer_buf, e_lo_m)
            work_out = _exchange_2die(
                out_b, rs_buf, rank=r_id, tp_group=tp_group, splits=splits_m, use_p2p=use_p2p
            )

        # 4. CATLASS GMM2(A)
        self.gmm2(act_a_buf, w2, gl_a, dn_a_buf)
        if shared_mode != "mid" and not _v20_defer_sh_dn:
            # Hide sh_dn (0.50 ms Cube) completely inside Unpermute_a (0.90 ms AIV) + Post2 (0.59 ms AIV)!
            ev_g2a = torch.npu.Event()
            ev_g2a.record()
            with torch.npu.stream(s_aux_m):
                s_aux_m.wait_event(ev_g2a)
                sh_local = F.linear(sh_act, blk.ffn.shared_experts._ascend_w_dn)
                sh_local.record_stream(cur_s_m)
                del sh_act
        elif _v20_defer_sh_dn:
            sh_act.record_stream(cur_s_m)
            sh_local = sh_act
            sp_ctx['_v20_sh_act_deferred'] = True

        cur_s_m.wait_event(ev_meta_a)
        out_a = torch_npu.npu_moe_token_unpermute(dn_a_buf, rc_a, probs=pm_a, padded_mode=False)
        if _evs is not None:
            _evs[6].record()
        _wait_works(work_out)
        cur_s_m.wait_stream(s_aux_m)
        if _evs is not None:
            _evs[7].record()
        return out_a, rs_buf, sh_local

    def run_one_p2p_gatherfirst_layer(
        self,
        *,
        blk,
        ffn_in_local: torch.Tensor,
        router_f32_buf: Optional[torch.Tensor],
        sc_peer_buf: torch.Tensor,
        rs_buf: torch.Tensor,
        act_ep_all: torch.Tensor,
        e_lo_m: int,
        tp_group,
        ops9,
        sp_ctx: dict,
        s_aux_m,
        _evs=None,
        rank: Optional[int] = None,
        use_p2p: bool = True,
        splits_m=None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Weapon #5B: 1-MB v18_catlass_moe (7.576 ms) + ep_one_p2p_gatherfirst (+109.2 ms)!

        Architecture:
          1. P2P exchange X[:N] -> X[N:] immediately (zero-copy if ffn_in_local IS x2n[:N]).
          2. FP32 Router solo on main -> ev_rtr -> s_aux runs ALL Shared MLP (sh_gu + swiglu + sh_dn)
             during main's 2ms idle Cube window (gating + P2P wait + merged 2N routing)!
          3. Single 1-MB merged route (t14_ep_routing) -> single 1-MB v18_catlass_moe.gmm1_swiglu (4.987ms)
             -> single 1-MB v18_catlass_moe.gmm2 (2.589ms)! Zero metadata kernel, zero 2-MB split!
          4. gather8(peer) -> async P2P return -> overlapped gather8(self) -> wait(P2P) + wait(s_aux).
        Odd-N safety: sc_a [N,8] and sc_peer_buf [N,8] stay separate 32B-aligned tensors;
                      rev_2n[N:] has 32B row stride (8*int32), always 32B aligned for any N.
        """
        n_tok = int(ffn_in_local.shape[0])
        r_id = (0 if int(e_lo_m) == 0 else 1) if rank is None else int(rank)
        self._ensure_one_bufs(n_tok)

        x2n = self._one_x2n[: 2 * n_tok]
        idx2n = self._one_idx2n[: 2 * n_tok]
        exp2n = self._one_exp2n[: 16 * n_tok]
        rev2n = self._one_rev2n[: 2 * n_tok]
        counts = self._one_counts
        scratch = self._one_scratch
        out_peer = self._one_out_peer[:n_tok]
        out_local = self._one_out_local[:n_tok]
        act2n = act_ep_all[: 16 * n_tok]
        dn2n = self._get_dn_all(16 * n_tok)

        if ffn_in_local.data_ptr() != x2n[:n_tok].data_ptr():
            x2n[:n_tok].copy_(ffn_in_local)
        x_local = x2n[:n_tok]
        x_peer = x2n[n_tok : 2 * n_tok]

        cur_s_m = torch.npu.current_stream()
        rtr = blk.ffn.router
        w13 = blk.ffn._ascend_w13_t
        w2 = blk.ffn._ascend_w2_t

        # 0. Start P2P exchange of X immediately
        work_x = _exchange_2die(
            x_local, x_peer, rank=r_id, tp_group=tp_group, splits=splits_m, use_p2p=use_p2p
        )

        # 1. Exact FP32 Router on main stream (solo Cube, zero contention)
        with torch.amp.autocast(device_type="npu", enabled=False):
            r_in_f32 = router_f32_buf if router_f32_buf is not None else x_local.float()
            r_logits = F.linear(r_in_f32, rtr.weight.float())
        ev_rtr = torch.npu.Event()
        ev_rtr.record()

        # 2. Hide ENTIRE Shared MLP (sh_gu + swiglu + sh_dn = 1.15ms) on s_aux inside main's 2ms idle Cube window!
        with torch.npu.stream(s_aux_m):
            s_aux_m.wait_event(ev_rtr)
            sh_gu = F.linear(x_local, blk.ffn.shared_experts._ascend_w_gu)
            sh_act = torch_npu.npu_swiglu(sh_gu, dim=-1)
            del sh_gu
            if bool(sp_ctx.get('_v20_defer_sh_dn', False)):
                sh_local = sh_act
                sp_ctx['_v20_sh_act_deferred'] = True
            else:
                sh_local = F.linear(sh_act, blk.ffn.shared_experts._ascend_w_dn)
                del sh_act
            sh_local.record_stream(cur_s_m)
        x_local.record_stream(s_aux_m)

        # 3. Gating + P2P exchange of idx (into idx2n[N:]) & probs (into 32B-aligned sc_peer_buf)
        idx_a, sc_a = ops9.prepare(r_logits, blk.ffn, sp_ctx)
        del r_logits
        idx2n[:n_tok].copy_(idx_a)
        work_idx = _exchange_2die(
            idx2n[:n_tok], idx2n[n_tok : 2 * n_tok], rank=r_id, tp_group=tp_group, splits=splits_m, use_p2p=use_p2p
        )
        work_sc = _exchange_2die(
            sc_a, sc_peer_buf, rank=r_id, tp_group=tp_group, splits=splits_m, use_p2p=use_p2p
        )
        if _evs is not None:
            _evs[5].record()

        # 4. Wait peer X & idx -> ONE single 1-MB merged routing over all 2*N tokens
        _wait_works(work_x)
        _wait_works(work_idx)
        if hasattr(torch.ops.t14_ep_routing, "run"):
            torch.ops.t14_ep_routing.run(x2n, idx2n, exp2n, rev2n, counts, scratch, int(e_lo_m))
        else:
            # Fallback to t9/routing op with identical signature
            torch.ops.lingbot_routing.run(x2n, idx2n, exp2n, rev2n, counts, scratch, int(e_lo_m))

        # 5. ONE single 1-MB CATLASS GMM1+SwiGLU (4.987ms) -> ONE single 1-MB CATLASS GMM2 (2.589ms)!
        self.gmm1_swiglu(exp2n, w13, counts, act2n)
        self.gmm2(act2n, w2, counts, dn2n)

        # 6. gatherfirst: unpermute peer half first -> launch async P2P return -> overlap self unpermute!
        _wait_works(work_sc)
        if not hasattr(torch.ops.t14_ep_gather8, "run"):
            raise RuntimeError("run_one_p2p_gatherfirst_layer requires t14_ep_gather8.so loaded!")
        torch.ops.t14_ep_gather8.run(dn2n, rev2n[n_tok : 2 * n_tok], sc_peer_buf, out_peer)
        work_out = _exchange_2die(
            out_peer, rs_buf, rank=r_id, tp_group=tp_group, splits=splits_m, use_p2p=use_p2p
        )
        torch.ops.t14_ep_gather8.run(dn2n, rev2n[:n_tok], sc_a, out_local)
        if _evs is not None:
            _evs[6].record()
        _wait_works(work_out)
        cur_s_m.wait_stream(s_aux_m)
        if _evs is not None:
            _evs[7].record()
        return out_local, rs_buf, sh_local
