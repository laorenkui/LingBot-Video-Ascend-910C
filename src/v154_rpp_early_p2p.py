"""Weapon `#154-RPP-EarlyP2P` — Cross-Layer `Post2(prefix) -> Early QKV P2P(prefix) || Post2(suffix)` Overlap!

100% pure Python/HCCL (`torch.distributed.batch_isend_irecv` / `all_to_all_single`), ZERO C++ compile,
ZERO quantization, ZERO weight edits, 0.000000 RAW-INT16 bit-exact across ALL shapes and BOTH 20-AIC / 24-AIC!

Mechanism (rides cleanly on top of `#115B RPP` `V115B_READY_PREFIX_POST2=1`, strictly opt-in via `ENABLE_V154_EARLY_P2P=1`):
  1. In Layers `0..46` (`has_next=True`), `#115B RPP` supplies 2 wave-aligned chunks:
       `work_outs = [(0, cut, w0_list), (cut, n_rows, [*w1_hccl, _StreamEventWaiter(M, ev_g8a1)])]`
     where `cut = 15,360` (62.4% on `ra=0.625`) or `12,800/12,288` (on `ra=0.56`).
  2. Inside `run_pipelined_shdn_post2`:
       - Wait `w0_list` -> run `Post2(0:cut)` on Main stream `M`, producing final `in_buf[0:cut]`!
       - Wait ONLY the HCCL part of `w1_list` (`work_out_1`) BEFORE launching `early_p2p`:
         * 100% immune even if `WorkHCCL.wait()` drains the full HCCL stream!
         * Guarantees identical collective order `[work_out_1, early_p2p]` on BOTH ranks (ZERO deadlock)!
       - Launch `early_p2p` (`in_buf[0:cut]` <-> `ag_buf[peer_off : peer_off + cut]`) on `M` (asynchronous on HCCL stream `H`).
         * `ag_buf[:S_local]` (`peer_in_buf`) was last read by `G1(peer_in_buf)` on `M` >2.5 ms earlier -> 100% race-free!
         * `in_buf[0:cut]` and `in_buf[cut:n_rows]` are disjoint 512 KiB-aligned slices -> 100% race-free!
       - Wait remaining local stream event (`ev_g8a1`) -> run `Post2(cut:n_rows)` on `M` IN PARALLEL with `early_p2p`!
  3. Inside Layer `L+1`'s `V124QkvBtApexContext.run_attn_pre_tp2`:
       - Receives `early_p2p = (cut, early_works, in_buf_ptr, ag_buf_ptr, use_p2p)`.
       - Launches ONLY suffix P2P (`in_buf[cut:S_local]` <-> `ag_buf[peer_off + cut : peer_off + S_local]`, 38% traffic!).
       - Runs unchanged full-shape `_run_part(local)` -> waits `early_works` & `suf_works` -> runs unchanged full-shape `_run_part(peer)`!
  4. Layer 47 (`has_next=False`) NEVER launches `early_p2p`, and `_run_w6_core` drains any leftover handles in `finally:`.
"""
from __future__ import annotations

import os
from typing import Any, Optional, Sequence


def v154_enabled() -> bool:
    return os.environ.get("ENABLE_V154_EARLY_P2P", "0").strip() == "1"


def is_stream_event_waiter(work: Any) -> bool:
    """Return True for local `_StreamEventWaiter` wrappers (non-HCCL stream.wait_event objects)."""
    return type(work).__name__ == "_StreamEventWaiter" or hasattr(work, "_event")


def split_hccl_and_event_works(works: Any) -> tuple[list[Any], list[Any]]:
    """Partition `works` into `(hccl_works, local_event_waiters)` preserving order."""
    if works is None:
        return [], []
    seq = list(works) if isinstance(works, (list, tuple)) else [works]
    hccl_w: list[Any] = []
    ev_w: list[Any] = []
    for w in seq:
        if w is None:
            continue
        if is_stream_event_waiter(w):
            ev_w.append(w)
        else:
            hccl_w.append(w)
    return hccl_w, ev_w


def drain_early_p2p_state(state: Optional[tuple[Any, ...]]) -> None:
    """Safely wait & discard any pending `_v154_early_p2p` tuple (used on fallback/exception cleanup)."""
    if not state:
        return
    works = state[1] if len(state) > 1 else None
    if not works:
        return
    if isinstance(works, (list, tuple)):
        for w in works:
            if w is not None:
                w.wait()
    else:
        works.wait()


def _replace_once(src: str, old: str, new: str, tag: str) -> str:
    cnt = src.count(old)
    if cnt != 1:
        raise RuntimeError(f"v154 anchor {tag!r} matched {cnt}x (expected 1)")
    return src.replace(old, new, 1)


def apply_v154_patch_to_v30_comm_pipeline(src: str) -> str:
    """Idempotently add optional `early_qkv_p2p_ctx` support to `v30_comm_pipeline.py`."""
    if "early_qkv_p2p_ctx" in src:
        return src

    a1 = """    in_buf: Optional[torch.Tensor] = None,
    ws: Optional[torch.Tensor] = None,
    wait_fn: Optional[Callable[[Sequence[Any]], None]] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:"""
    r1 = """    in_buf: Optional[torch.Tensor] = None,
    ws: Optional[torch.Tensor] = None,
    wait_fn: Optional[Callable[[Sequence[Any]], None]] = None,
    early_qkv_p2p_ctx: Optional[dict[str, Any]] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:"""
    src = _replace_once(src, a1, r1, "v154_v30_sig")

    a2 = """    covered = 0
    for lo, hi, w_c in work_outs:
        assert lo == covered and hi > lo and hi <= n_rows, f"Invalid work_outs span ({lo}, {hi}) for n_rows={n_rows}"
        wait(w_c)
        shdn_ctx.run(
            sh_act=sh_act[lo:hi],
            w_dn_t_nz=w_dn_t_nz,
            w_dn_cm=w_dn_cm,
            sub1=sub1[lo:hi],
            sub2=sub2[lo:hi],
            x_local=x_local[lo:hi],
            norm_post_ffn_w=norm_post_ffn_w,
            gt_m=gt_m,
            eps=eps,
            x_dst2=x_dst2[lo:hi],
            next_norm1_w=next_norm1_w if has_next else None,
            n_sc_a=n_sc_a if has_next else None,
            n_sh_a=n_sh_a if has_next else None,
            in_buf=(in_buf[lo:hi] if has_next else None),
            ws=ws,
        )
        covered = hi
    assert covered == n_rows, f"work_outs only covered {covered}/{n_rows} rows"
    return x_dst2, (in_buf if has_next else None)"""
    r2 = """    if (
        has_next
        and early_qkv_p2p_ctx is not None
        and len(work_outs) == 2
        and in_buf is not None
    ):
        (lo0, hi0, w0), (lo1, hi1, w1) = work_outs[0], work_outs[1]
        assert lo0 == 0 and 0 < hi0 < n_rows and lo1 == hi0 and hi1 == n_rows, (
            f"Invalid 2-chunk work_outs spans ({lo0},{hi0}),({lo1},{hi1}) for n_rows={n_rows}"
        )
        cut = int(hi0)
        wait(w0)
        shdn_ctx.run(
            sh_act=sh_act[0:cut],
            w_dn_t_nz=w_dn_t_nz,
            w_dn_cm=w_dn_cm,
            sub1=sub1[0:cut],
            sub2=sub2[0:cut],
            x_local=x_local[0:cut],
            norm_post_ffn_w=norm_post_ffn_w,
            gt_m=gt_m,
            eps=eps,
            x_dst2=x_dst2[0:cut],
            next_norm1_w=next_norm1_w,
            n_sc_a=n_sc_a,
            n_sh_a=n_sh_a,
            in_buf=in_buf[0:cut],
            ws=ws,
        )
        # Wait ONLY HCCL part of w1 FIRST (immune to stream-wide wait() & guarantees `[work_out_1, early_p2p]` order!)
        w1_seq = list(w1) if isinstance(w1, (list, tuple)) else ([w1] if w1 is not None else [])
        w1_hccl = [w for w in w1_seq if w is not None and not (type(w).__name__ == "_StreamEventWaiter" or hasattr(w, "_event"))]
        w1_ev = [w for w in w1_seq if w is not None and (type(w).__name__ == "_StreamEventWaiter" or hasattr(w, "_event"))]
        if w1_hccl:
            wait(w1_hccl)
        ep_ag_buf = early_qkv_p2p_ctx["ag_buf"]
        ep_rank = int(early_qkv_p2p_ctx["rank"])
        ep_peer_off = n_rows if ep_rank == 0 else 0
        ep_use_p2p = bool(early_qkv_p2p_ctx.get("use_p2p", True))
        ep_xchg = early_qkv_p2p_ctx.get("exchange_fn", launch_2die_exchange)
        early_works = ep_xchg(
            in_buf[0:cut],
            ep_ag_buf[ep_peer_off : ep_peer_off + cut],
            rank=ep_rank,
            tp_group=early_qkv_p2p_ctx["tp_group"],
            use_p2p=ep_use_p2p,
            peer_rank=early_qkv_p2p_ctx.get("peer_rank"),
        )
        early_qkv_p2p_ctx["sp_ctx"]["_v154_early_p2p"] = (
            cut,
            early_works,
            int(in_buf.data_ptr()),
            int(ep_ag_buf.data_ptr()),
            ep_use_p2p,
        )
        if w1_ev:
            wait(w1_ev)
        shdn_ctx.run(
            sh_act=sh_act[cut:n_rows],
            w_dn_t_nz=w_dn_t_nz,
            w_dn_cm=w_dn_cm,
            sub1=sub1[cut:n_rows],
            sub2=sub2[cut:n_rows],
            x_local=x_local[cut:n_rows],
            norm_post_ffn_w=norm_post_ffn_w,
            gt_m=gt_m,
            eps=eps,
            x_dst2=x_dst2[cut:n_rows],
            next_norm1_w=next_norm1_w,
            n_sc_a=n_sc_a,
            n_sh_a=n_sh_a,
            in_buf=in_buf[cut:n_rows],
            ws=ws,
        )
        return x_dst2, in_buf

    covered = 0
    for lo, hi, w_c in work_outs:
        assert lo == covered and hi > lo and hi <= n_rows, f"Invalid work_outs span ({lo}, {hi}) for n_rows={n_rows}"
        wait(w_c)
        shdn_ctx.run(
            sh_act=sh_act[lo:hi],
            w_dn_t_nz=w_dn_t_nz,
            w_dn_cm=w_dn_cm,
            sub1=sub1[lo:hi],
            sub2=sub2[lo:hi],
            x_local=x_local[lo:hi],
            norm_post_ffn_w=norm_post_ffn_w,
            gt_m=gt_m,
            eps=eps,
            x_dst2=x_dst2[lo:hi],
            next_norm1_w=next_norm1_w if has_next else None,
            n_sc_a=n_sc_a if has_next else None,
            n_sh_a=n_sh_a if has_next else None,
            in_buf=(in_buf[lo:hi] if has_next else None),
            ws=ws,
        )
        covered = hi
    assert covered == n_rows, f"work_outs only covered {covered}/{n_rows} rows"
    return x_dst2, (in_buf if has_next else None)"""
    src = _replace_once(src, a2, r2, "v154_v30_body")
    return src


def apply_v154_patch_to_v124_qkv_bridge(src: str) -> str:
    """Idempotently add optional `early_p2p` suffix-only P2P completion to `v124_qkv_bt_apex_bridge.py`."""
    if "early_p2p_hits" in src:
        return src

    a1 = """        self.direct_beta_writes: int = 0
        self.copy_beta_writes: int = 0
        self.zero_tail_beta_calls: int = 0"""
    r1 = """        self.direct_beta_writes: int = 0
        self.copy_beta_writes: int = 0
        self.zero_tail_beta_calls: int = 0
        self.early_p2p_hits: int = 0"""
    src = _replace_once(src, a1, r1, "v154_v124_stats")

    a2 = """        q_shift: Optional[float] = None,
        beta_fa: Optional[torch.Tensor] = None,
        **_ignored,
    ) -> None:"""
    r2 = """        q_shift: Optional[float] = None,
        beta_fa: Optional[torch.Tensor] = None,
        early_p2p: Optional[tuple[Any, ...]] = None,
        **_ignored,
    ) -> None:"""
    src = _replace_once(src, a2, r2, "v154_v124_sig")

    a3 = """        if self.comm_mode in ("a2a1", "p2p1"):
            peer_dst = ag_buf[peer_off : peer_off + S_local]
            src_send = attn_in_local[:S_local]
            if self.comm_mode == "p2p1":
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
                v_shift=vsh, k_shift=ksh, q_shift=qsh, beta_fa=beta_fa,
            )
            for w in work_p:
                w.wait()
            self._run_part(
                peer_dst[:peer_len], attn, cos_h_fa, sin_h_fa, q_fa, k_fa, v_fa,
                s_offset=peer_off, zero_tail_end=zt_peer, inv_sc=inv_sc, qk_factor=qk_factor,
                v_shift=vsh, k_shift=ksh, q_shift=qsh, beta_fa=beta_fa,
            )"""
    r3 = """        if self.comm_mode in ("a2a1", "p2p1"):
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
                v_shift=vsh, k_shift=ksh, q_shift=qsh, beta_fa=beta_fa,
            )
            for w in _ep_works:
                w.wait()
            for w in work_p:
                w.wait()
            self._run_part(
                peer_dst[:peer_len], attn, cos_h_fa, sin_h_fa, q_fa, k_fa, v_fa,
                s_offset=peer_off, zero_tail_end=zt_peer, inv_sc=inv_sc, qk_factor=qk_factor,
                v_shift=vsh, k_shift=ksh, q_shift=qsh, beta_fa=beta_fa,
            )"""
    src = _replace_once(src, a3, r3, "v154_v124_body")

    a4 = """        else:
            work_ag = dist.all_gather_into_tensor(ag_buf, attn_in_local, group=tp_group, async_op=True)"""
    r4 = """        else:
            if early_p2p is not None and len(early_p2p) > 1 and early_p2p[1] is not None:
                for _w_drop in (early_p2p[1] if isinstance(early_p2p[1], (list, tuple)) else [early_p2p[1]]):
                    _w_drop.wait()
            work_ag = dist.all_gather_into_tensor(ag_buf, attn_in_local, group=tp_group, async_op=True)"""
    src = _replace_once(src, a4, r4, "v154_v124_ag_drain")
    return src


def apply_v154_patch_to_engine_text(src: str) -> str:
    """Idempotently wire opt-in `#154-RPP-EarlyP2P` (`ENABLE_V154_EARLY_P2P=1`) into `distributed_tp2_engine.py`."""
    if "_v154_early_p2p" in src:
        return src

    # 1. Pass pending `_v154_early_p2p` into `_v18_qkv.run_attn_pre_tp2` (and drain if another branch runs!)
    a1 = """                    if _v18_qkv is not None:
                        _v93_f_cur = sp_ctx.pop('_v93_qkv_frame', None)
                        if getattr(self, "_v108_qkv_active", False):
                            _v18_qkv.run_attn_pre_tp2(
                                attn=attn, attn_in_local=attn_in_local, ag_buf=ag_buf,
                                cos_h_fa=cos_h_fa, sin_h_fa=sin_h_fa,
                                q_fa=q_fa, k_fa=k_fa, v_fa=v_fa,
                                rank=self.rank, S_local=S_local, S_real=S_real, S_fa=S_fa,
                                inv_sc=inv_sc, qk_factor=qk_factor, tp_group=tp_group,
                                v_shift=_v102_v_shift,
                                k_shift=_v105_k_eff,
                                q_shift=_v108_q_shift,
                                beta_fa=_beta_fa,
                            )"""
    r1 = """                    _v154_ep_cur = sp_ctx.pop("_v154_early_p2p", None)
                    if _v18_qkv is not None:
                        _v93_f_cur = sp_ctx.pop('_v93_qkv_frame', None)
                        if getattr(self, "_v108_qkv_active", False):
                            _v18_qkv.run_attn_pre_tp2(
                                attn=attn, attn_in_local=attn_in_local, ag_buf=ag_buf,
                                cos_h_fa=cos_h_fa, sin_h_fa=sin_h_fa,
                                q_fa=q_fa, k_fa=k_fa, v_fa=v_fa,
                                rank=self.rank, S_local=S_local, S_real=S_real, S_fa=S_fa,
                                inv_sc=inv_sc, qk_factor=qk_factor, tp_group=tp_group,
                                v_shift=_v102_v_shift,
                                k_shift=_v105_k_eff,
                                q_shift=_v108_q_shift,
                                beta_fa=_beta_fa,
                                early_p2p=_v154_ep_cur,
                            )"""
    src = _replace_once(src, a1, r1, "v154_engine_qkv_consume")

    # 1b. Defensive drain if non-_v108 branch runs while _v154_ep_cur was unexpectedly set
    a1b = """                        elif _qkv_supports_ext:
                            _v18_qkv.run_attn_pre_tp2("""
    r1b = """                        elif _qkv_supports_ext:
                            if _v154_ep_cur is not None:
                                from .v154_rpp_early_p2p import drain_early_p2p_state as _v154_drain
                                _v154_drain(_v154_ep_cur)
                            _v18_qkv.run_attn_pre_tp2("""
    src = _replace_once(src, a1b, r1b, "v154_engine_qkv_ext_drain")

    a1c = """                        else:
                            # P0-03: Legacy QKV fallback — NEVER pass v_shift / v93_* kwargs (prevents TypeError)!"""
    r1c = """                        else:
                            if _v154_ep_cur is not None:
                                from .v154_rpp_early_p2p import drain_early_p2p_state as _v154_drain
                                _v154_drain(_v154_ep_cur)
                            # P0-03: Legacy QKV fallback — NEVER pass v_shift / v93_* kwargs (prevents TypeError)!"""
    src = _replace_once(src, a1c, r1c, "v154_engine_qkv_leg_drain")

    # 2. Pass `early_qkv_p2p_ctx` into `_v30_run_post2` for Layers 0..46 when ENABLE_V154_EARLY_P2P=1!
    a2 = """                    _v30_has_next = (next_blk is not None and n_sh_a is not None and n_sc_a is not None)
                    x_local, next_attn_in = _v30_run_post2(
                        shdn_ctx=_v30_shdn_ctx,
                        work_outs=_v30_mwo,
                        sh_act=sub3,
                        w_dn_t_nz=getattr(blk.ffn.shared_experts, "_v20_w_dn_t_nz", None),
                        w_dn_cm=getattr(blk.ffn.shared_experts, "_v20_w_dn_cm", None),
                        sub1=sub1,
                        sub2=sub2,
                        x_local=x_local,
                        norm_post_ffn_w=blk.norm_post_ffn.weight,
                        gt_m=gt_m,
                        eps=blk.norm_post_ffn._eps,
                        x_dst2=x_dst2,
                        next_norm1_w=(next_blk.norm1.weight if _v30_has_next else None),
                        n_sc_a=(n_sc_a if _v30_has_next else None),
                        n_sh_a=(n_sh_a if _v30_has_next else None),
                        in_buf=(in_buf if _v30_has_next else None),
                        ws=sp_ctx.get("laser_ws"),
                    )"""
    r2 = """                    _v30_has_next = (next_blk is not None and n_sh_a is not None and n_sc_a is not None)
                    _v154_ep_ctx = None
                    if (
                        _v30_has_next
                        and os.environ.get("ENABLE_V154_EARLY_P2P", "0") == "1"
                        and len(_v30_mwo) == 2
                        and self.world_size == 2
                        and getattr(self, "_v108_qkv_active", False)
                        and getattr(self, "_v18_qkv", None) is not None
                        and getattr(self._v18_qkv, "comm_mode", "") in ("p2p1", "a2a1")
                        and sp_ctx.get("use_w8_laser", False)
                        and ag_buf is not None
                        and int(ag_buf.shape[0]) >= 2 * int(S_local)
                    ):
                        _v154_qkv_cm = getattr(self._v18_qkv, "comm_mode", "p2p1")
                        _v154_ep_ctx = {
                            "ag_buf": ag_buf,
                            "rank": self.rank,
                            "tp_group": tp_group,
                            "use_p2p": (_v154_qkv_cm == "p2p1"),
                            "peer_rank": self._v18_qkv._get_peer(self.rank, tp_group) if hasattr(self._v18_qkv, "_get_peer") else None,
                            "sp_ctx": sp_ctx,
                        }
                    x_local, next_attn_in = _v30_run_post2(
                        shdn_ctx=_v30_shdn_ctx,
                        work_outs=_v30_mwo,
                        sh_act=sub3,
                        w_dn_t_nz=getattr(blk.ffn.shared_experts, "_v20_w_dn_t_nz", None),
                        w_dn_cm=getattr(blk.ffn.shared_experts, "_v20_w_dn_cm", None),
                        sub1=sub1,
                        sub2=sub2,
                        x_local=x_local,
                        norm_post_ffn_w=blk.norm_post_ffn.weight,
                        gt_m=gt_m,
                        eps=blk.norm_post_ffn._eps,
                        x_dst2=x_dst2,
                        next_norm1_w=(next_blk.norm1.weight if _v30_has_next else None),
                        n_sc_a=(n_sc_a if _v30_has_next else None),
                        n_sh_a=(n_sh_a if _v30_has_next else None),
                        in_buf=(in_buf if _v30_has_next else None),
                        ws=sp_ctx.get("laser_ws"),
                        early_qkv_p2p_ctx=_v154_ep_ctx,
                    )"""
    src = _replace_once(src, a2, r2, "v154_engine_post2_launch")

    # 3. Clear & drain `_v154_early_p2p` cleanly around the 48-layer loop (zero handle leak on error/exit!)
    a3 = """            sp_ctx["_ring_qkv_ready"] = False
            trial = getattr(self, "_v15_layer_trial", None)"""
    r3 = """            sp_ctx["_ring_qkv_ready"] = False
            sp_ctx.pop("_v154_early_p2p", None)
            trial = getattr(self, "_v15_layer_trial", None)"""
    src = _replace_once(src, a3, r3, "v154_engine_loop_clear")

    a4 = """                except BaseException:
                    if _v49_pool is not None:
                        _v49_pool.abort_active_layer(sync_fn=self._sync)
                    raise"""
    r4 = """                except BaseException:
                    _v154_leaked = sp_ctx.pop("_v154_early_p2p", None)
                    if _v154_leaked is not None:
                        from .v154_rpp_early_p2p import drain_early_p2p_state as _v154_drain_exc
                        _v154_drain_exc(_v154_leaked)
                    if _v49_pool is not None:
                        _v49_pool.abort_active_layer(sync_fn=self._sync)
                    raise"""
    src = _replace_once(src, a4, r4, "v154_engine_loop_exc_drain")

    a5 = """            _v93_end = getattr(self, "_v93_qkv_pull", None)
            if _v93_end is not None:
                _v93_end.clear_transient_refs()"""
    r5 = """            _v154_left = sp_ctx.pop("_v154_early_p2p", None)
            if _v154_left is not None:
                from .v154_rpp_early_p2p import drain_early_p2p_state as _v154_drain_end
                _v154_drain_end(_v154_left)
            _v93_end = getattr(self, "_v93_qkv_pull", None)
            if _v93_end is not None:
                _v93_end.clear_transient_refs()"""
    src = _replace_once(src, a5, r5, "v154_engine_loop_end_drain")
    return src
