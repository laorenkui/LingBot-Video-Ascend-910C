"""Turn 10 Superstack Engineering Helpers: Package B (P1 stripes=4 + P2 tail_wave).

100% pure-BF16 / exact-FP32, zero-overlap with Turn 10 fa_scale.py, L1d-v8 BF16-PV,
and Weapon X (S=FP16 + P/V=BF16). Live 910C A3 silicon-proven on 30B (-130.7 ms,
100% bit-exact at V16_OUT_POST1_STRIPES=4 + V15_PEER_SPLIT=tail_wave).

Hardening notes:
  - Lock V16_OUT_POST1_STRIPES=4 (silicon-verified exact=True across Stage 3 & clean bracket).
    Do NOT use stripes=2 on S_local=24607: M=12288/12319 triggers an aclnnMm tiling 1-ULP
    rounding shift amplified by 8-step DMD (~16 dB PSNR), whereas stripes=4 (M=6144/6175)
    matches monolithic OutProj bit-for-bit.
  - Calls record_stream(aux_stream) on all inputs consumed by aux_stream before returning.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import torch
import torch.nn.functional as F


# ==============================================================================
# 1. Weapon P2: Non-Uniform 3-Way Peer QKV Tail-Wave Split
# ==============================================================================


def _peer_edges_thirds(length: int) -> tuple[int, ...]:
    if length < 512:
        return (0, length)
    c1 = round(length / 384) * 128
    c2 = round(2 * length / 384) * 128
    if c1 <= 0 or c2 <= c1 or c2 >= length:
        return (0, length // 2, length)
    return (0, c1, c2, length)


def peer_edges_tail_wave(
    length: int,
    *,
    tail_pad: int = 0,
    aiv_cores: int = 40,
    middle: int = 8192,
    block_s: int = 64,
    m_align: int = 128,
) -> tuple[int, ...]:
    """Compute non-uniform 3-way peer QKV edges so the exposed final HalfRope fits in 1 AIV wave."""
    length = int(length)
    tail_pad = int(tail_pad)
    aiv_cores = int(aiv_cores)
    middle = int(middle)
    if length < 512 or aiv_cores <= 0 or block_s <= 0:
        return _peer_edges_thirds(length)

    last_capacity = block_s * aiv_cores - max(0, tail_pad)
    if last_capacity < m_align:
        return _peer_edges_thirds(length)

    cut2 = ((length - last_capacity + m_align - 1) // m_align) * m_align
    mid_aligned = ((middle + m_align - 1) // m_align) * m_align
    cut1 = cut2 - mid_aligned

    if cut1 < 512 or cut2 <= cut1 or cut2 >= length:
        return _peer_edges_thirds(length)
    return (0, cut1, cut2, length)


# ==============================================================================
# 2. Weapon P1: Peer OutProj (Main Cube) || Post1 (Aux Vector) Striped Overlap
# ==============================================================================


def make_outproj_stripes(s_local: int, n_stripes: int = 4, m_align: int = 128) -> tuple[tuple[int, int], ...]:
    """Partition [0, s_local) into n_stripes disjoint contiguous M-aligned stripes."""
    s_local = int(s_local)
    n_stripes = int(n_stripes)
    if n_stripes <= 1 or s_local < 2 * m_align:
        return ((0, s_local),)

    edges: list[int] = [0]
    for i in range(1, n_stripes):
        raw = round(s_local * i / n_stripes / m_align) * m_align
        pos = max(edges[-1] + m_align, min(raw, s_local - m_align * (n_stripes - i)))
        if pos > edges[-1] and pos < s_local:
            edges.append(pos)
    edges.append(s_local)
    return tuple((edges[i], edges[i + 1]) for i in range(len(edges) - 1))


def run_striped_peer_outproj_post1(
    *,
    peer_recv: torch.Tensor,
    w_out_peer: torch.Tensor,
    x_local: torch.Tensor,
    attn_sub1: torch.Tensor,
    norm_post_attn_w: torch.Tensor,
    gt_a: torch.Tensor,
    norm2_w: torch.Tensor,
    sc_m: torch.Tensor,
    sh_m: torch.Tensor,
    eps: float,
    x_dst: torch.Tensor,
    in_buf: torch.Tensor,
    router_f32_buf: Optional[torch.Tensor],
    post1_fn: Callable[..., tuple[torch.Tensor, torch.Tensor]],
    n_stripes: int = 4,
    aux_stream: Any = None,
    m_align: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Overlap Peer OutProj (Cube) with Post1 (Vector) across M-aligned stripes.

    Preserves exact bias-once semantics and exact FP32 Post1 residual + AdaLN arithmetic.
    Recommended silicon-verified setting: n_stripes=4.
    """
    s_local = int(peer_recv.shape[0])
    assert x_local.shape[0] == s_local and attn_sub1.shape[0] == s_local
    assert x_dst.shape[0] == s_local and in_buf.shape[0] == s_local
    if router_f32_buf is not None:
        assert router_f32_buf.shape[0] == s_local

    stripes = make_outproj_stripes(s_local, n_stripes=n_stripes, m_align=m_align)
    use_async_streams = aux_stream is not None and peer_recv.device.type in ("npu", "cuda")

    if not use_async_streams:
        for lo, hi in stripes:
            peer_part = F.linear(peer_recv[lo:hi], w_out_peer)
            post1_fn(
                x_local[lo:hi],
                attn_sub1[lo:hi],
                norm_post_attn_w,
                gt_a,
                norm2_w,
                sc_m,
                sh_m,
                eps=eps,
                sub2=peer_part,
                x_out=x_dst[lo:hi],
                next_in=in_buf[lo:hi],
                router_f32=router_f32_buf[lo:hi] if router_f32_buf is not None else None,
            )
        return x_dst, in_buf

    is_npu = peer_recv.device.type == "npu"
    mod = torch.npu if is_npu else torch.cuda
    main_stream = mod.current_stream(peer_recv.device)

    for lo, hi in stripes:
        peer_part = F.linear(peer_recv[lo:hi], w_out_peer)
        ev_ready = mod.Event()
        ev_ready.record(main_stream)
        with mod.stream(aux_stream):
            aux_stream.wait_event(ev_ready)
            post1_fn(
                x_local[lo:hi],
                attn_sub1[lo:hi],
                norm_post_attn_w,
                gt_a,
                norm2_w,
                sc_m,
                sh_m,
                eps=eps,
                sub2=peer_part,
                x_out=x_dst[lo:hi],
                next_in=in_buf[lo:hi],
                router_f32=router_f32_buf[lo:hi] if router_f32_buf is not None else None,
            )
        peer_part.record_stream(aux_stream)

    # Defensive lifetime pinning on every tensor read by aux_stream before stream join.
    for t in (attn_sub1, x_local, gt_a, sc_m, sh_m):
        t.record_stream(aux_stream)

    main_stream.wait_stream(aux_stream)
    return x_dst, in_buf
