"""Ring-SP2 (16-Head Sequence Parallelism, World Size 2) Attention Engine Module.

1-to-1 aligned with Astra Turn 13 (`v15_turn13`) `torch.ops.t13_ring_sp2.stateful` ABI:
  - 128-aligned sequence length (`S_ring_fa = 24,704` for `S_real = 49,213`: `pad_my=97/98`,
    max pad across ALL `S_real >= 1` is `128 <= 255`, zero `pad=256` risk!).
  - Exact state layouts:
      `o_state`: `[S_ring_fa, H * 128]` FP32 (193.0 MiB at 24,704)
      `m_state`: `[H, S_ring_fa]` FP16 (0.754 MiB)
      `l_state`: `[H, S_ring_fa]` FP32 (1.508 MiB)
  - `pass_mode=1` (Pass 0 save state), `pass_mode=2` (Pass 1 continue + finalize BF16 `out2d`).
  - Dedicated `comm_stream` packed `uint8` `batch_isend_irecv` (rank-0 `[send,recv]`,
    rank-1 `[recv,send]`, matching `v15_turn13/micro.py`) OR `all_to_all_single` toggle.
  - Zero-AG Cross-Layer 3-Stage Pipeline (`Post2(i) || QKV(i+1) || HalfRoPE(i+1)`).
  - `load_t13_ring_sp2_library()` with mandatory `RTLD_GLOBAL` promotion of `libtorch_npu.so`
    for `dlsym(RTLD_DEFAULT, "rtGetC2cCtrlAddr" / "rtGetL2CacheOffset")`.

100% compliant pure-BF16 weights + strict FP32 sensitive modules (`norm_q`, `norm_k`,
`norm_post_attn`, `norm2`). Zero quantization, zero sparsity, zero cross-step/request caching.
"""

from __future__ import annotations

import ctypes
import importlib.util
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 1. Exact Turn 13 Loader (RTLD_GLOBAL Promotion for Zero-libruntime .so)
# ==============================================================================


def load_t13_ring_sp2_library(so_path: str | Path) -> ctypes.CDLL:
    """Load `v15_l1d11_sp2.so` with RTLD_GLOBAL promotion of `libtorch_npu.so`.

    Turn 13 removes direct `-lruntime` linking and resolves `rtGetC2cCtrlAddr` and
    `rtGetL2CacheOffset` via `dlsym(RTLD_DEFAULT, ...)`. Promoting `libtorch_npu.so`
    into the global symbol scope first ensures `dlsym` succeeds inside any engine process.
    """
    spec = importlib.util.find_spec("torch_npu")
    if spec is not None and spec.origin:
        lib_npu = Path(spec.origin).parent / "lib" / "libtorch_npu.so"
        if lib_npu.is_file():
            ctypes.CDLL(str(lib_npu), mode=ctypes.RTLD_GLOBAL)
    path_str = str(Path(so_path).resolve())
    torch.ops.load_library(path_str)
    return ctypes.CDLL(path_str)


# ==============================================================================
# 2. Exact Odd/Even 128-Aligned Sequence Geometry & RoPE Slicing
# ==============================================================================


@dataclass(frozen=True)
class RingSp2Geometry:
    """Exact per-rank sequence and padding geometry for world_size=2 Ring-SP2."""

    rank: int
    s_real: int
    pad_tok: int      # s_real % 2 (0 or 1)
    s_pad: int        # s_real + pad_tok (even)
    s_local: int      # s_pad // 2 (identical on both ranks for EP=2 MoE / W16 split_io)
    s_ring_fa: int    # 128-aligned padded length >= s_local (24704 for 49213; identical on both ranks)
    loc_off: int      # 0 on rank 0, s_local on rank 1
    loc_len: int      # valid local tokens: s_local on rank 0, s_real - s_local on rank 1
    peer_off: int     # s_local on rank 0, 0 on rank 1
    peer_len: int     # valid peer tokens: s_real - s_local on rank 0, s_local on rank 1
    pad_my: int       # s_ring_fa - loc_len (Pass 0 kv_pad; in [0, 128] for align=128!)
    pad_peer: int     # s_ring_fa - peer_len (Pass 1 kv_pad; in [0, 128] for align=128!)


def compute_ring_sp2_geometry(s_real: int, rank: int, align: int = 128) -> RingSp2Geometry:
    """Compute exact symmetric S_local / S_ring_fa and asymmetric valid-key pad counts.

    Under Turn 13's `align=128`:
      - Production `s_real=49213`: `s_local=24607`, `s_ring_fa=24704` (`96*256 + 128`),
        Rank 0 `pad_my=97 / pad_peer=98`, Rank 1 `pad_my=98 / pad_peer=97`.
      - Worst-case `s_real % 256 == 1` (e.g. `48641`): Rank 0 `pad=127`, Rank 1 `pad=128`
        (strictly `<= 128 <= 255` for ALL `s_real >= 1`, zero `pad=256` risk!).
    """
    if rank not in (0, 1):
        raise ValueError(f"Ring-SP2 requires rank in (0, 1), got {rank}")
    s_real = int(s_real)
    pad_tok = s_real % 2
    s_pad = s_real + pad_tok
    s_local = s_pad // 2
    s_ring_fa = ((s_local + align - 1) // align) * align
    if rank == 0:
        loc_off, loc_len = 0, s_local
        peer_off, peer_len = s_local, s_real - s_local
    else:
        loc_off, loc_len = s_local, s_real - s_local
        peer_off, peer_len = 0, s_local
    return RingSp2Geometry(
        rank=rank,
        s_real=s_real,
        pad_tok=pad_tok,
        s_pad=s_pad,
        s_local=s_local,
        s_ring_fa=s_ring_fa,
        loc_off=loc_off,
        loc_len=loc_len,
        peer_off=peer_off,
        peer_len=peer_len,
        pad_my=s_ring_fa - loc_len,
        pad_peer=s_ring_fa - peer_len,
    )


def slice_ring_sp2_half_rope(
    cos_h_full: torch.Tensor,
    sin_h_full: torch.Tensor,
    geom: RingSp2Geometry,
    device: Optional[torch.device] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Slice global [S_real, D//2] Half-Split RoPE tables to rank-local [S_ring_fa, D//2].

    Padded tail rows `[loc_len : s_ring_fa]` receive identity rotation `(cos=1, sin=0)`,
    allowing existing `triton_fused_qkv_qknorm_halfrope_offset_pad_fp32` to run unmodified
    at `N=16, s_offset=0, zero_tail_end=s_ring_fa` (24704 is a multiple of BLOCK_S=64).
    """
    half_d = int(cos_h_full.shape[-1])
    dtype = cos_h_full.dtype
    ch = torch.ones((geom.s_ring_fa, half_d), dtype=dtype, device=cos_h_full.device)
    sh = torch.zeros((geom.s_ring_fa, half_d), dtype=dtype, device=sin_h_full.device)
    ch[: geom.loc_len].copy_(cos_h_full[geom.loc_off : geom.loc_off + geom.loc_len])
    sh[: geom.loc_len].copy_(sin_h_full[geom.loc_off : geom.loc_off + geom.loc_len])
    if device is not None and ch.device != device:
        ch = ch.to(device, non_blocking=True)
        sh = sh.to(device, non_blocking=True)
    return ch.contiguous(), sh.contiguous()


# ==============================================================================
# 3. Weight Loading & Block Patching Helpers (A/B Toggleable ND vs FRACTAL_NZ)
# ==============================================================================


def should_replicate_key_ring_sp2(key: str) -> bool:
    """Return True if a checkpoint weight key must be replicated (not TP-sliced) under Ring-SP2."""
    return key.endswith(
        (
            ".attn.to_q.weight",
            ".attn.to_k.weight",
            ".attn.to_v.weight",
            ".attn.to_out.weight",
            ".attn.to_out.bias",
        )
    )


def prepare_ring_sp2_attn_weights(
    attn: nn.Module,
    *,
    use_half_split: bool = True,
    cast_qkv_nz: bool = False,
    cast_out_nz: bool = False,
    nz_caster: Optional[Callable[[torch.Tensor, bool], torch.Tensor]] = None,
) -> None:
    """Fuse full 16-head QKV (6144x2048) and keep monolithic OutProj (2048x2048).

    Pass `cast_qkv_nz` / `cast_out_nz` (env `RING_QKV_NZ` / `RING_OUT_NZ`) to A/B pure ND
    vs FRACTAL_NZ directly on real 30B (single-op CANN 9.3 favored ND `3.42 vs 3.51 ms`,
    while striped TP2 QKV favored NZ `+60.8 ms`).
    """
    num_heads = int(attn.num_heads)
    head_dim = int(attn.head_dim)
    wq = attn.to_q.weight.data
    wk = attn.to_k.weight.data
    wv = attn.to_v.weight.data

    if use_half_split:
        perm = torch.cat(
            [
                torch.arange(0, head_dim, 2, device=wq.device),
                torch.arange(1, head_dim, 2, device=wq.device),
            ]
        )
        in_h = int(wq.shape[1])
        wq = wq.view(num_heads, head_dim, in_h)[:, perm, :].reshape(num_heads * head_dim, in_h).contiguous()
        wk = wk.view(num_heads, head_dim, in_h)[:, perm, :].reshape(num_heads * head_dim, in_h).contiguous()
        attn.norm_q.weight.data = attn.norm_q.weight.data[perm].contiguous()
        attn.norm_k.weight.data = attn.norm_k.weight.data[perm].contiguous()

    w_qkv = torch.cat([wq, wk, wv], dim=0).contiguous()
    w_out = attn.to_out.weight.data.contiguous()
    if nz_caster is not None:
        w_qkv = nz_caster(w_qkv, cast_qkv_nz)
        w_out = nz_caster(w_out, cast_out_nz)

    attn._ascend_half_split_rope = bool(use_half_split)
    attn._ascend_ring_sp2 = True
    attn._ascend_qkv_dim = int(wq.shape[0])
    attn._ascend_w_qkv = w_qkv
    attn.to_out.weight = nn.Parameter(w_out, requires_grad=False)
    attn._ascend_w_out_peer = None
    attn._ascend_b_out_full = attn.to_out.bias.data.contiguous() if attn.to_out.bias is not None else None


# ==============================================================================
# 4. Zero-Leak Static Contiguous KV P2P Pool & Turn 13 Stateful Context
# ==============================================================================


class StaticRingKvPool:
    """Fixed-address 1D uint8 send/recv pool eliminating HCCL dynamic registration leaks.

    Packs K (BF16) and V (FP16) contiguously into one 2-slot buffer (`202,375,168 B` at
    `S_ring_fa=24,704`) so KV exchange is ONE single `batch_isend_irecv` (uint8) or
    `all_to_all_single` (int16) with zero packing copy.
    """

    def __init__(
        self,
        *,
        max_s_ring_fa: int = 26624,
        num_heads: int = 16,
        head_dim: int = 128,
        device: torch.device,
    ) -> None:
        self.max_s_ring_fa = int(max_s_ring_fa)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.device = device
        cap_bytes = 2 * self.num_heads * self.max_s_ring_fa * self.head_dim * 2
        self.send_pool = torch.zeros((cap_bytes,), device=device, dtype=torch.uint8)
        self.recv_pool = torch.zeros((cap_bytes,), device=device, dtype=torch.uint8)

    def zero_(self) -> None:
        self.send_pool.zero_()
        self.recv_pool.zero_()

    def slice_views(
        self,
        s_ring_fa: int,
        *,
        k_dtype: torch.dtype = torch.bfloat16,
        v_dtype: torch.dtype = torch.float16,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(kv_send_u8, kv_recv_u8, k_local, v_local, k_peer, v_peer)` zero-copy views."""
        if s_ring_fa > self.max_s_ring_fa:
            raise ValueError(f"s_ring_fa={s_ring_fa} exceeds StaticRingKvPool cap {self.max_s_ring_fa}")
        if k_dtype.itemsize != 2 or v_dtype.itemsize != 2:
            raise ValueError("Packed KV P2P pool requires 16-bit K and V dtypes")
        slot_bytes = self.num_heads * s_ring_fa * self.head_dim * 2
        kv_send = self.send_pool[: 2 * slot_bytes].view(2, slot_bytes)
        kv_recv = self.recv_pool[: 2 * slot_bytes].view(2, slot_bytes)
        k_local = kv_send[0].view(k_dtype).view(1, self.num_heads, s_ring_fa, self.head_dim)
        v_local = kv_send[1].view(v_dtype).view(1, self.num_heads, s_ring_fa, self.head_dim)
        k_peer = kv_recv[0].view(k_dtype).view(1, self.num_heads, s_ring_fa, self.head_dim)
        v_peer = kv_recv[1].view(v_dtype).view(1, self.num_heads, s_ring_fa, self.head_dim)
        return kv_send, kv_recv, k_local, v_local, k_peer, v_peer


@dataclass
class RingSp2Context:
    """All per-shape buffers required by Turn 13 `t13_ring_sp2` attention."""

    geom: RingSp2Geometry
    num_heads: int
    head_dim: int
    q_fa: torch.Tensor                    # [1, 16, s_ring_fa, 128] BF16
    kv_send: torch.Tensor                 # [2, slot_bytes] uint8
    kv_recv: torch.Tensor                 # [2, slot_bytes] uint8
    k_fa: torch.Tensor                    # [1, 16, s_ring_fa, 128] BF16 view into kv_send[0]
    v_fa: torch.Tensor                    # [1, 16, s_ring_fa, 128] FP16 view into kv_send[1]
    k_peer: torch.Tensor                  # [1, 16, s_ring_fa, 128] BF16 view into kv_recv[0]
    v_peer: torch.Tensor                  # [1, 16, s_ring_fa, 128] FP16 view into kv_recv[1]
    out2d_full: torch.Tensor              # [s_ring_fa, 2048] BF16
    o_state_fp32: Optional[torch.Tensor]  # [s_ring_fa, 2048] FP32 (Turn 13 exact 2D layout!)
    m_state_fp16: Optional[torch.Tensor]  # [16, s_ring_fa] FP16 (Turn 13 exact 2D layout!)
    l_state_fp32: Optional[torch.Tensor]  # [16, s_ring_fa] FP32 (Turn 13 exact 2D layout!)
    ws_pass0: Optional[torch.Tensor]
    ws_pass1: Optional[torch.Tensor]
    ws_arena: Optional[torch.Tensor] = None
    cos_half_local: Optional[torch.Tensor] = None
    sin_half_local: Optional[torch.Tensor] = None


def alloc_ring_sp2_ctx(
    s_real: int,
    *,
    rank: int,
    num_heads: int = 16,
    head_dim: int = 128,
    align: int = 128,
    device: torch.device,
    kv_pool: Optional[StaticRingKvPool] = None,
    v_dtype: torch.dtype = torch.float16,
    alloc_stateful_bufs: bool = True,
    ws_bytes: int = 0,
    ws_arena: Optional[torch.Tensor] = None,
    ws_offsets: tuple[int, int] = (0, 0),
    ws_color_reserve_bytes: int = 0,
) -> RingSp2Context:
    """Allocate or slice Turn 13 Ring-SP2 buffers for a given s_real."""
    geom = compute_ring_sp2_geometry(s_real, rank=rank, align=align)
    s_fa = geom.s_ring_fa
    q_fa = torch.empty((1, num_heads, s_fa, head_dim), device=device, dtype=torch.bfloat16)
    if kv_pool is not None and s_fa <= kv_pool.max_s_ring_fa and num_heads == kv_pool.num_heads:
        kv_send, kv_recv, k_fa, v_fa, k_peer, v_peer = kv_pool.slice_views(
            s_fa, k_dtype=torch.bfloat16, v_dtype=v_dtype
        )
    else:
        slot_bytes = num_heads * s_fa * head_dim * 2
        kv_send = torch.empty((2, slot_bytes), device=device, dtype=torch.uint8)
        kv_recv = torch.empty((2, slot_bytes), device=device, dtype=torch.uint8)
        k_fa = kv_send[0].view(torch.bfloat16).view(1, num_heads, s_fa, head_dim)
        v_fa = kv_send[1].view(v_dtype).view(1, num_heads, s_fa, head_dim)
        k_peer = kv_recv[0].view(torch.bfloat16).view(1, num_heads, s_fa, head_dim)
        v_peer = kv_recv[1].view(v_dtype).view(1, num_heads, s_fa, head_dim)

    out2d_full = torch.empty((s_fa, num_heads * head_dim), device=device, dtype=torch.bfloat16)
    if alloc_stateful_bufs:
        # Exact Turn 13 `v15_laser_l1d_api.cpp:91-93` layouts:
        #   os: [seq, heads*128] FP32, ms: [heads, seq] FP16, ls: [heads, seq] FP32
        o_state_fp32 = torch.empty((s_fa, num_heads * head_dim), device=device, dtype=torch.float32)
        m_state_fp16 = torch.empty((num_heads, s_fa), device=device, dtype=torch.float16)
        l_state_fp32 = torch.empty((num_heads, s_fa), device=device, dtype=torch.float32)
    else:
        o_state_fp32 = m_state_fp16 = l_state_fp32 = None

    ws_pass0 = ws_pass1 = None
    if ws_bytes > 0:
        if ws_arena is None:
            ws_arena = torch.empty((ws_bytes + ws_color_reserve_bytes,), device=device, dtype=torch.uint8)
        off0, off1 = int(ws_offsets[0]), int(ws_offsets[1])
        ws_pass0 = ws_arena[off0 : off0 + ws_bytes]
        ws_pass1 = ws_arena[off1 : off1 + ws_bytes]

    return RingSp2Context(
        geom=geom,
        num_heads=num_heads,
        head_dim=head_dim,
        q_fa=q_fa,
        kv_send=kv_send,
        kv_recv=kv_recv,
        k_fa=k_fa,
        v_fa=v_fa,
        k_peer=k_peer,
        v_peer=v_peer,
        out2d_full=out2d_full,
        o_state_fp32=o_state_fp32,
        m_state_fp16=m_state_fp16,
        l_state_fp32=l_state_fp32,
        ws_pass0=ws_pass0,
        ws_pass1=ws_pass1,
        ws_arena=ws_arena,
    )


def resolve_ring_sp2_stateful_op(op_namespace: Optional[str] = None) -> Callable[..., Any]:
    """Resolve stateful Ring-SP2 op by explicit name / V17_RING_OP_NS or auto-priority."""
    env_ns = (op_namespace or os.environ.get("V17_RING_OP_NS", "")).strip()
    candidates = [env_ns] if env_ns else ["t14_ring_clean", "t136_ring_clean", "t13_ring_sp2"]
    for ns in candidates:
        ns_obj = getattr(torch.ops, ns, None)
        if ns_obj is not None and hasattr(ns_obj, "stateful"):
            return ns_obj.stateful
    raise AttributeError(
        f"No Ring-SP2 stateful op loaded in torch.ops for candidates={candidates}"
    )


def make_t13_ring_sp2_fa_fns(
    op: Optional[Callable[..., Any]] = None,
    *,
    op_namespace: Optional[str] = None,
    score_scale: float = 1.0,
    out_scale: float = 4.0,
) -> tuple[Callable[..., None], Callable[..., None]]:
    """Build exact `(pass0_fa_fn, pass1_fa_fn)` bound to Turn 13.6/14/13 `.stateful` op."""
    stateful_op = op if op is not None else resolve_ring_sp2_stateful_op(op_namespace)

    def _pass0(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, ctx: RingSp2Context, pad_my: int) -> None:
        stateful_op(
            q, k, v, ctx.out2d_full, ctx.ws_pass0, int(pad_my),
            float(score_scale), float(out_scale), True, 1,
            ctx.o_state_fp32, ctx.m_state_fp16, ctx.l_state_fp32,
        )

    def _pass1(q: torch.Tensor, kp: torch.Tensor, vp: torch.Tensor, ctx: RingSp2Context, pad_peer: int) -> None:
        stateful_op(
            q, kp, vp, ctx.out2d_full, ctx.ws_pass1, int(pad_peer),
            float(score_scale), float(out_scale), True, 2,
            ctx.o_state_fp32, ctx.m_state_fp16, ctx.l_state_fp32,
        )

    return _pass0, _pass1


# ==============================================================================
# 5. Dual-Pass Exact FP32 LSE Merge & Turn-13-Matched CPU Stateful Reference
# ==============================================================================


def merge_two_pass_lse_fp32(
    o0: torch.Tensor,
    lse0: torch.Tensor,
    o1: torch.Tensor,
    lse1: torch.Tensor,
    *,
    out_scale: float = 1.0,
) -> torch.Tensor:
    """Exact FP32 log-sum-exp merge of two independent attention passes (natural-log LSE)."""
    if lse0.dim() == 3:
        lse0 = lse0.unsqueeze(-1)
    if lse1.dim() == 3:
        lse1 = lse1.unsqueeze(-1)
    l0 = lse0.float()
    l1 = lse1.float()
    m = torch.maximum(l0, l1)
    w0 = torch.exp(l0 - m)
    w1 = torch.exp(l1 - m)
    inv_denom = (float(out_scale)) / (w0 + w1)
    merged = (o0.float() * w0 + o1.float() * w1) * inv_denom
    return merged[0].transpose(0, 1).contiguous().view(merged.shape[2], -1).to(torch.bfloat16)


def exact_stateful_online_pass_cpu(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    pad_kv: int,
    scale: float,
    out_scale: float,
    o_state: Optional[torch.Tensor] = None,  # [S_q, H*D] FP32 (Turn 13 layout!)
    m_state: Optional[torch.Tensor] = None,  # [H, S_q] FP16 (Turn 13 layout!)
    l_state: Optional[torch.Tensor] = None,  # [H, S_q] FP32 (Turn 13 layout!)
    finalize: bool = False,
    tau: float = 0.0,
    kv_block: int = 4096,
) -> tuple[Optional[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact CPU reference of Turn 13 Stateful 2-Pass L1d with exact 2D state layouts & tau=2.0 guard."""
    _, H, S_q, D = q.shape
    S_kv = int(k.shape[2])
    valid_kv = S_kv - int(pad_kv)
    qf = q[0].float()          # [H, S_q, D]
    kf = k[0].float()          # [H, S_kv, D]
    vf = v[0].float()          # [H, S_kv, D]

    if o_state is None:
        carry = torch.zeros((H, S_q, D), dtype=torch.float32, device=q.device)
        peak = torch.full((H, S_q), float("-inf"), dtype=torch.float32, device=q.device)
        denom = torch.zeros((H, S_q), dtype=torch.float32, device=q.device)
        initialized = False
    else:
        # Unpack Turn 13 [S_q, H*D] -> [H, S_q, D]
        carry = o_state.view(S_q, H, D).transpose(0, 1).float().clone()
        peak = m_state.to(torch.float16).float().clone()
        denom = l_state.float().clone()
        initialized = True

    neg_inf_h = torch.tensor(float("-inf"), dtype=torch.float16, device=q.device)
    min_fin_h = torch.tensor(-65504.0, dtype=torch.float16, device=q.device)
    gap_lim_h = torch.tensor(2.5, dtype=torch.float16, device=q.device)

    for start in range(0, S_kv, kv_block):
        stop = min(S_kv, start + kv_block)
        scores = torch.matmul(qf, kf[:, start:stop, :].transpose(-1, -2)) * float(scale)
        scores_h = scores.to(torch.float16)
        if stop > valid_kv:
            cut = max(0, valid_kv - start)
            scores_h[:, :, cut:] = neg_inf_h
        seg_max = scores_h.amax(dim=-1)  # [H, S_q] FP16
        if not initialized:
            new_max = torch.maximum(seg_max, min_fin_h)
            initialized = True
        else:
            old_h = peak.to(torch.float16)
            if tau > 0.0:
                thresh = (old_h + torch.tensor(tau, dtype=torch.float16, device=q.device)).to(torch.float16)
                # Turn 13 FP16 high-binade rounding guard (e.g. half(4100 + 2) = 4104 -> gap > 2.5)
                gap = (thresh - old_h).to(torch.float16)
                thresh = torch.where(gap > gap_lim_h, old_h, thresh)
                new_max = torch.where(seg_max > thresh, seg_max, old_h)
            else:
                new_max = torch.maximum(seg_max, old_h)
            delta = (old_h - new_max).to(torch.float16)
            alpha = (torch.exp(delta.float()).to(torch.float16) + torch.tensor(2**-24, dtype=torch.float16, device=q.device)).float()
            carry = carry * alpha.unsqueeze(-1)
            denom = denom * alpha
        p_h = torch.exp((scores_h - new_max.unsqueeze(-1)).float()).to(torch.float16)
        if stop > valid_kv:
            cut = max(0, valid_kv - start)
            p_h[:, :, cut:] = 0
        seg_sum = p_h.float().sum(dim=-1).to(torch.float16).float()
        carry = carry + torch.matmul(p_h.float(), vf[:, start:stop, :])
        denom = denom + seg_sum
        peak = new_max.float()

    # Pack Turn 13 exact 2D states: o_state [S_q, H*D] FP32, m_state [H, S_q] FP16, l_state [H, S_q] FP32
    o_out_state = carry.transpose(0, 1).contiguous().view(S_q, H * D)
    m_out_state = peak.to(torch.float16)
    l_out_state = denom
    out2d = None
    if finalize:
        safe_denom = torch.maximum(denom, torch.tensor(1e-20, dtype=torch.float32, device=q.device))
        final_o = (carry * (float(out_scale) / safe_denom.unsqueeze(-1))).transpose(0, 1).contiguous()
        out2d = final_o.view(S_q, H * D).to(torch.bfloat16)
    return out2d, o_out_state, m_out_state, l_out_state


# ==============================================================================
# 6. Core Ring-SP2 Attention Block Runner (Zero AG, Zero P2P_out, Zero RS)
# ==============================================================================


def _start_kv_exchange(
    kv_send: torch.Tensor,
    kv_recv: torch.Tensor,
    *,
    rank: int,
    tp_group: Any,
    p2p_mode: str = "p2p",
    comm_stream: Any = None,
) -> tuple[Any, Any]:
    """Launch async single-collective KV P2P exchange (202.4 MB) overlapped with Pass-0 FA.

    Matches `v15_turn13/micro.py:218-224` when `p2p_mode="p2p"`:
      - Dedicated `comm_stream` waits on `main`, launches `batch_isend_irecv` on flat `uint8`
        with `[send, recv]` on rank 0 and `[recv, send]` on rank 1.
    """
    peer = 1 - rank
    if p2p_mode == "a2a":
        splits = [0, 2] if rank == 0 else [2, 0]
        send_i16 = kv_send.view(2, -1)
        recv_i16 = kv_recv.view(2, -1)
        handle = dist.all_to_all_single(
            recv_i16,
            send_i16,
            output_split_sizes=splits,
            input_split_sizes=splits,
            group=tp_group,
            async_op=True,
        )
        return handle, None

    send_u8 = kv_send.view(torch.uint8)
    recv_u8 = kv_recv.view(torch.uint8)
    ops = (
        [dist.P2POp(dist.isend, send_u8, peer, group=tp_group), dist.P2POp(dist.irecv, recv_u8, peer, group=tp_group)]
        if rank == 0
        else [dist.P2POp(dist.irecv, recv_u8, peer, group=tp_group), dist.P2POp(dist.isend, send_u8, peer, group=tp_group)]
    )
    if comm_stream is not None and kv_send.device.type == "npu":
        main = torch.npu.current_stream(kv_send.device)
        comm_stream.wait_stream(main)
        with torch.npu.stream(comm_stream):
            reqs = dist.batch_isend_irecv(ops)
        return reqs, comm_stream
    return dist.batch_isend_irecv(ops), None


def _wait_kv_exchange(handle: Any, comm_stream: Any = None, device: Optional[torch.device] = None) -> None:
    if handle is None:
        return
    if comm_stream is not None and device is not None and device.type == "npu":
        with torch.npu.stream(comm_stream):
            if isinstance(handle, (list, tuple)):
                for req in handle:
                    req.wait()
            else:
                handle.wait()
        torch.npu.current_stream(device).wait_stream(comm_stream)
        return
    if isinstance(handle, (list, tuple)):
        for req in handle:
            req.wait()
    else:
        handle.wait()


def make_m_aligned_stripes(length: int, n_stripes: int = 4, m_align: int = 128) -> tuple[tuple[int, int], ...]:
    """Partition [0, length) into n_stripes M-aligned stripes (matches stream_schedule_turbo.py)."""
    length = int(length)
    n_stripes = int(n_stripes)
    if n_stripes <= 1 or length < 2 * m_align:
        return ((0, length),)
    edges = [0]
    for i in range(1, n_stripes):
        raw = round(length * i / n_stripes / m_align) * m_align
        pos = max(edges[-1] + m_align, min(raw, length - m_align * (n_stripes - i)))
        if edges[-1] < pos < length:
            edges.append(pos)
    edges.append(length)
    return tuple((edges[i], edges[i + 1]) for i in range(len(edges) - 1))


def run_ring_sp2_attention_and_post1(
    *,
    x_local: torch.Tensor,               # [S_local, 2048] BF16
    attn_in_local: torch.Tensor,         # [S_local, 2048] BF16
    attn: nn.Module,
    norm_post_attn_w: torch.Tensor,      # [2048] FP32
    gt_a: torch.Tensor,                  # [2048] FP32
    norm2_w: torch.Tensor,               # [2048] FP32
    sc_m: torch.Tensor,                  # [2048] FP32
    sh_m: torch.Tensor,                  # [2048] FP32
    post_eps: float,
    x_dst: torch.Tensor,                 # [S_local, 2048] BF16
    in_buf: torch.Tensor,                # [S_local, 2048] BF16
    router_f32_buf: Optional[torch.Tensor],
    ring_ctx: RingSp2Context,
    halfrope_fn: Callable[..., Any],     # triton_fused_qkv_qknorm_halfrope_offset_pad_fp32
    post1_fn: Callable[..., tuple[torch.Tensor, torch.Tensor]],  # triton_fused_post_res_and_adaln
    pass0_fa_fn: Callable[..., Any],     # (q, k, v, ctx, pad_my) -> None (mode=1)
    pass1_fa_fn: Callable[..., Any],     # (q, k_peer, v_peer, ctx, pad_peer) -> None (mode=2)
    tp_group: Any,
    kv_exchange_fn: Optional[Callable[[torch.Tensor, torch.Tensor], Any]] = None,
    p2p_mode: str = "p2p",
    comm_stream: Any = None,
    score_qk_factor: float = 128.0 ** (-0.25),
    v_inv_scale: float = 0.25,
    qkv_edges: Optional[tuple[int, ...]] = None,
    out_post1_stripes: int = 1,          # 1 (monolithic) or 4 (M=6144/6175 bit-exact overlap; NEVER 2!)
    precomputed_qkv_ready: bool = False,
    prof_evs: Optional[list[Any]] = None,
    aux_stream: Any = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute one complete Turn-13 Ring-SP2 Attention + Post1 block, returning `(x_local_next, ffn_in_local)`."""
    geom = ring_ctx.geom
    loc_len = geom.loc_len
    s_local = geom.s_local
    s_ring_fa = geom.s_ring_fa
    num_heads = ring_ctx.num_heads
    head_dim = ring_ctx.head_dim
    cos_h = ring_ctx.cos_half_local
    sin_h = ring_ctx.sin_half_local
    assert cos_h is not None and sin_h is not None, "ring_ctx.cos_half_local/sin_half_local must be populated"

    is_npu = attn_in_local.device.type == "npu"
    use_aux = aux_stream is not None and is_npu

    # ---- Stage 1: Local QKV(6144) + HalfRoPE(16H) (Zero AG!) ----
    if not precomputed_qkv_ready:
        if qkv_edges is not None and len(qkv_edges) > 2 and use_aux:
            main_s = torch.npu.current_stream(attn_in_local.device)
            for lo, hi in zip(qkv_edges, qkv_edges[1:]):
                part = F.linear(attn_in_local[lo:hi].unsqueeze(0), attn._ascend_w_qkv)
                if hi < loc_len:
                    ev = torch.npu.Event()
                    ev.record(main_s)
                    with torch.npu.stream(aux_stream):
                        aux_stream.wait_event(ev)
                        halfrope_fn(
                            part,
                            attn.norm_q.weight,
                            attn.norm_k.weight,
                            cos_h,
                            sin_h,
                            ring_ctx.q_fa,
                            ring_ctx.k_fa,
                            ring_ctx.v_fa,
                            num_heads=num_heads,
                            head_dim=head_dim,
                            s_offset=lo,
                            zero_tail_end=0,
                            eps=attn._norm_eps,
                            inv_scale=v_inv_scale,
                            qk_factor=score_qk_factor,
                        )
                    part.record_stream(aux_stream)
                else:
                    halfrope_fn(
                        part,
                        attn.norm_q.weight,
                        attn.norm_k.weight,
                        cos_h,
                        sin_h,
                        ring_ctx.q_fa,
                        ring_ctx.k_fa,
                        ring_ctx.v_fa,
                        num_heads=num_heads,
                        head_dim=head_dim,
                        s_offset=lo,
                        zero_tail_end=s_ring_fa,
                        eps=attn._norm_eps,
                        inv_scale=v_inv_scale,
                        qk_factor=score_qk_factor,
                    )
                del part
            main_s.wait_stream(aux_stream)
        else:
            qkv_loc = F.linear(attn_in_local[:loc_len].unsqueeze(0), attn._ascend_w_qkv)
            halfrope_fn(
                qkv_loc,
                attn.norm_q.weight,
                attn.norm_k.weight,
                cos_h,
                sin_h,
                ring_ctx.q_fa,
                ring_ctx.k_fa,
                ring_ctx.v_fa,
                num_heads=num_heads,
                head_dim=head_dim,
                s_offset=0,
                zero_tail_end=s_ring_fa,
                eps=attn._norm_eps,
                inv_scale=v_inv_scale,
                qk_factor=score_qk_factor,
            )
            del qkv_loc

    # ---- Stage 2 & 3: Async Packed KV P2P || Pass-0 L1d (mode=1, Local KV) ----
    if prof_evs is not None:
        prof_evs[1].record()
    used_comm_stream = None
    if kv_exchange_fn is not None:
        kv_handle = kv_exchange_fn(ring_ctx.kv_send, ring_ctx.kv_recv)
    else:
        kv_handle, used_comm_stream = _start_kv_exchange(
            ring_ctx.kv_send,
            ring_ctx.kv_recv,
            rank=geom.rank,
            tp_group=tp_group,
            p2p_mode=p2p_mode,
            comm_stream=comm_stream,
        )
    pass0_fa_fn(ring_ctx.q_fa, ring_ctx.k_fa, ring_ctx.v_fa, ring_ctx, geom.pad_my)

    # ---- Stage 4 & 5: Join KV P2P (~0 ms exposed) -> Pass-1 L1d (mode=2, Peer KV) ----
    _wait_kv_exchange(kv_handle, comm_stream=used_comm_stream, device=attn_in_local.device)
    pass1_fa_fn(ring_ctx.q_fa, ring_ctx.k_peer, ring_ctx.v_peer, ring_ctx, geom.pad_peer)
    if prof_evs is not None:
        prof_evs[2].record()

    # ---- Stage 6: Zero Rank-1 SP-pad row before OutProj ----
    out2d_local = ring_ctx.out2d_full[:s_local]
    if loc_len < s_local:
        out2d_local[loc_len:s_local].zero_()

    # ---- Stage 7: Local OutProj(2048, full bias) + Post1(sub2=None) ----
    w_out = attn.to_out.weight
    b_out = getattr(attn, "_ascend_b_out_full", attn.to_out.bias)
    if out_post1_stripes > 1 and use_aux:
        if out_post1_stripes == 2 and s_local == 24607:
            raise ValueError("Do not use out_post1_stripes=2 on s_local=24607 (1-ULP aclnnMm shift); use 1 or 4")
        if prof_evs is not None:
            prof_evs[3].record()
        stripes = make_m_aligned_stripes(s_local, n_stripes=out_post1_stripes, m_align=128)
        main_s = torch.npu.current_stream(out2d_local.device)
        for lo, hi in stripes:
            proj_part = F.linear(out2d_local[lo:hi], w_out, b_out)
            ev = torch.npu.Event()
            ev.record(main_s)
            with torch.npu.stream(aux_stream):
                aux_stream.wait_event(ev)
                post1_fn(
                    x_local[lo:hi],
                    proj_part,
                    norm_post_attn_w,
                    gt_a,
                    norm2_w,
                    sc_m,
                    sh_m,
                    eps=post_eps,
                    sub2=None,
                    x_out=x_dst[lo:hi],
                    next_in=in_buf[lo:hi],
                    router_f32=router_f32_buf[lo:hi] if router_f32_buf is not None else None,
                )
            proj_part.record_stream(aux_stream)
        for t in (x_local, gt_a, sc_m, sh_m):
            t.record_stream(aux_stream)
        main_s.wait_stream(aux_stream)
        if prof_evs is not None:
            prof_evs[4].record()
        return x_dst, in_buf

    attn_proj = F.linear(out2d_local, w_out, b_out)
    if prof_evs is not None:
        prof_evs[3].record()
    out_pair = post1_fn(
        x_local,
        attn_proj,
        norm_post_attn_w,
        gt_a,
        norm2_w,
        sc_m,
        sh_m,
        eps=post_eps,
        sub2=None,
        x_out=x_dst,
        next_in=in_buf,
        router_f32=router_f32_buf,
    )
    if prof_evs is not None:
        prof_evs[4].record()
    return out_pair


# ==============================================================================
# 7. Dual-Pass Per-Die L2 Coloring Calibrator for Ring-SP2 (20-AIC & 24-AIC Safe)
# ==============================================================================


def calibrate_ring_sp2_l2_workspaces(
    *,
    ring_ctx: RingSp2Context,
    ws_arena: torch.Tensor,
    ws_bytes: int,
    pass0_launch: Callable[[torch.Tensor], None],
    pass1_launch: Callable[[torch.Tensor], None],
    coarse_step_mib: int = 16,
    fine_step_mib: int = 4,
    max_shift_mib: int = 160,
    warmup: int = 1,
    iters: int = 3,
) -> tuple[int, int]:
    """2-stage coarse-to-fine (16 MiB -> 4 MiB over 0..160 MiB) per-pass L2 coloring calibrator.

    Covers the full 168/192 MiB Ascend 910C L2 span (hitting 72M/120M valleys independently
    for Pass 0 and Pass 1) in ~1.0s ONCE per shape; callers cache `(off0, off1)` on the engine
    so timed requests pay 0.000 ms overhead.
    """
    mib = 1024 * 1024
    max_off = min(max_shift_mib * mib, int(ws_arena.numel()) - int(ws_bytes))
    if max_off <= 0 or ws_arena.device.type != "npu":
        ring_ctx.ws_pass0 = ws_arena[:ws_bytes]
        ring_ctx.ws_pass1 = ws_arena[:ws_bytes]
        return 0, 0

    coarse = list(range(0, max_off + 1, coarse_step_mib * mib))

    def _measure(fn: Callable[[torch.Tensor], None], off: int) -> float:
        view = ws_arena[off : off + ws_bytes]
        for _ in range(warmup):
            fn(view)
        torch.npu.synchronize(ws_arena.device)
        ev0 = torch.npu.Event(enable_timing=True)
        ev1 = torch.npu.Event(enable_timing=True)
        ev0.record()
        for _ in range(iters):
            fn(view)
        ev1.record()
        torch.npu.synchronize(ws_arena.device)
        return ev0.elapsed_time(ev1) / iters

    def _pick(fn: Callable[[torch.Tensor], None]) -> tuple[int, torch.Tensor]:
        seen: dict[int, float] = {}
        for off in coarse:
            seen[off] = _measure(fn, off)
        best_c = min(seen, key=seen.get)
        fstep = fine_step_mib * mib
        lo = max(0, best_c - coarse_step_mib * mib + fstep)
        hi = min(max_off, best_c + coarse_step_mib * mib - fstep)
        for off in range(lo, hi + 1, fstep):
            if off not in seen:
                seen[off] = _measure(fn, off)
        best_off = min(seen, key=seen.get)
        return best_off, ws_arena[best_off : best_off + ws_bytes]

    off0, ws0 = _pick(pass0_launch)
    off1, ws1 = _pick(pass1_launch)
    ring_ctx.ws_pass0 = ws0
    ring_ctx.ws_pass1 = ws1
    return off0, off1


# ==============================================================================
# 8. Zero-AG Cross-Layer 3-Stage Pipeline: Post2(i) || QKV(i+1) || HalfRoPE(i+1)
# ==============================================================================


def run_ring_sp2_cross_layer_post2_qkv_halfrope(
    *,
    x_local: torch.Tensor,               # [S_local, 2048] BF16 (Layer i input residual)
    sub1: torch.Tensor,                  # [S_local, 2048] BF16 (out_a)
    sub2: torch.Tensor,                  # [S_local, 2048] BF16 (rs_buf)
    sub3: Optional[torch.Tensor],        # [S_local, 2048] BF16 (sh_local)
    norm_post_ffn_w: torch.Tensor,       # [2048] FP32
    gt_m: torch.Tensor,                  # [2048] FP32
    next_norm1_w: torch.Tensor,          # [2048] FP32 (Layer i+1 norm1)
    n_sc_a: torch.Tensor,                # [2048] FP32
    n_sh_a: torch.Tensor,                # [2048] FP32
    post_eps: float,
    x_dst2: torch.Tensor,                # [S_local, 2048] BF16 (output x_local for Layer i+1)
    in_buf: torch.Tensor,                # [S_local, 2048] BF16 (output attn_in_local for Layer i+1)
    next_attn: nn.Module,                # Layer i+1 attention module (_ascend_w_qkv, norm_q, norm_k)
    ring_ctx: RingSp2Context,            # Populates q_fa, k_fa, v_fa for Layer i+1!
    post2_fn: Callable[..., tuple[torch.Tensor, torch.Tensor]],  # triton_fused_post_res3_and_adaln
    halfrope_fn: Callable[..., Any],     # triton_fused_qkv_qknorm_halfrope_offset_pad_fp32
    score_qk_factor: float = 128.0 ** (-0.25),
    v_inv_scale: float = 0.25,
    n_stripes: int = 4,                  # Lock to 4 (M=6144/6175); NEVER 2 on S_local=24607!
    aux_stream: Any = None,
    stream_mod: Any = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Overlap Layer-i Post2 (AIV) -> Layer-(i+1) QKV(6144) (Cube) -> Layer-(i+1) HalfRoPE(16H) (AIV)."""
    geom = ring_ctx.geom
    s_local = geom.s_local
    loc_len = geom.loc_len
    s_ring_fa = geom.s_ring_fa
    num_heads = ring_ctx.num_heads
    head_dim = ring_ctx.head_dim
    cos_h = ring_ctx.cos_half_local
    sin_h = ring_ctx.sin_half_local
    assert cos_h is not None and sin_h is not None, "ring_ctx.cos_half_local/sin_half_local must be populated"

    if n_stripes == 2 and s_local == 24607:
        raise ValueError("Do not use n_stripes=2 on s_local=24607 (1-ULP aclnnMm shift); use 4")

    stripes = make_m_aligned_stripes(s_local, n_stripes=n_stripes, m_align=128)
    mod = stream_mod if stream_mod is not None else (torch.npu if x_local.device.type == "npu" else None)
    use_async = aux_stream is not None and mod is not None

    if not use_async:
        for idx, (lo, hi) in enumerate(stripes):
            post2_fn(
                x_local[lo:hi],
                sub1[lo:hi],
                sub2[lo:hi],
                norm_post_ffn_w,
                gt_m,
                next_norm1_w,
                n_sc_a,
                n_sh_a,
                eps=post_eps,
                sub3=sub3[lo:hi] if sub3 is not None else None,
                x_out=x_dst2[lo:hi],
                next_in=in_buf[lo:hi],
            )
            hi_qkv = min(hi, loc_len)
            is_last = idx == len(stripes) - 1
            if hi_qkv > lo:
                part = F.linear(in_buf[lo:hi_qkv].unsqueeze(0), next_attn._ascend_w_qkv)
                halfrope_fn(
                    part,
                    next_attn.norm_q.weight,
                    next_attn.norm_k.weight,
                    cos_h,
                    sin_h,
                    ring_ctx.q_fa,
                    ring_ctx.k_fa,
                    ring_ctx.v_fa,
                    num_heads=num_heads,
                    head_dim=head_dim,
                    s_offset=lo,
                    zero_tail_end=s_ring_fa if is_last else 0,
                    eps=next_attn._norm_eps,
                    inv_scale=v_inv_scale,
                    qk_factor=score_qk_factor,
                )
        return x_dst2, in_buf

    main_s = mod.current_stream(x_local.device)
    ev_moe_done = mod.Event()
    ev_moe_done.record(main_s)

    ev_p2_list = []
    with mod.stream(aux_stream):
        aux_stream.wait_event(ev_moe_done)
        for lo, hi in stripes:
            post2_fn(
                x_local[lo:hi],
                sub1[lo:hi],
                sub2[lo:hi],
                norm_post_ffn_w,
                gt_m,
                next_norm1_w,
                n_sc_a,
                n_sh_a,
                eps=post_eps,
                sub3=sub3[lo:hi] if sub3 is not None else None,
                x_out=x_dst2[lo:hi],
                next_in=in_buf[lo:hi],
            )
            ev_p2 = mod.Event()
            ev_p2.record(aux_stream)
            ev_p2_list.append(ev_p2)

    qkv_parts_aux = []
    ev_qkv_list = []
    last_idx = len(stripes) - 1
    last_part = None
    last_lo = 0

    for idx, (lo, hi) in enumerate(stripes):
        main_s.wait_event(ev_p2_list[idx])
        hi_qkv = min(hi, loc_len)
        if hi_qkv <= lo:
            continue
        part = F.linear(in_buf[lo:hi_qkv].unsqueeze(0), next_attn._ascend_w_qkv)
        if idx < last_idx:
            ev_q = mod.Event()
            ev_q.record(main_s)
            qkv_parts_aux.append((lo, part))
            ev_qkv_list.append(ev_q)
        else:
            last_part = part
            last_lo = lo

    def _pin(tensor: Any) -> None:
        if tensor is None:
            return
        if hasattr(mod, "record_stream"):
            mod.record_stream(tensor, aux_stream)
        elif hasattr(tensor, "record_stream"):
            tensor.record_stream(aux_stream)

    with mod.stream(aux_stream):
        for (lo, part), ev_q in zip(qkv_parts_aux, ev_qkv_list):
            aux_stream.wait_event(ev_q)
            halfrope_fn(
                part,
                next_attn.norm_q.weight,
                next_attn.norm_k.weight,
                cos_h,
                sin_h,
                ring_ctx.q_fa,
                ring_ctx.k_fa,
                ring_ctx.v_fa,
                num_heads=num_heads,
                head_dim=head_dim,
                s_offset=lo,
                zero_tail_end=0,
                eps=next_attn._norm_eps,
                inv_scale=v_inv_scale,
                qk_factor=score_qk_factor,
            )
            _pin(part)

    if last_part is not None:
        halfrope_fn(
            last_part,
            next_attn.norm_q.weight,
            next_attn.norm_k.weight,
            cos_h,
            sin_h,
            ring_ctx.q_fa,
            ring_ctx.k_fa,
            ring_ctx.v_fa,
            num_heads=num_heads,
            head_dim=head_dim,
            s_offset=last_lo,
            zero_tail_end=s_ring_fa,
            eps=next_attn._norm_eps,
            inv_scale=v_inv_scale,
            qk_factor=score_qk_factor,
        )

    for t in (
        x_local, sub1, sub2, sub3, norm_post_ffn_w, gt_m,
        next_norm1_w, n_sc_a, n_sh_a, cos_h, sin_h,
        next_attn.norm_q.weight, next_attn.norm_k.weight,
    ):
        _pin(t)

    main_s.wait_stream(aux_stream)
    return x_dst2, in_buf
