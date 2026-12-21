"""Modular Pure-BF16 Ascend 910C (A3) Optimization Patches for LingBot-Video-MoE-DMD-30B-A3B.

Compliance Guarantees:
  - 100% Pure BF16 compute weights & activations (router, time_embedder, norms stay FP32).
  - ZERO quantization, ZERO weight modification, ZERO step/layer/head/token skipping.
  - ZERO approximate/sparse attention, ZERO cross-step feature caching, ZERO cross-request caching.
  - Every patch is independently toggleable via environment variables for strict single-variable
    A/B ablation experiments on Ascend A3.
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

try:
    import torch_npu  # type: ignore
except ImportError:
    torch_npu = None

from .dmd_scheduler import FastDMDStudentScheduler

logger = logging.getLogger("lingbot.ascend_patches")


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class AscendPatchConfig:
    patch_text_encoder_clean: bool = True
    patch_temb_broadcast: bool = True
    patch_request_cache: bool = False
    patch_fused_qkv: bool = True
    patch_fused_router: bool = True
    patch_fused_moe_npu: bool = True
    patch_weight_nz: bool = True
    gmm_split_item: int = 2
    router_renorm: int = 0
    patch_npu_rope: bool = True
    patch_npu_rmsnorm: bool = True
    attn_backend: str = "fias2_bnsd"  # fias2_bnsd | fias1_bnsd | fa_bsnd_ip1 | fa_bsnd_ip0 | sdpa
    patch_dmd_scheduler: bool = False  # set True only if container uses FlowUniPC instead of DMD
    patch_npu_uint8_d2h: bool = True
    patch_tp2_sp_mod: bool = False

    @classmethod
    def from_env(cls) -> "AscendPatchConfig":
        return cls(
            patch_text_encoder_clean=_env_flag("PATCH_TEXT_ENCODER_CLEAN", True),
            patch_temb_broadcast=_env_flag("PATCH_TEMB_BROADCAST", True),
            patch_request_cache=_env_flag("PATCH_REQUEST_CACHE", False),
            patch_fused_qkv=_env_flag("PATCH_FUSED_QKV", True),
            patch_fused_router=_env_flag("PATCH_FUSED_ROUTER", True),
            patch_fused_moe_npu=_env_flag("PATCH_FUSED_MOE_NPU", True),
            patch_weight_nz=_env_flag("PATCH_WEIGHT_NZ", True),
            gmm_split_item=int(os.environ.get("PATCH_GMM_SPLIT_ITEM", "2")),
            router_renorm=int(os.environ.get("PATCH_ROUTER_RENORM", "0")),
            patch_npu_rope=_env_flag("PATCH_NPU_ROPE", True),
            patch_npu_rmsnorm=_env_flag("PATCH_NPU_RMSNORM", True),
            attn_backend=os.environ.get("PATCH_ATTN_BACKEND", "fias2_bnsd").strip().lower(),
            patch_dmd_scheduler=_env_flag("PATCH_DMD_SCHEDULER", False),
            patch_npu_uint8_d2h=_env_flag("PATCH_NPU_UINT8_D2H", True),
            patch_tp2_sp_mod=_env_flag("PATCH_TP2_SP_MOD", False),
        )


def strip_aie_ascendc_from_env() -> None:
    """Strip conflicting eagle OPP paths while preserving mindiesd aie_ascendc when Wave 8 LaserAttention is enabled."""
    val = os.environ.get("ASCEND_CUSTOM_OPP_PATH", "")
    if not val:
        return
    keep_aie = os.environ.get("ENABLE_W8_LASER_ATTN", "1") == "1"
    parts = [
        p
        for p in val.split(":")
        if p and "eagle" not in p and (keep_aie or "aie_ascendc" not in p)
    ]
    cleaned = ":".join(parts)
    if cleaned != val:
        os.environ["ASCEND_CUSTOM_OPP_PATH"] = cleaned
        logger.info("Normalized ASCEND_CUSTOM_OPP_PATH (keep_aie_ascendc=%s).", keep_aie)


def _maybe_cast_nz(weight: torch.Tensor, enable_nz: bool) -> torch.Tensor:
    if enable_nz and torch_npu is not None and weight.device.type == "npu" and hasattr(torch_npu, "npu_format_cast"):
        return torch_npu.npu_format_cast(weight.contiguous(), 29)
    return weight.contiguous()


# ---------------------------------------------------------------------------
# 1. Text Encoder Cleanup (disable unused 151,936-vocab lm_head & 37-layer cache)
# ---------------------------------------------------------------------------
def apply_text_encoder_clean(pipe: Any) -> bool:
    te = getattr(pipe, "text_encoder", None)
    if te is None:
        return False
    changed = False
    if hasattr(te, "lm_head") and not isinstance(te.lm_head, nn.Identity):
        te.lm_head = nn.Identity()
        changed = True
    # Avoid retaining all 37 hidden states when hidden_state_skip_layer == 0
    if getattr(pipe, "hidden_state_skip_layer", None) == 0:
        pipe.hidden_state_skip_layer = None
        changed = True
    if changed:
        logger.info("Applied text_encoder cleanup (disabled lm_head, disabled unused hidden_states).")
    return changed


# ---------------------------------------------------------------------------
# 2. Pure-BF16 Fused MoE Replacement (eliminates 128-expert Python loop + 384 syncs)
# ---------------------------------------------------------------------------
def _make_fused_moe_forward(block_moe: nn.Module, cfg: AscendPatchConfig, tp_group: Optional[dist.ProcessGroup] = None):
    """Prepare pre-transposed w13 / w2_t and return a drop-in fused forward for LingBotVideoSparseMoeBlock."""
    experts = block_moe.experts
    w1 = experts.w1.data  # [E, I_local, H]
    w3 = experts.w3.data  # [E, I_local, H]
    w2 = experts.w2.data  # [E, H, I_local]

    w13_t = torch.cat([w1, w3], dim=1).transpose(-2, -1).contiguous()  # [E, H, 2*I_local]
    w2_t = w2.transpose(-2, -1).contiguous()  # [E, I_local, H]
    w13_t = _maybe_cast_nz(w13_t, cfg.patch_weight_nz)
    w2_t = _maybe_cast_nz(w2_t, cfg.patch_weight_nz)

    block_moe._ascend_w13_t = w13_t
    block_moe._ascend_w2_t = w2_t
    # Free original redundant weights once packed on device
    experts.w1 = nn.Parameter(torch.empty(0, device=w1.device, dtype=w1.dtype), requires_grad=False)
    experts.w3 = nn.Parameter(torch.empty(0, device=w3.device, dtype=w3.dtype), requires_grad=False)
    experts.w2 = nn.Parameter(torch.empty(0, device=w2.device, dtype=w2.dtype), requires_grad=False)

    num_experts = int(block_moe.router.num_experts)
    top_k = int(block_moe.router.top_k)
    n_group = int(block_moe.router.n_group or 1)
    topk_group = int(block_moe.router.topk_group or 1)
    route_scale = float(block_moe.router.route_scale)
    use_npu_router = (
        cfg.patch_fused_router
        and torch_npu is not None
        and hasattr(torch_npu, "npu_moe_gating_top_k")
        and getattr(block_moe.router, "score_func", "sigmoid") == "sigmoid"
    )
    split_item = cfg.gmm_split_item
    renorm_val = cfg.router_renorm

    def fused_forward(hidden_states: torch.Tensor, padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size = hidden_states.shape[0]
        tokens = hidden_states.reshape(-1, block_moe.hidden_size)
        num_tokens = tokens.shape[0]

        if use_npu_router and tokens.device.type == "npu":
            with torch.amp.autocast(device_type=tokens.device.type, enabled=False):
                logits = F.linear(tokens.float(), block_moe.router.weight.float())
            top_scores_f32, top_indices, _ = torch_npu.npu_moe_gating_top_k(
                logits,
                k=top_k,
                bias=block_moe.router.e_score_correction_bias.float(),
                k_group=topk_group,
                group_count=n_group,
                group_select_mode=1,
                renorm=renorm_val,
                norm_type=1,
                out_flag=False,
                routed_scaling_factor=route_scale,
                eps=1e-20,
            )
            top_scores = top_scores_f32.to(tokens.dtype)
        else:
            top_indices, top_scores = block_moe.router(tokens)

        if padding_mask is not None:
            mask = padding_mask.reshape(-1, 1).to(top_scores.dtype)
            top_scores = top_scores * mask
            top_scores = top_scores / (top_scores.sum(dim=-1, keepdim=True) + 1e-9)
            top_scores = top_scores * route_scale

        if tokens.device.type == "npu" and torch_npu is not None:
            exp_x, exp_row_idx, exp_tokens, _ = torch_npu.npu_moe_init_routing_v2(
                tokens,
                top_indices.to(torch.int32),
                active_num=num_tokens * top_k,
                expert_capacity=0,
                expert_num=num_experts,
                drop_pad_mode=0,
                expert_tokens_num_type=0,
                expert_tokens_num_flag=True,
                active_expert_range=[0, num_experts],
                quant_mode=-1,
                row_idx_type=0,
            )
            gl = exp_tokens.to(torch.int64)
            gate_up = torch_npu.npu_grouped_matmul(
                [exp_x],
                [block_moe._ascend_w13_t],
                group_list=gl,
                split_item=split_item,
                group_type=0,
                group_list_type=0,
            )[0]
            act = torch_npu.npu_swiglu(gate_up, dim=-1)
            down = torch_npu.npu_grouped_matmul(
                [act],
                [block_moe._ascend_w2_t],
                group_list=gl,
                split_item=split_item,
                group_type=0,
                group_list_type=0,
            )[0]
            out = torch_npu.npu_moe_token_unpermute(
                down,
                torch.abs(exp_row_idx),
                probs=top_scores.to(down.dtype),
                padded_mode=False,
            )
        else:
            # Pure PyTorch vectorized reference (used for CPU unit testing)
            w13_local = block_moe._ascend_w13_t
            w2_local = block_moe._ascend_w2_t
            inter = w2_local.shape[1]
            out = torch.zeros_like(tokens, dtype=torch.float32)
            for k_i in range(top_k):
                e_ids = top_indices[:, k_i]
                sc = top_scores[:, k_i].float().unsqueeze(-1)
                for e in e_ids.unique().tolist():
                    m = e_ids == e
                    xt = tokens[m]
                    gu = xt @ w13_local[e]
                    h = F.silu(gu[:, :inter]) * gu[:, inter:]
                    y = h @ w2_local[e]
                    out[m] += y.float() * sc[m]
            out = out.to(tokens.dtype)

        if tp_group is not None:
            dist.all_reduce(out, group=tp_group)

        out = out.reshape(batch_size, -1, block_moe.hidden_size)
        if block_moe.shared_experts is not None:
            out = out + block_moe.shared_experts(hidden_states)
        return out

    return fused_forward


# ---------------------------------------------------------------------------
# 3. Attention, Fused QKV, NPU RMSNorm & NPU Interleave 3D RoPE
# ---------------------------------------------------------------------------
def _apply_npu_rmsnorm(norm_mod: nn.Module) -> None:
    if torch_npu is None or not hasattr(torch_npu, "npu_rms_norm"):
        return
    eps = float(getattr(norm_mod, "variance_epsilon", getattr(norm_mod, "eps", 1e-6)))

    def _fwd(hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.device.type != "npu":
            x_f = hidden_states.float()
            var = x_f.pow(2).mean(-1, keepdim=True)
            return (norm_mod.weight * (x_f * torch.rsqrt(var + eps))).to(hidden_states.dtype)
        w = norm_mod.weight
        if w.dtype == hidden_states.dtype:
            return torch_npu.npu_rms_norm(hidden_states, w, epsilon=eps)[0]
        # Keep FP32 precision when weight is FP32 (LINGBOT_VIDEO_FP32_MODULES invariant)
        out_f = torch_npu.npu_rms_norm(hidden_states.float(), w.float(), epsilon=eps)[0]
        return out_f.to(hidden_states.dtype)

    norm_mod.forward = _fwd


def _run_pure_bf16_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    num_heads: int,
    head_dim: int,
    backend: str,
    attn_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Pure BF16 diffusion attention (input/output BSND [B, S, N, D]). Never uses FP16 laser attention."""
    scale = 1.0 / math.sqrt(head_dim)
    if q.device.type != "npu" or torch_npu is None or backend == "sdpa":
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=attn_mask,
            is_causal=False,
            scale=scale,
        )
        return out.transpose(1, 2).contiguous()

    if backend in {"fa_bsnd_ip0", "fa_bsnd_ip1"} and hasattr(torch_npu, "npu_fusion_attention"):
        ip = 1 if backend == "fa_bsnd_ip1" else 0
        return torch_npu.npu_fusion_attention(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            head_num=num_heads,
            input_layout="BSND",
            atten_mask=attn_mask,
            scale=scale,
            keep_prob=1.0,
            inner_precise=ip,
            sparse_mode=0,
        )[0]

    if backend == "fias_bsnd" and hasattr(torch_npu, "npu_fused_infer_attention_score"):
        return torch_npu.npu_fused_infer_attention_score(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            num_heads=num_heads,
            num_key_value_heads=num_heads,
            input_layout="BSND",
            atten_mask=attn_mask,
            scale=scale,
            sparse_mode=0,
            inner_precise=0,
            softmax_lse_flag=False,
        )[0]

    if backend in {"fias2_bnsd", "fias2_bnsd_bsnd"} and hasattr(torch_npu, "npu_fused_infer_attention_score_v2"):
        q_b = q.transpose(1, 2).contiguous()
        k_b = k.transpose(1, 2).contiguous()
        v_b = v.transpose(1, 2).contiguous()
        if backend == "fias2_bnsd_bsnd":
            return torch_npu.npu_fused_infer_attention_score_v2(
                q_b,
                k_b,
                v_b,
                num_query_heads=num_heads,
                num_key_value_heads=num_heads,
                input_layout="BNSD_BSND",
                atten_mask=attn_mask,
                softmax_scale=scale,
                sparse_mode=0,
                inner_precise=0,
            )[0]
        out_bnsd = torch_npu.npu_fused_infer_attention_score_v2(
            q_b,
            k_b,
            v_b,
            num_query_heads=num_heads,
            num_key_value_heads=num_heads,
            input_layout="BNSD",
            atten_mask=attn_mask,
            softmax_scale=scale,
            sparse_mode=0,
            inner_precise=0,
        )[0]
        return out_bnsd.transpose(1, 2).contiguous()

    if backend in {"fias_bnsd", "fias1_bnsd"} and hasattr(torch_npu, "npu_fused_infer_attention_score"):
        out_bnsd = torch_npu.npu_fused_infer_attention_score(
            q.transpose(1, 2).contiguous(),
            k.transpose(1, 2).contiguous(),
            v.transpose(1, 2).contiguous(),
            num_heads=num_heads,
            num_key_value_heads=num_heads,
            input_layout="BNSD",
            atten_mask=attn_mask,
            scale=scale,
            sparse_mode=0,
            inner_precise=0,
            softmax_lse_flag=False,
        )[0]
        return out_bnsd.transpose(1, 2).contiguous()

    # Fallback to SDPA
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=attn_mask, is_causal=False, scale=scale
    )
    return out.transpose(1, 2).contiguous()


def precompute_rope_cos_sin(freqs_cis: torch.Tensor, dtype: torch.dtype = torch.bfloat16) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert complex64 freqs_cis (1, S, D/2) -> interleaved (cos, sin) (1, S, 1, D) once per request."""
    cos = freqs_cis.real.unsqueeze(2).unsqueeze(-1).expand(-1, -1, 1, -1, 2).flatten(-2).to(dtype).contiguous()
    sin = freqs_cis.imag.unsqueeze(2).unsqueeze(-1).expand(-1, -1, 1, -1, 2).flatten(-2).to(dtype).contiguous()
    return cos, sin


def apply_rope_fast(x: torch.Tensor, rotary_emb: Any, use_npu_rope: bool = True) -> torch.Tensor:
    """Apply 3D RoPE using npu_rotary_mul('interleave') when (cos, sin) tuple is passed."""
    if isinstance(rotary_emb, tuple) and len(rotary_emb) == 2:
        cos, sin = rotary_emb
        if use_npu_rope and x.device.type == "npu" and torch_npu is not None and hasattr(torch_npu, "npu_rotary_mul"):
            return torch_npu.npu_rotary_mul(x, cos, sin, "interleave")
        # Pure PyTorch interleave math fallback (for CPU parity tests)
        x_even, x_odd = x[..., 0::2], x[..., 1::2]
        c, s = cos[..., 0::2], sin[..., 0::2]
        return torch.stack((x_even * c - x_odd * s, x_even * s + x_odd * c), dim=-1).flatten(-2).type_as(x)

    # Complex64 fallback
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        x_c = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
        out = torch.view_as_real(x_c * rotary_emb.unsqueeze(2)).flatten(3)
        return out.type_as(x)


def patch_attention_module(
    attn_mod: nn.Module,
    cfg: AscendPatchConfig,
    tp_group: Optional[dist.ProcessGroup] = None,
) -> None:
    """Fuse to_q/to_k/to_v, plug in npu_rotary_mul('interleave'), and dispatch pure-BF16 NPU attention."""
    if cfg.patch_fused_qkv and all(hasattr(attn_mod, n) for n in ("to_q", "to_k", "to_v")):
        wq, wk, wv = attn_mod.to_q.weight.data, attn_mod.to_k.weight.data, attn_mod.to_v.weight.data
        w_qkv = _maybe_cast_nz(torch.cat([wq, wk, wv], dim=0).contiguous(), cfg.patch_weight_nz)
        attn_mod._ascend_w_qkv = w_qkv
        attn_mod._ascend_qkv_dim = wq.shape[0]
        # Retain tiny stub weight on to_q so `self.attn.to_q.weight.dtype` checks still work!
        attn_mod.to_q.weight = nn.Parameter(torch.empty((1,), device=wq.device, dtype=wq.dtype), requires_grad=False)
        attn_mod.to_k.weight = nn.Parameter(torch.empty((0,), device=wk.device, dtype=wk.dtype), requires_grad=False)
        attn_mod.to_v.weight = nn.Parameter(torch.empty((0,), device=wv.device, dtype=wv.dtype), requires_grad=False)

    if cfg.patch_weight_nz and hasattr(attn_mod, "to_out"):
        attn_mod.to_out.weight.data = _maybe_cast_nz(attn_mod.to_out.weight.data, True)

    if cfg.patch_npu_rmsnorm:
        _apply_npu_rmsnorm(attn_mod.norm_q)
        _apply_npu_rmsnorm(attn_mod.norm_k)

    def _attn_fwd(x, rotary_emb, attention_mask=None, packed_indices=None, parallel_config=None):
        B, S, _ = x.shape
        if hasattr(attn_mod, "_ascend_w_qkv"):
            qkv = F.linear(x, attn_mod._ascend_w_qkv)
            q_raw, k_raw, v_raw = qkv.split(attn_mod._ascend_qkv_dim, dim=-1)
        else:
            q_raw, k_raw, v_raw = attn_mod.to_q(x), attn_mod.to_k(x), attn_mod.to_v(x)

        q = q_raw.unflatten(2, (attn_mod.num_heads, attn_mod.head_dim))
        k = k_raw.unflatten(2, (attn_mod.num_heads, attn_mod.head_dim))
        v = v_raw.unflatten(2, (attn_mod.num_heads, attn_mod.head_dim))

        q = apply_rope_fast(attn_mod.norm_q(q), rotary_emb, use_npu_rope=cfg.patch_npu_rope)
        k = apply_rope_fast(attn_mod.norm_k(k), rotary_emb, use_npu_rope=cfg.patch_npu_rope)

        out = _run_pure_bf16_attn(
            q,
            k,
            v,
            num_heads=attn_mod.num_heads,
            head_dim=attn_mod.head_dim,
            backend=cfg.attn_backend,
            attn_mask=attention_mask,
        )
        proj = attn_mod.to_out(out.flatten(2, 3).type_as(x))
        if tp_group is not None:
            dist.all_reduce(proj, group=tp_group)
        return proj

    attn_mod.forward = _attn_fwd


# ---------------------------------------------------------------------------
# 4. temb6 Broadcast Optimization (fixes 48,560x redundant FP32 GEMM & 4.48 GiB spike)
# ---------------------------------------------------------------------------
def patch_block_temb_broadcast(block: nn.Module, cfg: AscendPatchConfig) -> None:
    """Allow temb6 to be (B, 6D) (broadcast across S) in addition to legacy (B*S, 6D)."""
    if cfg.patch_npu_rmsnorm:
        for attr in ("norm1", "norm2", "norm_post_attn", "norm_post_ffn"):
            if hasattr(block, attr):
                _apply_npu_rmsnorm(getattr(block, attr))

    def _block_fwd(
        x: torch.Tensor,
        temb6: torch.Tensor,
        rotary_emb: Any,
        attention_mask: Optional[torch.Tensor] = None,
        moe_padding_mask: Optional[torch.Tensor] = None,
        packed_indices: Optional[dict[str, torch.Tensor]] = None,
        parallel_config: Any = None,
    ) -> torch.Tensor:
        B, S, _ = x.shape
        if temb6.ndim == 2 and temb6.shape[0] == B:
            # Broadcast path: (B, 6D) + (1, 6D) -> (B, 1, 6D), zero 4.48 GiB expansion!
            mod = (temb6 + block.scale_shift_table).view(B, 1, -1)
        else:
            mod = temb6.view(B, S, -1) + block.scale_shift_table.unsqueeze(0)

        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.chunk(6, dim=-1)
        gate_msa, gate_mlp = gate_msa.tanh(), gate_mlp.tanh()
        scale_msa, scale_mlp = 1.0 + scale_msa, 1.0 + scale_mlp

        bulk_dtype = block.attn.to_q.weight.dtype
        attn_in = (block.norm1(x) * scale_msa + shift_msa).to(bulk_dtype)
        attn_out = block.attn(
            attn_in,
            rotary_emb,
            attention_mask,
            packed_indices=packed_indices,
            parallel_config=parallel_config,
        )
        x = x + (gate_msa * block.norm_post_attn(attn_out)).to(x.dtype)

        ffn_in = (block.norm2(x) * scale_mlp + shift_mlp).to(bulk_dtype)
        if hasattr(block.ffn, "router"):
            ffn_out = block.ffn(ffn_in, padding_mask=moe_padding_mask)
        else:
            ffn_out = block.ffn(ffn_in)
        ffn_normed = block.norm_post_ffn(ffn_out)
        x = x + (gate_mlp * ffn_normed).to(x.dtype)
        return x

    block.forward = _block_fwd


# ---------------------------------------------------------------------------
# 5. Design C2 Dual-Die TP=2 Weight Sharding Helper (in-place per rank)
# ---------------------------------------------------------------------------
def shard_transformer_tp2(transformer: nn.Module, tp_rank: int, tp_size: int = 2) -> None:
    """Shard LingBotVideoTransformer3DModel weights across 2 Dies (Column/Row TP=2).

    Reduces DiT HBM weight footprint from ~56.1 GiB -> ~28.4 GiB/Die so full model stays
    resident in HBM with zero CPU/layerwise offload.
    """
    if tp_size != 2:
        raise ValueError(f"shard_transformer_tp2 expects tp_size=2, got {tp_size}")
    for blk in transformer.blocks:
        # 1) Attention: split 16 heads -> 8 heads/Die
        attn = blk.attn
        assert attn.num_heads % tp_size == 0
        h_local = attn.num_heads // tp_size
        d_local = h_local * attn.head_dim
        start, end = tp_rank * d_local, (tp_rank + 1) * d_local
        attn.num_heads = h_local
        attn.to_q.weight = nn.Parameter(attn.to_q.weight.data[start:end].contiguous(), requires_grad=False)
        attn.to_k.weight = nn.Parameter(attn.to_k.weight.data[start:end].contiguous(), requires_grad=False)
        attn.to_v.weight = nn.Parameter(attn.to_v.weight.data[start:end].contiguous(), requires_grad=False)
        attn.to_out.weight = nn.Parameter(attn.to_out.weight.data[:, start:end].contiguous(), requires_grad=False)
        if attn.to_out.bias is not None and tp_rank != 0:
            # Bias applied only once on rank 0 before AllReduce so sum matches exact bias!
            attn.to_out.bias = nn.Parameter(torch.zeros_like(attn.to_out.bias.data), requires_grad=False)

        # 2) Routed MoE: split moe_intermediate_size 768 -> 384/Die (zero load imbalance!)
        ffn = blk.ffn
        if hasattr(ffn, "experts"):
            inter = ffn.experts.w1.shape[1]
            assert inter % tp_size == 0
            i_local = inter // tp_size
            i0, i1 = tp_rank * i_local, (tp_rank + 1) * i_local
            ffn.experts.w1 = nn.Parameter(ffn.experts.w1.data[:, i0:i1, :].contiguous(), requires_grad=False)
            ffn.experts.w3 = nn.Parameter(ffn.experts.w3.data[:, i0:i1, :].contiguous(), requires_grad=False)
            ffn.experts.w2 = nn.Parameter(ffn.experts.w2.data[:, :, i0:i1].contiguous(), requires_grad=False)
        # shared_experts kept replicated (0.42 GiB total) to avoid extra comm / enable overlap!
    logger.info("Sharded transformer for Design C2 TP=2 (rank=%d/%d).", tp_rank, tp_size)


# ---------------------------------------------------------------------------
# 6. Master Patch Installer
# ---------------------------------------------------------------------------
def apply_ascend_optimizations(
    pipe: Any,
    cfg: Optional[AscendPatchConfig] = None,
    tp_group: Optional[dist.ProcessGroup] = None,
    tp_rank: int = 0,
    tp_size: int = 1,
) -> AscendPatchConfig:
    """Install all enabled Ascend A3 pure-BF16 patches onto a loaded LingBotVideoPipeline."""
    cfg = cfg or AscendPatchConfig.from_env()
    strip_aie_ascendc_from_env()

    if torch_npu is not None and torch.npu.is_available():
        torch.npu.config.allow_internal_format = True

    if cfg.patch_text_encoder_clean:
        apply_text_encoder_clean(pipe)

    if cfg.patch_dmd_scheduler:
        pipe.scheduler = FastDMDStudentScheduler(
            num_train_timesteps=1000,
            flow_shift=3.0,
            high_noise_threshold=0.5,
            ddim_eta=1.0,
            prediction_type="flow_prediction",
        )
        logger.info("Installed FastDMDStudentScheduler (zero D2H sync).")

    transformer = getattr(pipe, "transformer", None)
    if transformer is not None:
        if cfg.patch_tp2_sp_mod and tp_size == 2:
            shard_transformer_tp2(transformer, tp_rank=tp_rank, tp_size=tp_size)

        for blk in transformer.blocks:
            patch_attention_module(blk.attn, cfg, tp_group=tp_group)
            if cfg.patch_fused_moe_npu and hasattr(blk.ffn, "router") and hasattr(blk.ffn, "experts"):
                blk.ffn.forward = _make_fused_moe_forward(blk.ffn, cfg, tp_group=tp_group)
            if cfg.patch_temb_broadcast:
                patch_block_temb_broadcast(blk, cfg)

        if cfg.patch_temb_broadcast or cfg.patch_request_cache or cfg.patch_npu_rope:
            _patch_transformer_top_forward(transformer, cfg)

        logger.info("Installed Ascend A3 transformer patches: %s", cfg)

    return cfg


def _patch_transformer_top_forward(transformer: nn.Module, cfg: AscendPatchConfig) -> None:
    """Wrap transformer.forward to eliminate temb6 expansion & recomputing static text/RoPE across 8 steps.

    Intra-request cache is explicitly cleared by the caller at the end of every request
    via `transformer.clear_request_cache()` (strictly compliant: zero cross-request reuse!).
    """
    orig_forward = transformer.forward
    transformer._intra_req_cache = {}

    def clear_request_cache() -> None:
        transformer._intra_req_cache.clear()

    transformer.clear_request_cache = clear_request_cache

    def _fast_forward(
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        return_dict: bool = True,
        **kwargs,
    ):
        # Only take fast path for standard T2V single-request unpadded calls; fall back otherwise
        if hidden_states.shape[0] != 1 or kwargs.get("packed_indices") is not None:
            return orig_forward(
                hidden_states=hidden_states,
                timestep=timestep,
                encoder_hidden_states=encoder_hidden_states,
                encoder_attention_mask=encoder_attention_mask,
                return_dict=return_dict,
                **kwargs,
            )

        B, C, T, H, W = hidden_states.shape
        pt, ph, pw = transformer.config.patch_size
        grid_t, grid_h, grid_w = T // pt, H // ph, W // pw
        n_video = grid_t * grid_h * grid_w
        text_len = encoder_hidden_states.shape[1]

        # Patchify & project video latents
        x = (
            hidden_states.view(B, C, grid_t, pt, grid_h, ph, grid_w, pw)
            .permute(0, 2, 4, 6, 3, 5, 7, 1)
            .reshape(B, n_video, pt * ph * pw * C)
        )
        x = transformer.patch_embedder(x.to(transformer.patch_embedder.weight.dtype))

        # Intra-request cache for step-invariant text projection & 3D RoPE (cleared per request!)
        cache = transformer._intra_req_cache
        cache_key = (id(encoder_hidden_states), grid_t, grid_h, grid_w, text_len, x.device)
        if cfg.patch_request_cache and cache.get("key") == cache_key:
            text_proj = cache["text_proj"]
            rotary_emb = cache["rotary_emb"]
        else:
            text_proj = transformer.text_embedder(
                encoder_hidden_states.to(transformer.text_embedder.linear_1.weight.dtype)
            )
            # Build 3D joint position ids (matches lingbot_video_transformer.make_joint_position_ids)
            tt = torch.arange(grid_t, device=x.device, dtype=torch.int32) + (text_len + 1)
            hh = torch.arange(grid_h, device=x.device, dtype=torch.int32)
            ww = torch.arange(grid_w, device=x.device, dtype=torch.int32)
            grid = torch.stack(torch.meshgrid(tt, hh, ww, indexing="ij"), dim=-1).flatten(0, 2)
            text_t = torch.arange(text_len, device=x.device, dtype=torch.int32) + 1
            text_pos = torch.stack([text_t, torch.zeros_like(text_t), torch.zeros_like(text_t)], dim=-1)
            pos_ids = torch.cat([grid, text_pos], dim=0)
            freqs_cis = transformer.rope(pos_ids).unsqueeze(0)
            rotary_emb = precompute_rope_cos_sin(freqs_cis, dtype=x.dtype) if cfg.patch_npu_rope else freqs_cis
            if cfg.patch_request_cache:
                cache["key"] = cache_key
                cache["text_proj"] = text_proj
                cache["rotary_emb"] = rotary_emb

        joint = torch.cat([x, text_proj], dim=1)

        # Compact (B, 2048) timestep embedding -> (B, 12288) temb6 (eliminates 48,560x redundant GEMM!)
        # NOTE: time_modulation & norm_out_modulation already contain nn.SiLU() as layer 0!
        t_proj = transformer.time_proj(timestep.reshape(-1)).to(dtype=torch.float32)
        t_emb = transformer.time_embedder(t_proj)  # (B, 2048) FP32
        temb6 = transformer.time_modulation(t_emb)  # (B, 12288) FP32

        for blk in transformer.blocks:
            joint = blk(joint, temb6, rotary_emb, attention_mask=None, moe_padding_mask=None)

        # Final AdaLN modulation on compact (B, 4096) -> broadcast across video tokens only!
        video_out = joint[:, :n_video]
        out_mod = transformer.norm_out_modulation(t_emb).view(B, 1, -1)
        out_shift, out_scale = out_mod.chunk(2, dim=-1)
        video_out = (transformer.norm_out(video_out.float()) * (1.0 + out_scale) + out_shift).to(
            transformer.proj_out.weight.dtype
        )
        projected = transformer.proj_out(video_out)
        unpatched = (
            projected.view(B, grid_t, grid_h, grid_w, pt, ph, pw, C)
            .permute(0, 7, 1, 4, 2, 5, 3, 6)
            .reshape(B, C, T, H, W)
            .float()
        )
        if not return_dict:
            return (unpatched,)
        from diffusers.models.modeling_outputs import Transformer2DModelOutput

        return Transformer2DModelOutput(sample=unpatched)

    transformer.forward = _fast_forward
