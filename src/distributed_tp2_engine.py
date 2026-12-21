"""Dual-Die (TP=2) Full-Residency Pure-BF16 Engine for LingBot-Video-MoE-DMD-30B-A3B on Ascend A3.

Key engineering highlights (all empirically verified on Ascend910_9362):
  1. CPU-first TP=2 weight sharding BEFORE moving to NPU -> ~36.8 GiB Rank 0 / ~28.6 GiB Rank 1
     (eliminates load-time OOM on 61.3 GiB Dies and enables 100% HBM residency with ZERO offload).
  2. Pure-BF16 CANN fused chain:
     - npu_moe_gating_top_k (2.56 ms, bitwise 0.0 error vs reference)
     - npu_moe_init_routing_v2(active_expert_range=[0, 128], expert_capacity=0)
     - Pre-fused & pre-transposed FRACTAL_NZ w13 / w2_t + npu_grouped_matmul + npu_swiglu
       + npu_moe_token_unpermute (12.71 ms/layer @ S=49k, cos=0.999991)
     - MoE dist.all_reduce(async_op=True) overlapped with replicated shared_experts(ffn_in)
     - FIAS v2 BNSD_BSND (inner_precise=1, 76.49 ms/layer, max=0.0 vs ip=0)
     - temb6 compact (1, 2048)->(1, 12288) broadcast (2.30 ms vs 50.55 ms, -4.48 GiB HBM)
     - Per-step text_proj and per-request 3D RoPE (npu_rotary_mul, 0.466 ms)
     - Zero-sync FastDMDStudentScheduler (exact 8-step DDIM->Euler geometry)
  3. Wan 3D VAE 121-frame acceleration:
     - Supports 1die_fp32 (13.08s), 1die_bf16 (6.10s), 2die_fp32 (~6.5s), 2die_bf16 (~3.06s)
       via width-halo spatial split across NPU:0 and NPU:1 + on-NPU uint8 quantization (4x less D2H).
  4. Strict compliance: ZERO quantization, ZERO weight changes, ZERO step/token skipping,
     ZERO cross-request state (intra-request cache cleared in finally: block every request).
"""

from __future__ import annotations

import datetime as dt
import gc
import io
import json
import logging
import math
import os
import pathlib
import queue
import subprocess
import sys
import threading
import time
from typing import Any, Optional

import av
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

try:
    import torch_npu  # type: ignore
except ImportError:
    torch_npu = None

from .turn6_schedule import peer_edges
from .stream_schedule_turbo import (
    peer_edges_tail_wave,
    run_striped_peer_outproj_post1,
)
from .dmd_scheduler import FastDMDStudentScheduler
from .lingbot_ascend_patches import (
    AscendPatchConfig,
    _apply_npu_rmsnorm,
    _maybe_cast_nz,
    _run_pure_bf16_attn,
    apply_rope_fast,
    precompute_rope_cos_sin,
    shard_transformer_tp2,
    strip_aie_ascendc_from_env,
)
from .prompt_and_mp4_utils import (
    StageTimer,
    encode_rgb_frames_to_mp4_bytes,
    normalize_structured_prompt,
    verify_mp4_ftyp,
)
from .triton_ascend_kernels import (
    TRITON_AVAILABLE,
    triton_bnsd_depad_to_2d,
    triton_bnsd_scale_slice_to_2d,
    triton_bnsd_scale_to_2d,
    triton_ep2_dyn_swiglu,
    triton_ep2_local_unpermute_postres3_adaln,
    triton_ep2_ridx_probs_mask,
    triton_ep2_router_prep,
    triton_fused_adaln,
    triton_fused_post_res,
    triton_fused_post_res3,
    triton_fused_post_res3_and_adaln,
    triton_fused_post_res_and_adaln,
    triton_fused_qkv_bnsd_qknorm_fp32,
    triton_fused_qkv_bnsd_qknorm_packed_fp32,
    triton_fused_qkv_bnsd_qknorm_packed_offset_pad_fp32,
    triton_fused_qkv_qknorm_halfrope_offset_pad_fp32,
)
from .vae_turbo import patch_wan_vae_turbo, warmup_vae_triton_kernels
from .exact_zero_comm_2die_vae import exact_2die_decode_context, patch_wan_vae_exact_2die
# === V17_RING_SP2_PATCH_APPLIED ===
from .ring_sp2_attention import (
    StaticRingKvPool,
    alloc_ring_sp2_ctx,
    calibrate_ring_sp2_l2_workspaces,
    load_t13_ring_sp2_library,
    make_t13_ring_sp2_fa_fns,
    prepare_ring_sp2_attn_weights,
    run_ring_sp2_attention_and_post1,
    run_ring_sp2_cross_layer_post2_qkv_halfrope,
    should_replicate_key_ring_sp2,
    slice_ring_sp2_half_rope,
)

logger = logging.getLogger("lingbot.tp2_engine")

_WORKER_TRACE_PATH = os.environ.get("LINGBOT_WORKER_TRACE_FILE", "/tmp/lingbot_worker_trace.log")


def _worker_trace(msg: str) -> None:
    """Append a compact timestamped boot/failure breadcrumb for container diagnostics."""
    try:
        ts = time.strftime("%H:%M:%S")
        with open(_WORKER_TRACE_PATH, "a", encoding="utf-8") as f:
            f.write(f"[{ts} pid={os.getpid()}] {msg}\n")
    except Exception:
        pass


def _probe_triton_all_subprocess(
    device_str: str,
    project_root: str,
    include_post_res3: bool = False,
    include_w8_laser: bool = False,
    include_halfrope: bool = False,
    laser_fp16_qk: bool = False,
    include_ep2_swiglu: bool = False,
) -> tuple[bool, bool, bool, bool, bool]:
    """Run ONE isolated subprocess probe to compile & verify active DiT, Laser, VAE, and HalfRope Triton kernels.

    Each stage flushes a ``TRITON_STAGE <name>=1`` marker immediately upon completion and
    newer experimental kernels (HalfRope) run LAST in an independent try/except block.
    Even if Triton/BiShengIR triggers a hard C++ SIGSEGV/SIGABRT on a newer kernel under
    a different CANN version, already-verified core/Laser/VAE stages survive intact and
    the vLLM-Omni DiffusionWorker process is never terminated.
    """
    post_res3_block = (
        "    s3 = torch.randn(32, 2048, device=dev, dtype=torch.bfloat16)\n"
        "    y5 = triton_fused_post_res3(x, s1, s2, w, v, sub3=s3)\n"
        "    y5n = triton_fused_post_res3(x, s1, s2, w, v, sub3=None)\n"
        "    y6a, y6b = triton_fused_post_res3_and_adaln(x, s1, s2, w, v, w, v, v, sub3=s3)\n"
        "    y6c, y6d = triton_fused_post_res3_and_adaln(x, s1, s2, w, v, w, v, v, sub3=None)\n"
        "    assert torch.isfinite(y5).all() and torch.isfinite(y5n).all() and torch.isfinite(y6a).all() and torch.isfinite(y6d).all()\n"
        if include_post_res3
        else ""
    )
    laser_stage_block = ""
    if include_w8_laser:
        qk_init_line = (
            "        qk_p_l = torch.empty(1, 16, 128, 128, device=dev, dtype=torch.float16)\n"
            if laser_fp16_qk
            else "        qk_p_l = qk_p\n"
        )
        laser_stage_block = (
            "if dit_ok:\n"
            "    try:\n"
            "        v_f16 = torch.empty(1, 8, 128, 128, device=dev, dtype=torch.float16)\n"
            + qk_init_line
            + "        triton_fused_qkv_bnsd_qknorm_packed_offset_pad_fp32(qkv, wd, wd, qk_p_l, v_f16, num_heads=8, head_dim=128, s_offset=0, zero_tail_end=128, inv_scale=0.25)\n"
            "        o_b16 = torch.randn(1, 8, 128, 128, device=dev, dtype=torch.bfloat16)\n"
            "        o_f16 = torch.randn(1, 8, 128, 128, device=dev, dtype=torch.float16)\n"
            "        triton_bnsd_scale_to_2d(o_b16, o2d, 64, 128, 64, 4.0, 8, 128)\n"
            "        triton_bnsd_scale_to_2d(o_f16, o2d, 64, 128, 64, 4.0, 8, 128)\n"
            "        triton_bnsd_scale_slice_to_2d(o_b16, o2d[:32], 0, 32, 64, 128, 4.0, 8, 128)\n"
            "        triton_bnsd_scale_slice_to_2d(o_f16, o2d[32:], 32, 32, 64, 128, 4.0, 8, 128)\n"
            "        torch.npu.synchronize(dev)\n"
            "        assert torch.isfinite(v_f16).all() and torch.isfinite(o2d).all()\n"
            "        laser_ok = True\n"
            "        print('TRITON_STAGE laser=1', flush=True)\n"
            "    except Exception as exc:\n"
            "        print(f'TRITON_LASER_ERR={exc}', flush=True)\n"
        )
    halfrope_stage_block = ""
    if include_halfrope:
        hr_laser_lines = (
            "            q_hr_l = torch.empty(1, 8, 128, 128, device=dev, dtype=torch.float16)\n"
            "            k_hr_l = torch.empty(1, 8, 128, 128, device=dev, dtype=torch.float16)\n"
            "            triton_fused_qkv_qknorm_halfrope_offset_pad_fp32(qkv, wd, wd, cs_h, sn_h, q_hr_l, k_hr_l, v_f16, num_heads=8, head_dim=128, s_offset=0, zero_tail_end=128, inv_scale=0.25)\n"
            if laser_fp16_qk
            else "            triton_fused_qkv_qknorm_halfrope_offset_pad_fp32(qkv, wd, wd, cs_h, sn_h, q_hr, k_hr, v_f16, num_heads=8, head_dim=128, s_offset=0, zero_tail_end=128, inv_scale=0.25)\n"
        )
        halfrope_stage_block = (
            "if dit_ok:\n"
            "    try:\n"
            "        q_hr = torch.empty(1, 8, 128, 128, device=dev, dtype=torch.bfloat16)\n"
            "        k_hr = torch.empty(1, 8, 128, 128, device=dev, dtype=torch.bfloat16)\n"
            "        cs_h = torch.ones(128, 64, device=dev, dtype=torch.bfloat16)\n"
            "        sn_h = torch.zeros(128, 64, device=dev, dtype=torch.bfloat16)\n"
            "        triton_fused_qkv_qknorm_halfrope_offset_pad_fp32(qkv, wd, wd, cs_h, sn_h, q_hr, k_hr, v_p, num_heads=8, head_dim=128, s_offset=0, zero_tail_end=128, inv_scale=1.0)\n"
            "        if laser_ok:\n"
            + hr_laser_lines
            + "        torch.npu.synchronize(dev)\n"
            "        assert torch.isfinite(q_hr).all() and torch.isfinite(k_hr).all()\n"
            "        halfrope_ok = True\n"
            "        print('TRITON_STAGE halfrope=1', flush=True)\n"
            "    except Exception as exc:\n"
            "        print(f'TRITON_HALFROPE_ERR={exc}', flush=True)\n"
        )
    ep2_swiglu_stage_block = ""
    if include_ep2_swiglu:
        ep2_swiglu_stage_block = (
            "if dit_ok:\n"
            "    try:\n"
            "        from src.triton_ascend_kernels import triton_ep2_dyn_swiglu, triton_ep2_router_prep, triton_ep2_ridx_probs_mask\n"
            "        gu_ep = torch.randn(512, 1536, device=dev, dtype=torch.bfloat16)\n"
            "        et_ep = torch.full((64,), 4, device=dev, dtype=torch.int64)\n"
            "        ao_ep = torch.empty(512, 768, device=dev, dtype=torch.bfloat16)\n"
            "        triton_ep2_dyn_swiglu(gu_ep, et_ep, ao_ep)\n"
            "        r_idx_p = torch.randint(0, 128, (64, 8), device=dev, dtype=torch.int32)\n"
            "        r_sc_p = torch.rand(64, 8, device=dev, dtype=torch.float32)\n"
            "        idx_ep_p, sc_bf_p = triton_ep2_router_prep(r_idx_p, r_sc_p, half_e=64)\n"
        "        idx_i16_p = torch.empty(64, 8, device=dev, dtype=torch.int16)\n"
        "        triton_ep2_router_prep(r_idx_p, r_sc_p, half_e=64, idx_out=idx_ep_p, sc_out=sc_bf_p, idx_i16_out=idx_i16_p)\n"
            "        ridx_in_p = torch.randint(-1, 512, (512,), device=dev, dtype=torch.int32)\n"
            "        rc_p, pm_p = triton_ep2_ridx_probs_mask(ridx_in_p, idx_ep_p, sc_bf_p, 0, 64)\n"
            "        rc_p1, pm_p1 = triton_ep2_ridx_probs_mask(ridx_in_p, idx_ep_p, sc_bf_p, 64, 128)\n"
            "        torch.npu.synchronize(dev)\n"
            "        assert torch.isfinite(ao_ep[:256]).all() and torch.isfinite(pm_p).all() and torch.isfinite(pm_p1).all()\n"
            "        ep2_swiglu_ok = True\n"
            "        print('TRITON_STAGE ep2_swiglu=1', flush=True)\n"
            "    except Exception as exc:\n"
            "        print(f'TRITON_EP2_SWIGLU_ERR={exc}', flush=True)\n"
        )
    body = (
        "import sys, torch, torch_npu; "
        f"sys.path.insert(0, {project_root!r}); "
        f"dev = torch.device({device_str!r}); "
        "torch.npu.set_device(dev); "
        "dit_ok = False; laser_ok = False; halfrope_ok = False; vae_ok = False; ep2_swiglu_ok = False\n"
        "try:\n"
        "    from src.triton_ascend_kernels import ("
        "TRITON_AVAILABLE, triton_bnsd_depad_to_2d, triton_bnsd_scale_slice_to_2d, triton_bnsd_scale_to_2d, triton_fused_adaln, triton_fused_post_res, "
        "triton_fused_post_res3, triton_fused_post_res3_and_adaln, "
        "triton_fused_post_res_and_adaln, triton_fused_qkv_bnsd_qknorm_fp32, "
        "triton_fused_qkv_bnsd_qknorm_packed_offset_pad_fp32, triton_fused_qkv_qknorm_halfrope_offset_pad_fp32)\n"
        "    assert TRITON_AVAILABLE\n"
        "    x = torch.randn(32, 2048, device=dev, dtype=torch.bfloat16)\n"
        "    s1 = torch.randn(32, 2048, device=dev, dtype=torch.bfloat16)\n"
        "    s2 = torch.randn(32, 2048, device=dev, dtype=torch.bfloat16)\n"
        "    w = torch.ones(2048, device=dev, dtype=torch.float32)\n"
        "    v = torch.ones(2048, device=dev, dtype=torch.float32)\n"
        "    y1 = triton_fused_adaln(x, w, v, v)\n"
        "    y2 = triton_fused_post_res(x, s1, w, v, sub2=s2)\n"
        "    y3a, y3b = triton_fused_post_res_and_adaln(x, s1, w, v, w, v, v, sub2=None)\n"
        "    y4a, y4b = triton_fused_post_res_and_adaln(x, s1, w, v, w, v, v, sub2=s2)\n"
        "    rf32_p = torch.empty((32, 2048), device=dev, dtype=torch.float32)\n"
        "    y3r, y3rb = triton_fused_post_res_and_adaln(x, s1, w, v, w, v, v, sub2=None, router_f32=rf32_p)\n"
        "    y4r, y4rb = triton_fused_post_res_and_adaln(x, s1, w, v, w, v, v, sub2=s2, router_f32=rf32_p)\n"
        "    del rf32_p\n"
        + post_res3_block
        + "    qkv = torch.randn(1, 64, 3 * 8 * 128, device=dev, dtype=torch.bfloat16)\n"
        "    wd = torch.ones(128, device=dev, dtype=torch.float32)\n"
        "    q, k, vv = triton_fused_qkv_bnsd_qknorm_fp32(qkv, wd, wd, num_heads=8, head_dim=128)\n"
        "    qk_p = torch.empty(1, 16, 128, 128, device=dev, dtype=torch.bfloat16)\n"
        "    v_p = torch.empty(1, 8, 128, 128, device=dev, dtype=torch.bfloat16)\n"
        "    triton_fused_qkv_bnsd_qknorm_packed_offset_pad_fp32(qkv, wd, wd, qk_p, v_p, num_heads=8, head_dim=128, s_offset=0, zero_tail_end=128)\n"
        "    o_b = torch.randn(1, 8, 128, 128, device=dev, dtype=torch.bfloat16)\n"
        "    m_b = torch.ones(1, 8, 128, 8, device=dev, dtype=torch.float32) * 2.0\n"
        "    u_b = torch.ones(1, 8, 128, 8, device=dev, dtype=torch.float32) * 100.0\n"
        "    o2d = torch.empty(64, 1024, device=dev, dtype=torch.bfloat16)\n"
        "    triton_bnsd_depad_to_2d(o_b, m_b, u_b, o2d, 64, 128, 64, 64, 8, 128)\n"
        "    torch.npu.synchronize(dev)\n"
        "    assert torch.isfinite(y1).all() and torch.isfinite(y2).all() and torch.isfinite(y3a).all() and torch.isfinite(y4b).all()\n"
        "    assert torch.isfinite(q).all() and torch.isfinite(qk_p).all() and torch.isfinite(o2d).all()\n"
        "    dit_ok = True\n"
        "    print('TRITON_STAGE dit=1', flush=True)\n"
        "except Exception as exc:\n"
        "    print(f'TRITON_DIT_ERR={exc}', flush=True)\n"
        + laser_stage_block
        + "try:\n"
        "    from src.vae_turbo import warmup_vae_triton_kernels\n"
        "    vae_ok = bool(warmup_vae_triton_kernels(dev))\n"
        "    if vae_ok:\n"
        "        print('TRITON_STAGE vae=1', flush=True)\n"
        "except Exception as exc:\n"
        "    print(f'TRITON_VAE_ERR={exc}', flush=True)\n"
        + halfrope_stage_block
        + ep2_swiglu_stage_block
        + "print(f'TRITON_ALL_RESULT dit={int(dit_ok)} laser={int(laser_ok)} halfrope={int(halfrope_ok)} vae={int(vae_ok)} ep2={int(ep2_swiglu_ok)}', flush=True)\n"
    )

    env = dict(os.environ)
    env["ENABLE_LINGBOT_ASCEND_PLUGIN"] = "0"
    probe_timeout = int(os.environ.get("LINGBOT_TRITON_PROBE_TIMEOUT", "240"))
    try:
        proc = subprocess.run(
            [sys.executable, "-c", body],
            env=env,
            capture_output=True,
            text=True,
            timeout=probe_timeout,
        )
        out = (proc.stdout or "") + "\n" + (proc.stderr or "")
        has_result = "TRITON_ALL_RESULT" in out
        dit_ok = ("TRITON_STAGE dit=1" in out) or (has_result and "dit=1" in out)
        laser_ok = (
            bool(include_w8_laser)
            and (("TRITON_STAGE laser=1" in out) or (has_result and "laser=1" in out))
        )
        halfrope_ok = (
            bool(include_halfrope)
            and (("TRITON_STAGE halfrope=1" in out) or (has_result and "halfrope=1" in out))
        )
        vae_ok = ("TRITON_STAGE vae=1" in out) or (has_result and "vae=1" in out)
        ep2_ok = (
            bool(include_ep2_swiglu)
            and (("TRITON_STAGE ep2_swiglu=1" in out) or (has_result and "ep2=1" in out))
        )
        if proc.returncode == 0 and has_result:
            _worker_trace(
                f"triton_probe(all) OK dit={dit_ok} laser={laser_ok} halfrope={halfrope_ok} vae={vae_ok} ep2={ep2_ok} on {device_str}"
            )
            return dit_ok, laser_ok, halfrope_ok, vae_ok, ep2_ok
        err_tail = out.strip()[-600:]
        logger.warning(
            "Isolated Triton-all probe exited rc=%s (preserved stages: dit=%s laser=%s halfrope=%s vae=%s ep2=%s): %s",
            proc.returncode,
            dit_ok,
            laser_ok,
            halfrope_ok,
            vae_ok,
            ep2_ok,
            err_tail,
        )
        _worker_trace(
            f"triton_probe(all) PARTIAL/FAIL rc={proc.returncode} dit={dit_ok} laser={laser_ok} "
            f"halfrope={halfrope_ok} vae={vae_ok} ep2={ep2_ok}: {err_tail[:240]}"
        )
        return dit_ok, laser_ok, halfrope_ok, vae_ok, ep2_ok
    except Exception as exc:
        logger.warning("Isolated Triton-all probe exception: %s", exc)
        _worker_trace(f"triton_probe(all) EXC: {exc}")
        return False, False, False, False, False


def _dispatch_bnsd_bf16_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    num_heads: int,
    scale: float,
    kernel: str,
) -> torch.Tensor:
    """Execute pure-BF16 BNSD attention using the startup-verified fastest working kernel -> [B, S, N, D]."""
    if kernel == "fias2_bnsd_bsnd":
        return torch_npu.npu_fused_infer_attention_score_v2(
            q,
            k,
            v,
            num_query_heads=num_heads,
            num_key_value_heads=num_heads,
            input_layout="BNSD_BSND",
            softmax_scale=scale,
            sparse_mode=0,
            inner_precise=1,
        )[0]
    if kernel == "fa_v3_bnsd":
        return torch_npu.npu_fusion_attention_v3(
            q,
            k,
            v,
            head_num=num_heads,
            input_layout="BNSD",
            scale=scale,
            keep_prob=1.0,
            inner_precise=1,
        )[0].transpose(1, 2)
    if kernel == "fa_bnsd":
        return torch_npu.npu_fusion_attention(
            q,
            k,
            v,
            head_num=num_heads,
            input_layout="BNSD",
            scale=scale,
            keep_prob=1.0,
            inner_precise=1,
        )[0].transpose(1, 2)
    return F.scaled_dot_product_attention(q, k, v, is_causal=False, scale=scale).transpose(1, 2)

PROMPT_TEMPLATE = (
    "<|im_start|>system\nGiven a user input that may include a text prompt alone, "
    "a text prompt with an image reference, or a text prompt with a video reference "
    'or a video reference alone, generate an "Enhanced prompt" that provides detailed '
    "visual descriptions suitable for video generation. Evaluate the level of detail "
    "in the user's input: if it is simple, enrich it by adding specifics about colors, "
    "shapes, sizes, textures, lighting, motion dynamics, camera movement, temporal "
    "progression, and spatial relationships to create vivid, concrete, and temporally "
    "coherent scenes to create vivid and concrete scenes. Please generate only the "
    "enhanced description for the prompt below and avoid including any additional "
    "commentary or evaluations:<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n"
    "<|im_start|>assistant\n"
)

FP32_SEGMENTS = frozenset(
    {
        "time_embedder",
        "time_modulation",
        "scale_shift_table",
        "norm",
        "norm1",
        "norm2",
        "norm_q",
        "norm_k",
        "norm_post_attn",
        "norm_post_ffn",
        "norm_out",
        "norm_out_modulation",
        "router",
    }
)


def _should_keep_fp32(param_name: str) -> bool:
    return any(seg in FP32_SEGMENTS for seg in param_name.split("."))


def _make_fused_shared_experts(shared_mod: nn.Module, enable_nz: bool, device: torch.device):
    """Fuse shared_experts gate_proj+up_proj into one FRACTAL_NZ GEMM + npu_swiglu + NZ down_proj."""
    wg = shared_mod.gate_proj.weight.data.to(device=device, dtype=torch.bfloat16)
    wu = shared_mod.up_proj.weight.data.to(device=device, dtype=torch.bfloat16)
    wd = shared_mod.down_proj.weight.data.to(device=device, dtype=torch.bfloat16)
    # [V20_SHDN_POST2_WEIGHTS]
    if device.type == 'npu' and wd.shape == (2048, 768) and (os.environ.get('ENABLE_V20_SHDN_POST2', '0') == '1' or os.environ.get('V20_SHDN_SO', '').strip()):
        _v20_shdn_mode = os.environ.get('V20_SHDN_MODE', 'nz').strip().lower()
        if _v20_shdn_mode == 'cm':
            shared_mod._v20_w_dn_cm = wd.clone().contiguous()
        elif _v20_shdn_mode == 'both':
            shared_mod._v20_w_dn_cm = wd.clone().contiguous()
            _wd_t_nd = wd.t().contiguous()
            torch_npu.npu.config.allow_internal_format = True
            shared_mod._v20_w_dn_t_nz = torch_npu.npu_format_cast(_wd_t_nd, 29)
            del _wd_t_nd
        else:
            _wd_t_nd = wd.t().contiguous()
            torch_npu.npu.config.allow_internal_format = True
            shared_mod._v20_w_dn_t_nz = torch_npu.npu_format_cast(_wd_t_nd, 29)
            del _wd_t_nd
    w_gu = _maybe_cast_nz(torch.cat([wg, wu], dim=0).contiguous(), enable_nz)
    w_dn = _maybe_cast_nz(wd.contiguous(), enable_nz)
    shared_mod._ascend_w_gu = w_gu
    shared_mod._ascend_w_dn = w_dn
    shared_mod.gate_proj.weight = nn.Parameter(torch.empty(0, device=device, dtype=torch.bfloat16), requires_grad=False)
    shared_mod.up_proj.weight = nn.Parameter(torch.empty(0, device=device, dtype=torch.bfloat16), requires_grad=False)
    shared_mod.down_proj.weight = nn.Parameter(torch.empty(0, device=device, dtype=torch.bfloat16), requires_grad=False)

    use_npu_swiglu = device.type == "npu" and torch_npu is not None and hasattr(torch_npu, "npu_swiglu")

    def _sh_fwd(x: torch.Tensor) -> torch.Tensor:
        gu = F.linear(x, shared_mod._ascend_w_gu)
        if use_npu_swiglu:
            act = torch_npu.npu_swiglu(gu, dim=-1)
        else:
            g, u = gu.chunk(2, dim=-1)
            act = F.silu(g) * u
        return F.linear(act, shared_mod._ascend_w_dn)

    shared_mod.forward = _sh_fwd
    return _sh_fwd


def _run_router_fast(
    tokens_2d: torch.Tensor,
    router: nn.Module,
    use_npu_router: bool,
    renorm_val: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run FP32-exact group-limited sigmoid top-k router -> (top_indices_i32, top_scores_bf16)."""
    if use_npu_router and tokens_2d.device.type == "npu":
        with torch.amp.autocast(device_type="npu", enabled=False):
            logits = F.linear(tokens_2d.float(), router.weight.float())
        top_scores_f32, top_indices, _ = torch_npu.npu_moe_gating_top_k(
            logits,
            k=int(router.top_k),
            bias=router.e_score_correction_bias.float(),
            k_group=int(router.topk_group or 2),
            group_count=int(router.n_group or 4),
            group_select_mode=1,
            renorm=renorm_val,
            norm_type=1,
            out_flag=False,
            routed_scaling_factor=float(router.route_scale),
            eps=1e-20,
        )
        return top_indices.to(torch.int32), top_scores_f32.to(tokens_2d.dtype)
    top_indices, top_scores = router(tokens_2d)
    return top_indices.to(torch.int32), top_scores.to(tokens_2d.dtype)


def _run_grouped_experts_only(
    tokens_2d: torch.Tensor,
    top_indices_i32: torch.Tensor,
    top_scores_bf16: torch.Tensor,
    block_moe: nn.Module,
    split_item: int,
    sc_wait_work: Any = None,
    act_buf_ep: Optional[torch.Tensor] = None,
    zero_sc: Optional[torch.Tensor] = None,
    s_aux: Any = None,
    idx_already_ep2: bool = False,
) -> torch.Tensor:
    """Run fused NPU routed experts on [S, H] given precomputed (top_indices_i32, top_scores_bf16)."""
    num_tokens = tokens_2d.shape[0]
    num_experts = int(block_moe.router.num_experts)
    top_k = int(block_moe.router.top_k)
    is_ep2 = bool(getattr(block_moe, "_ascend_ep2", False))
    if tokens_2d.device.type == "npu" and torch_npu is not None:
        if is_ep2:
            ep_rank = int(getattr(block_moe, "_ascend_ep2_rank", 0))
            half_e = num_experts // 2
            e_lo, e_hi = ep_rank * half_e, (ep_rank + 1) * half_e
            if idx_already_ep2:
                idx_ep = top_indices_i32
            elif half_e == 64:
                idx_ep = ((top_indices_i32 & 1) << 6) | (top_indices_i32 >> 1)
            else:
                idx_ep = (top_indices_i32 & 1) * half_e + (top_indices_i32 >> 1)
            exp_x, exp_row_idx, exp_tokens, _ = torch_npu.npu_moe_init_routing_v2(
                tokens_2d,
                idx_ep,
                active_num=num_tokens * top_k,
                expert_capacity=0,
                expert_num=num_experts,
                drop_pad_mode=0,
                expert_tokens_num_type=1,
                expert_tokens_num_flag=True,
                active_expert_range=[e_lo, e_hi],
                quant_mode=-1,
                row_idx_type=0,
            )
            gl = exp_tokens if exp_tokens.dtype == torch.int64 else exp_tokens.to(torch.int64)
            gate_up = torch_npu.npu_grouped_matmul(
                [exp_x],
                [block_moe._ascend_w13_t],
                group_list=gl,
                split_item=split_item,
                group_type=0,
                group_list_type=1,
            )[0]
            del exp_x
            if (
                getattr(block_moe, "_ascend_ep2_swiglu_triton", False)
                and gate_up.shape[1] == 1536
                and gl.numel() == 64
            ):
                if act_buf_ep is not None and act_buf_ep.shape[0] >= gate_up.shape[0]:
                    act = act_buf_ep[: gate_up.shape[0]]
                else:
                    act = torch.empty((gate_up.shape[0], 768), device=gate_up.device, dtype=gate_up.dtype)
                triton_ep2_dyn_swiglu(gate_up, gl, act)
            else:
                act = torch_npu.npu_swiglu(gate_up, dim=-1)
            del gate_up
            if sc_wait_work is not None:
                sc_wait_work.wait()
            probs_arg = top_scores_bf16 if top_scores_bf16.dtype == act.dtype else top_scores_bf16.to(act.dtype)
            z_sc = zero_sc if zero_sc is not None else torch.zeros((), device=probs_arg.device, dtype=probs_arg.dtype)
            if s_aux is not None:
                cur_s = torch.npu.current_stream()
                ev_r = torch.npu.Event()
                ev_r.record()
                with torch.npu.stream(s_aux):
                    s_aux.wait_event(ev_r)
                    ridx_c = torch.clamp(exp_row_idx, min=0)
                    probs_m = torch.where((idx_ep >= e_lo) & (idx_ep < e_hi), probs_arg, z_sc)
                exp_row_idx.record_stream(s_aux)
                idx_ep.record_stream(s_aux)
                probs_arg.record_stream(s_aux)
                down = torch_npu.npu_grouped_matmul(
                    [act],
                    [block_moe._ascend_w2_t],
                    group_list=gl,
                    split_item=split_item,
                    group_type=0,
                    group_list_type=1,
                )[0]
                cur_s.wait_stream(s_aux)
                ridx_c.record_stream(cur_s)
                probs_m.record_stream(cur_s)
            else:
                down = torch_npu.npu_grouped_matmul(
                    [act],
                    [block_moe._ascend_w2_t],
                    group_list=gl,
                    split_item=split_item,
                    group_type=0,
                    group_list_type=1,
                )[0]
                ridx_c = torch.clamp(exp_row_idx, min=0)
                probs_m = torch.where((idx_ep >= e_lo) & (idx_ep < e_hi), probs_arg, z_sc)
            del act, exp_row_idx
            return torch_npu.npu_moe_token_unpermute(
                down,
                ridx_c,
                probs=probs_m,
                padded_mode=False,
            )
        exp_x, exp_row_idx, exp_tokens, _ = torch_npu.npu_moe_init_routing_v2(
            tokens_2d,
            top_indices_i32,
            active_num=num_tokens * top_k,
            expert_capacity=0,
            expert_num=num_experts,
            drop_pad_mode=0,
            expert_tokens_num_type=1,
            expert_tokens_num_flag=True,
            active_expert_range=[0, num_experts],
            quant_mode=-1,
            row_idx_type=0,
        )
        gl = exp_tokens if exp_tokens.dtype == torch.int64 else exp_tokens.to(torch.int64)
        gate_up = torch_npu.npu_grouped_matmul(
            [exp_x],
            [block_moe._ascend_w13_t],
            group_list=gl,
            split_item=split_item,
            group_type=0,
            group_list_type=1,
        )[0]
        act = torch_npu.npu_swiglu(gate_up, dim=-1)
        down = torch_npu.npu_grouped_matmul(
            [act],
            [block_moe._ascend_w2_t],
            group_list=gl,
            split_item=split_item,
            group_type=0,
            group_list_type=1,
        )[0]
        if sc_wait_work is not None:
            sc_wait_work.wait()
        probs_arg = top_scores_bf16 if top_scores_bf16.dtype == down.dtype else top_scores_bf16.to(down.dtype)
        return torch_npu.npu_moe_token_unpermute(
            down,
            exp_row_idx,
            probs=probs_arg,
            padded_mode=False,
        )
    if sc_wait_work is not None:
        sc_wait_work.wait()
    # CPU vectorized reference fallback (for local unit tests)
    w13_local = block_moe._ascend_w13_t
    w2_local = block_moe._ascend_w2_t
    inter = w2_local.shape[1]
    out = torch.zeros_like(tokens_2d, dtype=torch.float32)
    ep_rank = int(getattr(block_moe, "_ascend_ep2_rank", 0))
    half_e = num_experts // 2
    e_lo = ep_rank * half_e if is_ep2 else 0
    e_hi = (ep_rank + 1) * half_e if is_ep2 else num_experts
    idx_use = (
        top_indices_i32
        if (not is_ep2 or idx_already_ep2)
        else ((top_indices_i32 & 1) * half_e + (top_indices_i32 >> 1))
    )
    for k_i in range(top_k):
        e_ids = idx_use[:, k_i]
        sc = top_scores_bf16[:, k_i].float().unsqueeze(-1)
        for e in e_ids.unique().tolist():
            if e < e_lo or e >= e_hi:
                continue
            m = e_ids == e
            xt = tokens_2d[m]
            le = e - e_lo
            gu = xt @ w13_local[le]
            h = F.silu(gu[:, :inter]) * gu[:, inter:]
            y = h @ w2_local[le]
            out[m] += y.float() * sc[m]
    return out.to(tokens_2d.dtype)


def _make_overlapped_moe_forward(
    block_moe: nn.Module,
    cfg: AscendPatchConfig,
    tp_group: Optional[dist.ProcessGroup],
    device: torch.device,
    ep2_swiglu_triton: bool = False,
):
    """Build pure-BF16 fused MoE forward with async AllReduce overlapped against shared_experts."""
    experts = block_moe.experts
    w1 = experts.w1.data  # [E_local, I_local, H]
    w3 = experts.w3.data  # [E_local, I_local, H]
    w2 = experts.w2.data  # [E_local, H, I_local]

    is_ep2 = bool(
        tp_group is not None
        and dist.is_initialized()
        and dist.get_world_size(tp_group) == 2
        and w1.shape[0] == int(block_moe.router.num_experts) // 2
    )
    block_moe._ascend_ep2 = is_ep2
    block_moe._ascend_ep2_rank = dist.get_rank(tp_group) if is_ep2 else 0
    block_moe._ascend_ep2_swiglu_triton = bool(is_ep2 and ep2_swiglu_triton)

    w13_all = torch.cat([w1, w3], dim=1).transpose(-2, -1).contiguous().to(device=device, dtype=torch.bfloat16)
    w2_all = w2.transpose(-2, -1).contiguous().to(device=device, dtype=torch.bfloat16)
    block_moe._ascend_w13_t = _maybe_cast_nz(w13_all, cfg.patch_weight_nz)
    block_moe._ascend_w2_t = _maybe_cast_nz(w2_all, cfg.patch_weight_nz)
    experts.w1 = nn.Parameter(torch.empty(0, device=device, dtype=torch.bfloat16), requires_grad=False)
    experts.w3 = nn.Parameter(torch.empty(0, device=device, dtype=torch.bfloat16), requires_grad=False)
    experts.w2 = nn.Parameter(torch.empty(0, device=device, dtype=torch.bfloat16), requires_grad=False)

    if block_moe.shared_experts is not None and os.environ.get("FUSED_SHARED_EXPERTS_NZ", "1") == "1":
        _make_fused_shared_experts(block_moe.shared_experts, cfg.patch_weight_nz, device=device)

    split_item = cfg.gmm_split_item
    renorm_val = cfg.router_renorm
    use_npu_router = cfg.patch_fused_router and torch_npu is not None and hasattr(torch_npu, "npu_moe_gating_top_k")
    block_moe._ascend_use_npu_router = use_npu_router
    block_moe._ascend_renorm_val = renorm_val
    block_moe._ascend_split_item = split_item

    def fwd(hidden_states: torch.Tensor, padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        bsz = hidden_states.shape[0]
        tokens = hidden_states.reshape(-1, block_moe.hidden_size)
        top_indices, top_scores = _run_router_fast(tokens, block_moe.router, use_npu_router, renorm_val)

        if padding_mask is not None:
            mask = padding_mask.reshape(-1, 1).to(top_scores.dtype)
            top_scores = top_scores * mask
            top_scores = top_scores / (top_scores.sum(dim=-1, keepdim=True) + 1e-9)
            top_scores = top_scores * float(block_moe.router.route_scale)

        routed_out = _run_grouped_experts_only(tokens, top_indices, top_scores, block_moe, split_item)

        # Overlap HCCL AllReduce of routed_out with local replicated shared_experts compute!
        work = None
        if tp_group is not None:
            work = dist.all_reduce(routed_out, group=tp_group, async_op=True)

        shared_out = block_moe.shared_experts(hidden_states) if block_moe.shared_experts is not None else None
        if work is not None:
            work.wait()

        out = routed_out.reshape(bsz, -1, block_moe.hidden_size)
        if shared_out is not None:
            out = out + shared_out
        return out

    return fwd


def split_latent_width_for_2die(
    latents: torch.Tensor,
    rank: int,
    halo_latent: int = 4,
) -> tuple[torch.Tensor, int, int]:
    """Split [B, C, T, H, W] along width W across 2 Dies with symmetric halo overlap.

    For W=104 (832px, 8x spatial factor) and halo_latent=4 (32px):
      - Rank 0 decodes latent cols [0 : 56] -> pixel cols [0 : 448], keep valid [0 : 416]
      - Rank 1 decodes latent cols [48 : 104] -> pixel cols [384 : 832], keep valid [32 : 448] (= 416 cols)
    Returns (local_latent_slice, trim_left_px, trim_right_px_end).
    """
    w_lat = latents.shape[-1]
    if w_lat % 2 != 0:
        raise ValueError(f"Expected even latent width for 2-Die split, got {w_lat}")
    half = w_lat // 2
    eff_halo = min(int(halo_latent), half)
    scale_x = 8
    if rank == 0:
        sub = latents[..., : half + eff_halo].contiguous()
        return sub, 0, half * scale_x
    sub = latents[..., half - eff_halo :].contiguous()
    return sub, eff_halo * scale_x, (eff_halo + half) * scale_x


def stitch_2die_width_frames_u8(
    local_u8: torch.Tensor,
    rank: int,
    group: Optional[dist.ProcessGroup],
) -> Optional[np.ndarray]:
    """Gather [T, H, W/2, 3] uint8 halves from Rank 0 & Rank 1 onto Rank 0 -> [T, H, W, 3] numpy."""
    if group is None:
        return local_u8.contiguous().cpu().numpy()
    gathered = [torch.empty_like(local_u8) for _ in range(2)]
    dist.all_gather(gathered, local_u8.contiguous(), group=group)
    if rank != 0:
        return None
    full_u8 = torch.cat(gathered, dim=2).contiguous()  # concat along W dim
    return full_u8.cpu().numpy()



def _auto_configure_aic_cores(device: torch.device) -> int:
    """Detect physical Ascend 910C A3 AIC count (20 or 24) once per rank (unified across all native ops)."""
    override = ""
    for k in (
        "V18_FA_AIC_CORES", "T14_AIC_CORES", "T13_AIC_CORES", "T12_AIC_CORES", "T9_AIC_CORES",
        "V19_MOE_AIC_CORES", "V18_MOE_AIC_CORES", "V20_ROUTER_AIC_CORES", "V20_QKV_AIC_CORES",
        "V20_OUTP_AIC_CORES", "V20_SHDN_AIC_CORES",
    ):
        v = os.environ.get(k, "").strip().lower()
        if v in ("20", "24"):
            override = v
            break
    found: list[int] = []
    if device.type == "npu":
        # Tier 1: torch.npu.get_device_properties
        try:
            props = torch.npu.get_device_properties(device)
            for field, factor in (("cube_core_num", 1), ("ai_core_num", 1), ("vector_core_num", 2)):
                cnt = getattr(props, field, None)
                if isinstance(cnt, int) and cnt in (20 * factor, 24 * factor):
                    found.append(int(cnt) // factor)
        except Exception:
            pass
        # Tier 2: torch.npu.get_device_limit (fallback when props omits core counts)
        if not found:
            try:
                dev_idx = device.index if device.index is not None else torch.npu.current_device()
                lim = torch.npu.get_device_limit(dev_idx)
                if isinstance(lim, dict):
                    for field, factor in (("cube_core_num", 1), ("vector_core_num", 2)):
                        cnt = lim.get(field)
                        if isinstance(cnt, int) and cnt in (20 * factor, 24 * factor):
                            found.append(int(cnt) // factor)
            except Exception:
                pass
        # Tier 3: triton ascend runtime utils
        if not found:
            try:
                import triton.runtime.driver as _tdrv
                dev_idx = device.index if device.index is not None else torch.npu.current_device()
                util = _tdrv.active.utils.get_device_properties(dev_idx)
                if isinstance(util, dict):
                    for field, factor in (("num_aicore", 1), ("num_vectorcore", 2)):
                        cnt = util.get(field)
                        if isinstance(cnt, int) and cnt in (20 * factor, 24 * factor):
                            found.append(int(cnt) // factor)
            except Exception:
                pass
    if override in ("20", "24"):
        cores = int(override)
        if found and cores > min(found):
            cores = min(found)
    else:
        cores = min(found, default=20)
    # [V42_24AIC_FULL_SYNC]
    if found and os.environ.get("V42_ALLOW_AIC_DOWNGRADE", "0") != "1":
        cores = min(found)
    for k in (
        "T9_AIC_CORES", "T11_AIC_CORES", "T12_AIC_CORES", "T13_AIC_CORES",
        "T14_AIC_CORES", "T15_AIC_CORES", "V18_FA_AIC_CORES",
        "V18_MOE_AIC_CORES", "V19_MOE_AIC_CORES", "V25_MOE_AIC_CORES", "V39_MOE_AIC_CORES",
        "V20_ROUTER_AIC_CORES", "V20_QKV_AIC_CORES", "V38_QKV_AIC_CORES",
        "V20_OUTP_AIC_CORES", "V20_SHDN_AIC_CORES", "V24_OUTPROJ_LOCAL_AIC_CORES",
    ):
        os.environ[k] = str(cores)
    os.environ["V16_AIV_CORES"] = str(2 * cores)
    os.environ["TRITON_VEC_CORES"] = str(2 * cores)
    if os.environ.get("V42_KEEP_CUSTOM_TRITON_PROGS", "0") != "1":
        os.environ["TRITON_WAN_RMS_PROGS"] = str(2 * cores)
    else:
        os.environ.setdefault("TRITON_WAN_RMS_PROGS", str(2 * cores))
    try:
        from . import triton_ascend_kernels as _tak
        if hasattr(_tak, "_CACHED_VEC_CORES"):
            _tak._CACHED_VEC_CORES = None
    except Exception:
        pass
    return cores


class DualDieLingBotEngine:
    """Full-residency Ascend 910C (A3) Dual-Die TP=2 Engine for LingBot-Video-MoE-DMD-30B-A3B."""

    def __init__(
        self,
        model_dir: str,
        output_dir: str,
        lingbot_repo_dir: Optional[str] = None,
        unwrap_mode: str = "passthrough",
        vae_mode: str = "2die_bf16",  # 1die_fp32 | 1die_bf16 | 2die_fp32 | 2die_bf16
        vae_halo: int = 4,
        mp4_crf: str = "18",
        mp4_preset: str = "ultrafast",
        mp4_threads: str = "8",
        device: Optional[torch.device] = None,
        text_encoder_on_cpu: bool = False,
    ) -> None:
        self.model_dir = model_dir
        self.output_dir = pathlib.Path(output_dir)
        self.logs_dir = self.output_dir / "logs"
        try:
            self.logs_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            self.logs_dir = pathlib.Path("/tmp/lingbot_logs")
            self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.lingbot_repo_dir = lingbot_repo_dir
        self.unwrap_mode = unwrap_mode
        self.vae_mode = vae_mode.lower()
        self.vae_halo = int(os.environ.get("VAE_HALO", str(vae_halo)))
        self.mp4_crf = mp4_crf
        self.mp4_preset = mp4_preset
        self.mp4_threads = os.environ.get("MP4_THREADS", str(mp4_threads))
        self.text_encoder_on_cpu = bool(text_encoder_on_cpu)

        if dist.is_available() and dist.is_initialized():
            self.rank = dist.get_rank()
            self.world_size = dist.get_world_size()
            self.local_rank = int(os.environ.get("LOCAL_RANK", str(self.rank)))
        else:
            self.rank = int(os.environ.get("RANK", "0"))
            self.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
            self.world_size = int(os.environ.get("WORLD_SIZE", "1"))
        if device is not None:
            self.device = torch.device(device)
        else:
            self.device = torch.device(f"npu:{self.local_rank}" if (torch_npu and torch.npu.is_available()) else "cpu")
        self.tp_group: Optional[dist.ProcessGroup] = None
        self.cpu_group: Optional[dist.ProcessGroup] = None
        self.cfg = AscendPatchConfig.from_env()
        self.enable_sp_mod = (os.environ.get("ENABLE_SP_MOD", "1") == "1") and (self.world_size == 2)
        self.sp_mod_bf16_norm = os.environ.get("SP_MOD_BF16_NORM", "0") == "1"
        self.pre_bnsd_qkv = os.environ.get("PRE_BNSD_QKV", "1") == "1"
        self.qk_norm_fp32 = os.environ.get("QK_NORM_FP32", "1") == "1"
        self.vae_chunk_t = int(os.environ.get("VAE_CHUNK_T", "5"))
        self.enable_w6_overlap = (os.environ.get("ENABLE_W6_OVERLAP", "1") == "1") and (self.world_size == 2)
        self.enable_w7_fa1_lse = (os.environ.get("ENABLE_W7_FA1_LSE", "1") == "1") and (self.world_size == 2) and (self.device.type == "npu")
        self.enable_w8_laser_attn = (os.environ.get("ENABLE_W8_LASER_ATTN", "1") == "1") and (self.world_size == 2) and (self.device.type == "npu")
        self.laser_input_scale: float = max(0.0625, float(os.environ.get("LINGBOT_LASER_INPUT_SCALE", "4.0")))
        self.laser_fp16_qk: bool = os.environ.get("LINGBOT_LASER_FP16_QK", "0") == "1"
        self.profile_layer: bool = os.environ.get("LINGBOT_PROFILE_LAYER", "0") == "1"
        self.npu_graph_min_seen: int = max(1, int(os.environ.get("ENABLE_NPU_GRAPH_MIN_SEEN", "1")))
        self._mindiesd_laser_op: Any = None
        self.enable_w10_halfrope = (os.environ.get("ENABLE_W10_HALFROPE", "1") == "1") and (self.world_size == 2) and (self.device.type == "npu")
        self.enable_w10_p2p_out = (os.environ.get("ENABLE_W10_P2P_OUT", "1") == "1") and (self.world_size == 2) and (self.device.type == "npu")
        self.enable_w10_ag_qkv_overlap = (os.environ.get("ENABLE_W10_AG_QKV_OVERLAP", "1") == "1") and (self.world_size == 2) and (self.device.type == "npu")
        self.enable_w10_async_sc_ag = (os.environ.get("ENABLE_W10_ASYNC_SC_AG", "1") == "1") and (self.world_size == 2) and (self.device.type == "npu")
        self.enable_w11_attn_2stream = (os.environ.get("ENABLE_W11_ATTN_2STREAM", "1") == "1") and (self.world_size == 2) and (self.device.type == "npu")
        self.enable_w11_moe_split_p2p = (os.environ.get("ENABLE_W11_MOE_SPLIT_P2P", "1") == "1") and (self.world_size == 2) and (self.device.type == "npu")
        self.enable_w12_moe_3stage = (os.environ.get("ENABLE_W12_MOE_3STAGE", "1") == "1") and (self.world_size == 2) and (self.device.type == "npu")
        self.enable_w13_ep2_moe = (os.environ.get("ENABLE_W13_EP2_MOE", "1") == "1") and (self.world_size == 2) and (self.device.type == "npu")
        self._w13_ep2_swiglu_ok: bool = False
        self.enable_w14_async_rng = (os.environ.get("ENABLE_W14_ASYNC_RNG", "1") == "1") and (self.device.type == "npu")
        self.enable_w14_attn_split_pre = (os.environ.get("ENABLE_W14_ATTN_SPLIT_PRE", "1") == "1") and (self.world_size == 2) and (self.device.type == "npu")
        self.enable_w14_split_p2p_out = (os.environ.get("ENABLE_W14_SPLIT_P2P_OUT", "1") == "1") and (self.world_size == 2) and (self.device.type == "npu")
        self.enable_w16_split_io = (os.environ.get("ENABLE_W16_SPLIT_IO", "1") == "1") and (self.world_size == 2)
        self.enable_w17_split_moe_unp = (os.environ.get("ENABLE_W17_SPLIT_MOE_UNP", "0") == "1") and (self.world_size == 2) and (self.device.type == "npu")
        self.w17_moe_p2p_mode = os.environ.get("W17_MOE_P2P_MODE", "a2a").strip().lower()
        self.enable_w18_full_unp_a2a = (os.environ.get("ENABLE_W18_FULL_UNP_A2A", "1") == "1") and (self.world_size == 2) and (self.device.type == "npu")
        self.enable_w18_ep2_fused_prep = (os.environ.get("ENABLE_W18_EP2_FUSED_PREP", "1") == "1") and (self.world_size == 2) and (self.device.type == "npu")
        self.enable_w18_persistent_sp_ctx = (os.environ.get("ENABLE_W18_PERSISTENT_SP_CTX", "0") == "1") and (self.world_size == 2)
        self.enable_w18_vae_p2p = (os.environ.get("ENABLE_W18_VAE_P2P", "0") == "1") and (self.world_size == 2) and (self.device.type == "npu")
        self.enable_w18_laser_h2 = (os.environ.get("ENABLE_W18_LASER_H2", "0") == "1") and (self.world_size == 2) and (self.device.type == "npu")
        self.enable_w19_lf_moe_dbo = (os.environ.get("ENABLE_W19_LF_MOE_DBO", "1") == "1") and (self.world_size == 2) and (self.device.type == "npu")
        self.enable_v15_shared_early = (os.environ.get("ENABLE_V15_SHARED_EARLY", "1") == "1") and (self.world_size == 2) and (self.device.type == "npu")
        self.enable_v15_shared_defer = os.environ.get("ENABLE_V15_SHARED_DEFER", "1") == "1"
        from .turn9 import Dispatch
        self._t9 = Dispatch()
        self._t9_qk_mode = "legacy"
        self._t10_bf16 = False
        self._w19_order = os.environ.get("V15_W19_ORDER", "b")
        if self._w19_order not in ("b", "a_early", "a_dn"):
            raise ValueError(f"unknown W19 order {self._w19_order}")
        self._v4_peer = os.environ.get("V15_PEER_SPLIT", "half")
        self.v16_out_post1_stripes: int = max(0, int(os.environ.get("V16_OUT_POST1_STRIPES", "0")))
        self._v16_aiv_cores: int = int(
            os.environ.get(
                "V16_AIV_CORES",
                "48" if (os.environ.get("T13_AIC_CORES") == "24" or os.environ.get("T12_AIC_CORES") == "24") else "40",
            )
        )
        self._v16_tail_wave_mid: int = int(os.environ.get("V16_TAIL_WAVE_MID", "8192"))
        self._v16_halfrope_block_s: int = int(os.environ.get("TRITON_HALFROPE_BLOCK_S", "64"))
        self._v5_phase = os.environ.get("V15_WS_PHASE", "0") == "1"
        self.enable_v15_packed_meta = (os.environ.get("ENABLE_V15_PACKED_META", "0") == "1") and (self.world_size == 2) and (self.device.type == "npu")
        self.enable_v15_post1_router_f32 = (os.environ.get("ENABLE_V15_POST1_ROUTER_F32", "1") == "1") and (self.world_size == 2) and (self.device.type == "npu")
        self.v15_laser_mode = os.environ.get("LINGBOT_V15_LASER", "auto").strip().lower()
        self.v15_laser_ok: bool = False
        self.v15_laser_out_2d: bool = False
        self.v15_laser_ws_bytes: int = 108 * 1024 * 1024
        self._v15_laser_op: Any = None
        self._t13_ring_op: Any = None
        self.enable_v17_ring_sp2 = (os.environ.get("ENABLE_V17_RING_SP2", "0") == "1") and (self.world_size == 2) and (self.device.type == "npu")
        self.enable_v17_ring_pipe = (os.environ.get("ENABLE_V17_RING_PIPE", "0") == "1") and self.enable_v17_ring_sp2
        self.ring_qkv_nz: bool = os.environ.get("RING_QKV_NZ", "0") == "1"
        self.ring_out_nz: bool = os.environ.get("RING_OUT_NZ", "0") == "1"
        self.ring_p2p_mode: str = os.environ.get("RING_P2P_MODE", "p2p").strip().lower()
        self.ring_out_post1_stripes: int = max(1, int(os.environ.get("RING_OUT_POST1_STRIPES", "1")))
        self.enable_v17_ring_l2_calib: bool = os.environ.get("ENABLE_V17_RING_L2_CALIB", "1") == "1"
        self._static_ring_kv_pool: Optional[StaticRingKvPool] = None
        self._static_ring_ws_arena: Optional[torch.Tensor] = None
        self._ring_l2_off_cache: dict[tuple[int, int, int], tuple[int, int]] = {}
        self._s_ring_comm: Any = None
        if self.enable_v17_ring_sp2:
            self.enable_w10_p2p_out = False
        self.enable_v15_b1 = (os.environ.get("LINGBOT_V15_B1", "0") == "1") and (self.world_size == 2) and (self.device.type == "npu")
        self.v15_b1_ok: bool = False
        self.v15_b1_k_major: bool = False
        self.v15_b1_block: int = max(1, min(2, int(os.environ.get("TRITON_B1_BLOCK", "1"))))
        self.w10_p2p_out_pref = os.environ.get("W10_P2P_OUT_MODE", "a2a").strip().lower()
        # [V30_COMM_PIPELINE_INIT]
        self._v30_attn_post_chunks: int = max(1, int(os.environ.get("V30_ATTN_POST_CHUNKS", "1") or "1"))
        self._v30_attn_post_mode: str = os.environ.get("V30_ATTN_POST_MODE", "paced").strip().lower() or "paced"
        self._v30_attn_post_comm: str = os.environ.get("V30_ATTN_POST_COMM", "p2p").strip().lower() or "p2p"
        self._v30_attn_post_ratios_raw: str = os.environ.get("V30_ATTN_POST_RATIOS", "").strip()
        self._v30_elide_dead_router_f32: bool = (os.environ.get("V30_ELIDE_DEAD_ROUTER_F32", "1") == "1")
        self._v30_moe_post2_pipe: bool = (os.environ.get("V30_MOE_POST2_PIPE", "0") == "1")
        self.stage_timing_sync = os.environ.get("LINGBOT_STAGE_TIMING_SYNC", "1") == "1"
        self.qwen_on_die1 = (os.environ.get("LINGBOT_QWEN_ON_DIE1", "0") == "1") and (self.world_size == 2) and (self.device.type == "npu")
        self.qwen_owner_rank = 1 if self.qwen_on_die1 else 0
        _qwen_res_env = os.environ.get("LINGBOT_QWEN_RESIDENT", "").strip()
        if _qwen_res_env in ("0", "1"):
            self.qwen_resident = (_qwen_res_env == "1") and (self.device.type == "npu")
        else:
            self.qwen_resident = (self.qwen_on_die1 or (not self.text_encoder_on_cpu)) and (self.device.type == "npu")
        self.enable_exact_2die_vae = (os.environ.get("LINGBOT_EXACT_2DIE_VAE", "0") == "1") and (self.world_size == 2)
        self.enable_vae_full_midblock = (os.environ.get("ENABLE_VAE_FULL_MIDBLOCK", "0") == "1") and (self.world_size == 2)
        self.exact_vae_first_frame_conv2d = os.environ.get("LINGBOT_EXACT_VAE_FIRST_FRAME_CONV2D", "0") == "1"
        self.enable_w7_moe_2stream = (os.environ.get("ENABLE_W7_MOE_2STREAM", "0") == "1") and (self.world_size == 2) and (self.device.type == "npu")
        self.enable_vae_async_d2h = (os.environ.get("ENABLE_VAE_ASYNC_D2H", "1") == "1") and (self.device.type == "npu")
        self.enable_npu_graph = (os.environ.get("ENABLE_NPU_GRAPH", "0") == "1") and (self.world_size == 2) and (self.device.type == "npu")
        self.enable_vae_turbo = os.environ.get("ENABLE_VAE_TURBO", "1") == "1"
        self.enable_post_req_empty_cache = (
            os.environ.get("ENABLE_POST_REQ_EMPTY_CACHE", "1") == "1"
            and self.device.type == "npu"
        )
        self.idle_empty_cache_delay_s = max(
            0.0, float(os.environ.get("LINGBOT_IDLE_EMPTY_CACHE_S", "5.0"))
        )
        self._idle_cache_pending: bool = False
        globals()["_ACTIVE_ENGINE"] = self
        self._idle_cache_lock = threading.Lock()
        self._idle_cache_timer: Optional[threading.Timer] = None
        self._idle_cache_gen: int = 0
        self._idle_cache_in_request: bool = False
        self.use_triton_fused = False
        self._vae_triton_probe_ok: Optional[bool] = None
        self._selected_attn_kernel: str = os.environ.get("ATTN_KERNEL", "auto").strip().lower()
        self._static_moe_p2p_cap: int = 26624
        self._static_moe_send: Optional[torch.Tensor] = None
        self._static_moe_recv: Optional[torch.Tensor] = None
        self._static_out2d_pad: Optional[torch.Tensor] = None
        self._static_peer_out_recv: Optional[torch.Tensor] = None
        self._p2p_peer_rank: int = 1 - self.rank
        self._p2p_out_mode: str = "p2p"
        self._s_aux: Any = None
        self._s_d2h: Any = None
        self._s_h2d: Any = None
        self._vae_pin_bufs: list[torch.Tensor] = []

        self.processor: Any = None
        self.text_encoder: Any = None
        self.transformer: Any = None
        self.vae: Any = None
        self.scheduler = FastDMDStudentScheduler(
            num_train_timesteps=1000, flow_shift=3.0, high_noise_threshold=0.5, ddim_eta=1.0
        )
        self._latents_mean: Optional[torch.Tensor] = None
        self._latents_std: Optional[torch.Tensor] = None
        self._crop_start_idx: int = 0
        self.ready = False
        self.load_error: Optional[str] = None
        self._lock = threading.Lock()
        self._req_counter = 0

    def _sync(self) -> None:
        if self.device.type == "npu":
            torch.npu.synchronize(self.device)

    def _init_dist(self) -> None:
        strip_aie_ascendc_from_env()
        if self.device.type == "npu":
            torch.npu.set_device(self.device)
            torch.npu.config.allow_internal_format = True
            # [P0_09_FAIL_CLOSED_HF32] Strict IEEE FP32 contract (fail-closed readback)
            if not (hasattr(torch.npu, "matmul") and hasattr(torch.npu.matmul, "allow_hf32")):
                raise RuntimeError("IEEE FP32 fail-closed: torch.npu.matmul.allow_hf32 unavailable")
            torch.npu.matmul.allow_hf32 = False
            if torch.npu.matmul.allow_hf32 is not False:
                raise RuntimeError(f"IEEE FP32 fail-closed: allow_hf32 readback={torch.npu.matmul.allow_hf32!r}")
            if torch_npu is not None and hasattr(torch_npu.npu, "set_compile_mode"):
                try:
                    torch_npu.npu.set_compile_mode(jit_compile=False)
                except Exception:
                    pass
        if self.world_size > 1 and not dist.is_initialized():
            backend = "hccl" if self.device.type == "npu" else "gloo"
            dist.init_process_group(backend=backend)
        if self.world_size > 1:
            self.tp_group = dist.group.WORLD
            self.cpu_group = dist.group.WORLD
            # Inside vLLM-Omni DiffusionWorker, reuse its initialized device_group (HCCL) & cpu_group (Gloo)
            try:
                from vllm_omni.diffusion.distributed.parallel_state import get_world_group

                wg = get_world_group()
                dev_g = getattr(wg, "device_group", None)
                cpu_g = getattr(wg, "cpu_group", None)
                if dev_g is not None:
                    self.tp_group = dev_g
                if cpu_g is not None:
                    self.cpu_group = cpu_g
            except Exception:
                pass
            if self.world_size == 2 and self.tp_group is not None:
                try:
                    self._p2p_peer_rank = int(dist.get_global_rank(self.tp_group, 1 - self.rank))
                except Exception:
                    self._p2p_peer_rank = 1 - self.rank

    def _sync_bool_and(self, local_ok: bool) -> bool:
        """Return True iff every rank in tp_group reports True (prefers Gloo cpu_group)."""
        if self.tp_group is None or not (dist.is_available() and dist.is_initialized()):
            return bool(local_ok)
        flags: list[Any] = [False] * self.world_size
        if self.cpu_group is not None and self.cpu_group is not self.tp_group:
            with torch.device("cpu"):
                dist.all_gather_object(flags, bool(local_ok), group=self.cpu_group)
        else:
            dist.all_gather_object(flags, bool(local_ok), group=self.tp_group)
        return all(bool(x) for x in flags)

    def _barrier(self) -> None:
        """Cross-rank barrier preferring Gloo cpu_group (safe under any default torch.device context)."""
        if self.tp_group is None:
            return
        if self.cpu_group is not None and self.cpu_group is not self.tp_group:
            with torch.device("cpu"):
                dist.barrier(self.cpu_group)
        elif self.device.type == "npu":
            with torch.device(self.device):
                dist.barrier(self.tp_group)
        else:
            dist.barrier(self.tp_group)

    def _bcast_obj(self, obj_list: list[Any], src: int = 0) -> None:
        """Broadcast Python metadata safely across ranks (Gloo cpu_group preferred; explicit NPU device on HCCL)."""
        if self.tp_group is None:
            return
        if self.cpu_group is not None and self.cpu_group is not self.tp_group:
            with torch.device("cpu"):
                dist.broadcast_object_list(obj_list, src=src, group=self.cpu_group)
        elif self.device.type == "npu":
            with torch.device(self.device):
                dist.broadcast_object_list(obj_list, src=src, group=self.tp_group, device=self.device)
        else:
            dist.broadcast_object_list(obj_list, src=src, group=self.tp_group)

    def _import_transformer_cls(self):
        # Always prefer our bundled standalone LingBotVideoTransformer3DModel (zero external
        # vllm_omni Attention-wrapper/hook interference, 100% identical state_dict keys & FP32/BF16 math).
        from .lingbot_video_model import LingBotVideoTransformer3DModel as BundledCls

        logger.info("[Rank %d] Using bundled standalone LingBotVideoTransformer3DModel", self.rank)
        return BundledCls, "bundled_lingbot"

    def _move_transformer_mixed_dtype(self, transformer: nn.Module) -> None:
        """Move weights to NPU keeping FP32_SEGMENTS in FP32 and bulk weights in BF16."""
        for name, p in transformer.named_parameters():
            if not torch.is_floating_point(p):
                p.data = p.data.to(self.device)
            elif _should_keep_fp32(name):
                p.data = p.data.to(device=self.device, dtype=torch.float32)
            else:
                p.data = p.data.to(device=self.device, dtype=torch.bfloat16)
        for name, b in transformer.named_buffers():
            if not torch.is_floating_point(b):
                b.data = b.data.to(self.device)
            elif _should_keep_fp32(name):
                b.data = b.data.to(device=self.device, dtype=torch.float32)
            else:
                b.data = b.data.to(device=self.device, dtype=torch.bfloat16)

    def _compute_crop_start(self) -> int:
        # Matches LingBotVideoPipeline._compute_crop_start verbatim (including any BOS token).
        marker = "<|USER_INPUT_MARKER|>"
        marked = PROMPT_TEMPLATE.format(marker)
        marker_pos = marked.find(marker)
        if marker_pos < 0:
            return 0
        prefix = self.processor(text=marked[:marker_pos], images=None, videos=None, return_tensors="pt")
        return int(prefix["input_ids"].shape[1])

    def _load_transformer_streaming_tp2(self, TransformerCls: Any) -> nn.Module:
        """Stream safetensors shard-by-shard directly onto local NPU with TP=2 slicing.

        Keeps peak Host RAM < 4 GiB (critical for 32 GiB cgroup online evaluation containers!)
        and lets Rank 0 & Rank 1 load concurrently without CPU OOM.
        """
        from safetensors import safe_open

        tf_dir = pathlib.Path(self.model_dir) / "transformer"
        cfg_path = tf_dir / "config.json"
        index_path = tf_dir / "diffusion_pytorch_model.safetensors.index.json"
        single_path = tf_dir / "diffusion_pytorch_model.safetensors"

        if not cfg_path.is_file() or (not index_path.is_file() and not single_path.is_file()):
            logger.warning("[Rank %d] Safetensors index missing, falling back to from_pretrained.", self.rank)
            tf = TransformerCls.from_pretrained(self.model_dir, subfolder="transformer", torch_dtype=torch.bfloat16)
            tf.eval()
            if self.world_size == 2:
                shard_transformer_tp2(tf, tp_rank=self.rank, tp_size=2)
            self._move_transformer_mixed_dtype(tf)
            return tf

        cfg_dict = json.loads(cfg_path.read_text(encoding="utf-8"))
        # Strip diffusers metadata keys starting with '_'
        init_kwargs = {k: v for k, v in cfg_dict.items() if not k.startswith("_")}

        with torch.device("meta"):
            tf = TransformerCls(**init_kwargs)
        tf.eval()

        # Adjust attention num_heads metadata on TP=2 BEFORE streaming weights
        if self.world_size == 2 and not self.enable_v17_ring_sp2:
            for blk in tf.blocks:
                blk.attn.num_heads = blk.attn.num_heads // 2

        if index_path.is_file():
            weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
            shard_to_keys: dict[str, list[str]] = {}
            for k, fname in weight_map.items():
                shard_to_keys.setdefault(fname, []).append(k)
        else:
            with safe_open(str(single_path), framework="pt", device="cpu") as f:
                shard_to_keys = {single_path.name: list(f.keys())}

        keep_full_out = bool(self.world_size == 2 and getattr(self, "enable_w10_p2p_out", False))
        use_ep2_moe = bool(self.world_size == 2 and getattr(self, "enable_w13_ep2_moe", False))
        ep2_perm_by_blk: dict[str, list[int]] = {}
        if use_ep2_moe:
            from .turn7_ep import expert_plan
            mode = os.environ.get("V15_EP_PLAN", "bias_snake")
            if self.rank == 0:
                ep2_perm_by_blk = expert_plan(tf_dir, mode)
            box_p: list[Any] = [ep2_perm_by_blk if self.rank == 0 else None]
            self._bcast_obj(box_p, src=0)
            ep2_perm_by_blk = box_p[0]
            if len(ep2_perm_by_blk) != len(tf.blocks):
                raise RuntimeError("incomplete EP placement")
            self._turn7_plan = mode

        def _slice_tp2(tensor: torch.Tensor, key: str, rank: int) -> torch.Tensor:
            if self.enable_v17_ring_sp2 and should_replicate_key_ring_sp2(key):
                return tensor
            if key.endswith((".attn.to_q.weight", ".attn.to_k.weight", ".attn.to_v.weight")):
                half = tensor.shape[0] // 2
                return tensor[rank * half : (rank + 1) * half]
            if key.endswith(".attn.to_out.weight"):
                if keep_full_out:
                    return tensor
                half = tensor.shape[1] // 2
                return tensor[:, rank * half : (rank + 1) * half]
            if key.endswith(".attn.to_out.bias"):
                # Keep original unmodified bias on both ranks; fallback AllReduce/RS paths gate bias by rank==0.
                return tensor
            if use_ep2_moe and ".ffn." in key:
                blk_prefix = key.rsplit(".ffn.", 1)[0]
                if key.endswith((".ffn.router.weight", ".ffn.router.e_score_correction_bias")):
                    return tensor[ep2_perm_by_blk[blk_prefix]]
                if key.endswith((".ffn.experts.w1", ".ffn.experts.w3", ".ffn.experts.w2")):
                    sel = ep2_perm_by_blk[blk_prefix][rank::2]
                    return tensor[sel]
            if key.endswith((".ffn.experts.w1", ".ffn.experts.w3")):
                half = tensor.shape[1] // 2
                return tensor[:, rank * half : (rank + 1) * half, :]
            if key.endswith(".ffn.experts.w2"):
                half = tensor.shape[2] // 2
                return tensor[:, :, rank * half : (rank + 1) * half]
            return tensor

        def _peer_shape_tp2(full_shape: list[int], key: str) -> list[int]:
            sh = list(full_shape)
            if self.enable_v17_ring_sp2 and should_replicate_key_ring_sp2(key):
                return sh
            if key.endswith((".attn.to_q.weight", ".attn.to_k.weight", ".attn.to_v.weight")):
                sh[0] //= 2
            elif key.endswith(".attn.to_out.weight") and not keep_full_out:
                sh[1] //= 2
            elif use_ep2_moe and key.endswith((".ffn.experts.w1", ".ffn.experts.w3", ".ffn.experts.w2")):
                sh[0] //= 2
            elif key.endswith((".ffn.experts.w1", ".ffn.experts.w3")):
                sh[1] //= 2
            elif key.endswith(".ffn.experts.w2"):
                sh[2] //= 2
            return sh

        def _assign_tensor(key: str, dev_tensor: torch.Tensor) -> None:
            parts = key.split(".")
            mod = tf
            for seg in parts[:-1]:
                mod = getattr(mod, seg)
            leaf = parts[-1]
            if leaf in mod._parameters:
                mod._parameters[leaf] = nn.Parameter(dev_tensor, requires_grad=False)
            elif leaf in mod._buffers:
                mod._buffers[leaf] = dev_tensor
            else:
                setattr(mod, leaf, nn.Parameter(dev_tensor, requires_grad=False))

        loaded_keys = 0
        use_hccl_exchange = (
            self.world_size == 2
            and self.tp_group is not None
            and os.environ.get("LINGBOT_SHARD_HCCL_EXCHANGE", "1") == "1"
        )
        sorted_shards = sorted(shard_to_keys.items())
        for shard_idx, (shard_fname, keys) in enumerate(sorted_shards):
            sorted_keys = sorted(keys)
            shard_file = tf_dir / shard_fname
            if use_hccl_exchange:
                # Rank 0 reads each shard ONCE from disk (halves total storage I/O from 120 GB -> 60 GB!)
                # and transfers Rank 1's 50% TP slice via proven src=0 HCCL broadcast (200 GB/s).
                owner = 0
                peer = 1
                if self.rank == owner:
                    with safe_open(str(shard_file), framework="pt", device="cpu") as f:
                        peer_specs = [(k, _peer_shape_tp2(list(f.get_slice(k).get_shape()), k)) for k in sorted_keys]
                        self._bcast_obj([peer_specs], src=owner)
                        for key in sorted_keys:
                            tensor = f.get_tensor(key)
                            target_dtype = torch.float32 if _should_keep_fp32(key) else torch.bfloat16
                            my_dev = _slice_tp2(tensor, key, self.rank).to(device=self.device, dtype=target_dtype).contiguous()
                            peer_dev = _slice_tp2(tensor, key, peer).to(device=self.device, dtype=target_dtype).contiguous()
                            del tensor
                            if peer_dev.numel() > 0:
                                dist.broadcast(peer_dev, src=owner, group=self.tp_group)
                            del peer_dev
                            _assign_tensor(key, my_dev)
                            loaded_keys += 1
                else:
                    box: list[Any] = [None]
                    self._bcast_obj(box, src=owner)
                    peer_specs = box[0]
                    for key, peer_shape in peer_specs:
                        target_dtype = torch.float32 if _should_keep_fp32(key) else torch.bfloat16
                        recv_buf = torch.empty(peer_shape, device=self.device, dtype=target_dtype)
                        if recv_buf.numel() > 0:
                            dist.broadcast(recv_buf, src=owner, group=self.tp_group)
                        _assign_tensor(key, recv_buf)
                        loaded_keys += 1
            else:
                with safe_open(str(shard_file), framework="pt", device="cpu") as f:
                    for key in sorted_keys:
                        tensor = f.get_tensor(key)
                        if self.world_size == 2:
                            tensor = _slice_tp2(tensor, key, self.rank)
                        target_dtype = torch.float32 if _should_keep_fp32(key) else torch.bfloat16
                        dev_tensor = tensor.to(device=self.device, dtype=target_dtype).contiguous()
                        del tensor
                        _assign_tensor(key, dev_tensor)
                        loaded_keys += 1
            if (shard_idx + 1) % 4 == 0:
                gc.collect()
        gc.collect()

        # Verify zero leftover meta parameters/buffers
        meta_left = [n for n, p in tf.named_parameters() if p.device.type == "meta"] + [
            n for n, b in tf.named_buffers() if b.device.type == "meta"
        ]
        if meta_left:
            raise RuntimeError(f"Unloaded meta tensors after streaming load: {meta_left[:10]}")
        logger.info("[Rank %d] Streamed %d keys directly to %s (TP=%d).", self.rank, loaded_keys, self.device, self.world_size)
        return tf

    def _select_best_bf16_attn_kernel(self) -> str:
        """Startup pure-BF16 attention micro-probe with independent failure isolation and accuracy gate.

        Tests each available pure-BF16 BNSD kernel independently so an EZ1009 / custom-OPP failure
        in one op (e.g., EagleFusedInferAttentionScore inside npu_fused_infer_attention_score_v2)
        cleanly selects the fastest working native kernel (fa_v3_bnsd / fa_bnsd / sdpa_bnsd).
        """
        if self._selected_attn_kernel != "auto":
            return self._selected_attn_kernel
        if self.device.type != "npu" or torch_npu is None:
            return "sdpa_bnsd"

        chosen = "sdpa_bnsd"
        w7_fa1_lse_ok = False
        w8_laser_ok = False
        if self.rank == 0:
            N_p, D_p = 8, 128
            scale = 1.0 / math.sqrt(D_p)
            # Wave 8 primary path: verify MindIE-SD native dense exact aclnnLaserAttention (S >= 4000, 256-aligned)
            # with exact power-of-two input pre-scaling (prevents FP16 QK^T workspace overflow, ~1.5x faster than fa1).
            if getattr(self, "enable_w8_laser_attn", False):
                try:
                    import mindiesd as _mindiesd  # noqa: F401 - registers MindIE-SD vendor OPP path
                    from mindiesd.layers import _custom_ops as _msd_ops
                    from mindiesd.utils.get_platform import is_a5_device as _is_a5

                    if not _is_a5() and hasattr(_msd_ops, "laser_attention"):
                        s_r, s_p = 4090, 4096
                        pre_p = s_p - s_r
                        in_sc = float(getattr(self, "laser_input_scale", 4.0))
                        inv_sc = 1.0 / in_sc
                        q_r = torch.randn(1, N_p, s_r, D_p, device=self.device, dtype=torch.bfloat16)
                        k_r = torch.randn(1, N_p, s_r, D_p, device=self.device, dtype=torch.bfloat16)
                        v_r = torch.randn(1, N_p, s_r, D_p, device=self.device, dtype=torch.bfloat16)
                        ref_la = torch_npu.npu_fusion_attention(
                            q_r, k_r, v_r, head_num=N_p, input_layout="BNSD", scale=scale, keep_prob=1.0, inner_precise=0
                        )[0].float()
                        qk_dt = torch.float16 if getattr(self, "laser_fp16_qk", False) else torch.bfloat16
                        ql = torch.zeros(1, N_p, s_p, D_p, device=self.device, dtype=qk_dt)
                        kl = torch.zeros(1, N_p, s_p, D_p, device=self.device, dtype=qk_dt)
                        vl = torch.zeros(1, N_p, s_p, D_p, device=self.device, dtype=torch.float16)
                        ql[:, :, :s_r] = (q_r.float() * inv_sc).to(qk_dt)
                        kl[:, :, :s_r] = (k_r.float() * inv_sc).to(qk_dt)
                        vl[:, :, :s_r] = (v_r.float() * inv_sc).to(torch.float16)
                        _, out_la = _msd_ops.laser_attention(
                            ql, kl, vl, None, None, None, scale * (in_sc * in_sc), N_p, "BNSD", 1.0, pre_p, 1, True
                        )
                        self._sync()
                        o_real = out_la[:, :, :s_r].float() * in_sc
                        diff_la = (o_real - ref_la).abs().max().item()
                        if torch.isfinite(o_real).all() and diff_la <= 2e-2:
                            w8_laser_ok = True
                            self._mindiesd_laser_op = _msd_ops.laser_attention
                            logger.info(
                                "[Rank 0] Verified Wave 8 MindIE-SD aclnnLaserAttention (qk=%s, input_scale=%.1f, max_diff=%.5f).",
                                str(qk_dt).replace("torch.", ""),
                                in_sc,
                                diff_la,
                            )
                            _worker_trace(
                                f"attn_w8_laser OK qk={str(qk_dt).replace('torch.', '')} scale={in_sc:.1f} diff={diff_la:.5f}"
                            )
                        else:
                            logger.warning(
                                "[Rank 0] Wave 8 aclnnLaserAttention accuracy check failed (diff=%.5f); falling back to Wave 7 fa1.",
                                diff_la,
                            )
                        del q_r, k_r, v_r, ref_la, ql, kl, vl, out_la, o_real
                        torch.npu.empty_cache()
                except Exception as exc:
                    logger.info("[Rank 0] Wave 8 MindIE-SD aclnnLaserAttention unavailable (%s); using Wave 7 fa1_s128_lse.", exc)
                    _worker_trace(f"attn_w8_laser SKIP: {str(exc)[:180]}")

            # Wave 7 path (also serves small sequences S < 4000 such as dummy warmups): verify native fa1 + exact LSE de-pad!
            if getattr(self, "enable_w7_fa1_lse", False) and hasattr(torch_npu, "npu_fusion_attention"):
                try:
                    s_r, s_p = 250, 256
                    r_p = float(s_p - s_r)
                    q_sm = torch.randn(1, N_p, s_r, D_p, device=self.device, dtype=torch.bfloat16)
                    k_sm = torch.randn(1, N_p, s_r, D_p, device=self.device, dtype=torch.bfloat16)
                    v_sm = torch.randn(1, N_p, s_r, D_p, device=self.device, dtype=torch.bfloat16)
                    ref_sm = F.scaled_dot_product_attention(q_sm, k_sm, v_sm, is_causal=False, scale=scale).float()
                    qp = torch.zeros(1, N_p, s_p, D_p, device=self.device, dtype=torch.bfloat16); qp[:, :, :s_r] = q_sm
                    kp = torch.zeros(1, N_p, s_p, D_p, device=self.device, dtype=torch.bfloat16); kp[:, :, :s_r] = k_sm
                    vp = torch.zeros(1, N_p, s_p, D_p, device=self.device, dtype=torch.bfloat16); vp[:, :, :s_r] = v_sm
                    fa_res = torch_npu.npu_fusion_attention(
                        qp, kp, vp, head_num=N_p, input_layout="BNSD", scale=scale, keep_prob=1.0, inner_precise=1
                    )
                    o_p, m_p, u_p = fa_res[0], fa_res[1], fa_res[2]
                    self._sync()
                    assert m_p.ndim == 4 and m_p.shape[-1] == 8 and u_p.shape == m_p.shape
                    m_v = m_p[:, :, :s_r, 0:1].float()
                    u_v = u_p[:, :, :s_r, 0:1].float()
                    corr = u_v / torch.clamp(u_v - r_p * torch.exp(-m_v), min=1e-12)
                    o_exact = o_p[:, :, :s_r, :].float() * corr
                    diff_lse = (o_exact - ref_sm).abs().max().item()
                    if torch.isfinite(o_exact).all() and diff_lse <= 2e-2:
                        w7_fa1_lse_ok = True
                        chosen = "fa_bnsd"
                        logger.info("[Rank 0] Verified Wave 7 fa1_s128_lse exact de-padding (max_diff=%.5f).", diff_lse)
                        _worker_trace(f"attn_w7_fa1_lse OK diff={diff_lse:.5f}")
                    else:
                        logger.warning("[Rank 0] Wave 7 fa1_s128_lse accuracy check failed (diff=%.5f); falling back.", diff_lse)
                    del q_sm, k_sm, v_sm, ref_sm, qp, kp, vp, fa_res, o_p, m_p, u_p, o_exact
                    torch.npu.empty_cache()
                except Exception as exc:
                    logger.warning("[Rank 0] Wave 7 fa1_s128_lse probe failed (%s); falling back to multi-kernel probe.", exc)
                    _worker_trace(f"attn_w7_fa1_lse FAIL: {str(exc)[:180]}")

            if not w7_fa1_lse_ok:
                candidate_names: list[str] = []
                if hasattr(torch_npu, "npu_fused_infer_attention_score_v2"):
                    candidate_names.append("fias2_bnsd_bsnd")
                if hasattr(torch_npu, "npu_fusion_attention_v3"):
                    candidate_names.append("fa_v3_bnsd")
                if hasattr(torch_npu, "npu_fusion_attention"):
                    candidate_names.append("fa_bnsd")
                candidate_names.append("sdpa_bnsd")

                # Stage 1: fast S=256 smoke & accuracy check on each kernel independently
                working: list[str] = []
                q_sm = torch.randn(1, N_p, 256, D_p, device=self.device, dtype=torch.bfloat16)
                k_sm = torch.randn(1, N_p, 256, D_p, device=self.device, dtype=torch.bfloat16)
                v_sm = torch.randn(1, N_p, 256, D_p, device=self.device, dtype=torch.bfloat16)
                ref_sm = F.scaled_dot_product_attention(q_sm, k_sm, v_sm, is_causal=False, scale=scale).transpose(1, 2).float()
                self._sync()
                for name in candidate_names:
                    try:
                        out_sm = _dispatch_bnsd_bf16_attn(q_sm, k_sm, v_sm, num_heads=N_p, scale=scale, kernel=name)
                        self._sync()
                        diff = (out_sm.float() - ref_sm).abs().max().item()
                        if torch.isfinite(out_sm).all() and diff <= 2e-2:
                            working.append(name)
                        else:
                            logger.warning("[Rank 0] BF16 Attn candidate %s failed accuracy check (max_diff=%.5f)", name, diff)
                    except Exception as exc:
                        logger.warning("[Rank 0] BF16 Attn candidate %s unavailable on this runtime: %s", name, exc)
                        _worker_trace(f"attn_probe {name} FAIL: {str(exc)[:180]}")
                del q_sm, k_sm, v_sm, ref_sm
                torch.npu.empty_cache()

                npu_working = [n for n in working if n != "sdpa_bnsd"]
                if len(npu_working) == 1:
                    chosen = npu_working[0]
                elif len(npu_working) > 1:
                    # Stage 2: time working NPU kernels at exact production shape (S=49000)
                    S_p = 49000
                    q = torch.randn(1, N_p, S_p, D_p, device=self.device, dtype=torch.bfloat16)
                    k = torch.randn(1, N_p, S_p, D_p, device=self.device, dtype=torch.bfloat16)
                    v = torch.randn(1, N_p, S_p, D_p, device=self.device, dtype=torch.bfloat16)
                    timings: dict[str, float] = {}
                    for name in npu_working:
                        try:
                            _ = _dispatch_bnsd_bf16_attn(q, k, v, num_heads=N_p, scale=scale, kernel=name)
                            self._sync()
                            t0 = time.perf_counter()
                            for _ in range(2):
                                _ = _dispatch_bnsd_bf16_attn(q, k, v, num_heads=N_p, scale=scale, kernel=name)
                            self._sync()
                            timings[name] = (time.perf_counter() - t0) / 2.0
                        except Exception as exc:
                            logger.warning("[Rank 0] BF16 Attn S=%d timing failed for %s: %s", S_p, name, exc)
                    del q, k, v
                    torch.npu.empty_cache()
                    if timings:
                        chosen = min(timings, key=timings.__getitem__)
                        summary = ", ".join(f"{k}={v * 1000:.2f}ms" for k, v in timings.items())
                        logger.info("[Rank 0] BF16 Attn probe (S=%d): %s -> %s", S_p, summary, chosen)
                    elif working:
                        chosen = working[0]
                elif working:
                    chosen = working[0]
                logger.info("[Rank 0] Selected BF16 attention kernel: %s (working=%s)", chosen, working)
                _worker_trace(f"attn_selected={chosen} working={working}")

        if self.tp_group is not None:
            box = [[chosen, w7_fa1_lse_ok, w8_laser_ok]]
            self._bcast_obj(box, src=0)
            chosen = str(box[0][0])
            w7_fa1_lse_ok = bool(box[0][1])
            w8_laser_ok = bool(box[0][2])
        self.enable_w7_fa1_lse = bool(getattr(self, "enable_w7_fa1_lse", False) and w7_fa1_lse_ok)
        self.enable_w8_laser_attn = bool(getattr(self, "enable_w8_laser_attn", False) and w8_laser_ok)
        if self.enable_w8_laser_attn and self._mindiesd_laser_op is None:
            try:
                import mindiesd as _mindiesd  # noqa: F401 - ensure vendor OPP registered on Rank 1 too
                from mindiesd.layers import _custom_ops as _msd_ops

                self._mindiesd_laser_op = _msd_ops.laser_attention
            except Exception as exc:
                logger.warning("[Rank %d] Failed to bind MindIE-SD laser_attention: %s", self.rank, exc)
                # [V28_P0_1A_KEEP_W8_FOR_V15] Preserve W8 flag when self-contained V15_LASER_SO is present
                _v15_so_env = os.environ.get("V15_LASER_SO", "").strip()
                _v15_so_cand = pathlib.Path(_v15_so_env) if _v15_so_env else (pathlib.Path(__file__).resolve().parent / "native" / "v134_fa_release.so")
                if not (_v15_so_cand.is_file() and os.environ.get("ENABLE_W8_LASER_ATTN", "1") == "1"):
                    self.enable_w8_laser_attn = False
        return chosen

    def _warmup_triton_fused(self) -> None:
        """Compile & verify Triton-Ascend exact-FP32 fused kernels at boot with stage-isolated fallback."""
        if not (TRITON_AVAILABLE and self.enable_sp_mod and self.device.type == "npu"):
            self.use_triton_fused = False
            self.enable_w10_halfrope = False
            self._vae_triton_probe_ok = False
            return

        project_root = str(pathlib.Path(__file__).resolve().parents[1])
        use_probe = os.environ.get("LINGBOT_TRITON_SUBPROC_PROBE", "1") == "1"

        def _do_warmup() -> tuple[bool, bool, bool, bool]:
            core_ok = False
            laser_ok = False
            hr_ok = False
            try:
                with torch.device(self.device):
                    x = torch.randn(32, 2048, device=self.device, dtype=torch.bfloat16)
                    s1 = torch.randn(32, 2048, device=self.device, dtype=torch.bfloat16)
                    s2 = torch.randn(32, 2048, device=self.device, dtype=torch.bfloat16)
                    s3 = torch.randn(32, 2048, device=self.device, dtype=torch.bfloat16)
                    w = torch.ones(2048, device=self.device, dtype=torch.float32)
                    v = torch.ones(2048, device=self.device, dtype=torch.float32)
                    _ = triton_fused_adaln(x, w, v, v)
                    _ = triton_fused_post_res(x, s1, w, v, sub2=s2)
                    _ = triton_fused_post_res_and_adaln(x, s1, w, v, w, v, v, sub2=None)
                    _ = triton_fused_post_res_and_adaln(x, s1, w, v, w, v, v, sub2=s2)
                    if getattr(self, "enable_v15_post1_router_f32", False):
                        rf32 = torch.empty((32, 2048), device=self.device, dtype=torch.float32)
                        _ = triton_fused_post_res_and_adaln(x, s1, w, v, w, v, v, sub2=None, router_f32=rf32)
                        _ = triton_fused_post_res_and_adaln(x, s1, w, v, w, v, v, sub2=s2, router_f32=rf32)
                        del rf32
                    if self.enable_w7_moe_2stream or getattr(self, "enable_w17_split_moe_unp", False) or getattr(self, "enable_w18_full_unp_a2a", False):
                        _ = triton_fused_post_res3(x, s1, s2, w, v, sub3=s3)
                        _ = triton_fused_post_res3(x, s1, s2, w, v, sub3=None)
                        _ = triton_fused_post_res3_and_adaln(x, s1, s2, w, v, w, v, v, sub3=s3)
                        _ = triton_fused_post_res3_and_adaln(x, s1, s2, w, v, w, v, v, sub3=None)
                    qkv_p = torch.randn(1, 64, 3 * 8 * 128, device=self.device, dtype=torch.bfloat16)
                    w_d = torch.ones(128, device=self.device, dtype=torch.float32)
                    _ = triton_fused_qkv_bnsd_qknorm_fp32(qkv_p, w_d, w_d, num_heads=8, head_dim=128)
                    qk_p = torch.empty(1, 16, 128, 128, device=self.device, dtype=torch.bfloat16)
                    v_p = torch.empty(1, 8, 128, 128, device=self.device, dtype=torch.bfloat16)
                    _ = triton_fused_qkv_bnsd_qknorm_packed_offset_pad_fp32(
                        qkv_p, w_d, w_d, qk_p, v_p, num_heads=8, head_dim=128, s_offset=0, zero_tail_end=128
                    )
                    o_b = torch.randn(1, 8, 128, 128, device=self.device, dtype=torch.bfloat16)
                    m_b = torch.ones(1, 8, 128, 8, device=self.device, dtype=torch.float32) * 2.0
                    u_b = torch.ones(1, 8, 128, 8, device=self.device, dtype=torch.float32) * 100.0
                    o2d = torch.empty(64, 1024, device=self.device, dtype=torch.bfloat16)
                    _ = triton_bnsd_depad_to_2d(o_b, m_b, u_b, o2d, 64, 128, 64, 64, 8, 128)
                    self._sync()
                    core_ok = True

                    v_f16 = None
                    if self.enable_w8_laser_attn:
                        try:
                            v_f16 = torch.empty(1, 8, 128, 128, device=self.device, dtype=torch.float16)
                            qk_p_l = (
                                torch.empty(1, 16, 128, 128, device=self.device, dtype=torch.float16)
                                if getattr(self, "laser_fp16_qk", False)
                                else qk_p
                            )
                            _ = triton_fused_qkv_bnsd_qknorm_packed_offset_pad_fp32(
                                qkv_p,
                                w_d,
                                w_d,
                                qk_p_l,
                                v_f16,
                                num_heads=8,
                                head_dim=128,
                                s_offset=0,
                                zero_tail_end=128,
                                inv_scale=1.0 / self.laser_input_scale,
                            )
                            o_f16 = torch.randn(1, 8, 128, 128, device=self.device, dtype=torch.float16)
                            _ = triton_bnsd_scale_to_2d(o_b, o2d, 64, 128, 64, self.laser_input_scale, 8, 128)
                            _ = triton_bnsd_scale_to_2d(o_f16, o2d, 64, 128, 64, self.laser_input_scale, 8, 128)
                            _ = triton_bnsd_scale_slice_to_2d(o_b, o2d[:32], 0, 32, 64, 128, self.laser_input_scale, 8, 128)
                            _ = triton_bnsd_scale_slice_to_2d(o_f16, o2d[32:], 32, 32, 64, 128, self.laser_input_scale, 8, 128)
                            self._sync()
                            laser_ok = True
                        except Exception as exc:
                            logger.warning("[Rank %d] LaserAttention Triton warmup failed (%s); falling back to fa1_s128_lse.", self.rank, exc)
                            v_f16 = None

                    if self.enable_w10_halfrope:
                        try:
                            q_hr = torch.empty(1, 8, 128, 128, device=self.device, dtype=torch.bfloat16)
                            k_hr = torch.empty(1, 8, 128, 128, device=self.device, dtype=torch.bfloat16)
                            cs_h = torch.ones(128, 64, device=self.device, dtype=torch.bfloat16)
                            sn_h = torch.zeros(128, 64, device=self.device, dtype=torch.bfloat16)
                            _ = triton_fused_qkv_qknorm_halfrope_offset_pad_fp32(
                                qkv_p, w_d, w_d, cs_h, sn_h, q_hr, k_hr, v_p,
                                num_heads=8, head_dim=128, s_offset=0, zero_tail_end=128, inv_scale=1.0,
                            )
                            if laser_ok and v_f16 is not None:
                                q_hr_l = (
                                    torch.empty(1, 8, 128, 128, device=self.device, dtype=torch.float16)
                                    if getattr(self, "laser_fp16_qk", False)
                                    else q_hr
                                )
                                k_hr_l = (
                                    torch.empty(1, 8, 128, 128, device=self.device, dtype=torch.float16)
                                    if getattr(self, "laser_fp16_qk", False)
                                    else k_hr
                                )
                                _ = triton_fused_qkv_qknorm_halfrope_offset_pad_fp32(
                                    qkv_p, w_d, w_d, cs_h, sn_h, q_hr_l, k_hr_l, v_f16,
                                    num_heads=8, head_dim=128, s_offset=0, zero_tail_end=128, inv_scale=1.0 / self.laser_input_scale,
                                )
                            self._sync()
                            hr_ok = True
                        except Exception as exc:
                            logger.warning("[Rank %d] HalfRope Triton warmup failed (%s); falling back to npu_rotary_mul.", self.rank, exc)
                ep2_ok = False
                if getattr(self, "enable_w13_ep2_moe", False):
                    try:
                        gu_ep = torch.randn(512, 1536, device=self.device, dtype=torch.bfloat16)
                        et_ep = torch.full((64,), 4, device=self.device, dtype=torch.int64)
                        ao_ep = torch.empty(512, 768, device=self.device, dtype=torch.bfloat16)
                        triton_ep2_dyn_swiglu(gu_ep, et_ep, ao_ep)
                        r_idx_w = torch.randint(0, 128, (64, 8), device=self.device, dtype=torch.int32)
                        r_sc_w = torch.rand(64, 8, device=self.device, dtype=torch.float32)
                        idx_ep_w, sc_bf_w = triton_ep2_router_prep(r_idx_w, r_sc_w, half_e=64)
                        ridx_in_w = torch.randint(-1, 512, (512,), device=self.device, dtype=torch.int32)
                        e_lo_w, e_hi_w = (0, 64) if self.rank == 0 else (64, 128)
                        _ = triton_ep2_ridx_probs_mask(ridx_in_w, idx_ep_w, sc_bf_w, e_lo_w, e_hi_w)
                        self._sync()
                        ep2_ok = True
                    except Exception as exc:
                        logger.warning("[Rank %d] EP=2 dyn_swiglu Triton warmup failed (%s); using npu_swiglu.", self.rank, exc)
                return core_ok, laser_ok, hr_ok, ep2_ok
            except Exception as exc:
                logger.warning("[Rank %d] Triton-Ascend warmup failed (%s); falling back to eager SP-MOD.", self.rank, exc)
                return False, False, False, False

        # Probe DiT core, Laser Triton, VAE, HalfRope, and EP=2 dyn_swiglu (last) in ONE isolated child on Rank 0
        dit_probe_ok = True
        laser_probe_ok = bool(self.enable_w8_laser_attn)
        halfrope_probe_ok = bool(self.enable_w10_halfrope)
        vae_probe_ok = True
        ep2_probe_ok = bool(getattr(self, "enable_w13_ep2_moe", False))
        if use_probe:
            if self.rank == 0:
                dit_probe_ok, laser_probe_ok, halfrope_probe_ok, vae_probe_ok, ep2_probe_ok = _probe_triton_all_subprocess(
                    str(self.device),
                    project_root,
                    include_post_res3=bool(
                        self.enable_w7_moe_2stream
                        or getattr(self, "enable_w17_split_moe_unp", False)
                        or getattr(self, "enable_w18_full_unp_a2a", False)
                    ),
                    include_w8_laser=bool(self.enable_w8_laser_attn),
                    include_halfrope=bool(self.enable_w10_halfrope),
                    laser_fp16_qk=bool(getattr(self, "laser_fp16_qk", False)),
                    include_ep2_swiglu=bool(getattr(self, "enable_w13_ep2_moe", False)),
                )
            if self.tp_group is not None:
                box = [[dit_probe_ok, laser_probe_ok, halfrope_probe_ok, vae_probe_ok, ep2_probe_ok]]
                self._bcast_obj(box, src=0)
                dit_probe_ok, laser_probe_ok, halfrope_probe_ok, vae_probe_ok, ep2_probe_ok = (
                    bool(box[0][0]),
                    bool(box[0][1]),
                    bool(box[0][2]),
                    bool(box[0][3]),
                    bool(box[0][4]),
                )
        self._vae_triton_probe_ok = vae_probe_ok
        if not dit_probe_ok:
            self.use_triton_fused = False
            self.enable_w8_laser_attn = False
            self.enable_w10_halfrope = False
            self._w13_ep2_swiglu_ok = False
            logger.warning("[Rank %d] Skipping DiT Triton-Ascend kernels after isolated probe failure; using eager SP-MOD.", self.rank)
            return
        if self.enable_w8_laser_attn and not laser_probe_ok:
            self.enable_w8_laser_attn = False
            _worker_trace(f"R{self.rank} triton_laser_probe FAIL -> fallback fa1_s128_lse")
            logger.warning("[Rank %d] LaserAttention Triton probe failed; falling back to Wave 7 fa1_s128_lse.", self.rank)
        if self.enable_w10_halfrope and not halfrope_probe_ok:
            self.enable_w10_halfrope = False
            _worker_trace(f"R{self.rank} triton_halfrope_probe FAIL -> fallback npu_rotary_mul")
            logger.warning("[Rank %d] HalfRope Triton probe failed; falling back to npu_rotary_mul.", self.rank)

        core_ok, laser_ok, hr_ok, ep2_ok = False, False, False, False
        if self.rank == 0:
            core_ok, laser_ok, hr_ok, ep2_ok = _do_warmup()
        self._barrier()
        if self.rank != 0:
            core_ok, laser_ok, hr_ok, ep2_ok = _do_warmup()
        self.use_triton_fused = self._sync_bool_and(core_ok)
        all_laser_ok = self._sync_bool_and(laser_ok)
        all_hr_ok = self._sync_bool_and(hr_ok)
        all_ep2_ok = self._sync_bool_and(ep2_ok and ep2_probe_ok)
        self.enable_w8_laser_attn = bool(self.enable_w8_laser_attn and self.use_triton_fused and all_laser_ok)
        self.enable_w10_halfrope = bool(self.enable_w10_halfrope and self.use_triton_fused and all_hr_ok)
        self._w13_ep2_swiglu_ok = bool(getattr(self, "enable_w13_ep2_moe", False) and self.use_triton_fused and all_ep2_ok)
        if self.use_triton_fused:
            logger.info(
                "[Rank %d] Triton-Ascend exact-FP32 fused kernels verified (laser=%s, halfrope=%s, ep2_swiglu=%s).",
                self.rank,
                self.enable_w8_laser_attn,
                self.enable_w10_halfrope,
                self._w13_ep2_swiglu_ok,
            )

    def _probe_p2p_out_comm(self) -> None:
        """Warm up tp_group collective comm and verify static-pool 50 MB OutProj exchange BEFORE sharding weights.

        On Ascend ProcessGroupHCCL, calling batch_isend_irecv on a freshly created non-default
        sub-group (such as vLLM-Omni's wg.device_group) before any collective op can fail with
        EI0020 (port 16666 already bound). Running one tiny all_reduce first initializes the HCCL
        communicator cleanly, and we cascade automatically across:
          1. ``p2p`` (static-pool batch_isend_irecv, fastest & zero-leak)
          2. ``a2a`` (async cross-only all_to_all_single reusing the collective comm)
          3. ``rs``  (disables enable_w10_p2p_out before weight sharding -> proven ReduceScatter)
        """
        if not self.enable_w10_p2p_out:
            self._p2p_out_mode = "rs"
            return
        if not (
            self.world_size == 2
            and self.tp_group is not None
            and self.device.type == "npu"
            and self.use_triton_fused
            and (self.enable_w8_laser_attn or self.enable_w7_fa1_lse)
        ):
            self.enable_w10_p2p_out = False
            self._p2p_out_mode = "rs"
            return

        peer = int(getattr(self, "_p2p_peer_rank", 1 - self.rank))
        expected = float((1 - self.rank) + 1)
        pref_a2a = getattr(self, "w10_p2p_out_pref", "a2a") == "a2a"
        p2p_local_ok = False
        a2a_local_ok = False

        def _fallback_rs(reason: str) -> None:
            self.enable_w10_p2p_out = False
            self._p2p_out_mode = "rs"
            self._static_out2d_pad = None
            self._static_peer_out_recv = None
            if self.device.type == "npu" and hasattr(torch, "npu"):
                torch.npu.empty_cache()
            _worker_trace(f"R{self.rank} p2p_out_probe FAIL ({reason}) -> fallback ReduceScatter")
            logger.warning("[Rank %d] Disabled Wave 10 P2P OutProj after startup probe (%s); using ReduceScatter.", self.rank, reason)

        # Mandatory 1-op collective warmup prevents Ascend HCCL EI0020 on fresh new_group() comms!
        _warm_alloc_ok = True
        warm_t = None
        try:
            with torch.device(self.device):
                warm_t = torch.ones(4, device=self.device, dtype=torch.bfloat16)
        except Exception as exc:
            logger.warning("[Rank %d] P2P OutProj warmup tensor alloc failed (%s).", self.rank, exc)
            _warm_alloc_ok = False
        if not self._sync_bool_and(_warm_alloc_ok) or warm_t is None:
            _fallback_rs("warmup_alloc_failed")
            return
        _warm_ok = True
        try:
            with torch.device(self.device):
                dist.all_reduce(warm_t, group=self.tp_group)
                self._sync()
                del warm_t
        except Exception as exc:
            logger.warning("[Rank %d] P2P OutProj collective warmup failed (%s).", self.rank, exc)
            _warm_ok = False
        if not self._sync_bool_and(_warm_ok):
            _fallback_rs("collective_warmup_failed")
            return

        # [P0_05_OUTPROJ_ALLOC_CONSENSUS] Both ranks must confirm buffer alloc before ANY A2A/P2P collective!
        _buf_alloc_ok = True
        try:
            with torch.device(self.device):
                if self._static_out2d_pad is None:
                    self._static_out2d_pad = torch.zeros(
                        (2 * self._static_moe_p2p_cap, 1024), device=self.device, dtype=torch.bfloat16
                    )
                if self._static_peer_out_recv is None:
                    self._static_peer_out_recv = torch.zeros(
                        (self._static_moe_p2p_cap, 1024), device=self.device, dtype=torch.bfloat16
                    )
        except Exception as _be:
            logger.warning("[Rank %d] OutProj static buffer alloc failed (%s)", self.rank, _be)
            _buf_alloc_ok = False
        if not self._sync_bool_and(_buf_alloc_ok):
            _fallback_rs("static_buf_alloc_failed")
            return

        if pref_a2a:
            try:
                with torch.device(self.device):
                    send_v = self._static_out2d_pad[:16]
                    recv_v = self._static_peer_out_recv[:16]
                    send_v.fill_(float(self.rank + 1))
                    recv_v.zero_()
                    try:
                        splits = [0, 16] if self.rank == 0 else [16, 0]
                        work_a2a = dist.all_to_all_single(
                            recv_v, send_v, output_split_sizes=splits, input_split_sizes=splits,
                            group=self.tp_group, async_op=True,
                        )
                        work_a2a.wait()
                        self._sync()
                        max_err = (recv_v.float() - expected).abs().max().item()
                        a2a_local_ok = bool(math.isfinite(max_err) and max_err < 1e-2)
                    finally:
                        send_v.zero_()
                        recv_v.zero_()
            except Exception as exc:
                logger.warning("[Rank %d] Preferred a2a OutProj probe failed (%s); testing p2p.", self.rank, exc)
                a2a_local_ok = False
            if self._sync_bool_and(a2a_local_ok):
                self._p2p_out_mode = "a2a"
                _worker_trace(f"R{self.rank} p2p_out_probe OK mode=a2a peer={peer}")
                logger.info("[Rank %d] Verified preferred static-pool HCCL all_to_all_single OutProj (peer=%d).", self.rank, peer)
                return

        try:
            with torch.device(self.device):
                send_v = self._static_out2d_pad[:16]
                recv_v = self._static_peer_out_recv[:16]
                send_v.fill_(float(self.rank + 1))
                recv_v.zero_()
                try:
                    reqs = dist.batch_isend_irecv(
                        [
                            dist.P2POp(dist.isend, send_v, peer, group=self.tp_group),
                            dist.P2POp(dist.irecv, recv_v, peer, group=self.tp_group),
                        ]
                    )
                    for r_p in reqs:
                        r_p.wait()
                    self._sync()
                    max_err = (recv_v.float() - expected).abs().max().item()
                    p2p_local_ok = bool(math.isfinite(max_err) and max_err < 1e-2)
                    if not p2p_local_ok:
                        logger.warning("[Rank %d] P2P OutProj probe value mismatch (max_err=%.5f).", self.rank, max_err)
                finally:
                    send_v.zero_()
                    recv_v.zero_()
        except Exception as exc:
            logger.warning("[Rank %d] P2P OutProj batch_isend_irecv probe failed (%s); testing all_to_all_single.", self.rank, exc)
            p2p_local_ok = False

        if self._sync_bool_and(p2p_local_ok):
            self._p2p_out_mode = "p2p"
            _worker_trace(f"R{self.rank} p2p_out_probe OK mode=p2p peer={peer}")
            logger.info("[Rank %d] Verified static-pool HCCL batch_isend_irecv P2P OutProj (peer=%d).", self.rank, peer)
            return

        # Tier-2 fallback: async cross-only all_to_all_single (both ranks guaranteed non-None buffers!)
        a2a_local_ok = False
        try:
            with torch.device(self.device):
                send_v = self._static_out2d_pad[:16]
                recv_v = self._static_peer_out_recv[:16]
                send_v.fill_(float(self.rank + 1))
                recv_v.zero_()
                try:
                    splits = [0, 16] if self.rank == 0 else [16, 0]
                    work_a2a = dist.all_to_all_single(
                        recv_v,
                        send_v,
                        output_split_sizes=splits,
                        input_split_sizes=splits,
                        group=self.tp_group,
                        async_op=True,
                    )
                    work_a2a.wait()
                    self._sync()
                    max_err = (recv_v.float() - expected).abs().max().item()
                    a2a_local_ok = bool(math.isfinite(max_err) and max_err < 1e-2)
                finally:
                    send_v.zero_()
                    recv_v.zero_()
        except Exception as exc:
            logger.warning("[Rank %d] P2P OutProj all_to_all_single fallback failed (%s).", self.rank, exc)
            a2a_local_ok = False

        if self._sync_bool_and(a2a_local_ok):
            self._p2p_out_mode = "a2a"
            _worker_trace(f"R{self.rank} p2p_out_probe OK mode=a2a peer={peer}")
            logger.info("[Rank %d] Verified static-pool HCCL all_to_all_single OutProj fallback (peer=%d).", self.rank, peer)
            return

        _fallback_rs("probe_failed")


    def _load_v15_ep2_native(self) -> None:
        """Load and self-verify Ascend C EP2 gating + routing native ops (fallback cleanly to native)."""
        from .turn9 import Dispatch

        shared_mode = os.environ.get("V15_SHARED_MODE", "mid").strip() or "mid"
        gate_batch = int(os.environ.get("V15_EP2_GATE_BATCH", "16"))
        enabled: list[str] = []
        if self.device.type == "npu" and os.environ.get("ENABLE_V15_EP2_NATIVE", "1") == "1":
            native_dir = pathlib.Path(__file__).resolve().parent / "native"
            g_so = native_dir / "v15_ep2_gating_topk_prep.so"
            r_so = native_dir / "v15_ep2_init_routing.so"
            if g_so.is_file():
                try:
                    torch.ops.load_library(str(g_so))
                    if hasattr(torch.ops.v15_ep2_gating_topk_prep, "run"):
                        logits = torch.randn((256, 128), device=self.device, dtype=torch.float32) * 0.2
                        bias = torch.zeros((128,), device=self.device, dtype=torch.float32)
                        idx = torch.empty((256, 8), device=self.device, dtype=torch.int32)
                        prob = torch.empty((256, 8), device=self.device, dtype=torch.bfloat16)
                        torch.ops.v15_ep2_gating_topk_prep.run(logits, bias, idx, prob, 1.0, gate_batch)
                        self._sync()
                        if torch.isfinite(prob).all().item() and int(idx.min().item()) >= 0 and int(idx.max().item()) < 128:
                            enabled.append("gating")
                except Exception as exc:
                    logger.warning("[Rank %d] EP2 native gating probe failed (%s); falling back to native.", self.rank, exc)
            if r_so.is_file():
                try:
                    torch.ops.load_library(str(r_so))
                    if hasattr(torch.ops.v15_ep2_init_routing, "run"):
                        x = torch.randn((256, 2048), device=self.device, dtype=torch.bfloat16) * 0.1
                        idx = torch.randint(0, 128, (256, 8), device=self.device, dtype=torch.int32)
                        exp_buf = torch.empty((256 * 8, 2048), device=self.device, dtype=torch.bfloat16)
                        rev_buf = torch.empty((256, 8), device=self.device, dtype=torch.int32)
                        sz_buf = torch.empty((64,), device=self.device, dtype=torch.int64)
                        scr_buf = torch.empty((48, 64), device=self.device, dtype=torch.int32)
                        torch.ops.v15_ep2_init_routing.run(x, idx, exp_buf, rev_buf, sz_buf, scr_buf, 0)
                        self._sync()
                        if int(sz_buf.sum().item()) > 0:
                            enabled.append("routing")
                except Exception as exc:
                    logger.warning("[Rank %d] EP2 native routing probe failed (%s); falling back to native.", self.rank, exc)
        # Synchronize enabled list across both ranks so TP2 never desyncs
        ok_g = self._sync_bool_and("gating" in enabled)
        ok_r = self._sync_bool_and("routing" in enabled)
        synced = tuple([m for m, ok in (("gating", ok_g), ("routing", ok_r)) if ok])
        self._t9 = Dispatch(synced, native_km=False, shared_mode=shared_mode, gate_batch=gate_batch)
        qk_env = os.environ.get("V15_T9_QK_MODE", "scale1").strip().lower()
        if self.v15_laser_ok and qk_env in ("scale1", "native", "legacy"):
            self._t9_qk_mode = qk_env
        else:
            self._t9_qk_mode = "legacy"
        _worker_trace(
            f"R{self.rank} v18_ep2 laser={self.v15_laser_ok} qk={self._t9_qk_mode} "
            f"ep2={list(synced)} aic={os.environ.get('T14_AIC_CORES')} ws={self.v15_laser_ws_bytes>>20}M"
        )

    def _load_v18_catlass_moe(self) -> None:
        """Load, probe, and synchronize hardened Pure-BF16 CATLASS MoE (2-MB P2P post_g2a)."""
        self._v18_moe = None
        # [V20_SHDN_POST2_INIT]
        self._v20_shdn_post2 = None
        self._v20_shdn_post2_ctx = None
        if self.device.type == 'npu' and (os.environ.get('ENABLE_V20_SHDN_POST2', '0') == '1' or os.environ.get('V20_SHDN_SO', '').strip()):
            _shdn_so_cands = [
                os.environ.get('V20_SHDN_SO', '').strip(),
                str(pathlib.Path(__file__).resolve().parent / 'native' / 'v20_fused_sh_dn_post2.so'),
                '/tmp/v20_fused_sh_dn_post2/build/v20_fused_sh_dn_post2.so',
            ]
            _shdn_so_p = next((p for p in _shdn_so_cands if p and pathlib.Path(p).is_file()), None)
            _shdn_ok = False
            _shdn_ctx = None
            if _shdn_so_p is not None:
                try:
                    from .v20_fused_sh_dn_post2_bridge import V20FusedShDnPost2Context
                    _shdn_ctx = V20FusedShDnPost2Context.create(self.device, so_path=_shdn_so_p)
                    _shdn_ok = _shdn_ctx is not None
                except Exception as _shdn_exc:
                    logger.warning('[Rank %d] v20_shdn_post2 load failed (%s); falling back.', self.rank, _shdn_exc)
            if self._sync_bool_and(_shdn_ok) and _shdn_ctx is not None:
                self._v20_shdn_post2_ctx = _shdn_ctx
                if os.environ.get('ENABLE_V20_SHDN_POST2', '0') == '1':
                    self._v20_shdn_post2 = self._v20_shdn_post2_ctx
        self._v18_moe_mode = os.environ.get("V18_MOE_MODE", "w19_p2p").strip() or "w19_p2p"
        self._v18_moe_shared_mode = os.environ.get("V18_MOE_SHARED_MODE", "post_g2a").strip() or "post_g2a"
        self._v18_qkv = None
        # [V20_QKV_MIX_INIT]
        self._v20_qkv_ctx = None
        if self.device.type == 'npu' and (os.environ.get('ENABLE_V20_QKV_MIX', '0') == '1' or os.environ.get('V20_QKV_MIX_SO', '').strip()):
            _qkv_so_cands = [
                os.environ.get('V20_QKV_MIX_SO', '').strip(),
                str(pathlib.Path(__file__).resolve().parent / 'native' / 'v20_qkv_qknorm_halfrope_v2.so'),
                '/tmp/v20_qkv_qknorm_halfrope_v2/build/v20_qkv_qknorm_halfrope_v2.so',
                str(pathlib.Path(__file__).resolve().parent / 'native' / 'v20_qkv_qknorm_halfrope.so'),
            ]
            _qkv_so_p = next((p for p in _qkv_so_cands if p and pathlib.Path(p).is_file()), None)
            _qkv_ok = False
            _qkv_ctx = None
            if _qkv_so_p is not None:
                try:
                    from .v20_qkv_qknorm_halfrope_bridge import V20QkvHalfRopeMixContext
                    _qkv_ctx = V20QkvHalfRopeMixContext.create(self.device, so_path=_qkv_so_p)
                    _qkv_ok = _qkv_ctx is not None
                except Exception as _qkv_exc:
                    logger.warning('[Rank %d] v20_qkv_mix load failed (%s); falling back.', self.rank, _qkv_exc)
            if self._sync_bool_and(_qkv_ok) and _qkv_ctx is not None:
                self._v20_qkv_ctx = _qkv_ctx
                if os.environ.get('ENABLE_V20_QKV_MIX', '0') == '1':
                    self._v18_qkv = self._v20_qkv_ctx
        self._v18_outp = None
        # [V24_OUTPROJ_LOCAL_INIT]
        self._v24_outproj_local = None
        if self.device.type == 'npu' and os.environ.get('ENABLE_V24_OUTPROJ_LOCAL', '0') == '1':
            _ol_ok = False
            _ol_ctx = None
            try:
                _ol_so_cands = [
                    os.environ.get('V24_OUTPROJ_LOCAL_SO', '').strip(),
                    str(pathlib.Path(__file__).resolve().parent / 'native' / 'v24_outproj_local_fla.so'),
                    '/tmp/v24_outproj_local_fla/build/v24_outproj_local_fla.so',
                ]
                _ol_so_p = next((p for p in _ol_so_cands if p and pathlib.Path(p).is_file()), None)
                if _ol_so_p is not None:
                    from .v24_outproj_local_fla_bridge import V24OutProjLocalContext
                    _ol_ctx = V24OutProjLocalContext.create(self.device, so_path=_ol_so_p)
                    _ol_ok = True
                else:
                    logger.warning('[Rank %d] ENABLE_V24_OUTPROJ_LOCAL=1 but .so not found in %s', self.rank, _ol_so_cands)
            except Exception as _ol_exc:
                logger.warning('[Rank %d] v24_outproj_local_fla load failed (%s); falling back.', self.rank, _ol_exc)
                _ol_ok = False
            if self._sync_bool_and(_ol_ok) and _ol_ctx is not None:
                self._v24_outproj_local = _ol_ctx
        # [V20_OUTP_MIX_INIT]
        self._v20_outp_ctx = None
        if self.device.type == 'npu' and (os.environ.get('ENABLE_V20_OUTP_MIX', '0') == '1' or os.environ.get('V20_OUTP_SO', '').strip()):
            _outp_so_cands = [
                os.environ.get('V20_OUTP_SO', '').strip(),
                str(pathlib.Path(__file__).resolve().parent / 'native' / 'v20_fused_outproj_post1.so'),
                '/tmp/v20_fused_outproj_post1/build/v20_fused_outproj_post1.so',
            ]
            _outp_so_p = next((p for p in _outp_so_cands if p and pathlib.Path(p).is_file()), None)
            _outp_ok = False
            _outp_ctx = None
            if _outp_so_p is not None:
                try:
                    from .v20_fused_outproj_post1_bridge import V20FusedOutProjPost1Context
                    _outp_ctx = V20FusedOutProjPost1Context.create(self.device, so_path=_outp_so_p)
                    _outp_ok = _outp_ctx is not None
                except Exception as _outp_exc:
                    logger.warning('[Rank %d] v20_outp_mix load failed (%s); falling back.', self.rank, _outp_exc)
            if self._sync_bool_and(_outp_ok) and _outp_ctx is not None:
                self._v20_outp_ctx = _outp_ctx
                if os.environ.get('ENABLE_V20_OUTP_MIX', '0') == '1':
                    self._v18_outp = self._v20_outp_ctx
        # [V25_MOE_SUPER_STACK_INIT]
        if self.device.type == "npu" and os.environ.get("ENABLE_V25_MOE_SUPER", "0") == "1":
            super_ok = False
            super_ctx = None
            try:
                if getattr(self, "_v18_moe_mode", "w19_p2p") == "one_p2p_gf":
                    raise RuntimeError("V25_MOE_SUPER incompatible with V18_MOE_MODE=one_p2p_gf; use w19_p2p!")
                # [P0_07_PRELOAD_V58_V60] Pre-load native #58 Router & #60 GMM1 before V25MoeSuperW19Context.create()
                _nat_dir = pathlib.Path(__file__).resolve().parent / "native"
                for _so_nm in ("v58_fp32_router_v2.so", "v88_fp32_router_v3.so", "v60_gmm1_dualsrc_merged_m.so", "v82_moe_gmm2_token_prefix.so"):
                    _sp = _nat_dir / _so_nm
                    if _sp.is_file():
                        try:
                            torch.ops.load_library(str(_sp))
                        except Exception as _le:
                            logger.warning("[Rank %d] pre-load %s failed (%s)", self.rank, _so_nm, _le)
                from .v25_moe_super_w19_bridge import V25MoeSuperW19Context
                super_ctx = V25MoeSuperW19Context.create(self.device)
                n_nz_s = super_ctx.ensure_model_weights_nz(self.transformer)
                super_ok, s_cos = super_ctx.probe_startup(self.transformer.blocks[0])
                _worker_trace(f"R{self.rank} v25_moe_super probe ok={super_ok} cos={s_cos:.6f} n_nz={n_nz_s} cfg=({super_ctx.config_summary()})")
            except Exception as exc:
                logger.warning("[Rank %d] v25_moe_super load/probe failed (%s); falling back.", self.rank, exc)
                super_ok = False
            finally:
                if torch_npu is not None:
                    torch_npu.npu.config.allow_internal_format = True
            if self._sync_bool_and(super_ok) and super_ctx is not None:
                self._v18_moe = super_ctx
                logger.info("[Rank %d] v25_moe_super ACTIVE (%s)", self.rank, super_ctx.config_summary())
        if self.device.type == "npu" and (os.environ.get("ENABLE_V24_QKV_PARTIAL_A", "0") == "1" or os.environ.get("V24_QKV_VARIANT", "").strip()):
            qkv24_ok = False
            qkv24_ctx = None
            try:
                from .v24_qkv_partial_a_bridge import V24QkvPartialAMixContext
                qkv24_ctx = V24QkvPartialAMixContext.create(self.device)
                n_qkv_w = qkv24_ctx.validate_model_weights(self.transformer)
                qkv24_ok = bool(n_qkv_w > 0)
                _worker_trace(f"R{self.rank} v24_qkv_partial_a loaded backend={qkv24_ctx._backend_name} comm={qkv24_ctx.comm_mode} aic={qkv24_ctx.aic_cores} blocks={n_qkv_w}")
            except Exception as exc:
                logger.warning("[Rank %d] v24_qkv_partial_a init failed (%s); keeping existing QKV path.", self.rank, exc)
                qkv24_ok = False
            if self._sync_bool_and(qkv24_ok) and qkv24_ctx is not None:
                self._v18_qkv = qkv24_ctx
        local_ok = False
        ctx = None
        if self._v18_moe is None and self.device.type == "npu" and os.environ.get("ENABLE_V18_CATLASS_MOE", "1") == "1":
            try:
                from .v18_catlass_moe_w19_bridge import V18CatlassMoeContext
                so_path = pathlib.Path(__file__).resolve().parent / "native" / "v18_catlass_moe.so"
                if so_path.is_file():
                    cores = int(os.environ.get("V18_MOE_AIC_CORES", "20"))
                    ctx = V18CatlassMoeContext.create(self.device, so_path=so_path, aic_cores=cores, uc_dn=False)
                    n_nz = ctx.ensure_model_weights_nz(self.transformer)
                    # 2ms startup parity probe on real block-0 weights
                    blk0 = self.transformer.blocks[0]
                    torch.manual_seed(20261212)
                    x0 = torch.randn((512, 2048), device=self.device, dtype=torch.bfloat16) * 0.25
                    gl0 = torch.full((64,), 8, device=self.device, dtype=torch.int64)
                    w13, w2 = blk0.ffn._ascend_w13_t, blk0.ffn._ascend_w2_t
                    gu_ref = torch_npu.npu_grouped_matmul([x0], [w13], group_list=gl0, split_item=3, group_type=0, group_list_type=1)[0]
                    act_ref = torch_npu.npu_swiglu(gu_ref, dim=-1)
                    dn_ref = torch_npu.npu_grouped_matmul([act_ref], [w2], group_list=gl0, split_item=3, group_type=0, group_list_type=1)[0]
                    act_got = torch.empty_like(act_ref)
                    dn_got = torch.empty_like(dn_ref)
                    ctx.gmm1_swiglu(x0, w13, gl0, act_got)
                    ctx.gmm2(act_got, w2, gl0, dn_got)
                    self._sync()
                    cos = torch.nn.functional.cosine_similarity(dn_ref.float().flatten(), dn_got.float().flatten(), dim=0).item()
                    local_ok = bool(torch.isfinite(dn_got).all().item() and cos > 0.9995)
                    del x0, gl0, gu_ref, act_ref, dn_ref, act_got, dn_got
                    torch.npu.empty_cache()
                    _worker_trace(f"R{self.rank} v18_catlass_moe probe ok={local_ok} cos={cos:.6f} n_nz={n_nz} mode={self._v18_moe_mode}/{self._v18_moe_shared_mode}")
            except Exception as exc:
                logger.warning("[Rank %d] v18_catlass_moe load/probe failed (%s); falling back to stock W19.", self.rank, exc)
                local_ok = False
            finally:
                if torch_npu is not None:
                    torch_npu.npu.config.allow_internal_format = True
        if self._v18_moe is None:
            if self._sync_bool_and(local_ok) and ctx is not None:
                self._v18_moe = ctx
                logger.info(
                    "[Rank %d] v18_catlass_moe ACTIVE (mode=%s shared=%s aic=%d)",
                    self.rank, self._v18_moe_mode, self._v18_moe_shared_mode, ctx.aic_cores,
                )
            else:
                self._v18_moe = None

    def _init_v18_l2_arena_and_n1(self) -> None:
        """Warm up N1_B non-layer Triton DMD/norm_out and calibrate PerDieL2ColoringArena."""
        if self.device.type != "npu":
            return
        if os.environ.get("ENABLE_N1_TRITON_DMD", "1") == "1":
            ok_dmd = False
            _n1_warmup_fn = None
            try:
                from .nonlayer_zero_drift import warmup_nonlayer_zero_drift as _n1_warmup_fn
            except Exception as exc:
                logger.warning("[Rank %d] N1_B import skipped (%s)", self.rank, exc)
            if self.rank == 0 and _n1_warmup_fn is not None:
                try:
                    ok_dmd, _ = _n1_warmup_fn(self.device)
                except Exception as exc:
                    logger.warning("[Rank %d] N1_B warmup skipped (%s)", self.rank, exc)
                    ok_dmd = False
            self._barrier()
            if self.rank != 0 and _n1_warmup_fn is not None:
                try:
                    ok_dmd, _ = _n1_warmup_fn(self.device)
                except Exception as exc:
                    logger.warning("[Rank %d] N1_B warmup skipped (%s)", self.rank, exc)
                    ok_dmd = False
            self.enable_n1_triton_dmd = self._sync_bool_and(bool(ok_dmd))
            self._v152_triton_warmed = False
            try:
                from .v152_outer_dit_zerobubble import (
                    v152_flags as _v152_init_flags,
                    warmup_v152_triton as _v152_warmup_triton,
                )
                _, _v152_want_loc = _v152_init_flags()
                if _v152_want_loc:
                    _w_ok = False
                    if self.rank == 0:
                        try:
                            _w_ok = bool(_v152_warmup_triton(self.device))
                        except Exception as _v152_r0e:
                            logger.warning("[Rank 0] V152 Triton warmup failed (%s)", _v152_r0e)
                            _w_ok = False
                    self._barrier()
                    if self.rank != 0:
                        try:
                            _w_ok = bool(_v152_warmup_triton(self.device))
                        except Exception as _v152_r1e:
                            logger.warning("[Rank %d] V152 Triton warmup failed (%s)", self.rank, _v152_r1e)
                            _w_ok = False
                    self._v152_triton_warmed = self._sync_bool_and(bool(_w_ok))
                    logger.info("[Rank %d] V152 local-patch DMD Triton startup warmup=%s", self.rank, self._v152_triton_warmed)
            except Exception as _v152_wexc:
                logger.warning("[Rank %d] V152 Triton startup warmup skipped (%s)", self.rank, _v152_wexc)
            # [V29_INSTANT_D2H_N1_HOOK]
            # [V29_PATCHIFY_RANK_JOIN_R2]
            # [V29_MAINTHREAD_POLL_R3]
            # [V29_PRE_SYNC_DRAIN_R32]
            _v29_ok_a, _v29_ok_d, _v29_ok_n, _v29_ok_p = False, False, False, False
            _v29_msg_a, _v29_msg_d, _v29_msg_n, _v29_msg_p = "off", "off", "off", "off"
            try:
                import importlib as _v29_imp
                from .dmd_scheduler import FastDMDStudentScheduler as _V29SchCls
                from .nonlayer_zero_drift import (
                    fast_patchify_local_slice as _v29_patchify,
                    run_fast_dmd_step as _v29_dmd_step,
                    triton_fused_layernorm_adaln as _v29_ln_adaln,
                )
                try:
                    from . import v29_nonlayer_n1_bridge as _v29_n1
                except ImportError:
                    _v29_n1 = _v29_imp.import_module("v29_nonlayer_n1_bridge")
                if os.environ.get("ENABLE_V29_N1_PIN_RNG", "0") == "1":
                    _v29_ok_a, _v29_msg_a = _v29_n1.verify_n1_rng_raw_bit_gate(self.device, dma_stream=getattr(self, "_s_d2h", None))
                if self.enable_n1_triton_dmd and os.environ.get("ENABLE_V29_N1_DMD", "0") == "1":
                    _v29_ok_d, _v29_msg_d = _v29_n1.verify_n1_dmd_raw_bit_gate(_V29SchCls, _v29_dmd_step, self.device)
                if os.environ.get("ENABLE_V29_N1_NORM_OUT", "0") == "1":
                    _v29_norm_m = getattr(getattr(self, "transformer", None), "norm_out", None)
                    _v29_ok_n, _v29_msg_n = _v29_n1.verify_n1_norm_out_raw_bit_gate(_v29_ln_adaln, self.device, norm_out_module=_v29_norm_m)
                if os.environ.get("ENABLE_V29_N1_PATCHIFY", "0") == "1":
                    _v29_ok_p, _v29_msg_p = _v29_n1.verify_n1_patchify_raw_bit_gate(_v29_patchify, self.device)
            except Exception as _v29_exc:
                logger.warning("[Rank %d] V29 N1 startup gate exception (%s); keeping stock path", self.rank, _v29_exc)
                _v29_ok_a = _v29_ok_d = _v29_ok_n = _v29_ok_p = False
            self._v29_n1_rng_ok = self._sync_bool_and(bool(_v29_ok_a))
            self._v29_n1_dmd_ok = self._sync_bool_and(bool(_v29_ok_d))
            self._v29_n1_norm_out_ok = self._sync_bool_and(bool(_v29_ok_n))
            self._v29_n1_patchify_ok = self._sync_bool_and(bool(_v29_ok_p))
            logger.info(
                "[Rank %d] V29 N1 startup RAW-BIT gates: rng=%s(%s) dmd=%s(%s) norm=%s(%s) patchify=%s(%s)",
                self.rank, self._v29_n1_rng_ok, _v29_msg_a, self._v29_n1_dmd_ok, _v29_msg_d,
                self._v29_n1_norm_out_ok, _v29_msg_n, self._v29_n1_patchify_ok, _v29_msg_p,
            )
        if (
            self.v15_laser_ok
            and self._v15_laser_op is not None
            and os.environ.get("ENABLE_L2_ARENA", "1") == "1"
        ):
            # [V25_CAL_V5_HOOK]
                    # [V42_CAL_V5_R2_VERIFIED]
            try:
                if os.environ.get("ENABLE_V142_SAFESLOT", "0") == "1":
                    # [V28_P0_2B_SAFESLOT_PREFLIGHT] Dual-rank preflight before entering SafeSlot collectives
                    from .v142_l2_safeslot import calibrate_fa_l2_safeslot as _v142_cal_ss
                    _ss_ns_name = os.environ.get("V15_LASER_NS", "d134_ctrl_d8_el1_bt3").strip() or "d134_ctrl_d8_el1_bt3"
                    _ss_ns_lib = getattr(torch.ops, _ss_ns_name, None)
                    _ss_pre_ok = bool(_ss_ns_lib is not None and callable(getattr(_ss_ns_lib, "run_bt", None)))
                    if not self._sync_bool_and(_ss_pre_ok):
                        raise RuntimeError(f"V142_SAFESLOT requires run_bt on torch.ops.{_ss_ns_name} on ALL ranks")
                    _tp_g_ss = self.tp_group
                    class _SsTpDistAdapter:
                        @staticmethod
                        def is_available(): return bool(dist.is_available())
                        @staticmethod
                        def is_initialized(): return bool(_tp_g_ss is not None and dist.is_available() and dist.is_initialized())
                        @staticmethod
                        def get_world_size(): return dist.get_world_size(_tp_g_ss) if _tp_g_ss is not None else 1
                        @staticmethod
                        def get_rank(): return dist.get_rank(_tp_g_ss) if _tp_g_ss is not None else 0
                        @staticmethod
                        def barrier(): dist.barrier(group=_tp_g_ss)
                        @staticmethod
                        def all_reduce(t, op=dist.ReduceOp.MAX): dist.all_reduce(t, op=op, group=_tp_g_ss)
                        @staticmethod
                        def all_gather(tl, t): dist.all_gather(tl, t, group=_tp_g_ss)
                        @staticmethod
                        def broadcast(t, src=0):
                            _gsrc = dist.get_global_rank(_tp_g_ss, src) if (_tp_g_ss is not None and hasattr(dist, "get_global_rank")) else src
                            dist.broadcast(t, src=_gsrc, group=_tp_g_ss)
                        ReduceOp = dist.ReduceOp
                    _ss_qp = float(os.environ.get("V121_QK_RECIP_POW2", "1.0") or "1.0")
                    _ss_q_sh = float(getattr(self, "_v108_q_shift", 0.0) or 0.0) * _ss_qp
                    _ss_k_sh = float(getattr(self, "_v105_k_shift", 0.0) or 0.0) / _ss_qp
                    _ss_v_sh = float(getattr(self, "_v102_v_shift", 0.0) or 0.0)
                    _ss_bc = float(os.environ.get("V140_BETA_CONST", "0.0") or "0.0")
                    _ss_ext_out = getattr(self, "_v92_cal_out_buf", None)
                    if _ss_ext_out is None:
                        _ss_ext_out = getattr(self, "_static_out2d_pad", None)
                    _ss_bufs = _v142_cal_ss(
                        _ss_ns_lib,
                        self.device,
                        max_seq=53248,
                        probe_seq=49664,
                        probe_pad=0,
                        heads=8,
                        cores=0,
                        q_dtype=(torch.float16 if getattr(self, "laser_fp16_qk", False) else torch.bfloat16),
                        q_shift=_ss_q_sh,
                        k_shift=_ss_k_sh,
                        v_shift=_ss_v_sh,
                        beta_const=_ss_bc,
                        out_scale=float(self.laser_input_scale),
                        include_beta=True,
                        external_out_buf=_ss_ext_out,
                        dist_backend=_SsTpDistAdapter,
                    )
                    self._l2_arena = _ss_bufs
                    self.enable_l2_arena = True
                    _worker_trace(
                        f"R{self.rank} V142_SAFESLOT_V8 OK chosen_by_seq={_ss_bufs.chosen_by_seq} beta_arena={_ss_bufs.arena_beta is not None} "
                        f"base={_ss_bufs.base_ms:.2f} worst={_ss_bufs.worst_ms:.2f} best={_ss_bufs.best_ms:.2f}ms "
                        f"joint_max={_ss_bufs.joint_max_ms:.2f}ms anchor_max={_ss_bufs.anchor_max_ms:.2f}ms "
                        f"ws={_ss_bufs.ws_bytes>>20}MiB shapes={_ss_bufs.multi_shape_ms} calib={_ss_bufs.calib_s:.2f}s"
                    )
                elif os.environ.get("ENABLE_V25_CAL_V5", "0") == "1" or os.environ.get("ENABLE_V25_CAL_V7", "0") == "1" or os.environ.get("ENABLE_V25_CAL_V8", "0") == "1":
                    # [P0_06_CAL_V8_NATIVE]
                    _use_cal_v8 = os.environ.get("ENABLE_V25_CAL_V8", "0") == "1"
                    _use_cal_v7 = _use_cal_v8 or (os.environ.get("ENABLE_V25_CAL_V7", "0") == "1")
                    if _use_cal_v8:
                        from .l2_coloring_arena_v8 import PerDieL2ColoringArena as _PerDieCalCls
                    elif _use_cal_v7:
                        from .l2_coloring_arena_v7 import PerDieL2ColoringArena as _PerDieCalCls
                    else:
                        from .l2_coloring_arena_v5 import PerDieL2ColoringArena as _PerDieCalCls
                    _cal_ns = os.environ.get("V15_LASER_NS", "t14_ref_uc").strip() or "t14_ref_uc"
                    _cal_aic = os.environ.get("T14_AIC_CORES", "20").strip() or "20"
                    _cal_cfg_key = f"{_cal_ns}_aic{_cal_aic}"
                    _cal_alloc_ok = False
                    arena = None
                    try:
                        _cal_kw = dict(
                            device=self.device,
                            local_n_heads=8,
                            local_head_dim=128,
                            ws_bytes=int(self.v15_laser_ws_bytes),
                            s_max=53248,
                            q_dtype=(torch.float16 if getattr(self, "laser_fp16_qk", False) else torch.bfloat16),
                            v_dtype=torch.float16,
                            ws_span_mib=(192 if _use_cal_v7 else 160),
                            v_pad_mib=(64 if _use_cal_v7 else 32),
                            k_pad_mib=(64 if _use_cal_v7 else 2),
                            rank=self.rank,
                            external_out_buf=(getattr(self, "_v92_cal_out_buf", None) if getattr(self, "_v92_cal_out_buf", None) is not None else getattr(self, "_static_out2d_pad", None)),
                            config_key=_cal_cfg_key,
                        )
                        if _use_cal_v7:
                            _cal_kw["q_pad_mib"] = 32
                        arena = _PerDieCalCls(**_cal_kw)
                        _cal_alloc_ok = True
                    except Exception as _cal_ae:
                        logger.warning("[Rank %d] CAL_V5 arena alloc failed (%s)", self.rank, _cal_ae)
                    if not self._sync_bool_and(_cal_alloc_ok) or arena is None:
                        raise RuntimeError("CAL_V5 arena alloc failed on >=1 rank")
                    in_sc = float(self.laser_input_scale)
                    op = self._v15_laser_op
                    _tp_g = self.tp_group
                    class _TpDistAdapter:
                        @staticmethod
                        def is_available(): return bool(dist.is_available())
                        @staticmethod
                        def is_initialized(): return bool(_tp_g is not None and dist.is_available() and dist.is_initialized())
                        @staticmethod
                        def get_world_size(): return dist.get_world_size(_tp_g) if _tp_g is not None else 1
                        @staticmethod
                        def get_rank(): return dist.get_rank(_tp_g) if _tp_g is not None else 0
                        @staticmethod
                        def barrier(): dist.barrier(group=_tp_g)
                        @staticmethod
                        def all_reduce(t, op=dist.ReduceOp.MIN): dist.all_reduce(t, op=op, group=_tp_g)
                        @staticmethod
                        def all_gather(tl, t): dist.all_gather(tl, t, group=_tp_g)
                        @staticmethod
                        def broadcast(t, src=0):
                            _gsrc = dist.get_global_rank(_tp_g, src) if (_tp_g is not None and hasattr(dist, "get_global_rank")) else src
                            dist.broadcast(t, src=_gsrc, group=_tp_g)
                        ReduceOp = dist.ReduceOp
                    _cal_shapes_s = os.environ.get("V25_CAL_SHAPES", "49152,49408,49664,49920,50176")
                    _cal_shapes = [int(x.strip()) for x in _cal_shapes_s.split(",") if x.strip().isdigit()]
                    if not _cal_shapes:
                        _cal_shapes = [49152, 49408, 49664, 49920, 50176]
                    _cal_budget = float(os.environ.get("V25_CAL_BUDGET_S", "90.0"))
                    _cal_max_calls = int(os.environ.get("V25_CAL_MAX_CALLS", "1500"))  # [V134A_CAL_CALLS_1500]
                    _cal_kw = {}
                    if _use_cal_v7:
                        _cal_kw = dict(
                            coarse_step_mib=int(os.environ.get("V25_CAL_COARSE_MIB", "8") or "8"),
                            fine_step_mib=int(os.environ.get("V25_CAL_FINE_MIB", "2") or "2"),
                            fine_radius_mib=int(os.environ.get("V25_CAL_FINE_RAD_MIB", "4") or "4"),
                            v_step_mib=int(os.environ.get("V25_CAL_V_STEP_MIB", "8") or "8"),
                            k_step_mib=int(os.environ.get("V25_CAL_K_STEP_MIB", "8") or "8"),
                            q_step_mib=int(os.environ.get("V25_CAL_Q_STEP_MIB", "4") or "4"),
                            coarse_measure_iters=int(os.environ.get("V25_CAL_COARSE_ITERS", "1") or "1"),
                            preheat_iters=int(os.environ.get("V132_CAL_PREHEAT_ITERS", os.environ.get("V25_CAL_PREHEAT", "12")) or "12"),
                        )
                    else:
                        _cal_kw = dict(
                            coarse_step_mib=16, fine_step_mib=4, fine_radius_mib=8, v_step_mib=16,
                            preheat_iters=4,
                        )
                    # [V130_CAL_BT_RUNNER] Calibrate actual run_bt + beta + active V_SHIFT + hot gap_ms!
                    _cal_bt_en = os.environ.get("ENABLE_V130_CAL_BT", "1") == "1"
                    _cal_ns_lib = getattr(torch.ops, _cal_ns, None) if _cal_bt_en else None
                    _cal_bt_op = getattr(_cal_ns_lib, "run_bt", None) if _cal_ns_lib is not None else None
                    _cal_q_sh = float(os.environ.get("V108_Q_SHIFT", "0.0") or "0.0") if _cal_bt_en else 0.0
                    _cal_k_sh = float(os.environ.get("V105_K_SHIFT", os.environ.get("V108_K_SHIFT", "0.0")) or "0.0") if _cal_bt_en else 0.0
                    _cal_v_sh = float(os.environ.get("V102_V_SHIFT", os.environ.get("V65_QKV_V_SHIFT", "0.0")) or "0.0") if _cal_bt_en else 0.0
                    _cal_gap_ms = float(os.environ.get("V130_CAL_GAP_MS", "0.0") or "0.0") if _cal_bt_en else 12.0
                    _cal_beta_cache = {}
                    def _mk_cal_runner(_s):
                        if _cal_bt_op is not None and (_cal_q_sh != 0.0 or _cal_v_sh != 0.0):
                            def _run_bt_cal(q, k, v, o, ws, _bt=_cal_bt_op, _vs=_cal_v_sh, _qs=_cal_q_sh, _ks=_cal_k_sh, _sz=int(_s)):
                                _b = _cal_beta_cache.get(_sz)
                                if _b is None:
                                    if _qs != 0.0:
                                        _b = (-float(_qs) * k.float().sum(dim=-1)).contiguous()
                                        _b[:, :, max(0, _sz - 195):] = 0.0
                                    else:
                                        _b = torch.zeros((1, 8, _sz), device=self.device, dtype=torch.float32)
                                    _cal_beta_cache[_sz] = _b
                                return _bt(q, k, v, o, ws, 195, 1.0, in_sc, True, _vs, _b)
                            return _run_bt_cal
                        return (lambda q, k, v, o, ws: op(q, k, v, o, ws, 195, 1.0, in_sc, True))
                    _reps = arena.calibrate_shapes(
                        _cal_shapes,
                        _mk_cal_runner,
                        config_key=_cal_cfg_key,
                        warmup_iters=0, measure_iters=2, recheck_pairs=4,
                        total_budget_s=_cal_budget, max_total_fa_calls=_cal_max_calls, gap_ms=_cal_gap_ms,
                        joint_dual_die=(self.world_size == 2), enable_paired_independent=True,
                        dist_backend=_TpDistAdapter,
                        **_cal_kw,
                    )
                    _cal_tag = "CAL_V8" if _use_cal_v8 else ("CAL_V7" if _use_cal_v7 else "CAL_V5")
                    for _cs, _rp in _reps.items():
                        _worker_trace(
                            f"R{self.rank} {_cal_tag} cfg={_cal_cfg_key} S={_cs} {_rp.default_ms:.2f}->{_rp.best_ms:.2f}ms "
                            f"rec={getattr(_rp, 'recheck_baseline_ms', 0.0):.2f}->{getattr(_rp, 'recheck_best_ms', 0.0):.2f}ms "
                            f"done={_rp.completed} recheck={_rp.recheck_completed} calls={_rp.total_fa_calls} "
                            f"off=({_rp.best_ws_off_bytes>>10},{_rp.best_v_off_bytes>>10},{_rp.best_k_off_bytes>>10},{getattr(_rp, 'best_q_off_bytes', 0)>>10})KiB"
                        )
                    rep = _reps[_cal_shapes[0]]
                    self._l2_arena = arena
                    self.enable_l2_arena = True
                else:
                    from .l2_coloring_arena import PerDieL2ColoringArena
                    arena = PerDieL2ColoringArena(
                        device=self.device,
                        local_n_heads=8,
                        local_head_dim=128,
                        ws_bytes=int(self.v15_laser_ws_bytes),
                        s_max=51200,
                        q_dtype=torch.bfloat16,
                        v_dtype=torch.float16,
                        ws_span_mib=160,
                        v_pad_mib=32,
                        rank=self.rank,
                        external_out_buf=getattr(self, "_static_out2d_pad", None),
                    )
                    in_sc = float(self.laser_input_scale)
                    op = self._v15_laser_op
                    rep = arena.calibrate(
                        lambda q, k, v, o, ws: op(q, k, v, o, ws, 195, 1.0, in_sc, True),
                        s_cal=49408, coarse_step_mib=16, fine_step_mib=4, fine_radius_mib=8,
                        v_step_mib=16, warmup_iters=0, measure_iters=3, gap_ms=12.0,
                    )
                    self._l2_arena = arena
                    self.enable_l2_arena = True
                if os.environ.get("ENABLE_V142_SAFESLOT", "0") != "1":
                    _worker_trace(
                        f"R{self.rank} l2_arena OK {rep.default_ms:.2f}->{rep.best_ms:.2f}ms "
                        f"off={rep.best_ws_off_bytes>>20}M v_off={rep.best_v_off_bytes>>20}M "
                        f"uc={os.environ.get('AUTO_USE_UC_MEMORY','0')}/{os.environ.get('T13_UC_BYPASS','0')} "
                        f"tw_mid={os.environ.get('V16_TAIL_WAVE_MID','unset')} "
                        f"hr_progs={os.environ.get('TRITON_HALFROPE_PROGS','auto')}"
                    )
            except Exception as exc:
                logger.warning("[Rank %d] L2_ARENA init failed (%s); disabling.", self.rank, exc)
                self._l2_arena = None
                self.enable_l2_arena = False

    def _load_v15_laser(self, so_path: Optional[pathlib.Path] = None, namespace: Optional[str] = None) -> None:
        """Load and verify standalone v15 L1d Ascend C LaserAttention library; fall back cleanly to stock MindIE-SD."""
        self.v15_laser_ok = False
        self.v15_laser_out_2d = False
        self._v15_laser_op = None
        _auto_configure_aic_cores(self.device)
        if namespace is None:
            namespace = os.environ.get("V15_LASER_NS", "t14_ref_uc").strip() or "t14_ref_uc"
        self._t13_ring_op = None
        if self.v15_laser_mode in ("0", "off", "false", "none"):
            return
        local_ok = False
        local_out_2d = False
        try:
            _v107_allow_fp16_qk = bool(os.environ.get("ENABLE_V107_FP16_QK", "0") == "1")
            # [V28_P1_DECOUPLE_MINDIESD] Allow self-contained v134 FA even if mindiesd fails init
            _allow_v15_without_mindiesd = (
                self._mindiesd_laser_op is not None
                or (os.environ.get("ENABLE_W8_LASER_ATTN", "1") == "1" and self.use_triton_fused)
            )
            if (
                self.device.type == "npu"
                and self.enable_w10_halfrope
                and ((not self.laser_fp16_qk) or _v107_allow_fp16_qk)
                and _allow_v15_without_mindiesd
            ):
                if so_path is None:
                    ring_env_so = os.environ.get("V17_RING_SO", "").strip()
                    if self.enable_v17_ring_sp2 and ring_env_so:
                        so_path = pathlib.Path(ring_env_so)
                        if namespace == "lingbot_l1d":
                            namespace = os.environ.get("V17_RING_OP_NS", "").strip() or "t14_ring_clean"
                    else:
                        # [P0_07_NATIVE_V15_LASER_SO]
                        _env_laser_so = os.environ.get("V15_LASER_SO", "").strip()
                        so_path = pathlib.Path(_env_laser_so) if _env_laser_so else (pathlib.Path(__file__).resolve().parent / "native" / "v15_laser_l1d_npu.so")
                if so_path.is_file():
                    load_t13_ring_sp2_library(so_path)
                    use_2d = os.environ.get("LINGBOT_V15_LASER_2D", "1") == "1"
                    library = getattr(torch.ops, namespace, None)
                    if library is None and self.enable_v17_ring_sp2:
                        for _cand in ("t14_ring_clean", "t136_ring_clean", "t13_ring_sp2"):
                            _lib = getattr(torch.ops, _cand, None)
                            if _lib is not None and hasattr(_lib, "stateful"):
                                library = _lib
                                break
                    if library is None:
                        library = getattr(torch.ops, namespace)
                    if hasattr(library, "run"):
                        op = library.run
                        local_out_2d = use_2d
                    else:
                        op = None
                    if op is not None:
                        S_test, r_pad = 4352, 195
                        S_real = S_test - r_pad
                        H_t, D_t = 8, 128
                        in_sc = float(self.laser_input_scale)
                        scale = (in_sc * in_sc) / math.sqrt(D_t)
                        torch.manual_seed(20261212)
                        _v107_q_dt = torch.float16 if getattr(self, "laser_fp16_qk", False) else torch.bfloat16
                        q = torch.randn((1, H_t, S_test, D_t), device=self.device, dtype=_v107_q_dt).mul_(0.25)
                        k = torch.randn((1, H_t, S_test, D_t), device=self.device, dtype=_v107_q_dt).mul_(0.25)
                        v = torch.randn((1, H_t, S_test, D_t), device=self.device, dtype=torch.float16).mul_(0.25)
                        q[:, :, S_real:] = 0
                        k[:, :, S_real:] = 0
                        v[:, :, S_real:] = 0
                        ws_req = 108 * 1024 * 1024
                        ws_full = torch.empty((ws_req + 65536,), device=self.device, dtype=torch.uint8)
                        ws = ws_full[:ws_req]
                        guard = ws_full[ws_req:]
                        guard.fill_(0xA5)
                        if self._mindiesd_laser_op is not None:
                            ref_bnsd = self._mindiesd_laser_op(
                                q, k, v, None, None, None, scale, H_t, "BNSD", 1.0, r_pad, 1, True
                            )[1]
                        else:
                            # Exact chunked FP32 SDPA fallback (zero mindiesd dependency, <24 MiB HBM)
                            _qf, _kf, _vf = q[:, :, :S_real].float(), k[:, :, :S_real].float(), v[:, :, :S_real].float()
                            ref_bnsd = torch.empty((1, H_t, S_real, D_t), device=self.device, dtype=torch.float32)
                            for _qs in range(0, S_real, 256):
                                _qe = min(S_real, _qs + 256)
                                _sc = torch.matmul(_qf[:, :, _qs:_qe], _kf.transpose(-1, -2)) * float(scale)
                                ref_bnsd[:, :, _qs:_qe] = torch.matmul(torch.softmax(_sc, dim=-1), _vf)
                            del _qf, _kf, _vf, _sc
                        # [V25_FA_SHORT_PACKED_GUARD]
                        _v26_packed = os.environ.get("V26_FA_V_NZ16", "0") == "1"
                        if _v26_packed and os.environ.get("V26_STAGE2_PRODUCER_ACTIVE", "0") != "1":
                            raise RuntimeError("V26_FA_V_NZ16=1 blocked in 30B production until Stage-2 V-NZ16 QKV producer is active!")
                        if _v26_packed:
                            from .probe_fa_long_exact import pack_v_nz16 as _pack_v_nz16
                            _v_cand = _pack_v_nz16(v)
                        else:
                            _v_cand = v
                        if local_out_2d:
                            out = torch.empty((S_test, H_t * D_t), device=self.device, dtype=torch.bfloat16)
                            op(q, k, _v_cand, out, ws, r_pad, scale, in_sc, True)
                            ref_cmp = ref_bnsd[0, :, :S_real, :].permute(1, 0, 2).reshape(S_real, H_t * D_t).float() * in_sc
                            got_cmp = out[:S_real].float()
                        else:
                            out = torch.empty((1, H_t, S_test, D_t), device=self.device, dtype=torch.bfloat16)
                            op(q, k, _v_cand, out, ws, r_pad, scale, 1.0, False)
                            ref_cmp = ref_bnsd[:, :, :S_real, :].float()
                            got_cmp = out[:, :, :S_real, :].float()
                        self._sync()
                        max_err = (got_cmp - ref_cmp).abs().max().item()
                        mean_err = (got_cmp - ref_cmp).abs().mean().item()
                        guard_ok = bool((guard == 0xA5).all().item())
                        # Poison-V tail leak check (apply poison in logical ND space BEFORE pack_v_nz16!)
                        v_p = v.clone()
                        v_p[:, :, S_real:] = 100.0
                        _v_p_cand = _pack_v_nz16(v_p) if _v26_packed else v_p
                        out_p = torch.empty_like(out)
                        op(q, k, _v_p_cand, out_p, ws, r_pad, scale, in_sc if local_out_2d else 1.0, local_out_2d)
                        self._sync()
                        if local_out_2d:
                            poison_err = (out_p[:S_real].float() - out[:S_real].float()).abs().max().item()
                        else:
                            poison_err = (out_p[:, :, :S_real].float() - out[:, :, :S_real].float()).abs().max().item()
                        local_ok = bool(
                            torch.isfinite(got_cmp).all().item()
                            and guard_ok
                            and max_err < 0.02
                            and mean_err < 0.002
                            and poison_err == 0.0
                        )
                        if local_ok:
                            self._v15_laser_op = op
                            self._v102_laser_affine_op = getattr(library, "run_affine", None)
                            self._v102_v_shift = (
                                float(os.environ.get("V102_V_SHIFT", "0.0") or "0.0")
                                if self._v102_laser_affine_op is not None else 0.0
                            )
                            self._v105_k_shift = (
                                float(os.environ.get("V105_K_SHIFT", "0.0") or "0.0")
                                if self._v102_laser_affine_op is not None else 0.0
                            )
                            self._v108_laser_bt_op = getattr(library, "run_bt", None)
                            self._v108_q_shift = (
                                float(os.environ.get("V108_Q_SHIFT", "0.0") or "0.0")
                                if self._v108_laser_bt_op is not None else 0.0
                            )
                            self._t13_ring_op = getattr(library, "stateful", None)
                            self.v15_laser_ws_bytes = ws_req
                            _worker_trace(f"R{self.rank} v102_affine_bound={self._v102_laser_affine_op is not None} v108_bt_bound={self._v108_laser_bt_op is not None} v_shift={self._v102_v_shift} k_shift={self._v105_k_shift} q_shift={self._v108_q_shift}")
                            _worker_trace(
                                f"R{self.rank} v15_laser_l1d OK out2d={local_out_2d} "
                                f"max={max_err:.6f} mean={mean_err:.7f} poison={poison_err:.6f}"
                            )
                        else:
                            logger.warning(
                                "[Rank %d] v15_laser_l1d probe rejected (max=%.6f mean=%.7f poison=%.6f guard=%s).",
                                self.rank, max_err, mean_err, poison_err, guard_ok,
                            )
                        del q, k, v, v_p, ws_full, ws, guard, ref_bnsd, out, out_p, ref_cmp, got_cmp
                        torch.npu.empty_cache()
                        # [P0_B3_V102_AFFINE_LONG_PROBE] Independent long-seq S=49408 affine+poison+V=0 startup gate!
                        if (
                            local_ok
                            and local_out_2d
                            and getattr(self, "_v102_laser_affine_op", None) is not None
                            and os.environ.get("ENABLE_V102_AFFINE_LONG_PROBE", "1") == "1"
                        ):
                            from .probe_v102_affine_long import probe_v102_affine_long as _probe_v102_long
                            _v107_q_dt_long = torch.float16 if getattr(self, "laser_fp16_qk", False) else torch.bfloat16
                            _plain_ns = "v107_fp16qk_plain" if _v107_q_dt_long == torch.float16 else "v102_vshift_plain"
                            _plain_lib = getattr(torch.ops, _plain_ns, None)
                            _plain_aff = getattr(_plain_lib, "run_affine", None) if _plain_lib is not None else None
                            _aff_ok, _aff_m = _probe_v102_long(
                                device=self.device,
                                affine_op=self._v102_laser_affine_op,
                                plain_op=_plain_aff,
                                bt_op=getattr(self, "_v108_laser_bt_op", None),
                                q_shift=float(getattr(self, "_v108_q_shift", 0.0) or 0.0),
                                v_shift=float(getattr(self, "_v102_v_shift", 0.0) or 0.0),
                                k_shift=float(getattr(self, "_v105_k_shift", 0.0) or 0.0),
                                beta_const=float(os.environ.get("V140_BETA_CONST", "0.0") or "0.0"),
                                out_scale=float(getattr(self, "laser_input_scale", 4.0) or 4.0),
                                s_fa=49408,
                                pad=195,
                                ws_bytes=max(int(ws_req), 108 << 20),
                                sync_fn=self._sync,
                                qk_dtype=_v107_q_dt_long,
                            )
                            _worker_trace(f"R{self.rank} v102_affine_long_probe ok={_aff_ok} m={_aff_m}")
                            if not _aff_ok:
                                local_ok = False
                                self._v15_laser_op = None
                                self._v102_laser_affine_op = None
                                self._v102_v_shift = 0.0
                                self._v105_k_shift = 0.0
                                self._v108_laser_bt_op = None
                                self._v108_q_shift = 0.0
                                self._t13_ring_op = None
                                logger.warning("[Rank %d] v102_affine_long_probe REJECTED: %s", self.rank, _aff_m)
                        # [V25_FA_LONG_PROBE] (runs when P0_B3_V102_AFFINE_LONG_PROBE did not run)
                        elif local_ok and local_out_2d and os.environ.get("ENABLE_V25_FA_LONG_PROBE", "1") == "1":
                            _ref_names = ("v41_t14_ref_uc", "v40_t14_ref_uc", "v37_t14_ref_uc", "v34_t14_ref_uc", "v33_t14_ref_uc", "v32_t14_ref_uc", "v31_t14_ref_uc", "v28_t14_ref_uc", "v27_t14_ref_uc", "v26_t14_ref_uc", "v25r8_t14_ref_uc", "v25_t14_ref_uc", "t14_ref_uc")
                            _ref_ns_cands = [os.environ.get("V25_FA_REF_NS", "").strip(), *_ref_names]
                            _ref_fa_op = None
                            _ref_fa_ns = ""
                            for _rns in _ref_ns_cands:
                                if _rns:
                                    _rlib = getattr(torch.ops, _rns, None)
                                    if _rlib is not None and callable(getattr(_rlib, "run", None)):
                                        _ref_fa_op = _rlib.run
                                        _ref_fa_ns = _rns
                                        break
                            if _ref_fa_op is not None and _ref_fa_op is not op:
                                from .probe_fa_long_exact import probe_fa_long_exact
                                _long_packed = os.environ.get("V26_FA_V_NZ16", "0") == "1"
                                _long_ok = probe_fa_long_exact(
                                    device=self.device, candidate=op, ref_nd=_ref_fa_op,
                                    packed=_long_packed, s=49408, pad=195, sync_fn=self._sync,
                                )
                                _worker_trace(f"R{self.rank} v25_fa_long_probe cand={namespace} ref={_ref_fa_ns} s=49408 pad=195 packed={_long_packed} ok={_long_ok}")
                                if not _long_ok:
                                    local_ok = False
                                    self._v15_laser_op = None
                                    self._t13_ring_op = None
                                    logger.warning("[Rank %d] v25_fa_long_probe(49408) REJECTED candidate %s vs %s!", self.rank, namespace, _ref_fa_ns)
                            elif namespace not in _ref_names:
                                local_ok = False
                                self._v15_laser_op = None
                                self._t13_ring_op = None
                                logger.warning("[Rank %d] v25_fa_long_probe REJECTED non-ref candidate %s: no independent ND reference op loaded!", self.rank, namespace)
        except Exception as exc:
            logger.warning("[Rank %d] v15_laser_l1d load/probe failed (%s); keeping stock MindIE-SD.", self.rank, exc)
            local_ok = False
        self.v15_laser_ok = self._sync_bool_and(local_ok)
        self.v15_laser_out_2d = bool(self.v15_laser_ok and local_out_2d)
        if self.v15_laser_ok and not self.enable_w8_laser_attn:
            self.enable_w8_laser_attn = True
        if not self.v15_laser_ok:
            self._v15_laser_op = None
            self._v102_laser_affine_op = None
            self._v102_v_shift = 0.0
            self._v105_k_shift = 0.0
            self._v108_laser_bt_op = None
            self._v108_q_shift = 0.0
            self._t13_ring_op = None

    def _probe_v15_b1(self) -> None:
        """Probe Wave B1 fused local-unpermute+Post2 Triton kernel against native npu_moe_token_unpermute."""
        self.v15_b1_ok = False
        self.v15_b1_k_major = False
        if not (self.enable_v15_b1 and self.use_triton_fused and self._w13_ep2_swiglu_ok and self.device.type == "npu"):
            return
        local_ok = False
        found_kmajor = False
        try:
            S_t, K_t, H_t, E_t = 64, 8, 2048, 128
            e_lo, e_hi = (0, 64) if self.rank == 0 else (64, 128)
            torch.manual_seed(2612)
            x_in = torch.randn((S_t, H_t), device=self.device, dtype=torch.bfloat16)
            idx_raw = torch.randint(0, E_t, (S_t, K_t), device=self.device, dtype=torch.int32)
            sc_f32 = torch.rand((S_t, K_t), device=self.device, dtype=torch.float32)
            idx_ep2, sc_bf16 = triton_ep2_router_prep(idx_raw, sc_f32, half_e=E_t // 2)
            exp_x, ridx, tok, _ = torch_npu.npu_moe_init_routing_v2(
                x_in, idx_ep2, active_num=S_t * K_t, expert_capacity=0, expert_num=E_t,
                drop_pad_mode=0, expert_tokens_num_type=1, expert_tokens_num_flag=True,
                active_expert_range=[e_lo, e_hi], quant_mode=-1, row_idx_type=0,
            )
            rc, pm = triton_ep2_ridx_probs_mask(ridx, idx_ep2, sc_bf16, e_lo, e_hi)
            dn = torch.randn_like(exp_x)
            ref_local = torch_npu.npu_moe_token_unpermute(dn, rc, probs=pm, padded_mode=False)
            peer = torch.randn((S_t, H_t), device=self.device, dtype=torch.bfloat16)
            shared = torch.randn((S_t, H_t), device=self.device, dtype=torch.bfloat16)
            ws = [torch.randn((H_t,), device=self.device, dtype=torch.float32) for _ in range(5)]
            ref_x, ref_nxt = triton_fused_post_res3_and_adaln(
                x_in, ref_local, peer, ws[0], ws[1], ws[2], ws[3], ws[4], eps=1e-6, sub3=shared
            )
            dbg_loc = torch.empty_like(ref_local)
            out_x = torch.empty_like(x_in)
            out_nxt = torch.empty_like(x_in)
            for km in (False, True):
                triton_ep2_local_unpermute_postres3_adaln(
                    x_in, dn, rc, pm, peer, shared, ws[0], ws[1], ws[2], ws[3], ws[4],
                    eps=1e-6, x_out=out_x, next_in=out_nxt, k_major=km, debug=dbg_loc, block=self.v15_b1_block,
                )
                self._sync()
                loc_max = (dbg_loc.float() - ref_local.float()).abs().max().item()
                x_max = (out_x.float() - ref_x.float()).abs().max().item()
                n_max = (out_nxt.float() - ref_nxt.float()).abs().max().item()
                if loc_max <= 1e-2 and x_max <= 1e-2 and n_max <= 1e-2:
                    local_ok = True
                    found_kmajor = km
                    _worker_trace(
                        f"R{self.rank} v15_b1 OK k_major={km} loc_eq={torch.equal(dbg_loc, ref_local)} "
                        f"loc_max={loc_max:.6f} x_max={x_max:.6f} n_max={n_max:.6f}"
                    )
                    break
            del x_in, idx_raw, sc_f32, idx_ep2, sc_bf16, exp_x, ridx, tok, rc, pm, dn
            del ref_local, peer, shared, ws, ref_x, ref_nxt, dbg_loc, out_x, out_nxt
            torch.npu.empty_cache()
        except Exception as exc:
            logger.warning("[Rank %d] Wave B1 probe failed (%s); using native unpermute.", self.rank, exc)
            local_ok = False
        self.v15_b1_ok = self._sync_bool_and(local_ok)
        self.v15_b1_k_major = bool(found_kmajor)

    def load(self) -> None:
        self._init_dist()
        _detected_aic = _auto_configure_aic_cores(self.device)
        self._v16_aiv_cores = int(os.environ.get('V16_AIV_CORES', str(2 * _detected_aic)))
        # [V36_EARLY_AIC_AND_PRELOAD_CONSENSUS]
        # [V42_UNCONDITIONAL_PRELOAD_CONSENSUS]
        try:
            from .tp2_startup_consensus import build_preload_snapshot as _v36_pre_snap, tp2_consensus as _v36_cons
        except ImportError:
            from tp2_startup_consensus import build_preload_snapshot as _v36_pre_snap, tp2_consensus as _v36_cons
        _v36_cons(self, "preload", lambda: _v36_pre_snap(self))
        _worker_trace(f"R{self.rank} load_start dev={self.device} ws={self.world_size} model={self.model_dir}")
        t0 = time.perf_counter()
        if not os.path.isdir(self.model_dir):
            raise FileNotFoundError(f"Model directory missing: {self.model_dir}")

        from diffusers import AutoencoderKLWan
        from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor

        # 1. Text Encoder (Rank 0 layerwise offload by default; optional resident language tower via LINGBOT_QWEN_RESIDENT=1)
        # Compatible with both transformers 5.x (`dtype=`) and 4.x (`torch_dtype=`); never allow silent FP32 load!
        local_only = os.path.exists(self.model_dir)
        qwen_rank = int(self.qwen_owner_rank)
        if self.rank == qwen_rank:
            qwen_on_cpu_this = (not self.qwen_resident) if self.device.type == "npu" else self.text_encoder_on_cpu
            logger.info("[Rank %d] Loading Qwen3-VL text encoder & processor (on_cpu=%s, resident=%s)...", self.rank, qwen_on_cpu_this, self.qwen_resident)
            with torch.device("cpu"):
                self.processor = Qwen3VLProcessor.from_pretrained(
                    self.model_dir, subfolder="processor", local_files_only=local_only
                )
                self._crop_start_idx = self._compute_crop_start()
                try:
                    self.text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
                        self.model_dir,
                        subfolder="text_encoder",
                        dtype=torch.bfloat16,
                        low_cpu_mem_usage=True,
                        local_files_only=local_only,
                    )
                except TypeError:
                    self.text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
                        self.model_dir,
                        subfolder="text_encoder",
                        torch_dtype=torch.bfloat16,
                        low_cpu_mem_usage=True,
                        local_files_only=local_only,
                    )
                if hasattr(self.text_encoder, "lm_head"):
                    self.text_encoder.lm_head = nn.Identity()
                first_p = next(self.text_encoder.parameters(), None)
                if first_p is not None and first_p.dtype != torch.bfloat16:
                    logger.warning("[Rank %d] Qwen3-VL loaded as %s; casting to bfloat16 before NPU move.", self.rank, first_p.dtype)
                    self.text_encoder.to(dtype=torch.bfloat16)
            if qwen_on_cpu_this:
                self.text_encoder.eval()
            else:
                # Permanently drop unused Qwen3-VL visual tower (like lm_head above) so LayerWiseOffloadBackend
                # never copies ~1.0 GiB of unused vision weights onto npu:0 during T2V!
                _qwen_inner = getattr(self.text_encoder, "model", None)
                if _qwen_inner is not None and hasattr(_qwen_inner, "visual") and hasattr(_qwen_inner, "language_model"):
                    _qwen_inner.visual = nn.Identity()
                self.text_encoder.eval().to(self.device)
            gc.collect()
            if self.device.type == "npu":
                torch.npu.empty_cache()
            _worker_trace(
                f"R{self.rank} qwen_ok in {time.perf_counter() - t0:.1f}s crop={self._crop_start_idx} "
                f"on_cpu={qwen_on_cpu_this}"
            )
            logger.info(
                "[Rank %d] Qwen3-VL ready in %.1fs (crop_start=%d, on_cpu=%s)",
                self.rank,
                time.perf_counter() - t0,
                self._crop_start_idx,
                qwen_on_cpu_this,
            )

        # 2. DiT Transformer — Streaming shard-by-shard direct-to-NPU TP=2 load (< 4 GiB Host RAM!)
        t_dit = time.perf_counter()
        with torch.device(self.device):
            self._selected_attn_kernel = self._select_best_bf16_attn_kernel()
            self._warmup_triton_fused()
            self._probe_p2p_out_comm()
            self._load_v15_laser()
            self._load_v15_ep2_native()
            self._probe_v15_b1()
        _worker_trace(
            f"R{self.rank} triton_dit={self.use_triton_fused} attn={self._selected_attn_kernel} "
            f"w8_laser={self.enable_w8_laser_attn} v15_laser={self.v15_laser_ok}(2d={self.v15_laser_out_2d}) "
            f"v15_b1={self.v15_b1_ok}(km={self.v15_b1_k_major}) w10_hr={self.enable_w10_halfrope} "
            f"w10_p2p={self.enable_w10_p2p_out}({self._p2p_out_mode})"
        )
        TransformerCls, impl_kind = self._import_transformer_cls()
        logger.info(
            "[Rank %d] Streaming DiT weights directly to %s (impl=%s, attn=%s, triton_fused=%s)...",
            self.rank, self.device, impl_kind, self._selected_attn_kernel, self.use_triton_fused,
        )
        transformer = self._load_transformer_streaming_tp2(TransformerCls)
        with torch.device(self.device):
            if self.cfg.patch_weight_nz:
                for m in (transformer.patch_embedder, transformer.proj_out, transformer.text_embedder.linear_1, transformer.text_embedder.linear_2):
                    m.weight.data = _maybe_cast_nz(m.weight.data, True)
            for blk in transformer.blocks:
                self._patch_block_a3(blk)
            self._install_fast_transformer_forward(transformer)
        gc.collect()
        if self.device.type == "npu":
            torch.npu.empty_cache()
        self.transformer = transformer
        _worker_trace(f"R{self.rank} dit_ok in {time.perf_counter() - t_dit:.1f}s")
        logger.info(
            "[Rank %d] DiT TP=%d ready on %s in %.1fs (sp_mod=%s, bf16_norm=%s, pre_bnsd=%s)",
            self.rank,
            self.world_size,
            self.device,
            time.perf_counter() - t_dit,
            self.enable_sp_mod,
            self.sp_mod_bf16_norm,
            self.pre_bnsd_qkv,
        )

        # 3. Wan 3D VAE (load on Rank 0 always, and on Rank 1 if 2die VAE mode)
        need_vae = (self.rank == 0) or (self.world_size == 2 and self.vae_mode.startswith("2die"))
        if need_vae:
            vae_dtype = torch.bfloat16 if "bf16" in self.vae_mode else torch.float32
            with torch.device("cpu"):
                # Use low_cpu_mem_usage=False for tiny ~250 MB VAE to avoid accelerate meta-init issues
                self.vae = AutoencoderKLWan.from_pretrained(
                    self.model_dir,
                    subfolder="vae",
                    torch_dtype=vae_dtype,
                    low_cpu_mem_usage=False,
                    local_files_only=local_only,
                )
                first_vp = next(self.vae.parameters(), None)
                if first_vp is not None and first_vp.dtype != vae_dtype:
                    self.vae.to(dtype=vae_dtype)
            self.vae.eval().to(self.device)
            self._latents_mean = torch.tensor(self.vae.config.latents_mean, device=self.device, dtype=torch.float32).view(1, -1, 1, 1, 1)
            self._latents_std = torch.tensor(self.vae.config.latents_std, device=self.device, dtype=torch.float32).view(1, -1, 1, 1, 1)
            triton_vae_ok = False
            if self.enable_vae_turbo and self.device.type == "npu" and vae_dtype == torch.bfloat16:
                vae_probe_ok = True if self._vae_triton_probe_ok is None else bool(self._vae_triton_probe_ok)
                with torch.device(self.device):
                    _both_load_vae = bool(self.world_size == 2 and self.vae_mode.startswith("2die"))
                    if vae_probe_ok:
                        if self.rank == 0:
                            triton_vae_ok = warmup_vae_triton_kernels(self.device)
                        if _both_load_vae:
                            self._barrier()
                        if self.rank != 0:
                            triton_vae_ok = warmup_vae_triton_kernels(self.device)
                    if _both_load_vae:
                        triton_vae_ok = self._sync_bool_and(bool(triton_vae_ok))
                    v_counts = patch_wan_vae_turbo(self.vae, enable_triton_norm=triton_vae_ok)
                logger.info("[Rank %d] Wan 3D VAE Turbo patched (triton_norm=%s): %s", self.rank, triton_vae_ok, v_counts)
                if triton_vae_ok and os.environ.get("ENABLE_VAE_TURBO_V2", "1") == "1":
                    from .triton_ascend_kernels import triton_wan_rmsnorm_ncdhw as _twr_v2
                    from .vae_turbo_v2 import patch_wan_vae_turbo_v2, triton_wan_rmsnorm_c96_add_ncdhw, warmup_vae_turbo_v2
                    ok_v2 = False
                    if self.rank == 0:
                        ok_v2 = warmup_vae_turbo_v2(self.device)
                    if _both_load_vae:
                        self._barrier()
                    if self.rank != 0:
                        ok_v2 = warmup_vae_turbo_v2(self.device)
                    if _both_load_vae:
                        ok_v2 = self._sync_bool_and(bool(ok_v2))
                    if ok_v2:
                        v2_counts = patch_wan_vae_turbo_v2(self.vae, _twr_v2)
                        logger.info("[Rank %d] Wan 3D VAE Turbo v2 patched: %s", self.rank, v2_counts)
                        ok_v3 = False
                        self.enable_vae_turbo_v3 = os.environ.get("ENABLE_VAE_TURBO_V3", "1") == "1"
                        if self.enable_vae_turbo_v3:
                            from .vae_turbo_v3 import patch_wan_vae_turbo_v3, warmup_vae_turbo_v3
                            if self.rank == 0:
                                ok_v3 = warmup_vae_turbo_v3(self.device)
                            if _both_load_vae:
                                self._barrier()
                            if self.rank != 0:
                                ok_v3 = warmup_vae_turbo_v3(self.device)
                            if _both_load_vae:
                                ok_v3 = self._sync_bool_and(bool(ok_v3))
                            if ok_v3:
                                v3_counts = patch_wan_vae_turbo_v3(self.vae, _twr_v2, triton_wan_rmsnorm_c96_add_fn=triton_wan_rmsnorm_c96_add_ncdhw)
                                logger.info("[Rank %d] Wan 3D VAE Turbo v3 patched: %s", self.rank, v3_counts)
                        # [V25_VAE_HALO_CROP_BOOST]
                        if (
                            os.environ.get("ENABLE_V25_VAE_HALO_CROP", "0") == "1"
                            and _both_load_vae
                            and self.enable_vae_turbo_v3
                            and ok_v3
                            and not self.enable_exact_2die_vae
                        ):
                            import importlib
                            from . import vae_turbo_v3 as _v3_mod
                            from .vae_turbo_v2 import triton_upsample_nearest2x as _up2_fb
                            from .exact_zero_comm_2die_vae import _TRIM_CTX as _EXACT_TRIM_CTX
                            try:
                                from . import v25_vae_halo_crop_boost as _v25_mod
                            except ImportError:
                                _v25_mod = importlib.import_module("v25_vae_halo_crop_boost")
                            _v25_info = {}
                            for _v25_owner in (0, 1):
                                if self.rank == _v25_owner:
                                    try:
                                        _v25_info = _v25_mod.warmup_v25_vae_halo_crop_boost(self.device)
                                    except Exception as _v25_exc:
                                        logger.warning("[Rank %d] V25 VAE warmup exception (%s)", self.rank, _v25_exc)
                                        _v25_info = {}
                                self._barrier()
                            _v25_info = _v25_mod.sync_v25_vae_capabilities(_v25_info, self.device, dist_group=self.tp_group)
                            _v25_hpx = int(os.environ.get("V25_VAE_UP2_HALO_PX", "16"))
                            _v25_c192 = os.environ.get("ENABLE_V25_VAE_C192_2P", "0") == "1"
                            v25_counts = _v25_mod.patch_v25_vae_halo_crop_boost(
                                self.vae, _v3_mod,
                                rank=self.rank, vae_halo=self.vae_halo, target_halo_px=_v25_hpx,
                                triton_upsample_nearest2x_fallback=_up2_fb,
                                triton_rmsnorm_fn=_twr_v2,
                                enable_c192_2pass=_v25_c192,
                                exact_2die_ctx_var=_EXACT_TRIM_CTX,
                            )
                            logger.info("[Rank %d] V25 VAE Halo-Crop Boost patched (caps=%s): %s", self.rank, _v25_info, v25_counts)
                            self._v25_vae_mod = _v25_mod
                        _worker_trace(f"R{self.rank} vae_turbo v2={ok_v2} v3={ok_v3} chunk_t={self.vae_chunk_t} halo={self.vae_halo}")
                        # [V35_VAE_DUAL_CACHE_FUSION]
                        if (
                            os.environ.get("ENABLE_V35_VAE_CACHE_FUSION", "0") == "1"
                            and self.enable_vae_turbo_v3
                            and ok_v3
                            and not self.enable_exact_2die_vae
                        ):
                            import importlib as _v35_imp
                            from . import vae_turbo_v3 as _v35_v3_mod
                            try:
                                from . import v35_vae_dual_cache_fusion as _v35_mod
                            except ImportError:
                                _v35_mod = _v35_imp.import_module("v35_vae_dual_cache_fusion")
                            _v35_both = bool(self.world_size == 2 and self.vae_mode.startswith("2die"))
                            _v35_info = {}
                            for _v35_owner in (0, 1):
                                if self.rank == _v35_owner:
                                    try:
                                        _v35_info = _v35_mod.warmup_v35_vae_dual_cache_fusion(self.device)
                                    except Exception as _v35_exc:
                                        logger.warning("[Rank %d] V35 VAE warmup exception (%s)", self.rank, _v35_exc)
                                        _v35_info = {}
                                if _v35_both:
                                    self._barrier()
                            if _v35_both:
                                _v35_info = _v35_mod.sync_v35_vae_capabilities(_v35_info, self.device, dist_group=self.tp_group)
                            _v35_counts = _v35_mod.patch_v35_vae_dual_cache_fusion(self.vae, _v35_v3_mod)
                            logger.info("[Rank %d] V35 VAE Dual-Side Cache Fusion patched (caps=%s): %s", self.rank, _v35_info, _v35_counts)
            if self.enable_exact_2die_vae and self.vae_mode.startswith("2die"):
                from .triton_ascend_kernels import triton_wan_rmsnorm_ncdhw as _triton_wan_rms

                e_counts = patch_wan_vae_exact_2die(
                    self.vae,
                    enable_first_frame_conv2d=self.exact_vae_first_frame_conv2d,
                    enable_polyphase_upsample=False,
                    triton_rmsnorm_fn=_triton_wan_rms if (triton_vae_ok and vae_dtype == torch.bfloat16) else None,
                )
                logger.info(
                    "[Rank %d] Wan 3D VAE Exact Progressive-Trim 2-Die patched (ff2d=%s, triton_norm=%s): %s",
                    self.rank,
                    self.exact_vae_first_frame_conv2d,
                    bool(triton_vae_ok and vae_dtype == torch.bfloat16),
                    e_counts,
                )
            gc.collect()
            if self.device.type == "npu":
                torch.npu.empty_cache()
            _worker_trace(f"R{self.rank} vae_ok mode={self.vae_mode}")
            logger.info("[Rank %d] Wan 3D VAE loaded (mode=%s, dtype=%s, halo=%d, chunk_t=%d)", self.rank, self.vae_mode, vae_dtype, self.vae_halo, self.vae_chunk_t)

        self._barrier()
        if self.device.type == "npu":
            if self.enable_w7_moe_2stream and self.tp_group is not None:
                # Single fixed-address scratch pool for zero-leak HCCL P2P across all requests (zeroed per request).
                self._static_moe_send = torch.zeros(
                    (self._static_moe_p2p_cap, 2048), device=self.device, dtype=torch.bfloat16
                )
                self._static_moe_recv = torch.zeros(
                    (self._static_moe_p2p_cap, 2048), device=self.device, dtype=torch.bfloat16
                )
            if self.enable_w10_p2p_out and self.tp_group is not None:
                # Fixed-address HCCL P2P scratch pool for OutProj (zero dynamic HCCL mem-reg leak across requests)
                if self._static_out2d_pad is None:
                    self._static_out2d_pad = torch.zeros(
                        (2 * self._static_moe_p2p_cap, 1024), device=self.device, dtype=torch.bfloat16
                    )
                if self._static_peer_out_recv is None:
                    self._static_peer_out_recv = torch.zeros(
                        (self._static_moe_p2p_cap, 1024), device=self.device, dtype=torch.bfloat16
                    )
            if self.enable_v17_ring_sp2 and self.tp_group is not None:
                if self._static_ring_kv_pool is None:
                    self._static_ring_kv_pool = StaticRingKvPool(max_s_ring_fa=26624, num_heads=16, head_dim=128, device=self.device)
                if self._static_ring_ws_arena is None:
                    _ring_span = (160 * 1024 * 1024) if self.enable_v17_ring_l2_calib else 0
                    self._static_ring_ws_arena = torch.empty((self.v15_laser_ws_bytes + _ring_span,), device=self.device, dtype=torch.uint8)
                if self._s_ring_comm is None:
                    self._s_ring_comm = torch.npu.Stream()
            if (self.enable_w7_moe_2stream or self.enable_w11_attn_2stream or self.enable_w12_moe_3stage or self.enable_v17_ring_sp2) and self.tp_group is not None:
                self._s_aux = torch.npu.Stream()
            if self.enable_vae_async_d2h:
                self._s_d2h = torch.npu.Stream()
            free_b, total_b = torch.npu.mem_get_info(self.device)
            _worker_trace(
                f"R{self.rank} READY in {time.perf_counter() - t0:.1f}s "
                f"hbm={(total_b - free_b) / 1024**3:.2f}/{total_b / 1024**3:.2f}GiB "
                f"w8_laser={self.enable_w8_laser_attn} w10_hr={self.enable_w10_halfrope} "
                f"w10_p2p={self.enable_w10_p2p_out} w10_agqkv={self.enable_w10_ag_qkv_overlap} "
                f"w11_a2s={self.enable_w11_attn_2stream} w11_moe={self.enable_w11_moe_split_p2p} "
                f"w12_moe3={self.enable_w12_moe_3stage} w13_ep2={self.enable_w13_ep2_moe}(sw={self._w13_ep2_swiglu_ok}) "
                f"w17_unp={self.enable_w17_split_moe_unp}({self.w17_moe_p2p_mode})"
            )
            logger.info(
                "[Rank %d] Engine READY in %.1fs | HBM used=%.2f/%.2f GiB (free=%.2f GiB)",
                self.rank,
                time.perf_counter() - t0,
                (total_b - free_b) / 1024**3,
                total_b / 1024**3,
                free_b / 1024**3,
            )
        self._load_v18_catlass_moe()
        if os.environ.get("ENABLE_V38_QKV_TAIL_N", "0") == "1":
            try:
                from .v42_qkv38_loader import maybe_activate_v38_qkv as _v42_act_qkv38
            except ImportError:
                from v42_qkv38_loader import maybe_activate_v38_qkv as _v42_act_qkv38
            _v42_act_qkv38(self, resolved_aic=int(os.environ.get("T14_AIC_CORES", "20")), engine_file=pathlib.Path(__file__))
        # [V36_HOT_CAL_AND_RESOLVED_CONSENSUS]
        if os.environ.get("V36_SHDN_ISOLATE_WS", "0") == "1" and getattr(self, "_v20_shdn_post2", None) is not None:
            _v36_shdn = self._v20_shdn_post2
            if not getattr(_v36_shdn, "_v36_ws_isolated", False) and hasattr(_v36_shdn, "run"):
                _orig_shdn_run = _v36_shdn.run
                def _v36_isolated_shdn_run(*_a, **_kw):
                    _kw["ws"] = None
                    return _orig_shdn_run(*_a, **_kw)
                _v36_shdn.run = _v36_isolated_shdn_run
                _v36_shdn._v36_ws_isolated = True
                _worker_trace(f"R{self.rank} V36_SHDN_ISOLATE_WS=1 active (forcing ShDn_v2 self.ws)")
        # [P0_07_INIT_V21_NATIVE_WEAPONS] Activate ALL verified v21 native weapons BEFORE CAL_V7 & tp2_consensus!
        self._init_v21_native_weapons()
        if (
            os.environ.get("ENABLE_V36_HOT_CAL", "0") == "1"
            and self.device.type == "npu"
            and self.v15_laser_ok
            and self._v15_laser_op is not None
            and os.environ.get("ENABLE_L2_ARENA", "1") == "1"
        ):
            _v36_prev_l2_env = os.environ.get("ENABLE_L2_ARENA")
            os.environ["ENABLE_L2_ARENA"] = "0"
            try:
                # Run N1_B + V29 N1 startup gates cleanly without wasting a duplicate CAL_V5 pass!
                self._init_v18_l2_arena_and_n1()
            finally:
                if _v36_prev_l2_env is None:
                    os.environ.pop("ENABLE_L2_ARENA", None)
                else:
                    os.environ["ENABLE_L2_ARENA"] = _v36_prev_l2_env
            try:
                try:
                    from .l2_coloring_arena_v6 import PerDieL2ColoringArena as _PerDieCalV6
                    from .tp2_startup_consensus import build_real_qkv_hot_producer as _v36_mk_prod
                except ImportError:
                    from l2_coloring_arena_v6 import PerDieL2ColoringArena as _PerDieCalV6
                    from tp2_startup_consensus import build_real_qkv_hot_producer as _v36_mk_prod
                _cal_ns = os.environ.get("V15_LASER_NS", "t14_ref_uc").strip() or "t14_ref_uc"
                _cal_aic = os.environ.get("T14_AIC_CORES", "20").strip() or "20"
                _cal_cfg_key = f"{_cal_ns}_aic{_cal_aic}_hotv6"
                _cal_alloc_ok = False
                arena_v6 = None
                try:
                    arena_v6 = _PerDieCalV6(
                        device=self.device,
                        local_n_heads=8,
                        local_head_dim=128,
                        ws_bytes=int(self.v15_laser_ws_bytes),
                        s_max=53248,
                        q_dtype=torch.bfloat16,
                        v_dtype=torch.float16,
                        ws_span_mib=160,
                        v_pad_mib=32,
                        k_pad_mib=2,
                        rank=self.rank,
                        external_out_buf=getattr(self, "_static_out2d_pad", None),
                        config_key=_cal_cfg_key,
                    )
                    _cal_alloc_ok = True
                except Exception as _v36_ae:
                    logger.warning("[Rank %d] CAL_V6 arena alloc failed (%s)", self.rank, _v36_ae)
                if not self._sync_bool_and(_cal_alloc_ok) or arena_v6 is None:
                    raise RuntimeError("CAL_V6 arena alloc failed on >=1 rank")
                in_sc = float(self.laser_input_scale)
                op = self._v15_laser_op
                _tp_g = self.tp_group
                class _V36TpDistAdapter:
                    @staticmethod
                    def is_available(): return bool(dist.is_available())
                    @staticmethod
                    def is_initialized(): return bool(_tp_g is not None and dist.is_available() and dist.is_initialized())
                    @staticmethod
                    def get_world_size(): return dist.get_world_size(_tp_g) if _tp_g is not None else 1
                    @staticmethod
                    def get_rank(): return dist.get_rank(_tp_g) if _tp_g is not None else 0
                    @staticmethod
                    def barrier(): dist.barrier(group=_tp_g)
                    @staticmethod
                    def all_reduce(t, op=dist.ReduceOp.MIN): dist.all_reduce(t, op=op, group=_tp_g)
                    @staticmethod
                    def all_gather(tl, t): dist.all_gather(tl, t, group=_tp_g)
                    @staticmethod
                    def broadcast(t, src=0):
                        _gsrc = dist.get_global_rank(_tp_g, src) if (_tp_g is not None and hasattr(dist, "get_global_rank")) else src
                        dist.broadcast(t, src=_gsrc, group=_tp_g)
                    ReduceOp = dist.ReduceOp
                _cal_shapes_s = os.environ.get("V25_CAL_SHAPES", "49152,49408,49664,49920,50176")
                _cal_shapes = [int(x.strip()) for x in _cal_shapes_s.split(",") if x.strip().isdigit()]
                if not _cal_shapes:
                    _cal_shapes = [49152, 49408, 49664, 49920, 50176]
                _cal_budget = float(os.environ.get("V36_CAL_BUDGET_S", os.environ.get("V25_CAL_BUDGET_S", "150.0")))
                _cal_max_calls = int(os.environ.get("V36_CAL_MAX_CALLS", os.environ.get("V25_CAL_MAX_CALLS", "900")))
                _hot_top_k = int(os.environ.get("V36_HOT_TOP_K", "3") or "3")
                _hot_wu = int(os.environ.get("V36_HOT_WARMUP", "2") or "2")
                _hot_it = int(os.environ.get("V36_HOT_ITERS", "4") or "4")
                _touch_ws = int(os.environ.get("V36_HOT_TOUCH_WS_MIB", "0") or "0")
                _reps_v6 = arena_v6.calibrate_shapes(
                    _cal_shapes,
                    lambda _s: (lambda q, k, v, o, ws: op(q, k, v, o, ws, 195, 1.0, in_sc, True)),
                    hot_producer_factory=lambda _s: _v36_mk_prod(self, _s, touch_ws_mib=_touch_ws),
                    config_key=_cal_cfg_key,
                    coarse_step_mib=16, fine_step_mib=4, fine_radius_mib=8, v_step_mib=16,
                    preheat_iters=3, warmup_iters=0, measure_iters=2, recheck_pairs=4,
                    hot_recheck_top_k=_hot_top_k, hot_recheck_warmup=_hot_wu, hot_recheck_iters=_hot_it,
                    total_budget_s=_cal_budget, max_total_fa_calls=_cal_max_calls, gap_ms=10.0,
                    joint_dual_die=(self.world_size == 2), enable_paired_independent=True,
                    dist_backend=_V36TpDistAdapter,
                )
                for _cs, _rp in _reps_v6.items():
                    _worker_trace(
                        f"R{self.rank} CAL_V6 cfg={_cal_cfg_key} S={_cs} hot={_rp.hot_recheck_used} "
                        f"flipped={_rp.hot_changed_winner} fa={_rp.hot_base_fa_ms:.2f}->{_rp.hot_best_fa_ms:.2f}ms "
                        f"tot={_rp.hot_base_total_ms:.2f}->{_rp.hot_best_total_ms:.2f}ms "
                        f"done={_rp.completed} calls={_rp.total_fa_calls} "
                        f"off=({_rp.best_ws_off_bytes>>10},{_rp.best_v_off_bytes>>10},{_rp.best_k_off_bytes>>10})KiB"
                    )
                self._l2_arena = arena_v6
                self.enable_l2_arena = True
            except Exception as _v36_ce:
                logger.warning("[Rank %d] CAL_V6 init failed (%s); disabling L2 arena.", self.rank, _v36_ce)
                self._l2_arena = None
                self.enable_l2_arena = False
        else:
            self._init_v18_l2_arena_and_n1()
        # [V42_QKV38_AND_RESOLVED_CONSENSUS]
        try:
            from .tp2_startup_consensus import (
                build_resolved_snapshot as _v36_res_snap,
                format_24aic_audit_banner as _v42_banner,
                tp2_consensus as _v36_cons_r,
            )
        except ImportError:
            from tp2_startup_consensus import (
                build_resolved_snapshot as _v36_res_snap,
                format_24aic_audit_banner as _v42_banner,
                tp2_consensus as _v36_cons_r,
            )
        _v36_cons_r(self, "resolved", lambda: _v36_res_snap(self))
        _worker_trace(f"R{self.rank} TP2_CONSENSUS resolved=PASS | {_v42_banner(self)}")
        # [V28_P1_2_WEAPON_AUDIT] Direct bool-flag active-weapon summary + opt-in fail-closed gate for local release verification
        _wa_rec = getattr(self, "_v28_active_weapons", {})
        _wa_map = {
            "fa_v134": bool(self.v15_laser_ok and self._v15_laser_op is not None and getattr(self, "_v108_laser_bt_op", None) is not None),
            "qkv_v124": bool(_wa_rec.get("qkv_v124", False)),
            "dense_v86": bool(_wa_rec.get("dense_v86", False)),
            "gmm1_v109a": bool(_wa_rec.get("gmm1_v109a", False)),
            "route_v114": bool(_wa_rec.get("route_v114", False)),
            "gmm2_v115": bool(_wa_rec.get("gmm2_v115", False)),
            "safeslot": bool(self.enable_l2_arena and getattr(self, "_l2_arena", None) is not None),
            "vae_v51_84": bool(getattr(self, "_vae_defer_conv_out_rgb8", False)),
        }
        _wa_miss = [k for k, v in _wa_map.items() if not v]
        _worker_trace(f"R{self.rank} V28_WEAPON_AUDIT ok={len(_wa_miss) == 0} missing={_wa_miss} tqe={os.environ.get('TASK_QUEUE_ENABLE', '')} aff={os.environ.get('CPU_AFFINITY_CONF', '')} map={_wa_map}")
        if _wa_miss:
            logger.error("[Rank %d] V28_WEAPON_AUDIT MISSING NATIVE WEAPONS: %s", self.rank, _wa_miss)
            if os.environ.get("V28_REQUIRE_ALL_NATIVE", "0") == "1":
                raise RuntimeError(f"V28_REQUIRE_ALL_NATIVE=1 failed on Rank {self.rank}: missing {_wa_miss}")
        self.ready = True

    def _init_v21_native_weapons(self) -> None:
        """Activate v21 verified native weapons (#45/#47/#48/#49A/#65-QKV/5-Weapon VAE + LayerEventPool) BEFORE CAL_V7 & tp2_consensus."""
        if self.device.type != "npu" or os.environ.get("ENABLE_V21_NATIVE_WEAPONS", "1") != "1":
            return
        nat_dir = pathlib.Path(__file__).resolve().parent / "native"
        moe = getattr(self, "_v18_moe", None)
        aic_c = int(getattr(moe, "aic_cores", 0) or os.environ.get("T14_AIC_CORES", "0") or 20)
        vec_c = aic_c * 2

        # 1. P0-08 A: Persistent outer-scoped LayerEventPool (zero per-video event churn!)
        try:
            from .layer_event_pool_v4 import LayerEventPool
            self._v49r4_event_pool = LayerEventPool(depth=32, max_lag=4)
            if moe is not None and getattr(moe, "_rt", None) is not None:
                moe._rt._v49r4_pool = self._v49r4_event_pool
                moe._rt.create_event = self._v49r4_event_pool.get_event
            _worker_trace(f"R{self.rank} v21_event_pool=LayerEventPool(ring=4)")
        except Exception as exc:
            logger.warning("[Rank %d] LayerEventPool init failed (%s)", self.rank, exc)

        # 2. MoE native upgrades (#47 Gather8, #48 GMM2, #49A GMM1) — every _sync_bool_and strictly outside try!
        if moe is not None:
            _moe_up_imp_ok = False
            v25_mod = None
            prepare_v47_gather8 = commit_v47_gather8 = None
            prepare_v48_gmm2 = commit_v48_gmm2 = None
            prepare_v49a_gmm1 = commit_v49a_gmm1 = None
            try:
                from . import v25_moe_super_w19_bridge as v25_mod
                from .v47_gather8_30b_loader import prepare_v47_gather8, commit_v47_gather8
                from .v48_gmm2_30b_loader import prepare_v48_gmm2, commit_v48_gmm2
                from .v49a_gmm1_30b_loader import prepare_v49a_gmm1, commit_v49a_gmm1
                _moe_up_imp_ok = True
            except Exception as exc:
                logger.warning("[Rank %d] v21 MoE native upgrades import failed (%s)", self.rank, exc)
            if self._sync_bool_and(_moe_up_imp_ok) and v25_mod is not None:
                so47 = nat_dir / "v47_ep_gather8_ultra_pipe.so"
                so48 = nat_dir / "v48_moe_gmm2_fullA_palindrome.so"
                so49 = nat_dir / "v49a_moe_gmm1_palindrome.so"

                prep47 = None
                ok47_loc = False
                try:
                    if so47.is_file() and os.environ.get("ENABLE_V47_GATHER8", "1") == "1":
                        prep47 = prepare_v47_gather8(
                            arm=os.environ.get("V47_GATHER8_ARM", "w4_b3_lvl"),
                            so_path=so47, run_startup_gate=True, device=self.device, vec_cores=vec_c,
                        )
                        ok47_loc = bool(prep47.get("enabled", False))
                except Exception as _e47:
                    logger.warning("[Rank %d] v47 prepare failed (%s); falling back", self.rank, _e47)
                ok47 = False
                if self._sync_bool_and(ok47_loc) and prep47 is not None:
                    try:
                        r47 = commit_v47_gather8(v25_mod, prep47, ctx=moe)
                        ok47 = bool(r47.get("enabled", False))
                    except Exception as _ce47:
                        logger.warning("[Rank %d] v47 commit failed (%s)", self.rank, _ce47)

                prep48 = None
                ok48_loc = False
                try:
                    if so48.is_file() and os.environ.get("ENABLE_V48_GMM2", "1") == "1":
                        prep48 = prepare_v48_gmm2(
                            mode=os.environ.get("V48_GMM2_MODE", "fullA_pal"),
                            so_path=so48, run_startup_gate=True, device=self.device, aic_cores=aic_c,
                        )
                        ok48_loc = bool(prep48.get("enabled", False))
                except Exception as _e48:
                    logger.warning("[Rank %d] v48 prepare failed (%s); falling back", self.rank, _e48)
                ok48 = False
                if self._sync_bool_and(ok48_loc) and prep48 is not None:
                    try:
                        r48 = commit_v48_gmm2(v25_mod, prep48, ctx=moe)
                        ok48 = bool(r48.get("enabled", False))
                        if ok48:
                            moe.uc_act = True
                    except Exception as _ce48:
                        logger.warning("[Rank %d] v48 commit failed (%s)", self.rank, _ce48)

                prep49 = None
                ok49_loc = False
                try:
                    if so49.is_file() and os.environ.get("ENABLE_V49A_GMM1", "1") == "1":
                        prep49 = prepare_v49a_gmm1(
                            mode=os.environ.get("V49A_GMM1_MODE", "pal_b"),
                            so_path=so49, run_startup_gate=True, device=self.device, aic_cores=aic_c,
                        )
                        ok49_loc = bool(prep49.get("enabled", False))
                except Exception as _e49:
                    logger.warning("[Rank %d] v49a prepare failed (%s); falling back", self.rank, _e49)
                ok49 = False
                if self._sync_bool_and(ok49_loc) and prep49 is not None:
                    try:
                        r49 = commit_v49a_gmm1(v25_mod, prep49, ctx=moe)
                        ok49 = bool(r49.get("enabled", False))
                    except Exception as _ce49:
                        logger.warning("[Rank %d] v49a commit failed (%s)", self.rank, _ce49)
                _worker_trace(f"R{self.rank} v21_moe_upgrades r47={ok47} r48={ok48} r49a={ok49} aic={aic_c}")

        # 3. #45 Balanced M-Tail Dense MIX (OutProj_local + OutP_v2 + ShDn_Post2_v2)
        if os.environ.get("ENABLE_V45_MTAIL", "1") == "1":
            so45 = nat_dir / "v45_dense_mix_balanced_mtail.so"
            _fn45 = None
            _imp45_ok = False
            try:
                if not so45.is_file():
                    so45 = nat_dir / "v45_dense_mix_mtail.so"
                if so45.is_file():
                    from .v45_mtail_30b_loader import maybe_activate_v45_mtail as _fn45
                    os.environ["V45_MTAIL_SO"] = str(so45)
                    _imp45_ok = True
            except Exception as exc:
                logger.warning("[Rank %d] #45 Dense MIX import failed (%s)", self.rank, exc)
            if self._sync_bool_and(_imp45_ok) and _fn45 is not None:
                try:
                    ok45 = bool(_fn45(self, quantum=int(os.environ.get("V45_MTAIL_QUANTUM", "16") or "16")))
                    _worker_trace(f"R{self.rank} v21_dense45 ok={ok45} so={so45.name}")
                except Exception as exc:
                    logger.warning("[Rank %d] #45 Dense MIX init failed (%s)", self.rank, exc)

        # 3B. #86-Dense Full-Res-A (OutP+Post1, ShDn+Post2, OutProj_local b3)
        if os.environ.get("ENABLE_V86_DENSE", "0") == "1":
            so86 = nat_dir / "v86_dense_full_res_a.so"
            _fn86 = None
            _imp86_ok = False
            try:
                if so86.is_file():
                    from .v86_dense_30b_loader import maybe_activate_v86_dense as _fn86
                    os.environ["V86_DENSE_SO"] = str(so86)
                    _imp86_ok = True
            except Exception as exc:
                logger.warning("[Rank %d] #86-Dense import failed (%s)", self.rank, exc)
            if self._sync_bool_and(_imp86_ok) and _fn86 is not None:
                try:
                    ok86 = bool(_fn86(self, engine_file=pathlib.Path(__file__)))
                    self._v28_active_weapons = getattr(self, '_v28_active_weapons', {})
                    self._v28_active_weapons['dense_v86'] = ok86
                    _worker_trace(
                        f"R{self.rank} v22_dense86 ok={ok86} arm={os.environ.get('V86_DENSE_ARM','resa')} "
                        f"ol_b3={os.environ.get('V86_DENSE_OL_B3','0')}"
                    )
                except Exception as exc:
                    logger.warning("[Rank %d] #86-Dense init failed (%s)", self.rank, exc)

        # 3B2. #109C Fused ShDn + Gather8(A) + Post2 (zero-patch drop-in; auto v82 arm=b0; bit-exact startup gate)
        if os.environ.get("ENABLE_V109C_SHDN_G8_POST2", "0") == "1":
            so109c = nat_dir / "v109c_fused_shdn_gather8_post2.so"
            _fn109c = None
            _imp109c_ok = False
            try:
                if so109c.is_file():
                    from .v109c_30b_loader import maybe_activate_v109c_shdn_g8_post2 as _fn109c
                    os.environ["V109C_SO"] = str(so109c)
                    _imp109c_ok = True
            except Exception as exc:
                logger.warning("[Rank %d] #109C ShDn+Gather8+Post2 import failed (%s)", self.rank, exc)
            if self._sync_bool_and(_imp109c_ok) and _fn109c is not None:
                try:
                    ok109c = bool(_fn109c(self, engine_file=pathlib.Path(__file__)))
                    _worker_trace(
                        f"R{self.rank} v109c_shdn_g8_post2 ok={ok109c} arm={os.environ.get('V109C_ARM','exact_pipe')} "
                        f"q={os.environ.get('V109C_QUANTUM','16')}"
                    )
                except Exception as exc:
                    logger.warning("[Rank %d] #109C ShDn+Gather8+Post2 init failed (%s)", self.rank, exc)

        # 3B2b. #109C-R2 Partial-Suffix Fused ShDn + Gather8(A_suffix) + Post2 (keeps #82 ab 65-72.5% overlap!)
        if os.environ.get("ENABLE_V109CR2_PARTIAL_SHDN_G8_POST2", "0") == "1":
            so109cr2 = nat_dir / "v109c_r2_partial_shdn_g8_post2.so"
            _fn109cr2 = None
            _imp109cr2_ok = False
            try:
                if so109cr2.is_file():
                    from .v109c_r2_30b_loader import maybe_activate_v109c_r2 as _fn109cr2
                    os.environ["V109CR2_SO"] = str(so109cr2)
                    _imp109cr2_ok = True
            except Exception as exc:
                logger.warning("[Rank %d] #109C-R2 Partial-Suffix import failed (%s)", self.rank, exc)
            if self._sync_bool_and(_imp109cr2_ok) and _fn109cr2 is not None:
                try:
                    ok109cr2 = bool(_fn109cr2(self, engine_file=pathlib.Path(__file__)))
                    _worker_trace(
                        f"R{self.rank} v109c_r2_partial_shdn ok={ok109cr2} arm={os.environ.get('V109CR2_ARM','exact_pipe')} "
                        f"keep_ab={os.environ.get('V109CR2_KEEP_V82_AB','1')}"
                    )
                except Exception as exc:
                    logger.warning("[Rank %d] #109C-R2 Partial-Suffix init failed (%s)", self.rank, exc)

        # 3B3. #109A GMM1 BF16-Ring + Early kInDone + GatherBatch=8 (zero-patch hot-swap of #60)
        if os.environ.get("ENABLE_V109A_GMM1_BF16RING", "0") == "1":
            so109a = nat_dir / "v109a_gmm1_bf16ring.so"
            _fn109a = None
            _imp109a_ok = False
            try:
                if so109a.is_file():
                    from .v109a_30b_loader import maybe_activate_v109a_gmm1_bf16ring as _fn109a
                    os.environ["V109A_SO"] = str(so109a)
                    _imp109a_ok = True
            except Exception as exc:
                logger.warning("[Rank %d] #109A GMM1 BF16-Ring import failed (%s)", self.rank, exc)
            if self._sync_bool_and(_imp109a_ok) and _fn109a is not None:
                try:
                    ok109a = bool(_fn109a(self, engine_file=pathlib.Path(__file__)))
                    self._v28_active_weapons = getattr(self, '_v28_active_weapons', {})
                    self._v28_active_weapons['gmm1_v109a'] = ok109a
                    _worker_trace(
                        f"R{self.rank} v109a_gmm1_bf16ring ok={ok109a} arm={os.environ.get('V109A_ARM','bf16ring_g8')}"
                    )
                except Exception as exc:
                    logger.warning("[Rank %d] #109A GMM1 BF16-Ring init failed (%s)", self.rank, exc)

        # 3B3b. #112 Dual-Phase A-Prefix + Palindrome-B-L2-Reuse GMM1 (supersedes #109A when enabled!)
        if os.environ.get("ENABLE_V112_GMM1_APREFIX", "0") == "1":
            so112 = nat_dir / "v112_gmm1_aprefix_pal.so"
            _fn112 = None
            _imp112_ok = False
            try:
                if so112.is_file():
                    from .v112_30b_loader import maybe_activate_v112_gmm1_aprefix as _fn112
                    os.environ["V112_SO"] = str(so112)
                    _imp112_ok = True
            except Exception as exc:
                logger.warning("[Rank %d] #112 Dual-Phase GMM1 import failed (%s)", self.rank, exc)
            if self._sync_bool_and(_imp112_ok) and _fn112 is not None:
                try:
                    ok112 = bool(_fn112(self, engine_file=pathlib.Path(__file__)))
                    _worker_trace(
                        f"R{self.rank} v112_gmm1_aprefix ok={ok112} arm={os.environ.get('V112_ARM','bf16ring_g4')} "
                        f"ep={os.environ.get('V112_E_PREFIX','16')} aic_p={os.environ.get('V112_AIC_PREFIX','0')}"
                    )
                except Exception as exc:
                    logger.warning("[Rank %d] #112 Dual-Phase GMM1 init failed (%s)", self.rank, exc)

        # 3B4. #110 Fused OutP_peer + Post1 + Strict IEEE FP32 MoE Router + Top-8 EP=2 Gating
        if os.environ.get("ENABLE_V110_OUTP_POST1_ROUTER", "0") == "1":
            so110 = nat_dir / "v110_fused_outp_post1_router.so"
            _fn110 = None
            _imp110_ok = False
            try:
                if so110.is_file():
                    from .v110_30b_loader import maybe_activate_v110_outp_post1_router as _fn110
                    os.environ["V110_SO"] = str(so110)
                    _imp110_ok = True
            except Exception as exc:
                logger.warning("[Rank %d] #110 OutP+Post1+Router import failed (%s)", self.rank, exc)
            if self._sync_bool_and(_imp110_ok) and _fn110 is not None:
                try:
                    ok110 = bool(_fn110(self, engine_file=pathlib.Path(__file__)))
                    _worker_trace(
                        f"R{self.rank} v110_outp_post1_router ok={ok110} arm={os.environ.get('V110_ARM','resa')} "
                        f"q={os.environ.get('V110_QUANTUM','16')}"
                    )
                except Exception as exc:
                    logger.warning("[Rank %d] #110 OutP+Post1+Router init failed (%s)", self.rank, exc)

        # 3B5. #114 Ultra Index Route (3k zero-FFTS / 1k_ffts, -O3 + dcci + addr, drops 1-core prefix!)
        if os.environ.get("ENABLE_V114_ULTRA_ROUTE", "0") == "1":
            so114 = nat_dir / "v114_ultra_index_route.so"
            _fn114 = None
            _imp114_ok = False
            try:
                if so114.is_file():
                    from .v114_route_30b_loader import maybe_activate_v114_route as _fn114
                    os.environ["V114_ROUTE_SO"] = str(so114)
                    _imp114_ok = True
            except Exception as exc:
                logger.warning("[Rank %d] #114 Ultra Route import failed (%s)", self.rank, exc)
            if self._sync_bool_and(_imp114_ok) and _fn114 is not None:
                try:
                    ok114 = bool(_fn114(self, engine_file=pathlib.Path(__file__)))
                    self._v28_active_weapons = getattr(self, '_v28_active_weapons', {})
                    self._v28_active_weapons['route_v114'] = ok114
                    _worker_trace(
                        f"R{self.rank} v114_ultra_route ok={ok114} arm={os.environ.get('V114_ROUTE_ARM','3k')}"
                    )
                except Exception as exc:
                    logger.warning("[Rank %d] #114 Ultra Route init failed (%s)", self.rank, exc)

        # 3B6. #115 Dual-Source Merged-M Prefix GMM2 (3-launch B0 -> MERGED(B1+A0) -> A1, cuts 201 MiB/L W2!)
        if os.environ.get("ENABLE_V115_GMM2_MERGED", "0") == "1":
            so115 = nat_dir / "v115_gmm2_merged_prefix.so"
            _fn115 = None
            _imp115_ok = False
            try:
                if so115.is_file():
                    from .v115_gmm2_30b_loader import maybe_activate_v115_gmm2 as _fn115
                    os.environ["V115_SO"] = str(so115)
                    _imp115_ok = True
            except Exception as exc:
                logger.warning("[Rank %d] #115 Merged-M GMM2 import failed (%s)", self.rank, exc)
            if self._sync_bool_and(_imp115_ok) and _fn115 is not None:
                try:
                    ok115 = bool(_fn115(self, engine_file=pathlib.Path(__file__)))
                    self._v28_active_weapons = getattr(self, '_v28_active_weapons', {})
                    self._v28_active_weapons['gmm2_v115'] = ok115
                    _worker_trace(
                        f"R{self.rank} v115_gmm2_merged ok={ok115} sched={os.environ.get('V115_SCHEDULE','3launch')} "
                        f"rb={os.environ.get('V115_SPLIT_RATIO_B','0.65')} ra={os.environ.get('V115_SPLIT_RATIO_A','0.65')}"
                    )
                except Exception as exc:
                    logger.warning("[Rank %d] #115 Merged-M GMM2 init failed (%s)", self.rank, exc)

        # 3C. #94-MoE Ultra-Trinity (#94A Fused Shared-Expert sh_gu_swiglu + optional #94B gmm2)
        so94 = nat_dir / "v94_moe_ultra_trinity.so"
        if (
            so94.is_file()
            and moe is not None
            and (os.environ.get("ENABLE_V94_SH_GU", "0") == "1" or os.environ.get("ENABLE_V94_GMM2", "0") == "1")
        ):
            try:
                from .v94_moe_30b_loader import install_v94_into_v25
                rep94 = install_v94_into_v25(moe, self.transformer, so_path=so94)
                _worker_trace(f"R{self.rank} v23_moe94 ACTIVE rep={rep94}")
            except Exception as exc:
                logger.warning("[Rank %d] #94-MoE init failed (%s)", self.rank, exc)

        # 4A00. #124 Zero-BetaCopy Zero-BetaZero QKV-BT-Apex (supersedes #111 & #108A-BT when enabled!)
        so124q = nat_dir / "v124_qkv_bt_apex.so"
        v108_qkv_active = False
        if os.environ.get("ENABLE_V124_QKV_APEX", "0") == "1":
            qkv124_ok = False
            qkv124_ctx = None
            try:
                if so124q.is_file():
                    from .v124_qkv_bt_apex_bridge import V124QkvBtApexContext
                    old_qkv = getattr(self, "_v18_qkv", None)
                    qkv124_ctx = V124QkvBtApexContext.create(
                        self.device,
                        so_path=so124q,
                        aic_cores=aic_c,
                        arm=os.environ.get("V124_QKV_ARM", "ctrl_k256_c1_bs"),
                        comm_mode=os.environ.get("V20_QKV_COMM_MODE", "p2p1"),
                        uc_x=False,
                        uc_q=True,
                        uc_kv=False,
                        kv_cached_heads=int(os.environ.get("V65_QKV_KVC", "2") or "2"),
                        v_shift=float(getattr(self, "_v102_v_shift", 0.0) or 0.0),
                        k_shift=float(getattr(self, "_v105_k_shift", 0.0) or 0.0),
                        q_shift=float(getattr(self, "_v108_q_shift", 0.0) or 0.0),
                        beta_const=float(os.environ.get("V140_BETA_CONST", "0.0") or "0.0"),
                        shared_ws=getattr(old_qkv, "ws", None),
                    )
                    # [V28_P0_6A_QKV124_SMOKE] Execute 1-call S=192->256 smoke probe on blk0.attn (catches 24-AIC/ABI mismatch at boot!)
                    _blk0_q = self.transformer.blocks[0].attn if (getattr(self, "transformer", None) is not None and len(self.transformer.blocks) > 0) else None
                    if _blk0_q is None or getattr(_blk0_q, "_v20_w_qkv_nz", None) is None:
                        raise RuntimeError("V124 QKV-Apex startup smoke probe: blk0.attn._v20_w_qkv_nz missing!")
                    _sp_real, _sp_fa = 192, 256
                    _xp = torch.randn((_sp_real, 2048), device=self.device, dtype=torch.bfloat16) * 0.1
                    _cp = torch.ones((_sp_fa, 64), device=self.device, dtype=torch.bfloat16)
                    _sp_s = torch.zeros((_sp_fa, 64), device=self.device, dtype=torch.bfloat16)
                    _qdt = torch.float16 if getattr(self, "laser_fp16_qk", False) else torch.bfloat16
                    _qp = torch.empty((1, 8, _sp_fa, 128), device=self.device, dtype=_qdt)
                    _kp = torch.empty((1, 8, _sp_fa, 128), device=self.device, dtype=_qdt)
                    _vp = torch.empty((1, 8, _sp_fa, 128), device=self.device, dtype=torch.float16)
                    _bp = torch.ones((1, 8, _sp_fa), device=self.device, dtype=torch.float32)
                    qkv124_ctx._run_part(
                        _xp, _blk0_q, _cp, _sp_s, _qp, _kp, _vp,
                        s_offset=0, zero_tail_end=_sp_fa, inv_sc=0.5, qk_factor=1.0,
                        v_shift=qkv124_ctx.v_shift, k_shift=qkv124_ctx.k_shift,
                        q_shift=qkv124_ctx.q_shift, beta_const=qkv124_ctx.beta_const,
                        beta_fa=_bp,
                    )
                    self._sync()
                    if not (
                        torch.isfinite(_qp).all()
                        and torch.isfinite(_kp).all()
                        and torch.isfinite(_vp).all()
                        and torch.isfinite(_bp).all()
                    ):
                        raise RuntimeError("V124 QKV-Apex startup smoke probe produced non-finite output!")
                    if (qkv124_ctx.q_shift != 0.0 or qkv124_ctx.beta_const != 0.0) and float(_bp[:, :, _sp_real:].abs().max().item()) != 0.0:
                        raise RuntimeError("V124 QKV-Apex startup smoke probe failed ZeroTailRows on beta_fa!")
                    qkv124_ctx.calls = 0
                    qkv124_ctx.direct_beta_writes = 0
                    del _xp, _cp, _sp_s, _qp, _kp, _vp, _bp
                    _worker_trace(f"R{self.rank} v124_qkv_smoke_probe OK aic={qkv124_ctx.aic_cores}")
                    qkv124_ok = True
            except Exception as exc:
                logger.warning("[Rank %d] #124 QKV-Apex init failed (%s); falling back to #111/#108A", self.rank, exc)
            if self._sync_bool_and(qkv124_ok) and qkv124_ctx is not None:
                self._v18_qkv = qkv124_ctx
                self._v108_qkv_active = True
                v108_qkv_active = True
                self._v28_active_weapons = getattr(self, '_v28_active_weapons', {})
                self._v28_active_weapons['qkv_v124'] = True
                _worker_trace(
                    f"R{self.rank} v124_qkv_apex ACTIVE arm={qkv124_ctx.arm} comm={qkv124_ctx.comm_mode} "
                    f"kvc={qkv124_ctx.kv_cached_heads} aic={qkv124_ctx.aic_cores} "
                    f"q_shift={qkv124_ctx.q_shift} k_shift={qkv124_ctx.k_shift} v_shift={qkv124_ctx.v_shift} beta_const={qkv124_ctx.beta_const} qk_pow2={qkv124_ctx.qk_recip_pow2} policy={qkv124_ctx.cache_policy_summary()}"
                )

        # 4A0. #111 Partial-Resident-A QKV-BT (supersedes #108A-BT QKV when enabled!)
        so111q = nat_dir / "v111_qkv_bt_resa.so"
        if (not v108_qkv_active) and os.environ.get("ENABLE_V111_QKV_BT_RESA", "0") == "1":
            qkv111_ok = False
            qkv111_ctx = None
            try:
                if so111q.is_file():
                    from .v111_qkv_bt_resa_bridge import V111QkvBtResAContext
                    old_qkv = getattr(self, "_v18_qkv", None)
                    qkv111_ctx = V111QkvBtResAContext.create(
                        self.device,
                        so_path=so111q,
                        aic_cores=aic_c,
                        arm=os.environ.get("V111_QKV_ARM", "resa10_k128"),
                        comm_mode=os.environ.get("V20_QKV_COMM_MODE", "p2p1"),
                        uc_x=False,
                        uc_q=True,
                        uc_kv=False,
                        kv_cached_heads=int(os.environ.get("V65_QKV_KVC", "2") or "2"),
                        v_shift=float(getattr(self, "_v102_v_shift", 0.0) or 0.0),
                        k_shift=float(getattr(self, "_v105_k_shift", 0.0) or 0.0),
                        q_shift=float(getattr(self, "_v108_q_shift", 0.0) or 0.0),
                        k_sign_split=(os.environ.get("V108_K_SIGN_SPLIT", "0") == "1"),
                        shared_ws=getattr(old_qkv, "ws", None),
                    )
                    qkv111_ok = True
            except Exception as exc:
                logger.warning("[Rank %d] #111 QKV-ResA init failed (%s); falling back to #108A-BT QKV", self.rank, exc)
            if self._sync_bool_and(qkv111_ok) and qkv111_ctx is not None:
                self._v18_qkv = qkv111_ctx
                self._v108_qkv_active = True
                v108_qkv_active = True
                _worker_trace(
                    f"R{self.rank} v111_qkv_bt_resa ACTIVE arm={qkv111_ctx.arm} kvc={qkv111_ctx.kv_cached_heads} "
                    f"aic={qkv111_ctx.aic_cores} q_shift={qkv111_ctx.q_shift} k_shift={qkv111_ctx.k_shift} "
                    f"v_shift={qkv111_ctx.v_shift} k_split={qkv111_ctx.k_sign_split}"
                )

        # 4A. #108A-BT QKV Dual-Head QKNorm + RoPE + Exact Quantized-K FP32 Beta Emission
        so108q = nat_dir / "v108_qkv_bt.so"
        if (not v108_qkv_active) and os.environ.get("ENABLE_V108_QKV_BT", "0") == "1":
            qkv108_ok = False
            qkv108_ctx = None
            try:
                if so108q.is_file():
                    from .v108_qkv_bt_bridge import V108QkvBtMixContext
                    old_qkv = getattr(self, "_v18_qkv", None)
                    qkv108_ctx = V108QkvBtMixContext.create(
                        self.device,
                        so_path=so108q,
                        aic_cores=aic_c,
                        mode="nz",
                        comm_mode=os.environ.get("V20_QKV_COMM_MODE", "p2p1"),
                        dual_head=True,
                        shuffle_k=False,
                        uc_x=False,
                        uc_q=True,
                        uc_kv=False,
                        kv_cached_heads=int(os.environ.get("V65_QKV_KVC", "2") or "2"),
                        v_shift=float(getattr(self, "_v102_v_shift", 0.0) or 0.0),
                        k_shift=float(getattr(self, "_v105_k_shift", 0.0) or 0.0),
                        q_shift=float(getattr(self, "_v108_q_shift", 0.0) or 0.0),
                        k_sign_split=(os.environ.get("V108_K_SIGN_SPLIT", "0") == "1"),
                        v_bf16r=(os.environ.get("V108_V_BF16R", "0") == "1"),
                        shared_ws=getattr(old_qkv, "ws", None),
                    )
                    qkv108_ok = True
            except Exception as exc:
                logger.warning("[Rank %d] #108A-BT QKV init failed (%s); falling back to #65-QKV", self.rank, exc)
            if self._sync_bool_and(qkv108_ok) and qkv108_ctx is not None:
                self._v18_qkv = qkv108_ctx
                self._v108_qkv_active = True
                v108_qkv_active = True
                _worker_trace(f"R{self.rank} v108_qkv_bt ACTIVE kvc={qkv108_ctx.kv_cached_heads} aic={qkv108_ctx.aic_cores} q_shift={qkv108_ctx.q_shift} k_shift={qkv108_ctx.k_shift} v_shift={qkv108_ctx.v_shift} k_split={qkv108_ctx.k_sign_split} v_bf16r={qkv108_ctx.v_bf16r}")

        # 4. #65-QKV Dual-Head QKNorm + RoPE (CTRL51 + -O3, kvc=2)
        so65 = nat_dir / "v65_qkv_dualhead_qknorm.so"
        if (not v108_qkv_active) and os.environ.get("ENABLE_V65_QKV", "1") == "1":
            qkv65_ok = False
            qkv65_ctx = None
            try:
                if so65.is_file():
                    from .v65_qkv_dualhead_bridge import V65QkvDualHeadMixContext
                    old_qkv = getattr(self, "_v18_qkv", None)
                    qkv65_ctx = V65QkvDualHeadMixContext.create(
                        self.device,
                        so_path=so65,
                        aic_cores=aic_c,
                        mode="nz",
                        comm_mode=os.environ.get("V20_QKV_COMM_MODE", "a2a2"),
                        dual_head=True,
                        shuffle_k=False,
                        uc_x=False,
                        uc_q=True,
                        uc_kv=False,
                        kv_cached_heads=int(os.environ.get("V65_QKV_KVC", "2") or "2"),
                        shared_ws=getattr(old_qkv, "ws", None),
                    )
                    qkv65_ok = True
            except Exception as exc:
                logger.warning("[Rank %d] #65-QKV init failed (%s)", self.rank, exc)
            if self._sync_bool_and(qkv65_ok) and qkv65_ctx is not None:
                self._v18_qkv = qkv65_ctx
                _worker_trace(f"R{self.rank} v21_qkv65 ACTIVE kvc={qkv65_ctx.kv_cached_heads} aic={qkv65_ctx.aic_cores}")

        # 5. 6-Weapon NDC1HWC0/FZ3D VAE (#51A + #51D-C384/C192/C96 + #51E + #75-R5 + #87 + #84, ZERO #51B!)
        # P0-A1/P0-01: Pre-cast 0.1s dummy probe BEFORE mutating any VAE weights + symmetric collective + full NCDHW rollback!
        so51a = nat_dir / "v51a_vae_ndc1hwc0_ops.so"
        if os.environ.get("ENABLE_V51_VAE_TURBO", "1") == "1":
            probe_ok, probe_msg = False, "missing_so_or_vae"
            v51a = None
            vt3 = None
            try:
                if so51a.is_file() and self.vae is not None:
                    from . import vae_ndc1hwc0_turbo as v51a
                    from . import vae_turbo_v3 as vt3
                    probe_ok, probe_msg = v51a.probe_fz3d_conv3d_supported(self.device)
            except Exception as _pe:
                probe_ok, probe_msg = False, str(_pe)
            if not probe_ok and self.vae is not None:
                logger.warning("[Rank %d] 6-Weapon VAE FZ3D pre-cast probe failed (%s); keeping safe NCDHW VAE", self.rank, probe_msg)
            if self._sync_bool_and(probe_ok) and v51a is not None and vt3 is not None and self.vae is not None:
                _v25_vm = getattr(self, "_v25_vae_mod", None)
                _dec = getattr(self.vae, "decoder", None)
                _ubs = list(getattr(_dec, "up_blocks", ()) or ()) if _dec is not None else []
                _saved_dec_fwd = getattr(_dec, "forward", None) if _dec is not None else None
                _saved_ub_fwds = [getattr(u, "forward", None) for u in _ubs]
                _saved_u8_fn = getattr(_v25_vm, "triton_vae_crop_rgb_to_u8_hwc", None) if _v25_vm is not None else None
                _saved_w5d_w3 = (
                    [(m, getattr(m, "_w5d_w3")) for m in _dec.modules() if hasattr(m, "_w5d_w3")]
                    if _dec is not None
                    else []
                )
                vae6_ok = False
                v51_info = {}
                try:
                    if torch_npu is not None:
                        torch_npu.npu.config.allow_internal_format = True
                    v51_info = v51a.patch_wan_vae_ndc1hwc0_turbo(
                        self.vae,
                        vae_turbo_v3_mod=vt3,
                        v25_boost_mod=_v25_vm,
                        rank=self.rank,
                        vae_halo=self.vae_halo,
                        target_halo_px=int(os.environ.get("V25_VAE_UP2_HALO_PX", "8") or "8"),
                        so_path=so51a,
                        enable_v51d_c96_mix=True,
                        v51d_so_path=nat_dir / "v51d_vae_conv3d_c96_mix.so",
                        enable_v51d_c192_mix=True,
                        v51d_c192_so_path=nat_dir / "v51d_vae_conv3d_c192_mix.so",
                        enable_v51d_c384_mix=True,
                        v51d_c384_so_path=nat_dir / "v51d_vae_conv3d_c384_mix.so",
                        enable_v51e_conv_out=True,
                        v51e_so_path=nat_dir / "v51e_vae_conv_out_rgb8.so",
                        enable_v51d_c384_up0=(os.environ.get("ENABLE_V51D_C384_UP0", "0") == "1"),
                        enable_v75_up2=(
                            os.environ.get("ENABLE_V75_VAE_UP2", "1") == "1"
                            and (
                                (os.environ.get("ENABLE_V75_R5_UP2", "0") == "1" and (nat_dir / "v75_r5_vae_up2_2x_mix.so").is_file())
                                or (nat_dir / "v75_r4_vae_up2_2x_mix.so").is_file()
                            )
                        ),
                        v75_so_path=(
                            (nat_dir / "v75_r5_vae_up2_2x_mix.so")
                            if (os.environ.get("ENABLE_V75_R5_UP2", "0") == "1" and (nat_dir / "v75_r5_vae_up2_2x_mix.so").is_file())
                            else (nat_dir / "v75_r4_vae_up2_2x_mix.so")
                        ),
                        v75_arm=(
                            os.environ.get("V75_R5_VAE_UP2_ARM", "run_direct_l1p_frame")
                            if (os.environ.get("ENABLE_V75_R5_UP2", "0") == "1" and (nat_dir / "v75_r5_vae_up2_2x_mix.so").is_file())
                            else os.environ.get("V75_VAE_UP2_ARM", "run_wide_or_db")
                        ),
                        enable_v87_up1=(os.environ.get("ENABLE_V87_VAE_UP1", "0") == "1" and (nat_dir / "v87_vae_up1_2x_mix.so").is_file()),
                        v87_so_path=nat_dir / "v87_vae_up1_2x_mix.so",
                        v87_arm=os.environ.get("V87_UP1_ARM", "run_frame"),
                        enable_v84_triad=(os.environ.get("ENABLE_V84_VAE_TRIAD", "0") == "1"),
                        v84_c96_so_path=nat_dir / "v84_vae_conv3d_c96_mix.so",
                        v84_c192_so_path=nat_dir / "v84_vae_conv3d_c192_mix.so",
                        v84_c384_so_path=nat_dir / "v84_vae_c384_vec6144.so",
                        aic_cores=aic_c,
                    )
                    if not bool(v51_info.get("ndc1hwc0_active", False)):
                        raise RuntimeError(f"v51a patch returned inactive: {v51_info}")
                    self._vae_defer_conv_out_rgb8 = bool(v51_info.get("defer_conv_out_rgb8", False))
                    with torch.no_grad():
                        _fm_warm = bool(getattr(self, "enable_vae_full_midblock", False) and (not self.enable_exact_2die_vae))
                        z_w = torch.zeros((1, 16, 11, 60, 104 if _fm_warm else 56), device=self.device, dtype=torch.bfloat16)
                        self.vae.clear_cache()
                        for ci, (s_i, e_i) in enumerate(((0, 1), (1, 11))):
                            self.vae._conv_idx = [0]
                            from contextlib import ExitStack as _VaeWarmStack
                            with _VaeWarmStack() as _wstack:
                                _wstack.enter_context(vt3.vae_chunk_context(is_last_chunk=(ci == 1)))
                                if _fm_warm:
                                    _wstack.enter_context(v51a.full_midblock_2die_context(rank=self.rank, w_lat_full=104))
                                dec_w = self.vae.decoder(
                                    self.vae.post_quant_conv(z_w[:, :, s_i:e_i]),
                                    feat_cache=self.vae._feat_map,
                                    feat_idx=self.vae._conv_idx,
                                    first_chunk=(ci == 0),
                                )
                            if _v25_vm is not None and hasattr(_v25_vm, "triton_vae_crop_rgb_to_u8_hwc"):
                                _ = _v25_vm.triton_vae_crop_rgb_to_u8_hwc(dec_w, trim_l=0, trim_r=416, rank=self.rank)
                            del dec_w
                        del z_w
                        self.vae.clear_cache()
                        self._sync()
                        torch.npu.empty_cache()
                    vae6_ok = True
                except Exception as exc:
                    logger.warning("[Rank %d] 6-Weapon VAE warmup failed (%s); rolling back cleanly to NCDHW VAE", self.rank, exc)
                    vae6_ok = False
                if self._sync_bool_and(vae6_ok):
                    self._barrier()
                    _worker_trace(f"R{self.rank} v21_vae6 ACTIVE defer_rgb8={self._vae_defer_conv_out_rgb8} info={v51_info}")
                else:
                    if _dec is not None and _saved_dec_fwd is not None:
                        _dec.forward = _saved_dec_fwd
                    for u_mod, orig_uf in zip(_ubs, _saved_ub_fwds):
                        if orig_uf is not None:
                            u_mod.forward = orig_uf
                    if _v25_vm is not None and _saved_u8_fn is not None:
                        _v25_vm.triton_vae_crop_rgb_to_u8_hwc = _saved_u8_fn
                    if _dec is not None:
                        _v51_clean_attrs = (
                            "_w5d_w3", "_v51a_w_fz3d", "_v51b_bias_f32", "_v51d_gamma_f32", "_v51e_bias_f32",
                            "_v51a_active", "_v75_bias_f32", "_v75_ready", "_v75_up2_active",
                            "_v87_bias_f32", "_v87_ready", "_v87_up1_active", "_v84_active",
                        )
                        for _m in _dec.modules():
                            for _attr in _v51_clean_attrs:
                                if hasattr(_m, _attr):
                                    try:
                                        delattr(_m, _attr)
                                    except Exception:
                                        pass
                        for _m_orig, _orig_w3 in _saved_w5d_w3:
                            _m_orig._w5d_w3 = _orig_w3
                        for _m in _dec.modules():
                            if hasattr(_m, "_w5d_c2") and not hasattr(_m, "_w5d_w3"):
                                try:
                                    _m._w5d_w3 = _m._w5d_c2.weight.detach().unsqueeze(2)
                                except Exception:
                                    pass
                    for _vattr in ("_v75_up2_ctx", "_v75_up2_enabled", "_v87_up1_ctx", "_v87_up1_enabled", "_v84_triad_ctx"):
                        if hasattr(self.vae, _vattr):
                            try:
                                delattr(self.vae, _vattr)
                            except Exception:
                                pass
                    self.vae._v51a_ndc1hwc0_active = False
                    self.vae._v51e_defer_conv_out_rgb8 = False
                    self._vae_defer_conv_out_rgb8 = False
                    self.vae.clear_cache()
                    if torch_npu is not None:
                        torch_npu.npu.config.allow_internal_format = True
                    torch.npu.empty_cache()
                    _worker_trace(f"R{self.rank} v21_vae6 FALLBACK_NCDHW")

        # 6. Inter-Die transport: 100% standard torch.distributed HCCL collectives only (zero SIO/IPC).
        self._v76b_sio = None
        self._v76b_meta_active = False
        self._v76c_moe_in_ch = None
        self._enable_v76c_moe_in_pull = False
        self._v92_post_pull = None
        self._v92_cal_out_buf = None
        self._v93_qkv_pull = None
        self._v95_moe_out_ch = None

    def _patch_block_a3(self, blk: nn.Module) -> None:
        cfg = self.cfg
        # Attention: fused QKV (NZ) + optional Wave 10 lossless Half-Split head-dim permutation
        attn = blk.attn
        num_heads = int(attn.num_heads)
        head_dim = int(attn.head_dim)
        wq, wk, wv = attn.to_q.weight.data, attn.to_k.weight.data, attn.to_v.weight.data
        use_half_split = bool(self.enable_w10_halfrope and self.use_triton_fused and head_dim == 128)
        if use_half_split:
            # Pure orthogonal channel permutation [0,2,...,126, 1,3,...,127] along head_dim:
            # preserves every weight bit and leaves QK^T dot products mathematically invariant,
            # enabling contiguous single-pass Triton FP32 QK-Norm + Half-Split RoPE!
            perm = torch.cat(
                [torch.arange(0, head_dim, 2, device=wq.device), torch.arange(1, head_dim, 2, device=wq.device)]
            )
            in_h = wq.shape[1]
            wq = wq.view(num_heads, head_dim, in_h)[:, perm, :].reshape(num_heads * head_dim, in_h).contiguous()
            wk = wk.view(num_heads, head_dim, in_h)[:, perm, :].reshape(num_heads * head_dim, in_h).contiguous()
            attn.norm_q.weight.data = attn.norm_q.weight.data[perm].contiguous()
            attn.norm_k.weight.data = attn.norm_k.weight.data[perm].contiguous()
        if self.enable_v17_ring_sp2:
            prepare_ring_sp2_attn_weights(
                attn,
                use_half_split=False,  # Half-Split permutation already applied above when use_half_split=True
                cast_qkv_nz=self.ring_qkv_nz,
                cast_out_nz=self.ring_out_nz,
                nz_caster=_maybe_cast_nz,
            )
            attn._ascend_half_split_rope = use_half_split
            attn._ascend_qkv_dim = wq.shape[0]
            attn._ascend_w_qkv = _maybe_cast_nz(torch.cat([wq, wk, wv], dim=0).contiguous(), self.ring_qkv_nz)
            attn.to_q.weight = nn.Parameter(torch.empty((1,), device=self.device, dtype=wq.dtype), requires_grad=False)
            attn.to_k.weight = nn.Parameter(torch.empty((0,), device=self.device, dtype=wk.dtype), requires_grad=False)
            attn.to_v.weight = nn.Parameter(torch.empty((0,), device=self.device, dtype=wv.dtype), requires_grad=False)
        else:
            attn._ascend_half_split_rope = use_half_split
            attn._ascend_qkv_dim = wq.shape[0]
            # [V20_QKV_MIX_WEIGHTS]
            _v20_qkv_nd = torch.cat([wq, wk, wv], dim=0).contiguous()
            if os.environ.get('ENABLE_V20_QKV_MIX', '0') == '1' or os.environ.get('V20_QKV_MIX_SO', '').strip():
                _v20_qkv_mode = os.environ.get('V20_QKV_MIX_MODE', 'nz').strip().lower()
                if _v20_qkv_mode in ('nz', 'both'):
                    _v20_qkv_t_nd = _v20_qkv_nd.t().contiguous()
                    torch_npu.npu.config.allow_internal_format = True
                    attn._v20_w_qkv_nz = torch_npu.npu_format_cast(_v20_qkv_t_nd, 29)
                    del _v20_qkv_t_nd
                if _v20_qkv_mode in ('cm', 'both'):
                    attn._v20_w_qkv_cm = _v20_qkv_nd.clone().contiguous()
            attn._ascend_w_qkv = _maybe_cast_nz(_v20_qkv_nd, cfg.patch_weight_nz)
            del _v20_qkv_nd
            attn.to_q.weight = nn.Parameter(torch.empty((1,), device=self.device, dtype=wq.dtype), requires_grad=False)
            attn.to_k.weight = nn.Parameter(torch.empty((0,), device=self.device, dtype=wk.dtype), requires_grad=False)
            attn.to_v.weight = nn.Parameter(torch.empty((0,), device=self.device, dtype=wv.dtype), requires_grad=False)
            # [V25_QKV_PARTIAL_A_WEIGHTS]
            if (
                self.device.type == "npu"
                and (
                    os.environ.get("ENABLE_V24_QKV_PARTIAL_A", "0") == "1"
                    or bool(os.environ.get("V24_QKV_VARIANT", "").strip())
                )
            ):
                if not use_half_split:
                    raise RuntimeError("V24 QKV Partial-A requires Half-Split RoPE (use_half_split=True)")
                _v24_qkv_mode = os.environ.get("V20_QKV_MIX_MODE", "nz").strip().lower()
                if _v24_qkv_mode in ("nz", "both") and getattr(attn, "_v20_w_qkv_nz", None) is None:
                    _v24_qkv_t = torch.cat((wq, wk, wv), dim=0).t().contiguous()
                    if tuple(_v24_qkv_t.shape) != (2048, 3072):
                        raise RuntimeError(f"Unexpected QKV^T shape {tuple(_v24_qkv_t.shape)}")
                    torch_npu.npu.config.allow_internal_format = True
                    attn._v20_w_qkv_nz = torch_npu.npu_format_cast(_v24_qkv_t, 29)
                    del _v24_qkv_t
                if _v24_qkv_mode in ("cm", "both") and getattr(attn, "_v20_w_qkv_cm", None) is None:
                    attn._v20_w_qkv_cm = torch.cat((wq, wk, wv), dim=0).contiguous()
            half_in = num_heads * head_dim
            if self.enable_w10_p2p_out and self.world_size == 2 and attn.to_out.weight.shape[1] == 2 * half_in:
                w_full = attn.to_out.weight.data
                w_my = w_full[:, self.rank * half_in : (self.rank + 1) * half_in].contiguous()
                w_peer = w_full[:, (1 - self.rank) * half_in : (2 - self.rank) * half_in].contiguous()
                # [V24_OUTPROJ_LOCAL_WEIGHTS]
                attn._ascend_w_out_my_t_nz = None
                attn._ascend_b_out_f32 = None
                if os.environ.get('ENABLE_V24_OUTPROJ_LOCAL', '0') == '1':
                    _w_my_t_nd = w_my.t().contiguous()
                    torch_npu.npu.config.allow_internal_format = True
                    try:
                        attn._ascend_w_out_my_t_nz = torch_npu.npu_format_cast(_w_my_t_nd, 29)
                    finally:
                        torch_npu.npu.config.allow_internal_format = True
                    del _w_my_t_nd
                    if attn.to_out.bias is not None:
                        attn._ascend_b_out_f32 = attn.to_out.bias.data.float().contiguous()
                attn.to_out.weight = nn.Parameter(_maybe_cast_nz(w_my, cfg.patch_weight_nz), requires_grad=False)
                # [V20_OUTP_MIX_WEIGHTS]
                if os.environ.get('ENABLE_V20_OUTP_MIX', '0') == '1' or os.environ.get('V20_OUTP_SO', '').strip():
                    _v20_outp_mode = os.environ.get('V20_OUTP_MODE', 'nz').strip().lower()
                    if _v20_outp_mode == 'cm':
                        attn._ascend_w_out_peer_t_nz = w_peer.clone().contiguous()
                    else:
                        _w_peer_t_nd = w_peer.t().contiguous()
                        torch_npu.npu.config.allow_internal_format = True
                        attn._ascend_w_out_peer_t_nz = torch_npu.npu_format_cast(_w_peer_t_nd, 29)
                        del _w_peer_t_nd
                attn._ascend_w_out_peer = _maybe_cast_nz(w_peer, cfg.patch_weight_nz)
                attn._ascend_b_out_full = attn.to_out.bias.data if attn.to_out.bias is not None else None
            else:
                attn._ascend_w_out_peer = None
                attn._ascend_b_out_full = None
                attn.to_out.weight.data = _maybe_cast_nz(attn.to_out.weight.data, cfg.patch_weight_nz)

        # P0-B4: Sensitive norms stay strictly FP32; skip unused lossy BF16 norm copies in production!
        _want_legacy_bf16_norm = (os.environ.get("ENABLE_LEGACY_BF16_NORM_CACHE", "0") == "1")
        attn._norm_eps = float(getattr(attn.norm_q, "variance_epsilon", getattr(attn.norm_q, "eps", 1e-6)))
        if _want_legacy_bf16_norm:
            attn._norm_q_w_bf16 = attn.norm_q.weight.data.to(device=self.device, dtype=torch.bfloat16).contiguous()
            attn._norm_k_w_bf16 = attn.norm_k.weight.data.to(device=self.device, dtype=torch.bfloat16).contiguous()

        for attr in ("norm1", "norm2", "norm_post_attn", "norm_post_ffn"):
            nm = getattr(blk, attr, None)
            if nm is not None:
                nm._eps = float(getattr(nm, "variance_epsilon", getattr(nm, "eps", 1e-6)))
                if _want_legacy_bf16_norm:
                    nm._w_bf16 = nm.weight.data.to(device=self.device, dtype=torch.bfloat16).contiguous()

        if cfg.patch_npu_rmsnorm:
            _apply_npu_rmsnorm(attn.norm_q)
            _apply_npu_rmsnorm(attn.norm_k)
            for attr in ("norm1", "norm2", "norm_post_attn", "norm_post_ffn"):
                if hasattr(blk, attr):
                    _apply_npu_rmsnorm(getattr(blk, attr))

        scale = 1.0 / math.sqrt(head_dim)
        rope_mode_str = "half" if attn._ascend_half_split_rope else "interleave"
        tp_group = self.tp_group
        use_npu = self.device.type == "npu" and torch_npu is not None
        use_pre_bnsd = self.pre_bnsd_qkv and use_npu
        # [P0_09_LOCK_SENSITIVE_FP32] Competition contract: all 13 sensitive norm modules strictly FP32
        use_qk_fp32 = True
        use_bf16_norm = False

        def _attn_compute_no_comm(
            x: torch.Tensor,
            rotary_emb: tuple[torch.Tensor, torch.Tensor],
            qkv_bufs: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        ) -> torch.Tensor:
            # x: [B, S, H] BF16 -> returns local partial proj [B, S, H] BF16 (caller runs AllReduce or ReduceScatter)
            bsz, seqlen, _ = x.shape
            qkv = F.linear(x, attn._ascend_w_qkv)
            if use_pre_bnsd:
                if self.use_triton_fused and bsz == 1 and head_dim == 128:
                    # Single-pass Triton-Ascend QKV->BNSD + 100% Exact-FP32 QK-Norm (1.85ms vs 2.12ms BF16, max=0.0!)
                    qb, kb, vb = qkv_bufs if qkv_bufs is not None else (None, None, None)
                    q, k, v = triton_fused_qkv_bnsd_qknorm_fp32(
                        qkv,
                        attn.norm_q.weight,
                        attn.norm_k.weight,
                        num_heads=num_heads,
                        head_dim=head_dim,
                        eps=attn._norm_eps,
                        q_out=qb,
                        k_out=kb,
                        v_out=vb,
                    )
                else:
                    q, k, v = qkv.view(bsz, seqlen, 3, num_heads, head_dim).permute(2, 0, 3, 1, 4).contiguous().unbind(0)
                    if use_qk_fp32:
                        q = torch_npu.npu_rms_norm(q.float(), attn.norm_q.weight.float(), epsilon=attn._norm_eps)[0].to(torch.bfloat16)
                        k = torch_npu.npu_rms_norm(k.float(), attn.norm_k.weight.float(), epsilon=attn._norm_eps)[0].to(torch.bfloat16)
                    else:
                        q = torch_npu.npu_rms_norm(q, attn._norm_q_w_bf16, epsilon=attn._norm_eps)[0]
                        k = torch_npu.npu_rms_norm(k, attn._norm_k_w_bf16, epsilon=attn._norm_eps)[0]
                cos_bnsd, sin_bnsd = rotary_emb
                q = torch_npu.npu_rotary_mul(q, cos_bnsd, sin_bnsd, rope_mode_str)
                k = torch_npu.npu_rotary_mul(k, cos_bnsd, sin_bnsd, rope_mode_str)
                out = _dispatch_bnsd_bf16_attn(
                    q, k, v, num_heads=num_heads, scale=scale, kernel=self._selected_attn_kernel
                )
            else:
                q_r, k_r, v_r = qkv.split(attn._ascend_qkv_dim, dim=-1)
                q = q_r.unflatten(2, (num_heads, head_dim))
                k = k_r.unflatten(2, (num_heads, head_dim))
                v = v_r.unflatten(2, (num_heads, head_dim))
                q = apply_rope_fast(attn.norm_q(q), rotary_emb, use_npu_rope=cfg.patch_npu_rope)
                k = apply_rope_fast(attn.norm_k(k), rotary_emb, use_npu_rope=cfg.patch_npu_rope)
                if use_npu:
                    out = _dispatch_bnsd_bf16_attn(
                        q.transpose(1, 2).contiguous(),
                        k.transpose(1, 2).contiguous(),
                        v.transpose(1, 2).contiguous(),
                        num_heads=num_heads,
                        scale=scale,
                        kernel=self._selected_attn_kernel,
                    )
                else:
                    out = _run_pure_bf16_attn(q, k, v, num_heads, head_dim, backend=cfg.attn_backend)
            return F.linear(
                out.flatten(2, 3).type_as(x),
                attn.to_out.weight,
                attn.to_out.bias if self.rank == 0 else None,
            )

        def _attn_fwd(x: torch.Tensor, rotary_emb: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
            proj = _attn_compute_no_comm(x, rotary_emb)
            if tp_group is not None:
                dist.all_reduce(proj, group=tp_group)
            return proj

        attn._compute_no_comm = _attn_compute_no_comm
        attn.forward = _attn_fwd

        # Fused MoE NZ + fused NZ shared_experts
        has_sparse_moe = hasattr(blk.ffn, "router") and hasattr(blk.ffn, "experts")
        if has_sparse_moe:
            blk.ffn.forward = _make_overlapped_moe_forward(
                blk.ffn,
                cfg,
                tp_group=tp_group,
                device=self.device,
                ep2_swiglu_triton=bool(getattr(self, "_w13_ep2_swiglu_ok", False)),
            )

        def _adaln(x_in: torch.Tensor, norm_mod: nn.Module, scale_v: torch.Tensor, shift_v: torch.Tensor) -> torch.Tensor:
            if use_bf16_norm:
                n = torch_npu.npu_rms_norm(x_in, norm_mod._w_bf16, epsilon=norm_mod._eps)[0]
                return torch.addcmul(shift_v.to(torch.bfloat16), n, scale_v.to(torch.bfloat16))
            # FP32-exact without redundant intermediate BF16 cast
            if use_npu and hasattr(torch_npu, "npu_rms_norm"):
                n_f = torch_npu.npu_rms_norm(x_in.float(), norm_mod.weight.float(), epsilon=norm_mod._eps)[0]
            else:
                n_f = norm_mod(x_in).float()
            return (n_f * scale_v + shift_v).to(torch.bfloat16)

        def _post_res(x_res: torch.Tensor, sub_out: torch.Tensor, norm_mod: nn.Module, gate_v: torch.Tensor) -> torch.Tensor:
            if use_bf16_norm:
                n = torch_npu.npu_rms_norm(sub_out, norm_mod._w_bf16, epsilon=norm_mod._eps)[0]
                return torch.addcmul(x_res, gate_v.to(torch.bfloat16), n)
            if use_npu and hasattr(torch_npu, "npu_rms_norm"):
                n_f = torch_npu.npu_rms_norm(sub_out.float(), norm_mod.weight.float(), epsilon=norm_mod._eps)[0]
            else:
                n_f = norm_mod(sub_out).float()
            return x_res + (gate_v * n_f).to(x_res.dtype)

        # Wave-2 SP-MOD Block Forward (B=1, world_size=2):
        #   - All 4 RMSNorms, AdaLN, Residuals, Router, and SharedExperts run on S_local = S_pad // 2
        #   - AllGather(ffn_in_local) is 100% hidden behind local Router compute!
        #   - ReduceScatter(routed_out) is 100% hidden behind local fused NZ SharedExperts compute!
        def _block_fwd_sp2(
            x_local: torch.Tensor,  # [S_local, H] BF16
            temb6: torch.Tensor,  # [1, 6*H] FP32
            rotary_emb: tuple[torch.Tensor, torch.Tensor],
            sp_ctx: dict[str, Any],
        ) -> torch.Tensor:
            S_real: int = sp_ctx["S_real"]
            pad_tok: int = sp_ctx["pad_tok"]
            ag_buf: torch.Tensor = sp_ctx["ag_buf"]  # [S_pad, H]
            rs_buf: torch.Tensor = sp_ctx["rs_buf"]  # [S_local, H]
            pad_zero: Optional[torch.Tensor] = sp_ctx["pad_zero"]  # [1, H] or None

            mod = temb6 + blk.scale_shift_table  # [1, 6*H] FP32
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.chunk(6, dim=-1)
            gate_msa, gate_mlp = gate_msa.tanh(), gate_mlp.tanh()
            scale_msa, scale_mlp = 1.0 + scale_msa, 1.0 + scale_mlp

            # 1. Pre-Attn AdaLN on S_local -> AllGather -> Attention -> ReduceScatter
            attn_in_local = _adaln(x_local, blk.norm1, scale_msa, shift_msa)
            dist.all_gather_into_tensor(ag_buf, attn_in_local, group=tp_group)
            attn_in_full = ag_buf[:S_real].unsqueeze(0)
            proj_full = attn._compute_no_comm(attn_in_full, rotary_emb).squeeze(0)  # [S_real, H]
            proj_pad = torch.cat([proj_full, pad_zero], dim=0) if pad_tok else proj_full
            dist.reduce_scatter_tensor(rs_buf, proj_pad, group=tp_group)
            x_local = _post_res(x_local, rs_buf, blk.norm_post_attn, gate_msa)

            # 2. Pre-FFN AdaLN on S_local -> Overlapped AllGather + Local SP-Router!
            ffn_in_local = _adaln(x_local, blk.norm2, scale_mlp, shift_mlp)
            if has_sparse_moe:
                work_ag = dist.all_gather_into_tensor(ag_buf, ffn_in_local, group=tp_group, async_op=True)
                # Compute local half of router while HCCL gathers ffn_in across Dies!
                top_idx_loc, top_sc_loc = _run_router_fast(
                    ffn_in_local,
                    blk.ffn.router,
                    blk.ffn._ascend_use_npu_router,
                    blk.ffn._ascend_renorm_val,
                )
                work_ag.wait()
                idx_full_pad: torch.Tensor = sp_ctx["idx_buf"]
                sc_full_pad: torch.Tensor = sp_ctx["sc_buf"]
                w_idx = dist.all_gather_into_tensor(idx_full_pad, top_idx_loc.contiguous(), group=tp_group, async_op=True)
                w_sc = dist.all_gather_into_tensor(sc_full_pad, top_sc_loc.contiguous(), group=tp_group, async_op=True)
                w_idx.wait()
                w_sc.wait()

                routed_full = _run_grouped_experts_only(
                    ag_buf[:S_real],
                    idx_full_pad[:S_real],
                    sc_full_pad[:S_real],
                    blk.ffn,
                    blk.ffn._ascend_split_item,
                )
                routed_pad = torch.cat([routed_full, pad_zero], dim=0) if pad_tok else routed_full
                work_rs = dist.reduce_scatter_tensor(rs_buf, routed_pad, group=tp_group, async_op=True)
                # Overlap local fused NZ shared_experts (1.12 ms) with ReduceScatter (0.98 ms)!
                sh_local = blk.ffn.shared_experts(ffn_in_local) if blk.ffn.shared_experts is not None else None
                work_rs.wait()
                ffn_out_local = (rs_buf + sh_local) if sh_local is not None else rs_buf
            else:
                ffn_out_local = blk.ffn(ffn_in_local.unsqueeze(0)).squeeze(0)

            x_local = _post_res(x_local, ffn_out_local, blk.norm_post_ffn, gate_mlp)
            return x_local

        # Standard non-SP block forward (for world_size==1 or ENABLE_SP_MOD=0)
        def _block_fwd(x: torch.Tensor, temb6: torch.Tensor, rotary_emb: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
            B = x.shape[0]
            mod = (temb6 + blk.scale_shift_table).view(B, 1, -1)
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.chunk(6, dim=-1)
            gate_msa, gate_mlp = gate_msa.tanh(), gate_mlp.tanh()
            scale_msa, scale_mlp = 1.0 + scale_msa, 1.0 + scale_mlp

            attn_in = _adaln(x, blk.norm1, scale_msa, shift_msa)
            attn_out = blk.attn(attn_in, rotary_emb)
            x = _post_res(x, attn_out, blk.norm_post_attn, gate_msa)

            ffn_in = _adaln(x, blk.norm2, scale_mlp, shift_mlp)
            ffn_out = blk.ffn(ffn_in)
            x = _post_res(x, ffn_out, blk.norm_post_ffn, gate_mlp)
            return x

        def _block_fwd_sp2_triton(
            x_local: torch.Tensor,
            attn_in_local: torch.Tensor,
            mod_cur: tuple[torch.Tensor, ...],
            next_blk: Optional[nn.Module],
            mod_next: Optional[tuple[torch.Tensor, ...]],
            rotary_emb: tuple[torch.Tensor, torch.Tensor],
            sp_ctx: dict[str, Any],
        ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
            S_real: int = sp_ctx["S_real"]
            pad_tok: int = sp_ctx["pad_tok"]
            ag_buf: torch.Tensor = sp_ctx["ag_buf"]
            rs_buf: torch.Tensor = sp_ctx["rs_buf"]
            pad_zero: Optional[torch.Tensor] = sp_ctx["pad_zero"]
            x_ping: torch.Tensor = sp_ctx["x_ping"]
            x_pong: torch.Tensor = sp_ctx["x_pong"]
            in_buf: torch.Tensor = sp_ctx["in_buf"]

            _, _, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod_cur

            # 1. AllGather precomputed attn_in_local -> Attention -> ReduceScatter
            dist.all_gather_into_tensor(ag_buf, attn_in_local, group=tp_group)
            attn_in_full = ag_buf[:S_real].unsqueeze(0)
            proj_full = attn._compute_no_comm(attn_in_full, rotary_emb, qkv_bufs=sp_ctx.get("qkv_bufs")).squeeze(0)
            proj_pad = torch.cat([proj_full, pad_zero], dim=0) if pad_tok else proj_full
            dist.reduce_scatter_tensor(rs_buf, proj_pad, group=tp_group)

            # 2. Fused Exact-FP32 Post-Attn Residual + Pre-FFN AdaLN in ONE Triton UB pass (0.42 ms!)
            x_dst = x_pong if x_local is x_ping else x_ping
            x_local, ffn_in_local = triton_fused_post_res_and_adaln(
                x_local,
                rs_buf,
                blk.norm_post_attn.weight,
                gate_msa,
                blk.norm2.weight,
                scale_mlp,
                shift_mlp,
                eps=blk.norm_post_attn._eps,
                sub2=None,
                x_out=x_dst,
                next_in=in_buf,
            )

            # 3. Overlapped AllGather(ffn_in) + Local SP-Router -> Packed 1-Collective Router AG -> MoE -> Overlapped RS + Fused NZ SharedExperts
            if has_sparse_moe:
                work_ag = dist.all_gather_into_tensor(ag_buf, ffn_in_local, group=tp_group, async_op=True)
                top_idx_loc, top_sc_loc = _run_router_fast(
                    ffn_in_local,
                    blk.ffn.router,
                    blk.ffn._ascend_use_npu_router,
                    blk.ffn._ascend_renorm_val,
                )
                pack_loc = torch.cat([top_idx_loc.to(torch.int16), top_sc_loc.view(torch.int16)], dim=-1).contiguous()
                work_ag.wait()
                pack_full_pad: torch.Tensor = sp_ctx["rpack_buf"]
                dist.all_gather_into_tensor(pack_full_pad, pack_loc, group=tp_group)
                top_k = top_idx_loc.shape[1]
                idx_full = pack_full_pad[:S_real, :top_k].to(torch.int32)
                sc_full = pack_full_pad[:S_real, top_k:].view(torch.bfloat16).contiguous()

                routed_full = _run_grouped_experts_only(
                    ag_buf[:S_real],
                    idx_full,
                    sc_full,
                    blk.ffn,
                    blk.ffn._ascend_split_item,
                )
                routed_pad = torch.cat([routed_full, pad_zero], dim=0) if pad_tok else routed_full
                work_rs = dist.reduce_scatter_tensor(rs_buf, routed_pad, group=tp_group, async_op=True)
                sh_local = blk.ffn.shared_experts(ffn_in_local) if blk.ffn.shared_experts is not None else None
                work_rs.wait()
                sub1, sub2 = rs_buf, sh_local
            else:
                sub1 = blk.ffn(ffn_in_local.unsqueeze(0)).squeeze(0)
                sub2 = None

            # 4. Cross-layer Fused Exact-FP32 (routed + shared -> Post-FFN Res) + Next Layer's Pre-Attn AdaLN (0.47 ms!)
            x_dst2 = x_pong if x_local is x_ping else x_ping
            if next_blk is not None and mod_next is not None:
                n_shift_msa, n_scale_msa = mod_next[0], mod_next[1]
                x_local, next_attn_in = triton_fused_post_res_and_adaln(
                    x_local,
                    sub1,
                    blk.norm_post_ffn.weight,
                    gate_mlp,
                    next_blk.norm1.weight,
                    n_scale_msa,
                    n_shift_msa,
                    eps=blk.norm_post_ffn._eps,
                    sub2=sub2,
                    x_out=x_dst2,
                    next_in=in_buf,
                )
                return x_local, next_attn_in

            x_local = triton_fused_post_res(
                x_local,
                sub1,
                blk.norm_post_ffn.weight,
                gate_mlp,
                eps=blk.norm_post_ffn._eps,
                sub2=sub2,
                out=x_dst2,
            )
            return x_local, None

        # Wave-6 Zero-Leak Zero-Copy SP2 Block (B=1, world_size=2, Triton-Ascend, NPUGraph-ready):
        #   - Pure HCCL AG/RS collectives (zero P2P buffer bloat!)
        #   - Direct S_pad routed MoE (zero 200 MB pad_cat!) + overlapped RS + fused NZ SharedExperts
        #   - Half-width out_pad_2d (100 MB instead of 200 MB) + vectorized 48-layer scale_shift_table
        def _block_fwd_sp2_triton_w6(
            x_local: torch.Tensor,
            attn_in_local: torch.Tensor,
            sh_a: torch.Tensor,
            sc_a: torch.Tensor,
            gt_a: torch.Tensor,
            sh_m: torch.Tensor,
            sc_m: torch.Tensor,
            gt_m: torch.Tensor,
            next_blk: Optional[nn.Module],
            n_sh_a: Optional[torch.Tensor],
            n_sc_a: Optional[torch.Tensor],
            cos_bnsd: torch.Tensor,
            sin_bnsd: torch.Tensor,
            sp_ctx: dict[str, Any],
        ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
            S_real: int = sp_ctx["S_real"]
            S_pad: int = sp_ctx["S_pad"]
            S_local: int = sp_ctx["S_local"]
            pad_tok: int = sp_ctx["pad_tok"]
            ag_buf: torch.Tensor = sp_ctx["ag_buf"]
            rs_buf: torch.Tensor = sp_ctx["rs_buf"]
            x_ping: torch.Tensor = sp_ctx["x_ping"]
            x_pong: torch.Tensor = sp_ctx["x_pong"]
            in_buf: torch.Tensor = sp_ctx["in_buf"]
            _prof = sp_ctx.get("_prof")
            if _prof is not None:
                _evs = [torch.npu.Event(enable_timing=True) for _ in range(9)]
                _evs[0].record()
            else:
                _evs = None

            # 1. Attention: Wave 10/8 (zero-copy Half-Split Fused RoPE + MindIE-SD aclnnLaserAttention + 50MB P2P OutProj)
            #    or Wave 7 (async AG||QKV_loc + S128 fa1 + exact algebraic LSE de-pad)
            #    or Wave 6 fallback
            attn_sub1: torch.Tensor
            attn_sub2: Optional[torch.Tensor] = None
            attn_peer_recv: Optional[torch.Tensor] = None
            # [V30_COMM_PIPELINE_PRE_INIT]
            _v30_post1_done: bool = False
            use_halfrope = bool(
                attn._ascend_half_split_rope
                and sp_ctx.get("q_fa") is not None
                and sp_ctx.get("cos_half_fa") is not None
            )
            use_p2p_out = bool(
                self.enable_w10_p2p_out
                and attn._ascend_w_out_peer is not None
                and sp_ctx.get("peer_out_recv") is not None
            )
            _ring_ctx = sp_ctx.get("ring_ctx")
            if self.enable_v17_ring_sp2 and _ring_ctx is not None and self._t13_ring_op is not None and use_halfrope:
                _p0_fn, _p1_fn = sp_ctx["ring_fa_fns"]
                x_dst = x_pong if x_local is x_ping else x_ping
                router_f32_buf = sp_ctx.get("router_f32") if has_sparse_moe and self.enable_v15_post1_router_f32 else None
                _pre_ready = bool(sp_ctx.pop("_ring_qkv_ready", False))
                x_local, ffn_in_local = run_ring_sp2_attention_and_post1(
                    x_local=x_local,
                    attn_in_local=attn_in_local,
                    attn=attn,
                    norm_post_attn_w=blk.norm_post_attn.weight,
                    gt_a=gt_a,
                    norm2_w=blk.norm2.weight,
                    sc_m=sc_m,
                    sh_m=sh_m,
                    post_eps=blk.norm_post_attn._eps,
                    x_dst=x_dst,
                    in_buf=in_buf,
                    router_f32_buf=router_f32_buf,
                    ring_ctx=_ring_ctx,
                    halfrope_fn=triton_fused_qkv_qknorm_halfrope_offset_pad_fp32,
                    post1_fn=triton_fused_post_res_and_adaln,
                    pass0_fa_fn=_p0_fn,
                    pass1_fa_fn=_p1_fn,
                    tp_group=tp_group,
                    p2p_mode=self.ring_p2p_mode,
                    comm_stream=self._s_ring_comm,
                    score_qk_factor=128.0 ** (-0.25),
                    v_inv_scale=1.0 / float(sp_ctx["laser_in_scale"]),
                    out_post1_stripes=self.ring_out_post1_stripes,
                    precomputed_qkv_ready=_pre_ready,
                    prof_evs=_evs,
                    aux_stream=self._s_aux,
                )
                _ring_handled_attn = True
            else:
                _ring_handled_attn = False
            _v92_post = getattr(self, "_v92_post_pull", None)
            _v92_frame = None
            if (not _ring_handled_attn) and sp_ctx["use_w8_laser"]:
                S_fa: int = sp_ctx["S_fa"]
                pre_tokens: int = sp_ctx["laser_pre_tokens"]
                in_sc: float = sp_ctx["laser_in_scale"]
                inv_sc: float = sp_ctx["laser_inv_scale"]
                v_fa: torch.Tensor = sp_ctx["v_fa"]
                out2d_pad: torch.Tensor = sp_ctx["out2d_pad"]

                if use_halfrope:
                    from .fa_scale import resolve_fa_scale_bundle
                    fa = resolve_fa_scale_bundle(
                        head_dim=head_dim, num_heads=num_heads, in_sc=in_sc,
                        requested_qk_mode=self._t9_qk_mode, bf16_v=self._t10_bf16,
                        v15_laser_ok=(self.v15_laser_ok and int(S_fa) <= 53248),
                        v15_laser_op_present=self._v15_laser_op is not None,
                        v15_laser_out_2d=self.v15_laser_out_2d, use_p2p_out=use_p2p_out,
                        enable_split_p2p_out=self.enable_w14_split_p2p_out,
                        has_laser_ws=sp_ctx.get("laser_ws") is not None,
                        has_out2d_full=sp_ctx.get("out2d_full") is not None,
                        has_o_la_buf=sp_ctx.get("o_la_buf") is not None,
                        enable_laser_h2=self.enable_w18_laser_h2,
                        s_fa=S_fa)
                    if v_fa.dtype != fa.v_dtype:
                        v_fa = sp_ctx["v_fa"] = (v_fa.view(fa.v_dtype) if v_fa.element_size() == 2 and fa.v_dtype in (torch.float16, torch.bfloat16) else torch.empty_like(v_fa, dtype=fa.v_dtype))
                    inv_sc, qk_factor = fa.v_inv_scale, fa.qk_factor
                    q_fa: torch.Tensor = sp_ctx["q_fa"]
                    k_fa: torch.Tensor = sp_ctx["k_fa"]
                    cos_h_fa: torch.Tensor = sp_ctx["cos_half_fa"]
                    sin_h_fa: torch.Tensor = sp_ctx["sin_half_fa"]
                    _v102_cnt = getattr(self, "_v102_call_cnt", 0)
                    if S_real > 40000:
                        self._v102_call_cnt = _v102_cnt + 1
                    _v102_sf = (
                        os.environ.get("V102_V_SHIFT_FILE", "").strip()
                        if os.environ.get("LINGBOT_ALLOW_DYNAMIC_SHIFT_FILE", "0") == "1"
                        else ""
                    )
                    if _v102_sf and S_real > 40000 and (_v102_cnt % 48) == 0 and getattr(self, "_v102_laser_affine_op", None) is not None:
                        try:
                            _new_vsh = float(open(_v102_sf).read().strip())
                        except Exception:
                            _new_vsh = 0.0
                        if _new_vsh != getattr(self, "_v102_v_shift", 0.0) or (_v102_cnt % 384) == 0:
                            self._v102_v_shift = _new_vsh
                            if self.rank == 0:
                                _worker_trace(f"V102_STEP_VSHIFT call={_v102_cnt} v_shift={self._v102_v_shift}")
                    # === V18_CATLASS_QKV_HOOK ===
                    _v18_qkv = getattr(self, '_v18_qkv', None)
                    _qkv_supports_ext = bool(
                        _v18_qkv is not None
                        and (getattr(_v18_qkv, '_supports_v93_and_shift', False) or hasattr(_v18_qkv, 'k_shift'))
                    )
                    # P0-B1: Zero half-transform guarantee — shift ONLY when BOTH affine FA AND compatible #65-QKV active!
                    _v102_v_shift = (
                        float(getattr(self, "_v102_v_shift", 0.0) or 0.0)
                        if (
                            _qkv_supports_ext
                            and fa.backend in ("v15_direct_2d", "v15_bnsd")
                            and fa.v_dtype == torch.float16
                            and getattr(self, "_v102_laser_affine_op", None) is not None
                        )
                        else 0.0
                    )
                    _v108_bt_op = getattr(self, "_v108_laser_bt_op", None)
                    _v108_q_shift = (
                        float(getattr(self, "_v108_q_shift", 0.0) or 0.0)
                        if (
                            getattr(self, "_v108_qkv_active", False)
                            and fa.backend in ("v15_direct_2d", "v15_bnsd")
                            and fa.v_dtype == torch.float16
                            and _v108_bt_op is not None
                        )
                        else 0.0
                    )
                    _v105_k_eff = (
                        float(getattr(self, "_v105_k_shift", 0.0) or 0.0)
                        if (fa.backend in ("v15_direct_2d", "v15_bnsd") and _v102_v_shift != 0.0)
                        else 0.0
                    )
                    _beta_fa = None
                    # [V28_P0_6B_BETA_CONST_ALIGN] Gate beta_const strictly on active v15 BT backend
                    _v140_bc = (
                        float(getattr(_v18_qkv, "beta_const", 0.0) or 0.0)
                        if (
                            _v18_qkv is not None
                            and fa.backend in ("v15_direct_2d", "v15_bnsd")
                            and fa.v_dtype == torch.float16
                            and _v108_bt_op is not None
                        )
                        else 0.0
                    )
                    if _v108_q_shift != 0.0 or _v140_bc != 0.0:
                        _arena_b = getattr(self, "_l2_arena", None)
                        if (
                            getattr(self, "enable_l2_arena", False)
                            and _arena_b is not None
                            and getattr(_arena_b, "arena_beta", None) is not None
                            and int(S_fa) <= int(_arena_b.s_max)
                        ):
                            _beta_fa = _arena_b.view_beta(int(S_fa), num_heads)
                        else:
                            _beta_fa = sp_ctx.get("beta_fa")
                            if _beta_fa is None or int(_beta_fa.shape[2]) != int(S_fa):
                                _beta_fa = torch.zeros((1, num_heads, S_fa), device=self.device, dtype=torch.float32)
                                sp_ctx["beta_fa"] = _beta_fa
                    _v154_ep_cur = sp_ctx.pop("_v154_early_p2p", None)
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
                                beta_const=_v140_bc,
                                beta_fa=_beta_fa,
                                early_p2p=_v154_ep_cur,
                            )
                        elif _qkv_supports_ext:
                            if _v154_ep_cur is not None:
                                from .v154_rpp_early_p2p import drain_early_p2p_state as _v154_drain
                                _v154_drain(_v154_ep_cur)
                            _v18_qkv.run_attn_pre_tp2(
                                attn=attn, attn_in_local=attn_in_local, ag_buf=ag_buf,
                                cos_h_fa=cos_h_fa, sin_h_fa=sin_h_fa,
                                q_fa=q_fa, k_fa=k_fa, v_fa=v_fa,
                                rank=self.rank, S_local=S_local, S_real=S_real, S_fa=S_fa,
                                inv_sc=inv_sc, qk_factor=qk_factor, tp_group=tp_group,
                                v_shift=_v102_v_shift,
                                k_shift=_v105_k_eff,
                                v93_qkv_ctx=(getattr(self, '_v93_qkv_pull', None) if _v93_f_cur is not None else None),
                                v93_frame=_v93_f_cur,
                                v93_peer_rx=(sp_ctx.get('_v93_qkv_peer_rx') if _v93_f_cur is not None else None),
                            )
                        else:
                            if _v154_ep_cur is not None:
                                from .v154_rpp_early_p2p import drain_early_p2p_state as _v154_drain
                                _v154_drain(_v154_ep_cur)
                            # P0-03: Legacy QKV fallback — NEVER pass v_shift / v93_* kwargs (prevents TypeError)!
                            _v18_qkv.run_attn_pre_tp2(
                                attn=attn, attn_in_local=attn_in_local, ag_buf=ag_buf,
                                cos_h_fa=cos_h_fa, sin_h_fa=sin_h_fa,
                                q_fa=q_fa, k_fa=k_fa, v_fa=v_fa,
                                rank=self.rank, S_local=S_local, S_real=S_real, S_fa=S_fa,
                                inv_sc=inv_sc, qk_factor=qk_factor, tp_group=tp_group,
                            )
                    else:
                        if self.enable_w10_ag_qkv_overlap:
                            loc_len = S_local if self.rank == 0 else (S_real - S_local)
                            loc_off = 0 if self.rank == 0 else S_local
                            peer_len = (S_real - S_local) if self.rank == 0 else S_local
                            peer_off = S_local if self.rank == 0 else 0
                            work_ag_a = dist.all_gather_into_tensor(ag_buf, attn_in_local, group=tp_group, async_op=True)
                            qkv_loc = F.linear(attn_in_local[:loc_len].unsqueeze(0), attn._ascend_w_qkv)
                            if self.enable_w11_attn_2stream and self._s_aux is not None:
                                s_aux_a = self._s_aux
                                ev_q0 = torch.npu.Event()
                                ev_q0.record()
                                with torch.npu.stream(s_aux_a):
                                    s_aux_a.wait_event(ev_q0)
                                    triton_fused_qkv_qknorm_halfrope_offset_pad_fp32(
                                        qkv_loc, attn.norm_q.weight, attn.norm_k.weight, cos_h_fa, sin_h_fa,
                                        q_fa, k_fa, v_fa, num_heads=num_heads, head_dim=head_dim,
                                        s_offset=loc_off, zero_tail_end=S_fa if (loc_off + loc_len == S_real) else 0,
                                        eps=attn._norm_eps, inv_scale=inv_sc, qk_factor=qk_factor,
                                    )
                                qkv_loc.record_stream(s_aux_a)
                                work_ag_a.wait()
                                if self.enable_w14_attn_split_pre and peer_len >= 512:
                                    if self._v4_peer == "tail_wave":
                                        edges = peer_edges_tail_wave(
                                            peer_len,
                                            tail_pad=(S_fa - S_real) if (peer_off + peer_len == S_real) else 0,
                                            aiv_cores=self._v16_aiv_cores,
                                            middle=self._v16_tail_wave_mid,
                                            block_s=self._v16_halfrope_block_s,
                                        )
                                    else:
                                        edges = peer_edges(peer_len, self._v4_peer)
                                    for lo, hi in zip(edges, edges[1:]):
                                        start, stop = peer_off + lo, peer_off + hi
                                        part = F.linear(ag_buf[start:stop].unsqueeze(0), attn._ascend_w_qkv)
                                        if hi < peer_len:
                                            ready = torch.npu.Event()
                                            ready.record()
                                            with torch.npu.stream(s_aux_a):
                                                s_aux_a.wait_event(ready)
                                                triton_fused_qkv_qknorm_halfrope_offset_pad_fp32(
                                                    part, attn.norm_q.weight, attn.norm_k.weight, cos_h_fa, sin_h_fa,
                                                    q_fa, k_fa, v_fa, num_heads=num_heads, head_dim=head_dim,
                                                    s_offset=start, zero_tail_end=0,
                                                    eps=attn._norm_eps, inv_scale=inv_sc, qk_factor=qk_factor,
                                                )
                                            part.record_stream(s_aux_a)
                                        else:
                                            triton_fused_qkv_qknorm_halfrope_offset_pad_fp32(
                                                part, attn.norm_q.weight, attn.norm_k.weight, cos_h_fa, sin_h_fa,
                                                q_fa, k_fa, v_fa, num_heads=num_heads, head_dim=head_dim,
                                                s_offset=start, zero_tail_end=S_fa if stop == S_real else 0,
                                                eps=attn._norm_eps, inv_scale=inv_sc, qk_factor=qk_factor,
                                            )
                                        del part
                                    torch.npu.current_stream().wait_stream(s_aux_a)
                                    del qkv_loc
                                else:
                                    qkv_peer = F.linear(ag_buf[peer_off : peer_off + peer_len].unsqueeze(0), attn._ascend_w_qkv)
                                    triton_fused_qkv_qknorm_halfrope_offset_pad_fp32(
                                        qkv_peer, attn.norm_q.weight, attn.norm_k.weight, cos_h_fa, sin_h_fa,
                                        q_fa, k_fa, v_fa, num_heads=num_heads, head_dim=head_dim,
                                        s_offset=peer_off, zero_tail_end=S_fa if (peer_off + peer_len == S_real) else 0,
                                        eps=attn._norm_eps, inv_scale=inv_sc, qk_factor=qk_factor,
                                    )
                                    torch.npu.current_stream().wait_stream(s_aux_a)
                                    del qkv_loc, qkv_peer
                            else:
                                triton_fused_qkv_qknorm_halfrope_offset_pad_fp32(
                                    qkv_loc, attn.norm_q.weight, attn.norm_k.weight, cos_h_fa, sin_h_fa,
                                    q_fa, k_fa, v_fa, num_heads=num_heads, head_dim=head_dim,
                                    s_offset=loc_off, zero_tail_end=S_fa if (loc_off + loc_len == S_real) else 0,
                                    eps=attn._norm_eps, inv_scale=inv_sc, qk_factor=qk_factor,
                                )
                                del qkv_loc
                                work_ag_a.wait()
                                qkv_peer = F.linear(ag_buf[peer_off : peer_off + peer_len].unsqueeze(0), attn._ascend_w_qkv)
                                triton_fused_qkv_qknorm_halfrope_offset_pad_fp32(
                                    qkv_peer, attn.norm_q.weight, attn.norm_k.weight, cos_h_fa, sin_h_fa,
                                    q_fa, k_fa, v_fa, num_heads=num_heads, head_dim=head_dim,
                                    s_offset=peer_off, zero_tail_end=S_fa if (peer_off + peer_len == S_real) else 0,
                                    eps=attn._norm_eps, inv_scale=inv_sc, qk_factor=qk_factor,
                                )
                                del qkv_peer
                        else:
                            dist.all_gather_into_tensor(ag_buf, attn_in_local, group=tp_group)
                            qkv_all = F.linear(ag_buf[:S_real].unsqueeze(0), attn._ascend_w_qkv)
                            triton_fused_qkv_qknorm_halfrope_offset_pad_fp32(
                                qkv_all, attn.norm_q.weight, attn.norm_k.weight, cos_h_fa, sin_h_fa,
                                q_fa, k_fa, v_fa, num_heads=num_heads, head_dim=head_dim,
                                s_offset=0, zero_tail_end=S_fa, eps=attn._norm_eps, inv_scale=inv_sc, qk_factor=qk_factor,
                            )
                            del qkv_all
                    if _evs is not None:
                        _evs[1].record()
                    direct_2d_v15 = fa.direct_2d
                    if fa.backend in ("v15_direct_2d","v15_bnsd"):
                        if (
                            _v92_post is not None
                            and fa.direct_2d
                            and use_p2p_out
                            and self.enable_w14_split_p2p_out
                            and getattr(self, "_v30_attn_post_chunks", 1) < 2
                            and int(S_fa) <= 53248
                            and (int(S_fa) * 2048) <= int(getattr(_v92_post, "slot_bytes", 0))
                        ):
                            _v92_frame, target = _v92_post.acquire_fa_output_slot(S_fa)
                            out2d_pad = target[:S_pad]
                        else:
                            target = sp_ctx["out2d_full"] if fa.direct_2d else sp_ctx["o_la_buf"]
                        if os.environ.get("V97_DUMP_QKV_STATS", "0") == "1" and self.rank == 0 and S_real > 40000 and _v102_cnt < 384:
                            _st_s, _st_l = _v102_cnt // 48, _v102_cnt % 48
                            if _st_s in (0, 4) and _st_l in (0, 11, 23, 35, 47):
                                def _st(t):
                                    x = t[0, :, :S_real, :].float(); ax = x.abs()
                                    return f"mean={x.mean().item():+.4f} std={x.std().item():.4f} rms={(x*x).mean().sqrt().item():.4f} p99={torch.quantile(ax.reshape(-1)[::37], 0.99).item():.4f} max={ax.max().item():.4f}"
                                _worker_trace(f"V97_QKV_STATS step={_st_s} L={_st_l:02d} | Q({_st(q_fa)}) | K({_st(k_fa)}) | V_scaled({_st(v_fa)})")
                        _v102_aff = getattr(self, "_v102_laser_affine_op", None)
                        if (_v108_q_shift != 0.0 or _v140_bc != 0.0) and _beta_fa is not None and _v108_bt_op is not None:
                            _v108_bt_op(q_fa, k_fa, v_fa, target, sp_ctx["laser_ws"],
                                        S_fa-S_real, fa.score_scale, fa.out_scale, fa.direct_2d, _v102_v_shift, _beta_fa)
                        elif _v102_v_shift != 0.0 and _v102_aff is not None:
                            _v102_aff(q_fa, k_fa, v_fa, target, sp_ctx["laser_ws"],
                                      S_fa-S_real, fa.score_scale, fa.out_scale, fa.direct_2d, _v102_v_shift)
                        else:
                            self._v15_laser_op(q_fa, k_fa, v_fa, target, sp_ctx["laser_ws"],
                                               S_fa-S_real, fa.score_scale, fa.out_scale, fa.direct_2d)
                        # Both custom layouts have already applied out_scale.
                        in_sc = 1.0
                        o_la = None if fa.direct_2d else target
                        if fa.direct_2d and _v92_frame is None and S_pad > S_real:
                            out2d_pad[S_real:S_pad].zero_()
                    elif fa.backend == "mindiesd_h2":
                        _, o_la0 = self._mindiesd_laser_op(
                            q_fa[:, :4], k_fa[:, :4], v_fa[:, :4], None, None, None,
                            fa.score_scale, 4, "BNSD", 1.0, pre_tokens, 1, True)
                        _, o_la1 = self._mindiesd_laser_op(
                            q_fa[:, 4:], k_fa[:, 4:], v_fa[:, 4:], None, None, None,
                            fa.score_scale, 4, "BNSD", 1.0, pre_tokens, 1, True)
                        o_la = torch.cat([o_la0, o_la1], dim=1)
                        del o_la0, o_la1
                    else:
                        _, o_la = self._mindiesd_laser_op(
                            q_fa,k_fa,v_fa,None,None,None,fa.score_scale,num_heads,"BNSD",
                            1.0,pre_tokens,1,True)
                    if _evs is not None:
                        _evs[2].record()
                else:
                    direct_2d_v15 = False
                    qk_fa: torch.Tensor = sp_ctx["qk_fa"]
                    cos_fa: torch.Tensor = sp_ctx["cos_fa"]
                    sin_fa: torch.Tensor = sp_ctx["sin_fa"]
                    dist.all_gather_into_tensor(ag_buf, attn_in_local, group=tp_group)
                    qkv_all = F.linear(ag_buf[:S_real].unsqueeze(0), attn._ascend_w_qkv)
                    triton_fused_qkv_bnsd_qknorm_packed_offset_pad_fp32(
                        qkv_all, attn.norm_q.weight, attn.norm_k.weight, qk_fa, v_fa,
                        num_heads=num_heads, head_dim=head_dim, s_offset=0, zero_tail_end=S_fa,
                        eps=attn._norm_eps, inv_scale=inv_sc,
                    )
                    del qkv_all
                    qk_r = torch_npu.npu_rotary_mul(qk_fa, cos_fa, sin_fa, "interleave")
                    _, o_la = self._mindiesd_laser_op(
                        qk_r[:, :num_heads], qk_r[:, num_heads:], v_fa, None, None, None,
                        scale * (in_sc * in_sc), num_heads, "BNSD", 1.0, pre_tokens, 1, True,
                    )
                    del qk_r
                # [V30_COMM_PIPELINE_ATTN_POST]
                _v30_outp_ctx = getattr(self, "_v18_outp", None)
                if (
                    use_p2p_out
                    and self.enable_w14_split_p2p_out
                    and direct_2d_v15
                    and self._s_aux is not None
                    and _v30_outp_ctx is not None
                    and getattr(self, "_v30_attn_post_chunks", 1) >= 2
                    and S_local >= 256
                ):
                    from .v30_comm_pipeline import parse_ratios as _v30_parse_ratios, run_pipelined_attn_post_outp as _v30_run_attn_post
                    _v30_my_s = slice(0, S_local) if self.rank == 0 else slice(S_local, S_pad)
                    _v30_pe_s = slice(S_local, S_pad) if self.rank == 0 else slice(0, S_local)
                    _v30_x_dst = x_pong if x_local is x_ping else x_ping
                    _v30_rtr_f32 = sp_ctx.get("router_f32") if has_sparse_moe and self.enable_v15_post1_router_f32 else None
                    if _v30_rtr_f32 is not None and getattr(self, "_v30_elide_dead_router_f32", True):
                        _v30_m = getattr(self, "_v18_moe", None)
                        if _v30_m is not None and str(getattr(_v30_m, "router_mode", "")).startswith("v20_"):
                            _v30_rtr_f32 = None
                    router_f32_buf = _v30_rtr_f32
                    sp_ctx["router_f32_valid"] = (_v30_rtr_f32 is not None)
                    _v30_ol = getattr(self, "_v24_outproj_local", None)
                    _v30_ol_w = getattr(attn, "_ascend_w_out_my_t_nz", None)
                    _v30_ol_b = getattr(attn, "_ascend_b_out_f32", None)
                    _v30_comm = self._v30_attn_post_comm
                    if _v30_comm == "auto":
                        _v30_comm = self._p2p_out_mode
                    x_local, ffn_in_local = _v30_run_attn_post(
                        my_src=out2d_pad[_v30_my_s],
                        pe_src=out2d_pad[_v30_pe_s],
                        peer_recv=sp_ctx["peer_out_recv"],
                        outproj_local_fn=(
                            (lambda _s: _v30_ol.run(_s, _v30_ol_w, _v30_ol_b))
                            if (_v30_ol is not None and _v30_ol_w is not None)
                            else (lambda _s: F.linear(_s, attn.to_out.weight, attn._ascend_b_out_full))
                        ),
                        outp_ctx=_v30_outp_ctx,
                        w_out_peer_t_nz=attn._ascend_w_out_peer_t_nz,
                        x_local=x_local,
                        norm_post_attn_w=blk.norm_post_attn.weight,
                        gt_a=gt_a,
                        norm2_w=blk.norm2.weight,
                        sc_m=sc_m,
                        sh_m=sh_m,
                        eps=blk.norm_post_attn._eps,
                        x_dst=_v30_x_dst,
                        in_buf=in_buf,
                        router_f32_buf=_v30_rtr_f32,
                        rank=self.rank,
                        tp_group=tp_group,
                        chunks=self._v30_attn_post_chunks,
                        mode=self._v30_attn_post_mode,
                        comm_mode=_v30_comm,
                        ratios=_v30_parse_ratios(self._v30_attn_post_ratios_raw, self._v30_attn_post_chunks),
                        peer_rank=self._p2p_peer_rank,
                        prof_evs=_evs,
                    )
                    _v30_post1_done = True
                elif _v92_frame is not None and _v92_post is not None:
                    peer_recv: torch.Tensor = sp_ctx["peer_out_recv"]
                    attn_sub1, attn_peer_recv = _v92_post.exchange_and_local_outproj(
                        frame=_v92_frame,
                        s_real=S_real,
                        s_fa=S_fa,
                        peer_recv=peer_recv,
                        local_outproj_fn=(
                            (lambda _s: self._v24_outproj_local.run(_s, attn._ascend_w_out_my_t_nz, attn._ascend_b_out_f32))
                            if (self._v24_outproj_local is not None and getattr(attn, "_ascend_w_out_my_t_nz", None) is not None)
                            else (lambda _s: F.linear(_s, attn.to_out.weight, attn._ascend_b_out_full))
                        ),
                    )
                elif use_p2p_out and self.enable_w14_split_p2p_out:
                    peer = self._p2p_peer_rank
                    my_s = slice(0, S_local) if self.rank == 0 else slice(S_local, S_pad)
                    pe_s = slice(S_local, S_pad) if self.rank == 0 else slice(0, S_local)
                    my_start = 0 if self.rank == 0 else S_local
                    pe_start = S_local if self.rank == 0 else 0
                    peer_recv: torch.Tensor = sp_ctx["peer_out_recv"]
                    # Wave 14 Split-P2P AttnPost: transpose peer half first, overlap P2P with my half transpose + OutProj!
                    if not direct_2d_v15:
                        triton_bnsd_scale_slice_to_2d(
                            o_la, out2d_pad[pe_s], pe_start, S_local, S_real, S_fa, in_sc, num_heads=num_heads, head_dim=head_dim
                        )
                    if self._p2p_out_mode == "a2a":
                        splits_out = [0, S_local] if self.rank == 0 else [S_local, 0]
                        work_out = dist.all_to_all_single(
                            peer_recv,
                            out2d_pad[pe_s],
                            output_split_sizes=splits_out,
                            input_split_sizes=splits_out,
                            group=tp_group,
                            async_op=True,
                        )
                        if not direct_2d_v15:
                            triton_bnsd_scale_slice_to_2d(
                                o_la, out2d_pad[my_s], my_start, S_local, S_real, S_fa, in_sc, num_heads=num_heads, head_dim=head_dim
                            )
                            if o_la is not sp_ctx.get("o_la_buf"):
                                del o_la
                        attn_sub1 = (self._v24_outproj_local.run(out2d_pad[my_s], attn._ascend_w_out_my_t_nz, attn._ascend_b_out_f32) if (self._v24_outproj_local is not None and getattr(attn, '_ascend_w_out_my_t_nz', None) is not None) else F.linear(out2d_pad[my_s], attn.to_out.weight, attn._ascend_b_out_full))  # [V24_OUTPROJ_LOCAL_CALL]
                        work_out.wait()
                    else:
                        reqs_out = dist.batch_isend_irecv(
                            [
                                dist.P2POp(dist.isend, out2d_pad[pe_s], peer, group=tp_group),
                                dist.P2POp(dist.irecv, peer_recv, peer, group=tp_group),
                            ]
                        )
                        if not direct_2d_v15:
                            triton_bnsd_scale_slice_to_2d(
                                o_la, out2d_pad[my_s], my_start, S_local, S_real, S_fa, in_sc, num_heads=num_heads, head_dim=head_dim
                            )
                            if o_la is not sp_ctx.get("o_la_buf"):
                                del o_la
                        attn_sub1 = (self._v24_outproj_local.run(out2d_pad[my_s], attn._ascend_w_out_my_t_nz, attn._ascend_b_out_f32) if (self._v24_outproj_local is not None and getattr(attn, '_ascend_w_out_my_t_nz', None) is not None) else F.linear(out2d_pad[my_s], attn.to_out.weight, attn._ascend_b_out_full))  # [V24_OUTPROJ_LOCAL_CALL]
                        for r_o in reqs_out:
                            r_o.wait()
                    if self.v16_out_post1_stripes > 1 and self._s_aux is not None:
                        attn_peer_recv = peer_recv
                    else:
                        attn_sub2 = F.linear(peer_recv, attn._ascend_w_out_peer)
                else:
                    triton_bnsd_scale_to_2d(
                        o_la, out2d_pad, S_real, S_fa, S_pad, in_sc, num_heads=num_heads, head_dim=head_dim
                    )
                    if o_la is not sp_ctx.get("o_la_buf"):
                        del o_la
                    if use_p2p_out:
                        peer = self._p2p_peer_rank
                        my_s = slice(0, S_local) if self.rank == 0 else slice(S_local, S_pad)
                        pe_s = slice(S_local, S_pad) if self.rank == 0 else slice(0, S_local)
                        peer_recv = sp_ctx["peer_out_recv"]
                        if self._p2p_out_mode == "a2a":
                            splits_out = [0, S_local] if self.rank == 0 else [S_local, 0]
                            work_out = dist.all_to_all_single(
                                peer_recv,
                                out2d_pad[pe_s],
                                output_split_sizes=splits_out,
                                input_split_sizes=splits_out,
                                group=tp_group,
                                async_op=True,
                            )
                            attn_sub1 = (self._v24_outproj_local.run(out2d_pad[my_s], attn._ascend_w_out_my_t_nz, attn._ascend_b_out_f32) if (self._v24_outproj_local is not None and getattr(attn, '_ascend_w_out_my_t_nz', None) is not None) else F.linear(out2d_pad[my_s], attn.to_out.weight, attn._ascend_b_out_full))  # [V24_OUTPROJ_LOCAL_CALL]
                            work_out.wait()
                        else:
                            reqs_out = dist.batch_isend_irecv(
                                [
                                    dist.P2POp(dist.isend, out2d_pad[pe_s], peer, group=tp_group),
                                    dist.P2POp(dist.irecv, peer_recv, peer, group=tp_group),
                                ]
                            )
                            attn_sub1 = (self._v24_outproj_local.run(out2d_pad[my_s], attn._ascend_w_out_my_t_nz, attn._ascend_b_out_f32) if (self._v24_outproj_local is not None and getattr(attn, '_ascend_w_out_my_t_nz', None) is not None) else F.linear(out2d_pad[my_s], attn.to_out.weight, attn._ascend_b_out_full))  # [V24_OUTPROJ_LOCAL_CALL]
                            for r_o in reqs_out:
                                r_o.wait()
                        if self.v16_out_post1_stripes > 1 and self._s_aux is not None:
                            attn_peer_recv = peer_recv
                        else:
                            attn_sub2 = F.linear(peer_recv, attn._ascend_w_out_peer)
                    else:
                        proj_pad = F.linear(out2d_pad, attn.to_out.weight, attn.to_out.bias if self.rank == 0 else None)
                        dist.reduce_scatter_tensor(rs_buf, proj_pad, group=tp_group)
                        del proj_pad
                        attn_sub1 = rs_buf
            elif (not _ring_handled_attn) and sp_ctx["use_w7_fa"]:
                S_fa: int = sp_ctx["S_fa"]
                r_pad: int = sp_ctx["r_pad"]
                v_fa: torch.Tensor = sp_ctx["v_fa"]
                out2d_pad: torch.Tensor = sp_ctx["out2d_pad"]

                loc_len = S_local if self.rank == 0 else (S_real - S_local)
                loc_off = 0 if self.rank == 0 else S_local
                peer_len = (S_real - S_local) if self.rank == 0 else S_local
                peer_off = S_local if self.rank == 0 else 0

                if use_halfrope:
                    q_fa = sp_ctx["q_fa"]
                    k_fa = sp_ctx["k_fa"]
                    cos_h_fa = sp_ctx["cos_half_fa"]
                    sin_h_fa = sp_ctx["sin_half_fa"]
                    work_ag_a = dist.all_gather_into_tensor(ag_buf, attn_in_local, group=tp_group, async_op=True)
                    qkv_loc = F.linear(attn_in_local[:loc_len].unsqueeze(0), attn._ascend_w_qkv)
                    triton_fused_qkv_qknorm_halfrope_offset_pad_fp32(
                        qkv_loc, attn.norm_q.weight, attn.norm_k.weight, cos_h_fa, sin_h_fa,
                        q_fa, k_fa, v_fa, num_heads=num_heads, head_dim=head_dim,
                        s_offset=loc_off, zero_tail_end=S_fa if (loc_off + loc_len == S_real) else 0,
                        eps=attn._norm_eps, inv_scale=1.0,
                    )
                    del qkv_loc
                    work_ag_a.wait()
                    qkv_peer = F.linear(ag_buf[peer_off : peer_off + peer_len].unsqueeze(0), attn._ascend_w_qkv)
                    triton_fused_qkv_qknorm_halfrope_offset_pad_fp32(
                        qkv_peer, attn.norm_q.weight, attn.norm_k.weight, cos_h_fa, sin_h_fa,
                        q_fa, k_fa, v_fa, num_heads=num_heads, head_dim=head_dim,
                        s_offset=peer_off, zero_tail_end=S_fa if (peer_off + peer_len == S_real) else 0,
                        eps=attn._norm_eps, inv_scale=1.0,
                    )
                    del qkv_peer
                    o_fa, m_fa, u_fa, *_ = torch_npu.npu_fusion_attention(
                        q_fa, k_fa, v_fa, head_num=num_heads, input_layout="BNSD", scale=scale, keep_prob=1.0, inner_precise=1
                    )
                else:
                    qk_fa = sp_ctx["qk_fa"]
                    cos_fa = sp_ctx["cos_fa"]
                    sin_fa = sp_ctx["sin_fa"]
                    work_ag_a = dist.all_gather_into_tensor(ag_buf, attn_in_local, group=tp_group, async_op=True)
                    qkv_loc = F.linear(attn_in_local[:loc_len].unsqueeze(0), attn._ascend_w_qkv)
                    triton_fused_qkv_bnsd_qknorm_packed_offset_pad_fp32(
                        qkv_loc, attn.norm_q.weight, attn.norm_k.weight, qk_fa, v_fa,
                        num_heads=num_heads, head_dim=head_dim, s_offset=loc_off,
                        zero_tail_end=S_fa if (loc_off + loc_len == S_real) else 0, eps=attn._norm_eps,
                    )
                    del qkv_loc
                    work_ag_a.wait()
                    qkv_peer = F.linear(ag_buf[peer_off : peer_off + peer_len].unsqueeze(0), attn._ascend_w_qkv)
                    triton_fused_qkv_bnsd_qknorm_packed_offset_pad_fp32(
                        qkv_peer, attn.norm_q.weight, attn.norm_k.weight, qk_fa, v_fa,
                        num_heads=num_heads, head_dim=head_dim, s_offset=peer_off,
                        zero_tail_end=S_fa if (peer_off + peer_len == S_real) else 0, eps=attn._norm_eps,
                    )
                    del qkv_peer
                    qk_r = torch_npu.npu_rotary_mul(qk_fa, cos_fa, sin_fa, "interleave")
                    o_fa, m_fa, u_fa, *_ = torch_npu.npu_fusion_attention(
                        qk_r[:, :num_heads], qk_r[:, num_heads:], v_fa,
                        head_num=num_heads, input_layout="BNSD", scale=scale, keep_prob=1.0, inner_precise=1,
                    )
                    del qk_r
                triton_bnsd_depad_to_2d(
                    o_fa, m_fa, u_fa, out2d_pad, S_real, S_fa, S_pad, r_pad, num_heads=num_heads, head_dim=head_dim
                )
                del o_fa, m_fa, u_fa
                if use_p2p_out:
                    peer = self._p2p_peer_rank
                    my_s = slice(0, S_local) if self.rank == 0 else slice(S_local, S_pad)
                    pe_s = slice(S_local, S_pad) if self.rank == 0 else slice(0, S_local)
                    peer_recv = sp_ctx["peer_out_recv"]
                    if self._p2p_out_mode == "a2a":
                        splits_out = [0, S_local] if self.rank == 0 else [S_local, 0]
                        work_out = dist.all_to_all_single(
                            peer_recv,
                            out2d_pad[pe_s],
                            output_split_sizes=splits_out,
                            input_split_sizes=splits_out,
                            group=tp_group,
                            async_op=True,
                        )
                        attn_sub1 = (self._v24_outproj_local.run(out2d_pad[my_s], attn._ascend_w_out_my_t_nz, attn._ascend_b_out_f32) if (self._v24_outproj_local is not None and getattr(attn, '_ascend_w_out_my_t_nz', None) is not None) else F.linear(out2d_pad[my_s], attn.to_out.weight, attn._ascend_b_out_full))  # [V24_OUTPROJ_LOCAL_CALL]
                        work_out.wait()
                    else:
                        reqs_out = dist.batch_isend_irecv(
                            [
                                dist.P2POp(dist.isend, out2d_pad[pe_s], peer, group=tp_group),
                                dist.P2POp(dist.irecv, peer_recv, peer, group=tp_group),
                            ]
                        )
                        attn_sub1 = (self._v24_outproj_local.run(out2d_pad[my_s], attn._ascend_w_out_my_t_nz, attn._ascend_b_out_f32) if (self._v24_outproj_local is not None and getattr(attn, '_ascend_w_out_my_t_nz', None) is not None) else F.linear(out2d_pad[my_s], attn.to_out.weight, attn._ascend_b_out_full))  # [V24_OUTPROJ_LOCAL_CALL]
                        for r_o in reqs_out:
                            r_o.wait()
                    if self.v16_out_post1_stripes > 1 and self._s_aux is not None:
                        attn_peer_recv = peer_recv
                    else:
                        attn_sub2 = F.linear(peer_recv, attn._ascend_w_out_peer)
                else:
                    proj_pad = F.linear(out2d_pad, attn.to_out.weight, attn.to_out.bias if self.rank == 0 else None)
                    dist.reduce_scatter_tensor(rs_buf, proj_pad, group=tp_group)
                    del proj_pad
                    attn_sub1 = rs_buf
            elif not _ring_handled_attn:
                dist.all_gather_into_tensor(ag_buf, attn_in_local, group=tp_group)
                attn_in_full = ag_buf[:S_real].unsqueeze(0)
                qkv = F.linear(attn_in_full, attn._ascend_w_qkv)
                qb, kb, vb = sp_ctx["qkv_bufs"]
                q, k, v = triton_fused_qkv_bnsd_qknorm_fp32(
                    qkv, attn.norm_q.weight, attn.norm_k.weight,
                    num_heads=num_heads, head_dim=head_dim, eps=attn._norm_eps,
                    q_out=qb, k_out=kb, v_out=vb,
                )
                del qkv
                q = torch_npu.npu_rotary_mul(q, cos_bnsd, sin_bnsd, rope_mode_str)
                k = torch_npu.npu_rotary_mul(k, cos_bnsd, sin_bnsd, rope_mode_str)
                out = _dispatch_bnsd_bf16_attn(
                    q, k, v, num_heads=num_heads, scale=scale, kernel=self._selected_attn_kernel
                )
                del q, k
                out_2d = out.reshape(S_real, num_heads * head_dim)
                if pad_tok:
                    out_2d = torch.cat([out_2d, sp_ctx["out_pad_zero"]], dim=0)
                del out
                proj_pad = F.linear(out_2d, attn.to_out.weight, attn.to_out.bias if self.rank == 0 else None)
                del out_2d
                dist.reduce_scatter_tensor(rs_buf, proj_pad, group=tp_group)
                del proj_pad
                attn_sub1 = rs_buf

            # 2. Fused Exact-FP32 Post-Attn Residual + Pre-FFN AdaLN in ONE Triton UB pass
            # [V30_COMM_PIPELINE_POST1_GUARD]
            if not _ring_handled_attn and not _v30_post1_done:
                if _evs is not None:
                    _evs[3].record()
                x_dst = x_pong if x_local is x_ping else x_ping
                router_f32_buf = sp_ctx.get("router_f32") if has_sparse_moe and self.enable_v15_post1_router_f32 else None
                if router_f32_buf is not None and getattr(self, "_v30_elide_dead_router_f32", True):
                    _v30_m_p1 = getattr(self, "_v18_moe", None)
                    if _v30_m_p1 is not None and str(getattr(_v30_m_p1, "router_mode", "")).startswith("v20_"):
                        router_f32_buf = None
                sp_ctx["router_f32_valid"] = (router_f32_buf is not None)
                if attn_peer_recv is not None:
                    # === V18_CATLASS_OUTP_HOOK ===
                    # [V76C2_OUTP45_MOE_IN_PULL]
                    _v18_outp = getattr(self, '_v18_outp', None)
                    if _v18_outp is not None:
                        _v76c_pf = None
                        _v76c_in_buf = in_buf
                        _v76c_ch = getattr(self, '_v76c_moe_in_ch', None)
                        _v76c_moe_chk = getattr(self, '_v18_moe', None)
                        if (
                            bool(getattr(self, '_enable_v76c_moe_in_pull', False))
                            and has_sparse_moe
                            and _v76c_ch is not None
                            and _v76c_moe_chk is not None
                            and hasattr(getattr(_v76c_moe_chk, '_rt', None), 'set_pre_signaled_work_in')
                            and in_buf.nbytes <= int(getattr(_v76c_ch, 'slot_bytes', 0))
                        ):
                            _v76c_pf = _v76c_ch.acquire_tx_slot(in_buf.shape, in_buf.dtype)
                            _v76c_in_buf = _v76c_pf.tx_view
                        x_local, ffn_in_local = _v18_outp.run(
                            peer_recv=attn_peer_recv,
                            w_out_peer_t_nz=attn._ascend_w_out_peer_t_nz,
                            attn_sub1=attn_sub1,
                            x_local=x_local,
                            norm_post_attn_w=blk.norm_post_attn.weight,
                            gt_a=gt_a,
                            norm2_w=blk.norm2.weight,
                            sc_m=sc_m,
                            sh_m=sh_m,
                            eps=blk.norm_post_attn._eps,
                            x_dst=x_dst,
                            in_buf=_v76c_in_buf,
                            router_f32_buf=router_f32_buf,
                        )
                        if _v92_frame is not None and _v92_post is not None:
                            _v92_post.mark_peer_recv_free()
                        if _v76c_pf is not None:
                            if os.environ.get('V76C_DEFER_MOE_IN_AFTER_ROUTER', '1') != '1':
                                _v76c_pf.signal_tx()
                            sp_ctx['_v76c_moe_in_frame'] = _v76c_pf
                    else:
                        x_local, ffn_in_local = run_striped_peer_outproj_post1(
                            peer_recv=attn_peer_recv,
                            w_out_peer=attn._ascend_w_out_peer,
                            x_local=x_local,
                            attn_sub1=attn_sub1,
                            norm_post_attn_w=blk.norm_post_attn.weight,
                            gt_a=gt_a,
                            norm2_w=blk.norm2.weight,
                            sc_m=sc_m,
                            sh_m=sh_m,
                            eps=blk.norm_post_attn._eps,
                            x_dst=x_dst,
                            in_buf=in_buf,
                            router_f32_buf=router_f32_buf,
                            post1_fn=triton_fused_post_res_and_adaln,
                            n_stripes=self.v16_out_post1_stripes,
                            aux_stream=self._s_aux,
                        )
                        if _v92_frame is not None and _v92_post is not None:
                            _v92_post.mark_peer_recv_free()
                else:
                    x_local, ffn_in_local = triton_fused_post_res_and_adaln(
                        x_local,
                        attn_sub1,
                        blk.norm_post_attn.weight,
                        gt_a,
                        blk.norm2.weight,
                        sc_m,
                        sh_m,
                        eps=blk.norm_post_attn._eps,
                        sub2=attn_sub2,
                        x_out=x_dst,
                        next_in=in_buf,
                        router_f32=router_f32_buf,
                    )
                if _evs is not None:
                    _evs[4].record()

            # 3. Overlapped AG(ffn_in)+Router -> Packed Router AG -> Wave 7 M4 2-Stream MoE (or W6 RS+Shared)
            use_3sub = False
            post_t9 = None
            use_w19_lf_dbo = False
            sub1: Optional[torch.Tensor] = None
            sub2: Optional[torch.Tensor] = None
            sub3: Optional[torch.Tensor] = None
            if has_sparse_moe:
                use_w7_moe = (
                    self.enable_w7_moe_2stream
                    and self._s_aux is not None
                    and self._static_moe_send is not None
                    and self._static_moe_recv is not None
                    and S_local <= self._static_moe_p2p_cap
                )
                is_ep2_blk = bool(getattr(blk.ffn, "_ascend_ep2", False))
                use_w12_moe = bool(
                    getattr(self, "enable_w12_moe_3stage", False)
                    and self.enable_w10_async_sc_ag
                    and not use_w7_moe
                    and self._s_aux is not None
                    and torch_npu is not None
                    and ffn_in_local.device.type == "npu"
                    and hasattr(torch_npu, "npu_swiglu")
                    and blk.ffn._ascend_use_npu_router
                    and blk.ffn.shared_experts is not None
                    and hasattr(blk.ffn.shared_experts, "_ascend_w_gu")
                    and hasattr(blk.ffn.shared_experts, "_ascend_w_dn")
                )
                use_w19_lf_dbo = bool(
                    use_w12_moe
                    and getattr(self, "enable_w19_lf_moe_dbo", False)
                    and is_ep2_blk
                    and getattr(self, "enable_w18_ep2_fused_prep", False)
                    and getattr(self, "_w13_ep2_swiglu_ok", False)
                    and getattr(blk.ffn, "_ascend_ep2_swiglu_triton", False)
                    and ffn_in_local.dtype == torch.bfloat16
                    and sp_ctx.get("act_buf_ep") is not None
                    and sp_ctx.get("idx_loc_buf") is not None
                    and sp_ctx.get("ridx_c_buf") is not None
                    and sp_ctx.get("probs_m_buf") is not None
                )
                if use_w19_lf_dbo:
                    # Wave 19 Local-First 2-Microbatch EP=2 MoE DBO (G1s -> G1p -> G2p B-first -> G2s):
                    #   - Zero AllGather wait before self half-batch starts; A2A_in hidden behind router + init(s)
                    #   - AIV (init_p, masks, swiglu, unpermute_p) overlapped on s_aux || Cube GMMs on main
                    #   - B-first G2p launches unpermute_p + A2A_out on s_aux hidden behind G2s (Cube)
                    #   - Zero extra static buffers (slices existing sp_ctx buffers) & halves transient MoE HBM!
                    rtr = blk.ffn.router
                    num_experts_m = int(rtr.num_experts)
                    half_e_m = num_experts_m // 2
                    top_k_m = int(rtr.top_k)
                    split_item_m = blk.ffn._ascend_split_item
                    ep_rank_m = int(getattr(blk.ffn, "_ascend_ep2_rank", 0))
                    e_lo_m, e_hi_m = ep_rank_m * half_e_m, (ep_rank_m + 1) * half_e_m
                    active_range_m = [e_lo_m, e_hi_m]
                    splits_m = [0, S_local] if self.rank == 0 else [S_local, 0]

                    peer_in_buf = ag_buf[:S_local]
                    idx_peer_buf = sp_ctx["idx_buf"][:S_local]
                    sc_peer_buf = sp_ctx["sc_buf"][:S_local]
                    ridx_c_all = sp_ctx["ridx_c_buf"]
                    probs_m_all = sp_ctx["probs_m_buf"]
                    act_ep_all = sp_ctx["act_buf_ep"]
                    n_half_tok = S_local * top_k_m
                    ridx_c_a = ridx_c_all[:n_half_tok]
                    ridx_c_b = ridx_c_all[n_half_tok : 2 * n_half_tok]
                    probs_m_a = probs_m_all[:S_local]
                    probs_m_b = probs_m_all[S_local : 2 * S_local]
                    act_a_buf = act_ep_all[:n_half_tok]
                    act_b_buf = act_ep_all[n_half_tok : 2 * n_half_tok]

                    cur_s_m = torch.npu.current_stream()
                    s_aux_m = self._s_aux
                    # [V30_COMM_PIPELINE_MOE_FLAG]
                    sp_ctx["_v30_post2_can_pipe"] = bool(
                        getattr(self, "_v30_moe_post2_pipe", False)
                        and getattr(self, "_v20_shdn_post2", None) is not None
                        and not getattr(self._t9, "post", None)
                        and not (_ring_handled_attn and self.enable_v17_ring_pipe)
                        and (hasattr(blk.ffn.shared_experts, "_v20_w_dn_t_nz") or hasattr(blk.ffn.shared_experts, "_v20_w_dn_cm"))
                    )
                    sp_ctx.pop("_v30_moe_work_outs", None)

                    # [V20_SHDN_POST2_MOE_HOOK]
                    _v20_shdn_ctx = getattr(self, '_v20_shdn_post2', None)
                    sp_ctx['_v20_defer_sh_dn'] = bool(
                        _v20_shdn_ctx is not None
                        and not getattr(self._t9, 'post', None)
                        and not (_ring_handled_attn and self.enable_v17_ring_pipe)
                        and (hasattr(blk.ffn.shared_experts, '_v20_w_dn_t_nz') or hasattr(blk.ffn.shared_experts, '_v20_w_dn_cm'))
                    )
                    sp_ctx['_v20_sh_act_deferred'] = False
                    # === V18_CATLASS_MOE_HOOK ===
                    # [V76C2_MOE_PULL_LIFECYCLE]
                    _v18_moe = getattr(self, '_v18_moe', None)
                    if _v18_moe is not None:
                        sp_ctx['_v95_block_moe_out'] = bool(attn_sub1 is rs_buf)
                        _v76c_pf_m = sp_ctx.pop('_v76c_moe_in_frame', None)
                        _v76c_rt = getattr(_v18_moe, '_rt', None)
                        if _v76c_pf_m is not None and hasattr(_v76c_rt, 'set_pre_signaled_work_in'):
                            _v76c_rt.set_pre_signaled_work_in(_v76c_pf_m)
                        _mmode = getattr(self, '_v18_moe_mode', 'w19')
                        if _mmode == 'one_p2p_gf':
                            out_a, rs_buf, sh_local = _v18_moe.run_one_p2p_gatherfirst_layer(
                                blk=blk, ffn_in_local=ffn_in_local, router_f32_buf=router_f32_buf,
                                sc_peer_buf=sc_peer_buf, rs_buf=rs_buf, act_ep_all=act_ep_all,
                                e_lo_m=e_lo_m, tp_group=tp_group, ops9=self._t9,
                                sp_ctx=sp_ctx, s_aux_m=s_aux_m, _evs=_evs,
                                rank=self.rank, use_p2p=True, splits_m=splits_m,
                            )
                        else:
                            out_a, rs_buf, sh_local = _v18_moe.run_w19_layer(
                                blk=blk, ffn_in_local=ffn_in_local, router_f32_buf=router_f32_buf,
                                peer_in_buf=peer_in_buf, idx_peer_buf=idx_peer_buf, sc_peer_buf=sc_peer_buf,
                                rs_buf=rs_buf, act_ep_all=act_ep_all,
                                ridx_c_a=ridx_c_a, probs_m_a=probs_m_a, ridx_c_b=ridx_c_b, probs_m_b=probs_m_b,
                                splits_m=splits_m, e_lo_m=e_lo_m, tp_group=tp_group,
                                ops9=self._t9, sp_ctx=sp_ctx, s_aux_m=s_aux_m, _evs=_evs,
                                shared_mode=getattr(self, '_v18_moe_shared_mode', 'post_g2a'),
                                rank=self.rank, use_p2p=(_mmode == 'w19_p2p'),
                            )
                        if _v76c_pf_m is not None:
                            _v76c_pf_m.mark_local_reader_done(stream=cur_s_m)
                            if hasattr(_v76c_rt, 'mark_peer_in_dst_free'):
                                _v76c_rt.mark_peer_in_dst_free(stream=cur_s_m)
                        use_3sub = True
                        sub1, sub2, sub3 = out_a, rs_buf, sh_local
                    else:
                        # 0. Start A2A_in(ffn_in_local -> peer_in_buf) immediately on HCCL stream
                        work_in = dist.all_to_all_single(
                            peer_in_buf, ffn_in_local,
                            output_split_sizes=splits_m, input_split_sizes=splits_m,
                            group=tp_group, async_op=True,
                        )
                        # The split schedule can consume ffn_in as soon as post1 finishes.
                        ev_rtr = torch.npu.Event()
                        if self._t9.shared_mode in ("split", "mid"):
                            ev_rtr.record()
                        # 1. Exact FP32 router linear on main (Cube)
                        with torch.amp.autocast(device_type="npu", enabled=False):
                            r_in_f32 = router_f32_buf if router_f32_buf is not None else ffn_in_local.float()
                            r_logits = F.linear(r_in_f32, rtr.weight.float())
                        if self._t9.shared_mode not in ("split", "mid"):
                            ev_rtr.record()

                        ops9 = self._t9
                        if (self._w19_order != "b" or not self.enable_v15_shared_defer or not self.enable_v15_shared_early
                                or self.v15_b1_ok or self.enable_v15_packed_meta):
                            raise RuntimeError("Turn 9 requires W19 B-first, early+defer, native metadata exchange")
                        mode = ops9.shared_mode
                        pool_a, pool_b = sp_ctx["route_pool"]
                        with torch.npu.stream(s_aux_m):
                            s_aux_m.wait_event(ev_rtr)
                            if mode != "after_gmm2":
                                sh_gu = F.linear(ffn_in_local, blk.ffn.shared_experts._ascend_w_gu)
                                sh_act = torch_npu.npu_swiglu(sh_gu,dim=-1)
                                del sh_gu
                                if mode == "early_all":
                                    sh_local = F.linear(sh_act,blk.ffn.shared_experts._ascend_w_dn)
                                    sh_local.record_stream(cur_s_m)
                                    del sh_act
                        ffn_in_local.record_stream(s_aux_m)
                        idx_a, sc_a = ops9.prepare(r_logits,blk.ffn,sp_ctx)
                        del r_logits
                        work_idx = dist.all_to_all_single(
                            idx_peer_buf,idx_a,output_split_sizes=splits_m,input_split_sizes=splits_m,
                            group=tp_group,async_op=True)
                        work_sc = dist.all_to_all_single(
                            sc_peer_buf,sc_a,output_split_sizes=splits_m,input_split_sizes=splits_m,
                            group=tp_group,async_op=True)
                        if _evs is not None:
                            _evs[5].record()

                        exp_xa, ridx_a, gl_a = ops9.route(ffn_in_local,idx_a,e_lo_m,pool_a)
                        ev_a_init = torch.npu.Event()
                        ev_a_init.record()
                        gu_a = torch_npu.npu_grouped_matmul(
                            [exp_xa],[blk.ffn._ascend_w13_t],group_list=gl_a,split_item=split_item_m,
                            group_type=0,group_list_type=1)[0]
                        del exp_xa
                        ev_gua = torch.npu.Event()
                        ev_gua.record()
                        with torch.npu.stream(s_aux_m):
                            work_in.wait()
                            work_idx.wait()
                            exp_xb, ridx_b, gl_b = ops9.route(peer_in_buf,idx_peer_buf,e_lo_m,pool_b)
                            ev_b_ready = torch.npu.Event()
                            ev_b_ready.record()
                            s_aux_m.wait_event(ev_a_init)
                            rc_a, pm_a = ops9.metadata(ridx_a,idx_a,sc_a,e_lo_m,ridx_c_a,probs_m_a)
                            work_sc.wait()
                            rc_b, pm_b = ops9.metadata(ridx_b,idx_peer_buf,sc_peer_buf,e_lo_m,ridx_c_b,probs_m_b)
                            if ops9.post:
                                rc_a.record_stream(cur_s_m)
                            s_aux_m.wait_event(ev_gua)
                            ops9.activate(gu_a,gl_a,act_a_buf)
                            ev_acta = torch.npu.Event()
                            ev_acta.record()
                        cur_s_m.wait_event(ev_b_ready)
                        gu_b = torch_npu.npu_grouped_matmul(
                            [exp_xb],[blk.ffn._ascend_w13_t],group_list=gl_b,split_item=split_item_m,
                            group_type=0,group_list_type=1)[0]
                        ev_gub = torch.npu.Event()
                        ev_gub.record()
                        with torch.npu.stream(s_aux_m):
                            s_aux_m.wait_event(ev_gub)
                            ops9.activate(gu_b,gl_b,act_b_buf)
                            ev_actb = torch.npu.Event()
                            ev_actb.record()
                        if mode == "mid":
                            # Weapon M1: fill exposed G1b->swiglu_b Cube bubble with sh_dn (sh_act ready before ev_b_ready).
                            sh_local = F.linear(sh_act,blk.ffn.shared_experts._ascend_w_dn)
                            sh_act.record_stream(cur_s_m)
                            del sh_act
                        cur_s_m.wait_event(ev_actb)
                        del gu_b
                        dn_b = torch_npu.npu_grouped_matmul(
                            [act_b_buf],[blk.ffn._ascend_w2_t],group_list=gl_b,split_item=split_item_m,
                            group_type=0,group_list_type=1)[0]
                        ev_dnb = torch.npu.Event()
                        ev_dnb.record()
                        with torch.npu.stream(s_aux_m):
                            s_aux_m.wait_event(ev_dnb)
                            out_b = ops9.peer_out(dn_b,rc_b,pm_b,idx_peer_buf,e_lo_m)
                            work_out = dist.all_to_all_single(
                                rs_buf,out_b,output_split_sizes=splits_m,input_split_sizes=splits_m,
                                group=tp_group,async_op=True)
                        cur_s_m.wait_event(ev_acta)
                        del gu_a
                        dn_a = torch_npu.npu_grouped_matmul(
                            [act_a_buf],[blk.ffn._ascend_w2_t],group_list=gl_a,split_item=split_item_m,
                            group_type=0,group_list_type=1)[0]
                        if mode not in ("early_all", "mid"):
                            # No dependency on work_out completion. The final stream join
                            # fences both the shared result and the two route pools.
                            ev_g2a = torch.npu.Event()
                            ev_g2a.record()
                            with torch.npu.stream(s_aux_m):
                                s_aux_m.wait_event(ev_g2a)
                                if mode == "after_gmm2":
                                    sh_gu = F.linear(ffn_in_local,blk.ffn.shared_experts._ascend_w_gu)
                                    sh_act = torch_npu.npu_swiglu(sh_gu,dim=-1)
                                    del sh_gu
                                sh_local = F.linear(sh_act,blk.ffn.shared_experts._ascend_w_dn)
                                sh_local.record_stream(cur_s_m)
                                del sh_act
                        if ops9.post:
                            out_a = None
                            post_t9 = (dn_a,rc_a,pm_a,idx_a,e_lo_m)
                        else:
                            out_a = torch_npu.npu_moe_token_unpermute(dn_a,rc_a,probs=pm_a,padded_mode=False)
                            del dn_a
                        if _evs is not None:
                            _evs[6].record()
                        work_out.wait()
                        cur_s_m.wait_stream(s_aux_m)
                        del dn_b, out_b, exp_xb, gl_b, ridx_a, ridx_b
                        if _evs is not None:
                            _evs[7].record()
                        use_3sub = True
                        sub1, sub2, sub3 = out_a, rs_buf, sh_local
                elif use_w12_moe:
                    work_ag = dist.all_gather_into_tensor(ag_buf, ffn_in_local, group=tp_group, async_op=True)
                    # Wave 12A/15 3-Stage Zero-Contention AIC/AIV Shared-Expert Pipeline (supports both TP=2 and EP=2!):
                    #   Stage 0: Cube sh_gu (s_aux) || AIV gating_top_k + AIV init_routing_v2
                    #   Stage 1: AIV sh_swiglu (s_aux) || Cube GMM1
                    #   Stage 2 (EP=2): AIV ridx_clamp+probs_mask (s_aux) || Cube GMM2
                    #   Stage 3: Cube sh_dn (s_aux) || AIV unpermute + HCCL RS
                    idx_full = sp_ctx["idx_buf"]
                    sc_full = sp_ctx["sc_buf"]
                    rtr = blk.ffn.router
                    with torch.amp.autocast(device_type="npu", enabled=False):
                        r_logits = F.linear(ffn_in_local.float(), rtr.weight.float())
                    ev_rtr = torch.npu.Event()
                    ev_rtr.record()
                    s_aux_m = self._s_aux
                    with torch.npu.stream(s_aux_m):
                        s_aux_m.wait_event(ev_rtr)
                        sh_gu = F.linear(ffn_in_local, blk.ffn.shared_experts._ascend_w_gu)
                    ffn_in_local.record_stream(s_aux_m)

                    top_scores_f32, top_idx_raw, _ = torch_npu.npu_moe_gating_top_k(
                        r_logits,
                        k=int(rtr.top_k),
                        bias=rtr.e_score_correction_bias.float(),
                        k_group=int(rtr.topk_group or 2),
                        group_count=int(rtr.n_group or 4),
                        group_select_mode=1,
                        renorm=blk.ffn._ascend_renorm_val,
                        norm_type=1,
                        out_flag=False,
                        routed_scaling_factor=float(rtr.route_scale),
                        eps=1e-20,
                    )
                    del r_logits
                    num_experts_m = int(rtr.num_experts)
                    half_e_m = num_experts_m // 2
                    if (
                        is_ep2_blk
                        and getattr(self, "enable_w18_ep2_fused_prep", False)
                        and getattr(self, "_w13_ep2_swiglu_ok", False)
                        and ffn_in_local.dtype == torch.bfloat16
                    ):
                        idx_loc_send, top_sc_loc = triton_ep2_router_prep(
                            top_idx_raw,
                            top_scores_f32,
                            half_e=half_e_m,
                            idx_out=sp_ctx.get("idx_loc_buf"),
                            sc_out=sp_ctx.get("sc_loc_buf"),
                        )
                    else:
                        top_idx_loc = top_idx_raw.to(torch.int32)
                        if is_ep2_blk:
                            ep2_lut = sp_ctx.get("ep2_lut")
                            if ep2_lut is not None:
                                idx_loc_send = torch.index_select(ep2_lut, 0, top_idx_loc.reshape(-1)).view_as(top_idx_loc)
                            else:
                                idx_loc_send = (
                                    (((top_idx_loc & 1) << 6) | (top_idx_loc >> 1))
                                    if half_e_m == 64
                                    else ((top_idx_loc & 1) * half_e_m + (top_idx_loc >> 1))
                                )
                        else:
                            idx_loc_send = top_idx_loc
                        top_sc_loc = top_scores_f32.to(ffn_in_local.dtype)
                    work_idx = dist.all_gather_into_tensor(
                        idx_full, idx_loc_send.contiguous(), group=tp_group, async_op=True
                    )
                    work_sc = dist.all_gather_into_tensor(
                        sc_full, top_sc_loc.contiguous(), group=tp_group, async_op=True
                    )
                    work_ag.wait()
                    work_idx.wait()
                    if _evs is not None:
                        _evs[5].record()

                    num_tokens_m = ag_buf.shape[0]
                    top_k_m = int(rtr.top_k)
                    split_item_m = blk.ffn._ascend_split_item
                    if is_ep2_blk:
                        ep_rank_m = int(getattr(blk.ffn, "_ascend_ep2_rank", 0))
                        e_lo_m, e_hi_m = ep_rank_m * half_e_m, (ep_rank_m + 1) * half_e_m
                        active_range_m = [e_lo_m, e_hi_m]
                    else:
                        e_lo_m, e_hi_m = 0, num_experts_m
                        active_range_m = [0, num_experts_m]
                    exp_x, exp_row_idx, exp_tokens, _ = torch_npu.npu_moe_init_routing_v2(
                        ag_buf,
                        idx_full,
                        active_num=num_tokens_m * top_k_m,
                        expert_capacity=0,
                        expert_num=num_experts_m,
                        drop_pad_mode=0,
                        expert_tokens_num_type=1,
                        expert_tokens_num_flag=True,
                        active_expert_range=active_range_m,
                        quant_mode=-1,
                        row_idx_type=0,
                    )
                    gl = exp_tokens if exp_tokens.dtype == torch.int64 else exp_tokens.to(torch.int64)
                    ev_gmm1 = torch.npu.Event()
                    ev_gmm1.record()
                    with torch.npu.stream(s_aux_m):
                        s_aux_m.wait_event(ev_gmm1)
                        sh_act = torch_npu.npu_swiglu(sh_gu, dim=-1)
                    del sh_gu

                    gate_up = torch_npu.npu_grouped_matmul(
                        [exp_x],
                        [blk.ffn._ascend_w13_t],
                        group_list=gl,
                        split_item=split_item_m,
                        group_type=0,
                        group_list_type=1,
                    )[0]
                    del exp_x
                    if (
                        is_ep2_blk
                        and getattr(blk.ffn, "_ascend_ep2_swiglu_triton", False)
                        and gate_up.shape[1] == 1536
                        and gl.numel() == 64
                    ):
                        act_buf_ep = sp_ctx.get("act_buf_ep")
                        if act_buf_ep is not None and act_buf_ep.shape[0] >= gate_up.shape[0]:
                            act = act_buf_ep[: gate_up.shape[0]]
                        else:
                            act = torch.empty((gate_up.shape[0], 768), device=gate_up.device, dtype=gate_up.dtype)
                        triton_ep2_dyn_swiglu(gate_up, gl, act)
                    else:
                        act = torch_npu.npu_swiglu(gate_up, dim=-1)
                    del gate_up

                    if is_ep2_blk:
                        if work_sc is not None:
                            work_sc.wait()
                        probs_arg = sc_full if sc_full.dtype == act.dtype else sc_full.to(act.dtype)
                        z_sc = sp_ctx.get("zero_sc")
                        if z_sc is None:
                            z_sc = torch.zeros((), device=probs_arg.device, dtype=probs_arg.dtype)
                        ev_ep_m = torch.npu.Event()
                        ev_ep_m.record()
                        use_fused_ridx = bool(
                            getattr(self, "enable_w18_ep2_fused_prep", False)
                            and getattr(self, "_w13_ep2_swiglu_ok", False)
                            and probs_arg.dtype == torch.bfloat16
                        )
                        with torch.npu.stream(s_aux_m):
                            s_aux_m.wait_event(ev_ep_m)
                            if use_fused_ridx:
                                ridx_c, probs_m = triton_ep2_ridx_probs_mask(
                                    exp_row_idx,
                                    idx_full,
                                    probs_arg,
                                    e_lo_m,
                                    e_hi_m,
                                    ridx_out=sp_ctx.get("ridx_c_buf"),
                                    probs_out=sp_ctx.get("probs_m_buf"),
                                )
                            else:
                                ridx_c = torch.clamp(exp_row_idx, min=0)
                                in_ep_mask = (idx_full < e_hi_m) if ep_rank_m == 0 else (idx_full >= e_lo_m)
                                probs_m = torch.where(in_ep_mask, probs_arg, z_sc)
                            ev_ep_done = torch.npu.Event()
                            ev_ep_done.record()
                        exp_row_idx.record_stream(s_aux_m)
                        idx_full.record_stream(s_aux_m)
                        probs_arg.record_stream(s_aux_m)
                        down = torch_npu.npu_grouped_matmul(
                            [act],
                            [blk.ffn._ascend_w2_t],
                            group_list=gl,
                            split_item=split_item_m,
                            group_type=0,
                            group_list_type=1,
                        )[0]
                        del act
                        cur_s_m = torch.npu.current_stream()
                        cur_s_m.wait_event(ev_ep_done)
                        ridx_c.record_stream(cur_s_m)
                        probs_m.record_stream(cur_s_m)
                        del exp_row_idx
                    else:
                        down = torch_npu.npu_grouped_matmul(
                            [act],
                            [blk.ffn._ascend_w2_t],
                            group_list=gl,
                            split_item=split_item_m,
                            group_type=0,
                            group_list_type=1,
                        )[0]
                        del act
                        if work_sc is not None:
                            work_sc.wait()
                        ridx_c = exp_row_idx
                        probs_m = sc_full if sc_full.dtype == down.dtype else sc_full.to(down.dtype)

                    ev_unp = torch.npu.Event()
                    ev_unp.record()
                    with torch.npu.stream(s_aux_m):
                        s_aux_m.wait_event(ev_unp)
                        sh_local = F.linear(sh_act, blk.ffn.shared_experts._ascend_w_dn)
                    del sh_act

                    if getattr(self, "enable_w18_full_unp_a2a", False):
                        # Wave 18: 1x FULL unpermute (-0.33 ms vs 2x half!) overlapped with sh_dn (Cube on s_aux),
                        # followed by 50 MB all_to_all_single (half the bytes of 100 MB ReduceScatter, zero AIV reduce)
                        # + fused 3-branch post_res3_and_adaln!
                        routed_pad = torch_npu.npu_moe_token_unpermute(
                            down,
                            ridx_c,
                            probs=probs_m,
                            padded_mode=False,
                        )
                        del down
                        if _evs is not None:
                            _evs[6].record()
                        my_s_m = slice(0, S_local) if self.rank == 0 else slice(S_local, S_pad)
                        pe_s_m = slice(S_local, S_pad) if self.rank == 0 else slice(0, S_local)
                        splits_m = [0, S_local] if self.rank == 0 else [S_local, 0]
                        work_m = dist.all_to_all_single(
                            rs_buf,
                            routed_pad[pe_s_m],
                            output_split_sizes=splits_m,
                            input_split_sizes=splits_m,
                            group=tp_group,
                            async_op=True,
                        )
                        work_m.wait()
                        torch.npu.current_stream().wait_stream(s_aux_m)
                        sh_local.record_stream(torch.npu.current_stream())
                        if _evs is not None:
                            _evs[7].record()
                        use_3sub = True
                        sub1, sub2, sub3 = routed_pad[my_s_m], rs_buf, sh_local
                    elif self.enable_w17_split_moe_unp:
                        peer_m = self._p2p_peer_rank
                        my_start_m = 0 if self.rank == 0 else S_local
                        pe_start_m = S_local if self.rank == 0 else 0
                        pe_r = ridx_c[pe_start_m * top_k_m : (pe_start_m + S_local) * top_k_m]
                        my_r = ridx_c[my_start_m * top_k_m : (my_start_m + S_local) * top_k_m]
                        pe_p = probs_m[pe_start_m : pe_start_m + S_local]
                        my_p = probs_m[my_start_m : my_start_m + S_local]
                        pe_out = torch_npu.npu_moe_token_unpermute(
                            down,
                            pe_r,
                            probs=pe_p,
                            padded_mode=False,
                        )
                        if self.w17_moe_p2p_mode == "a2a":
                            splits_m = [0, S_local] if self.rank == 0 else [S_local, 0]
                            work_m = dist.all_to_all_single(
                                rs_buf,
                                pe_out,
                                output_split_sizes=splits_m,
                                input_split_sizes=splits_m,
                                group=tp_group,
                                async_op=True,
                            )
                            reqs_m = None
                        else:
                            reqs_m = dist.batch_isend_irecv(
                                [
                                    dist.P2POp(dist.isend, pe_out, peer_m, group=tp_group),
                                    dist.P2POp(dist.irecv, rs_buf, peer_m, group=tp_group),
                                ]
                            )
                            work_m = None
                        my_out = torch_npu.npu_moe_token_unpermute(
                            down,
                            my_r,
                            probs=my_p,
                            padded_mode=False,
                        )
                        del down, ridx_c
                        if _evs is not None:
                            _evs[6].record()
                        if work_m is not None:
                            work_m.wait()
                        elif reqs_m is not None:
                            for r_m in reqs_m:
                                r_m.wait()
                        del pe_out
                        torch.npu.current_stream().wait_stream(s_aux_m)
                        sh_local.record_stream(torch.npu.current_stream())
                        if _evs is not None:
                            _evs[7].record()
                        use_3sub = True
                        sub1, sub2, sub3 = my_out, rs_buf, sh_local
                    else:
                        routed_pad = torch_npu.npu_moe_token_unpermute(
                            down,
                            ridx_c,
                            probs=probs_m,
                            padded_mode=False,
                        )
                        del down, ridx_c
                        if _evs is not None:
                            _evs[6].record()
                        work_rs = dist.reduce_scatter_tensor(rs_buf, routed_pad, group=tp_group, async_op=True)
                        work_rs.wait()
                        del routed_pad
                        torch.npu.current_stream().wait_stream(s_aux_m)
                        sh_local.record_stream(torch.npu.current_stream())
                        if _evs is not None:
                            _evs[7].record()
                        sub1, sub2 = rs_buf, sh_local
                else:
                    work_ag = dist.all_gather_into_tensor(ag_buf, ffn_in_local, group=tp_group, async_op=True)
                    top_idx_loc, top_sc_loc = _run_router_fast(
                        ffn_in_local,
                        blk.ffn.router,
                        blk.ffn._ascend_use_npu_router,
                        blk.ffn._ascend_renorm_val,
                    )
                    if self.enable_w10_async_sc_ag and not use_w7_moe:
                        idx_full = sp_ctx["idx_buf"]
                        sc_full = sp_ctx["sc_buf"]
                        use_w11_moe = bool(
                            self.enable_w11_moe_split_p2p
                            and torch_npu is not None
                            and hasattr(torch_npu, "npu_swiglu")
                            and blk.ffn.shared_experts is not None
                            and hasattr(blk.ffn.shared_experts, "_ascend_w_gu")
                            and hasattr(blk.ffn.shared_experts, "_ascend_w_dn")
                        )
                        if use_w11_moe:
                            is_ep2_blk = bool(getattr(blk.ffn, "_ascend_ep2", False))
                            if is_ep2_blk:
                                half_e_blk = int(blk.ffn.router.num_experts) // 2
                                ep2_lut = sp_ctx.get("ep2_lut")
                                if ep2_lut is not None:
                                    idx_loc_send = torch.index_select(ep2_lut, 0, top_idx_loc.reshape(-1)).view_as(top_idx_loc)
                                else:
                                    idx_loc_send = (
                                        (((top_idx_loc & 1) << 6) | (top_idx_loc >> 1))
                                        if half_e_blk == 64
                                        else ((top_idx_loc & 1) * half_e_blk + (top_idx_loc >> 1))
                                    )
                            else:
                                idx_loc_send = top_idx_loc
                            work_idx = dist.all_gather_into_tensor(
                                idx_full, idx_loc_send.contiguous(), group=tp_group, async_op=True
                            )
                            work_sc = dist.all_gather_into_tensor(
                                sc_full, top_sc_loc.contiguous(), group=tp_group, async_op=True
                            )
                            sh_gu = F.linear(ffn_in_local, blk.ffn.shared_experts._ascend_w_gu)
                            sh_act = torch_npu.npu_swiglu(sh_gu, dim=-1)
                            del sh_gu
                            work_ag.wait()
                            work_idx.wait()
                            if _evs is not None:
                                _evs[5].record()
                            routed_pad = _run_grouped_experts_only(
                                ag_buf,
                                idx_full,
                                sc_full,
                                blk.ffn,
                                blk.ffn._ascend_split_item,
                                sc_wait_work=work_sc,
                                act_buf_ep=sp_ctx.get("act_buf_ep"),
                                zero_sc=sp_ctx.get("zero_sc"),
                                s_aux=self._s_aux if is_ep2_blk else None,
                                idx_already_ep2=is_ep2_blk,
                            )
                            if _evs is not None:
                                _evs[6].record()
                            work_rs = dist.reduce_scatter_tensor(rs_buf, routed_pad, group=tp_group, async_op=True)
                            sh_local = F.linear(sh_act, blk.ffn.shared_experts._ascend_w_dn)
                            del sh_act
                            work_rs.wait()
                            del routed_pad
                            if _evs is not None:
                                _evs[7].record()
                            sub1, sub2 = rs_buf, sh_local
                        else:
                            work_ag.wait()
                            dist.all_gather_into_tensor(idx_full, top_idx_loc.contiguous(), group=tp_group)
                            work_sc = dist.all_gather_into_tensor(
                                sc_full, top_sc_loc.contiguous(), group=tp_group, async_op=True
                            )
                            routed_pad = _run_grouped_experts_only(
                                ag_buf,
                                idx_full,
                                sc_full,
                                blk.ffn,
                                blk.ffn._ascend_split_item,
                                sc_wait_work=work_sc,
                            )
                            work_rs = dist.reduce_scatter_tensor(rs_buf, routed_pad, group=tp_group, async_op=True)
                            sh_local = blk.ffn.shared_experts(ffn_in_local) if blk.ffn.shared_experts is not None else None
                            work_rs.wait()
                            del routed_pad
                            sub1, sub2 = rs_buf, sh_local
                    else:
                        pack_loc = torch.cat([top_idx_loc.to(torch.int16), top_sc_loc.view(torch.int16)], dim=-1).contiguous()
                        work_ag.wait()
                        pack_full_pad: torch.Tensor = sp_ctx["rpack_buf"]
                        dist.all_gather_into_tensor(pack_full_pad, pack_loc, group=tp_group)
                        del pack_loc
                        top_k = top_idx_loc.shape[1]
                        idx_full = pack_full_pad[:, :top_k].to(torch.int32)
                        sc_full = pack_full_pad[:, top_k:].view(torch.bfloat16).contiguous()

                        if use_w7_moe:
                            peer = self._p2p_peer_rank
                            my_s = slice(0, S_local) if self.rank == 0 else slice(S_local, S_pad)
                            pe_s = slice(S_local, S_pad) if self.rank == 0 else slice(0, S_local)
                            moe_send = self._static_moe_send[:S_local]
                            moe_recv = self._static_moe_recv[:S_local]
                            s_aux = self._s_aux
                            s_aux.wait_stream(torch.npu.current_stream())
                            with torch.npu.stream(s_aux):
                                pe_out = _run_grouped_experts_only(
                                    ag_buf[pe_s],
                                    idx_full[pe_s],
                                    sc_full[pe_s],
                                    blk.ffn,
                                    blk.ffn._ascend_split_item,
                                )
                                moe_send.copy_(pe_out)
                                del pe_out
                                reqs_moe = dist.batch_isend_irecv(
                                    [
                                        dist.P2POp(dist.isend, moe_send, peer, group=tp_group),
                                        dist.P2POp(dist.irecv, moe_recv, peer, group=tp_group),
                                    ]
                                )
                            sh_local = blk.ffn.shared_experts(ffn_in_local) if blk.ffn.shared_experts is not None else None
                            my_out = _run_grouped_experts_only(
                                ag_buf[my_s],
                                idx_full[my_s],
                                sc_full[my_s],
                                blk.ffn,
                                blk.ffn._ascend_split_item,
                            )
                            for r_m in reqs_moe:
                                r_m.wait()
                            torch.npu.current_stream().wait_stream(s_aux)
                            del idx_full, sc_full
                            use_3sub = True
                            sub1, sub2, sub3 = my_out, moe_recv, sh_local
                        else:
                            routed_pad = _run_grouped_experts_only(
                                ag_buf,
                                idx_full,
                                sc_full,
                                blk.ffn,
                                blk.ffn._ascend_split_item,
                            )
                            del idx_full, sc_full
                            work_rs = dist.reduce_scatter_tensor(rs_buf, routed_pad, group=tp_group, async_op=True)
                            sh_local = blk.ffn.shared_experts(ffn_in_local) if blk.ffn.shared_experts is not None else None
                            work_rs.wait()
                            del routed_pad
                            sub1, sub2 = rs_buf, sh_local
            else:
                if _evs is not None:
                    _evs[5].record()
                sub1 = blk.ffn(ffn_in_local.unsqueeze(0)).squeeze(0)
                sub2 = None
                if _evs is not None:
                    _evs[6].record()
                    _evs[7].record()

            # 4. The main stream has joined both the HCCL transfer and Aux.
            x_dst2 = x_pong if x_local is x_ping else x_ping
            if post_t9 is not None:
                x_local, next_attn_in = ops9.finish(
                    *post_t9,x_local,rs_buf,sh_local,blk.norm_post_ffn,gt_m,
                    next_blk,n_sc_a,n_sh_a,x_dst2,in_buf)
                del dn_a
            if use_w19_lf_dbo and os.environ.get("ENABLE_V21_DBO_LAG_SYNC", "1") == "1":
                lag = sp_ctx.setdefault("_dbo_lag_evs",[])
                done = torch.npu.Event()
                done.record()
                lag.append(done)
                if len(lag)>3:
                    lag.pop(0).synchronize()
            if post_t9 is not None:
                if _evs is not None:
                    _evs[8].record()
                    _prof.append(_evs)
                return x_local,next_attn_in
            # [V30_COMM_PIPELINE_POST2_PIPE]
            _v30_mwo = sp_ctx.pop("_v30_moe_work_outs", None)
            if _v30_mwo is not None:
                from .v30_comm_pipeline import (
                    drain_pending_moe_work_outs as _v30_drain_mwo,
                    run_pipelined_shdn_post2 as _v30_run_post2,
                )
                _v30_shdn_ctx = getattr(self, "_v20_shdn_post2", None)
                if (
                    use_3sub
                    and sp_ctx.get("_v20_sh_act_deferred", False)
                    and sub1 is not None
                    and sub2 is not None
                    and sub3 is not None
                    and sub3.shape[-1] == 768
                    and _v30_shdn_ctx is not None
                    and not (_ring_handled_attn and self.enable_v17_ring_pipe)
                ):
                    sp_ctx.pop("_v20_sh_act_deferred", None)
                    _v30_has_next = (next_blk is not None and n_sh_a is not None and n_sc_a is not None)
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
                    )
                    if _evs is not None:
                        _evs[8].record()
                        _prof.append(_evs)
                    return x_local, next_attn_in
                _v30_drain_mwo(_v30_mwo)
            if next_blk is not None and n_sh_a is not None and n_sc_a is not None:
                if (
                    use_3sub
                    and _ring_handled_attn
                    and self.enable_v17_ring_pipe
                    and self._s_aux is not None
                    and hasattr(next_blk.attn, "_ascend_w_qkv")
                ):
                    assert sub1 is not None and sub2 is not None
                    x_local, next_attn_in = run_ring_sp2_cross_layer_post2_qkv_halfrope(
                        x_local=x_local,
                        sub1=sub1,
                        sub2=sub2,
                        sub3=sub3,
                        norm_post_ffn_w=blk.norm_post_ffn.weight,
                        gt_m=gt_m,
                        next_norm1_w=next_blk.norm1.weight,
                        n_sc_a=n_sc_a,
                        n_sh_a=n_sh_a,
                        post_eps=blk.norm_post_ffn._eps,
                        x_dst2=x_dst2,
                        in_buf=in_buf,
                        next_attn=next_blk.attn,
                        ring_ctx=_ring_ctx,
                        post2_fn=triton_fused_post_res3_and_adaln,
                        halfrope_fn=triton_fused_qkv_qknorm_halfrope_offset_pad_fp32,
                        score_qk_factor=128.0 ** (-0.25),
                        v_inv_scale=1.0 / float(sp_ctx["laser_in_scale"]),
                        n_stripes=4,
                        aux_stream=self._s_aux,
                    )
                    sp_ctx["_ring_qkv_ready"] = True
                else:
                    _v93_f_nxt = None
                    _v93_in_dst = in_buf
                    _v93_ctx_p2 = getattr(self, '_v93_qkv_pull', None)
                    if sp_ctx.get('_v93_qkv_enabled', False) and _v93_ctx_p2 is not None:
                        _v93_f_nxt, _v93_in_dst = _v93_ctx_p2.acquire_producer_slot(S_local, int(in_buf.shape[1]))
                    if use_3sub and sp_ctx.pop('_v20_sh_act_deferred', False) and sub3 is not None and sub3.shape[-1] == 768:
                        # [V20_SHDN_POST2_MID]
                        assert sub1 is not None and sub2 is not None
                        x_local, next_attn_in = self._v20_shdn_post2.run(
                            sh_act=sub3,
                            w_dn_t_nz=getattr(blk.ffn.shared_experts, '_v20_w_dn_t_nz', None),
                            w_dn_cm=getattr(blk.ffn.shared_experts, '_v20_w_dn_cm', None),
                            sub1=sub1,
                            sub2=sub2,
                            x_local=x_local,
                            norm_post_ffn_w=blk.norm_post_ffn.weight,
                            gt_m=gt_m,
                            eps=blk.norm_post_ffn._eps,
                            x_dst2=x_dst2,
                            next_norm1_w=next_blk.norm1.weight,
                            n_sc_a=n_sc_a,
                            n_sh_a=n_sh_a,
                            in_buf=_v93_in_dst,
                            ws=sp_ctx.get('laser_ws'),
                        )
                    elif use_3sub:
                        assert sub1 is not None and sub2 is not None
                        x_local, next_attn_in = triton_fused_post_res3_and_adaln(
                            x_local,
                            sub1,
                            sub2,
                            blk.norm_post_ffn.weight,
                            gt_m,
                            next_blk.norm1.weight,
                            n_sc_a,
                            n_sh_a,
                            eps=blk.norm_post_ffn._eps,
                            sub3=sub3,
                            x_out=x_dst2,
                            next_in=_v93_in_dst,
                        )
                    else:
                        assert sub1 is not None
                        x_local, next_attn_in = triton_fused_post_res_and_adaln(
                            x_local,
                            sub1,
                            blk.norm_post_ffn.weight,
                            gt_m,
                            next_blk.norm1.weight,
                            n_sc_a,
                            n_sh_a,
                            eps=blk.norm_post_ffn._eps,
                            sub2=sub2,
                            x_out=x_dst2,
                            next_in=_v93_in_dst,
                        )
                    if _v93_f_nxt is not None:
                        sp_ctx['_v93_qkv_frame'] = _v93_f_nxt
                _v95_rt_mid = getattr(getattr(self, '_v18_moe', None), '_rt', None)
                if _v95_rt_mid is not None and hasattr(_v95_rt_mid, 'mark_peer_out_dst_free'):
                    _v95_rt_mid.mark_peer_out_dst_free(stream=torch.npu.current_stream())
                if _evs is not None:
                    _evs[8].record()
                    _prof.append(_evs)
                return x_local, next_attn_in

            if use_3sub and sp_ctx.pop('_v20_sh_act_deferred', False) and sub3 is not None and sub3.shape[-1] == 768:
                # [V20_SHDN_POST2_LAST]
                assert sub1 is not None and sub2 is not None
                x_local, _ = self._v20_shdn_post2.run(
                    sh_act=sub3,
                    w_dn_t_nz=getattr(blk.ffn.shared_experts, '_v20_w_dn_t_nz', None),
                    w_dn_cm=getattr(blk.ffn.shared_experts, '_v20_w_dn_cm', None),
                    sub1=sub1,
                    sub2=sub2,
                    x_local=x_local,
                    norm_post_ffn_w=blk.norm_post_ffn.weight,
                    gt_m=gt_m,
                    eps=blk.norm_post_ffn._eps,
                    x_dst2=x_dst2,
                    ws=sp_ctx.get('laser_ws'),
                )
            elif use_3sub:
                assert sub2 is not None
                x_local = triton_fused_post_res3(
                    x_local,
                    sub1,
                    sub2,
                    blk.norm_post_ffn.weight,
                    gt_m,
                    eps=blk.norm_post_ffn._eps,
                    sub3=sub3,
                    out=x_dst2,
                )
            else:
                x_local = triton_fused_post_res(
                    x_local,
                    sub1,
                    blk.norm_post_ffn.weight,
                    gt_m,
                    eps=blk.norm_post_ffn._eps,
                    sub2=sub2,
                    out=x_dst2,
                )
            _v95_rt_last = getattr(getattr(self, '_v18_moe', None), '_rt', None)
            if _v95_rt_last is not None and hasattr(_v95_rt_last, 'mark_peer_out_dst_free'):
                _v95_rt_last.mark_peer_out_dst_free(stream=torch.npu.current_stream())
            if _evs is not None:
                _evs[8].record()
                _prof.append(_evs)
            return x_local, None

        blk._forward_sp2 = _block_fwd_sp2
        blk._forward_sp2_triton = _block_fwd_sp2_triton
        blk._forward_sp2_triton_w6 = _block_fwd_sp2_triton_w6
        blk.forward = _block_fwd

    def _install_fast_transformer_forward(self, transformer: nn.Module) -> None:
        transformer._intra_req_cache = {}
        transformer._persistent_sp_ctx = None
        transformer._npu_graph_entry = None
        # Pre-stack all blocks' scale_shift_table into [n_blks, 6, H] FP32 for 5-op vectorized AdaLN modulation
        if len(transformer.blocks) > 0 and hasattr(transformer.blocks[0], "scale_shift_table"):
            H_ss = transformer.blocks[0].scale_shift_table.shape[-1] // 6
            transformer._all_scale_shift = torch.stack(
                [b.scale_shift_table.detach().reshape(6, H_ss).float() for b in transformer.blocks],
                dim=0,
            ).contiguous()
        else:
            transformer._all_scale_shift = None
        # NOTE: transformer.norm_out is nn.LayerNorm(elementwise_affine=False), NOT RMSNorm!
        if self.cfg.patch_npu_rmsnorm:
            if hasattr(transformer, "text_embedder") and hasattr(transformer.text_embedder, "norm"):
                _apply_npu_rmsnorm(transformer.text_embedder.norm)

        def clear_request_cache() -> None:
            transformer._intra_req_cache.clear()
            if self._static_moe_send is not None:
                self._static_moe_send.zero_()
            if self._static_moe_recv is not None:
                self._static_moe_recv.zero_()
            if self._static_out2d_pad is not None:
                self._static_out2d_pad.zero_()
            if self._static_peer_out_recv is not None:
                self._static_peer_out_recv.zero_()
            if self._static_ring_kv_pool is not None:
                self._static_ring_kv_pool.zero_()

        transformer.clear_request_cache = clear_request_cache

        def _alloc_sp_ctx(S_real: int, H_dim: int, dev: torch.device) -> dict[str, Any]:
            pad_tok = S_real % 2
            S_pad = S_real + pad_tok
            S_local = S_pad // 2
            top_k = int(transformer.blocks[0].ffn.router.top_k) if hasattr(transformer.blocks[0].ffn, "router") else 8
            num_experts_ctx = int(transformer.blocks[0].ffn.router.num_experts) if hasattr(transformer.blocks[0].ffn, "router") else 128
            local_n_heads = int(transformer.blocks[0].attn.num_heads)
            local_head_dim = int(transformer.blocks[0].attn.head_dim)
            use_w8_laser = bool(
                self.enable_w8_laser_attn
                and (
                    self._mindiesd_laser_op is not None
                    or (self.v15_laser_ok and self.enable_w10_halfrope and ((S_real + 255) // 256) * 256 <= 53248)
                )
                and self.use_triton_fused
                and self.pre_bnsd_qkv
                and S_real >= 4000
                and local_head_dim == 128
                and dev.type == "npu"
                and torch_npu is not None
            )
            use_w7_fa = bool(
                (not use_w8_laser)
                and self.enable_w7_fa1_lse
                and self.use_triton_fused
                and self.pre_bnsd_qkv
                and S_real >= 512
                and local_head_dim == 128
                and dev.type == "npu"
                and torch_npu is not None
                and hasattr(torch_npu, "npu_fusion_attention")
            )
            if use_w8_laser:
                S_fa = ((S_real + 255) // 256) * 256
            elif use_w7_fa:
                S_fa = ((S_real + 127) // 128) * 128
            else:
                S_fa = S_real
            r_pad = S_fa - S_real
            laser_pre_tokens = 2147483647 if r_pad == 0 else r_pad
            laser_in_scale = float(self.laser_input_scale)
            laser_inv_scale = 1.0 / laser_in_scale
            qkv_bufs = None
            qk_fa = None
            q_fa = None
            k_fa = None
            v_fa = None
            out2d_pad = None
            peer_out_recv = None
            use_hr_buf = bool(
                self.enable_w10_halfrope
                and self.use_triton_fused
                and len(transformer.blocks) > 0
                and getattr(transformer.blocks[0].attn, "_ascend_half_split_rope", False)
            )
            use_static_out_p2p = bool(
                self._static_out2d_pad is not None
                and self._static_peer_out_recv is not None
                and max(S_pad, S_fa) <= self._static_out2d_pad.shape[0]
                and S_local <= self._static_peer_out_recv.shape[0]
                and (local_n_heads * local_head_dim) == self._static_out2d_pad.shape[1]
            )
            out2d_full = None
            laser_ws = None
            o_la_buf = None
            ring_ctx = None
            ring_fa_fns = None
            if self.enable_v17_ring_sp2 and use_w8_laser and use_hr_buf and self._t13_ring_op is not None and S_local >= 4000:
                ring_ws_reserve = (160 * 1024 * 1024) if self.enable_v17_ring_l2_calib else 0
                if self._static_ring_ws_arena is None or self._static_ring_ws_arena.numel() < (self.v15_laser_ws_bytes + ring_ws_reserve):
                    self._static_ring_ws_arena = torch.empty((self.v15_laser_ws_bytes + ring_ws_reserve,), device=dev, dtype=torch.uint8)
                    self._ring_l2_off_cache.clear()
                ring_ctx = alloc_ring_sp2_ctx(
                    S_real,
                    rank=self.rank,
                    num_heads=local_n_heads,
                    head_dim=local_head_dim,
                    align=128,
                    device=dev,
                    kv_pool=self._static_ring_kv_pool,
                    v_dtype=torch.float16,
                    alloc_stateful_bufs=True,
                    ws_bytes=self.v15_laser_ws_bytes,
                    ws_arena=self._static_ring_ws_arena,
                    ws_offsets=(0, 0),
                )
                ring_fa_fns = make_t13_ring_sp2_fa_fns(self._t13_ring_op, score_scale=1.0, out_scale=float(laser_in_scale))
                if self.enable_v17_ring_l2_calib and ring_ctx.ws_arena is not None:
                    _l2_key = (ring_ctx.geom.s_ring_fa, int(ring_ctx.k_fa.data_ptr()), int(ring_ctx.k_peer.data_ptr()))
                    _cached_off = self._ring_l2_off_cache.get(_l2_key)
                    if _cached_off is not None:
                        _off0, _off1 = _cached_off
                        ring_ctx.ws_pass0 = ring_ctx.ws_arena[_off0 : _off0 + self.v15_laser_ws_bytes]
                        ring_ctx.ws_pass1 = ring_ctx.ws_arena[_off1 : _off1 + self.v15_laser_ws_bytes]
                    else:
                        # Runs ONCE per shape (during warmup); 0.000 ms on all subsequent timed requests!
                        _g_cal = torch.Generator(device="cpu").manual_seed(20261212 + self.rank)
                        _tile = (torch.randn((1, 1, 256, 128), generator=_g_cal) * 0.25).to(device=dev, dtype=torch.bfloat16)
                        _rep_s = ring_ctx.geom.s_ring_fa // 256
                        _rem_s = ring_ctx.geom.s_ring_fa - _rep_s * 256
                        _qcal = _tile.repeat(1, local_n_heads, _rep_s, 1)
                        if _rem_s > 0:
                            _qcal = torch.cat([_qcal, _tile[:, :, :_rem_s, :].repeat(1, local_n_heads, 1, 1)], dim=2)
                        ring_ctx.q_fa.copy_(_qcal)
                        ring_ctx.k_fa.copy_(_qcal)
                        ring_ctx.k_peer.copy_(_qcal)
                        ring_ctx.v_fa.copy_(_qcal.to(torch.float16))
                        ring_ctx.v_peer.copy_(_qcal.to(torch.float16))
                        del _tile, _qcal
                        _off0, _off1 = calibrate_ring_sp2_l2_workspaces(
                            ring_ctx=ring_ctx,
                            ws_arena=ring_ctx.ws_arena,
                            ws_bytes=self.v15_laser_ws_bytes,
                            pass0_launch=lambda w: self._t13_ring_op(
                                ring_ctx.q_fa, ring_ctx.k_fa, ring_ctx.v_fa, ring_ctx.out2d_full, w,
                                ring_ctx.geom.pad_my, 1.0, float(laser_in_scale), True, 1,
                                ring_ctx.o_state_fp32, ring_ctx.m_state_fp16, ring_ctx.l_state_fp32),
                            pass1_launch=lambda w: self._t13_ring_op(
                                ring_ctx.q_fa, ring_ctx.k_peer, ring_ctx.v_peer, ring_ctx.out2d_full, w,
                                ring_ctx.geom.pad_peer, 1.0, float(laser_in_scale), True, 2,
                                ring_ctx.o_state_fp32, ring_ctx.m_state_fp16, ring_ctx.l_state_fp32),
                        )
                        self._ring_l2_off_cache[_l2_key] = (_off0, _off1)
                        _worker_trace(f"R{self.rank} RING_L2_CALIB_ONCE S_fa={ring_ctx.geom.s_ring_fa} off0={_off0>>20}MiB off1={_off1>>20}MiB")
                q_fa, k_fa, v_fa = ring_ctx.q_fa, ring_ctx.k_fa, ring_ctx.v_fa
                out2d_full = ring_ctx.out2d_full
                out2d_pad = out2d_full[:S_local]
                laser_ws = ring_ctx.ws_pass0
            elif use_w8_laser:
                qk_laser_dt = torch.float16 if getattr(self, "laser_fp16_qk", False) else torch.bfloat16
                _arena = getattr(self, "_l2_arena", None)
                _use_l2_arena = bool(
                    getattr(self, "enable_l2_arena", False)
                    and _arena is not None
                    and use_hr_buf
                    and self.v15_laser_ok
                    and self.v15_laser_out_2d
                    and qk_laser_dt == _arena.q_dtype
                    and S_fa <= _arena.s_max
                    and (
                        _arena._external_out_buf is None
                        or S_fa <= int(_arena._external_out_buf.shape[0])
                    )
                    and (not use_static_out_p2p or _arena._external_out_buf is self._static_out2d_pad or (_arena._external_out_buf is not None and _arena._external_out_buf is getattr(self, "_v92_cal_out_buf", None)))
                )
                if _use_l2_arena:
                    q_fa, k_fa, v_fa, out2d_full, laser_ws = (_arena.views_for(S_fa, pad=(S_fa - S_real)) if 'pad' in _arena.views_for.__code__.co_varnames else _arena.views_for(S_fa))
                    if self._t10_bf16 and v_fa.dtype != torch.bfloat16:
                        v_fa = v_fa.view(torch.bfloat16)
                    out2d_pad = out2d_full[:S_pad]
                    if not getattr(self, "_l2_arena_trace_logged", False):
                        self._l2_arena_trace_logged = True
                        _worker_trace(
                            f"R{self.rank} l2_arena_ACTIVE S_fa={S_fa} "
                            f"q={hex(q_fa.data_ptr())} k={hex(k_fa.data_ptr())} "
                            f"v={hex(v_fa.data_ptr())} ws={hex(laser_ws.data_ptr())}"
                        )
                else:
                    if use_hr_buf:
                        q_fa = torch.empty((1, local_n_heads, S_fa, local_head_dim), device=dev, dtype=qk_laser_dt)
                        k_fa = torch.empty((1, local_n_heads, S_fa, local_head_dim), device=dev, dtype=qk_laser_dt)
                    else:
                        qk_fa = torch.empty((1, 2 * local_n_heads, S_fa, local_head_dim), device=dev, dtype=qk_laser_dt)
                    v_fa = torch.empty((1, local_n_heads, S_fa, local_head_dim), device=dev,
                                       dtype=torch.bfloat16 if self._t10_bf16 and use_hr_buf else torch.float16)
                    if use_static_out_p2p:
                        out2d_full = self._static_out2d_pad[:S_fa]
                        out2d_pad = out2d_full[:S_pad]
                    else:
                        out2d_full = torch.empty((S_fa, local_n_heads * local_head_dim), device=dev, dtype=torch.bfloat16)
                        out2d_pad = out2d_full[:S_pad]
                    if self.v15_laser_ok:
                        reserve = (1 << 20) if self._v5_phase and use_hr_buf else 0
                        laser_ws = torch.empty((self.v15_laser_ws_bytes + reserve,), device=dev, dtype=torch.uint8)
                        if self._v5_phase and use_hr_buf:
                            from .turn7_placement import displacement
                            shift = displacement("phase", S_fa, laser_ws.data_ptr(), k_fa.data_ptr())
                            laser_ws = laser_ws[shift:shift+self.v15_laser_ws_bytes]
                        if not self.v15_laser_out_2d:
                            o_la_buf = torch.empty((1, local_n_heads, S_fa, local_head_dim), device=dev, dtype=torch.bfloat16)
            elif use_w7_fa:
                if use_hr_buf:
                    q_fa = torch.empty((1, local_n_heads, S_fa, local_head_dim), device=dev, dtype=torch.bfloat16)
                    k_fa = torch.empty((1, local_n_heads, S_fa, local_head_dim), device=dev, dtype=torch.bfloat16)
                else:
                    qk_fa = torch.empty((1, 2 * local_n_heads, S_fa, local_head_dim), device=dev, dtype=torch.bfloat16)
                v_fa = torch.empty((1, local_n_heads, S_fa, local_head_dim), device=dev, dtype=torch.bfloat16)
                out2d_pad = (
                    self._static_out2d_pad[:S_pad]
                    if use_static_out_p2p
                    else torch.empty((S_pad, local_n_heads * local_head_dim), device=dev, dtype=torch.bfloat16)
                )
            elif self.use_triton_fused and self.pre_bnsd_qkv and local_head_dim == 128:
                qkv_bufs = (
                    torch.empty((1, local_n_heads, S_real, local_head_dim), device=dev, dtype=torch.bfloat16),
                    torch.empty((1, local_n_heads, S_real, local_head_dim), device=dev, dtype=torch.bfloat16),
                    torch.empty((1, local_n_heads, S_real, local_head_dim), device=dev, dtype=torch.bfloat16),
                )
            if (use_w8_laser or use_w7_fa) and self.enable_w10_p2p_out and self.world_size == 2:
                peer_out_recv = (
                    self._static_peer_out_recv[:S_local]
                    if use_static_out_p2p
                    else torch.empty((S_local, local_n_heads * local_head_dim), device=dev, dtype=torch.bfloat16)
                )
            return {
                "S_real": S_real,
                "S_pad": S_pad,
                "S_local": S_local,
                "pad_tok": pad_tok,
                "use_w8_laser": use_w8_laser,
                "laser_pre_tokens": laser_pre_tokens,
                "laser_in_scale": laser_in_scale,
                "laser_inv_scale": laser_inv_scale,
                "use_w7_fa": use_w7_fa,
                "S_fa": S_fa,
                "r_pad": r_pad,
                "qk_fa": qk_fa,
                "q_fa": q_fa,
                "k_fa": k_fa,
                "v_fa": v_fa,
                "out2d_pad": out2d_pad,
                "out2d_full": out2d_full,
                "laser_ws": laser_ws,
                "ring_ctx": ring_ctx,
                "ring_fa_fns": ring_fa_fns,
                "_ring_rope_key": None,
                "_ring_qkv_ready": False,
                "o_la_buf": o_la_buf,
                "router_f32": (
                    torch.empty((S_local, H_dim), device=dev, dtype=torch.float32)
                    if self.enable_v15_post1_router_f32
                    else None
                ),
                "peer_out_recv": peer_out_recv,
                "cos_fa": None,
                "sin_fa": None,
                "cos_half_fa": None,
                "sin_half_fa": None,
                "ag_buf": torch.empty((S_pad, H_dim), device=dev, dtype=torch.bfloat16),
                "rs_buf": torch.empty((S_local, H_dim), device=dev, dtype=torch.bfloat16),
                "idx_buf": torch.empty((S_pad, top_k), device=dev, dtype=torch.int32),
                "sc_buf": torch.empty((S_pad, top_k), device=dev, dtype=torch.bfloat16),
                "idx_loc_buf": torch.empty((S_local, top_k), device=dev, dtype=torch.int32) if self.enable_w13_ep2_moe else None,
                "sc_loc_buf": torch.empty((S_local, top_k), device=dev, dtype=torch.bfloat16) if self.enable_w13_ep2_moe else None,
                "ridx_c_buf": torch.empty((S_pad * top_k,), device=dev, dtype=torch.int32) if self.enable_w13_ep2_moe else None,
                "probs_m_buf": torch.empty((S_pad, top_k), device=dev, dtype=torch.bfloat16) if self.enable_w13_ep2_moe else None,
                "act_buf_ep": (
                    torch.empty((S_pad * top_k, 768), device=dev, dtype=torch.bfloat16)
                    if (self.enable_w13_ep2_moe and self._w13_ep2_swiglu_ok)
                    else None
                ),
                "zero_sc": torch.zeros((), device=dev, dtype=torch.bfloat16) if self.enable_w13_ep2_moe else None,
                "route_pool": self._t9.reserve_routes(S_local, dev),
                "ep2_lut": (
                    torch.tensor(
                        [((i & 1) * (num_experts_ctx // 2)) + (i >> 1) for i in range(num_experts_ctx)],
                        device=dev,
                        dtype=torch.int32,
                    )
                    if self.enable_w13_ep2_moe
                    else None
                ),
                "rpack_buf": torch.empty((S_pad, 2 * top_k), device=dev, dtype=torch.int16),
                "proj_ag_buf": (
                    torch.empty((S_pad, int(transformer.proj_out.out_features)), device=dev, dtype=torch.bfloat16)
                    if self.enable_w16_split_io
                    else None
                ),
                "qkv_bufs": qkv_bufs,
                "x_ping": torch.empty((S_local, H_dim), device=dev, dtype=torch.bfloat16),
                "x_pong": torch.empty((S_local, H_dim), device=dev, dtype=torch.bfloat16),
                "in_buf": torch.empty((S_local, H_dim), device=dev, dtype=torch.bfloat16),
                "pad_zero": torch.zeros((1, H_dim), device=dev, dtype=torch.bfloat16) if pad_tok else None,
                "out_pad_zero": torch.zeros((1, local_n_heads * local_head_dim), device=dev, dtype=torch.bfloat16) if pad_tok else None,
            }

        def _run_w6_core(
            lat_in: torch.Tensor,
            t_in: torch.Tensor,
            text_proj_in: torch.Tensor,
            cos_in: torch.Tensor,
            sin_in: torch.Tensor,
            sp_ctx: dict[str, Any],
            grid_t: int,
            grid_h: int,
            grid_w: int,
            pt: int,
            ph: int,
            pw: int,
            C: int,
            T: int,
            H: int,
            W: int,
            n_video: int,
        ) -> torch.Tensor:
            S_local = sp_ctx["S_local"]
            x_local = sp_ctx["x_ping"]
            _v152_loc_bf16 = sp_ctx.get("_v152_lat_loc_bf16")
            if self.enable_w16_split_io and self.world_size == 2 and S_local <= n_video:
                if _v152_loc_bf16 is not None:
                    if self.rank == 0:
                        x_local.copy_(transformer.patch_embedder(_v152_loc_bf16))
                    else:
                        n_vid_r1 = n_video - S_local
                        if n_vid_r1 > 0:
                            x_local[:n_vid_r1].copy_(transformer.patch_embedder(_v152_loc_bf16))
                elif getattr(self, "_v29_n1_patchify_ok", False) and os.environ.get("ENABLE_V29_N1_PATCHIFY", "0") == "1":
                    from .nonlayer_zero_drift import fast_patchify_local_slice as _v29_fpls
                    if self.rank == 0:
                        _loc_p = _v29_fpls(lat_in, grid_t=grid_t, grid_h=grid_h, grid_w=grid_w, pt=pt, ph=ph, pw=pw, C=C, start_patch=0, end_patch=S_local)
                        x_local.copy_(transformer.patch_embedder(_loc_p))
                    else:
                        n_vid_r1 = n_video - S_local
                        if n_vid_r1 > 0:
                            _loc_p = _v29_fpls(lat_in, grid_t=grid_t, grid_h=grid_h, grid_w=grid_w, pt=pt, ph=ph, pw=pw, C=C, start_patch=S_local, end_patch=n_video)
                            x_local[:n_vid_r1].copy_(transformer.patch_embedder(_loc_p))
                else:
                    lat_patches = (
                        lat_in.view(1, C, grid_t, pt, grid_h, ph, grid_w, pw)
                        .permute(0, 2, 4, 6, 3, 5, 7, 1)
                        .reshape(n_video, pt * ph * pw * C)
                        .to(torch.bfloat16)
                    )
                    if self.rank == 0:
                        x_local.copy_(transformer.patch_embedder(lat_patches[:S_local]))
                    else:
                        n_vid_r1 = n_video - S_local
                        if n_vid_r1 > 0:
                            x_local[:n_vid_r1].copy_(transformer.patch_embedder(lat_patches[S_local:n_video]))
                if self.rank != 0:
                    n_vid_r1 = n_video - S_local
                    txt_2d = text_proj_in.squeeze(0)
                    t_len_r1 = int(txt_2d.shape[0])
                    x_local[n_vid_r1 : n_vid_r1 + t_len_r1].copy_(txt_2d)
                    if sp_ctx["pad_tok"]:
                        x_local[n_vid_r1 + t_len_r1 :].zero_()
                H_dim = int(x_local.shape[1])
            else:
                x = (
                    lat_in.view(1, C, grid_t, pt, grid_h, ph, grid_w, pw)
                    .permute(0, 2, 4, 6, 3, 5, 7, 1)
                    .reshape(1, n_video, pt * ph * pw * C)
                )
                x = transformer.patch_embedder(x.to(torch.bfloat16))
                joint_2d = torch.cat([x, text_proj_in], dim=1).squeeze(0)
                if sp_ctx["pad_tok"]:
                    joint_2d = torch.cat([joint_2d, sp_ctx["pad_zero"]], dim=0)
                x_local.copy_(joint_2d[self.rank * S_local : (self.rank + 1) * S_local])
                H_dim = joint_2d.shape[1]

            t_proj = transformer.time_proj(t_in.reshape(-1)).to(dtype=torch.float32)
            t_emb = transformer.time_embedder(t_proj)
            temb6 = transformer.time_modulation(t_emb)

            n_blks = len(transformer.blocks)
            m_all = temb6.view(1, 6, H_dim) + transformer._all_scale_shift
            m_sh_a = m_all[:, 0, :].contiguous()
            m_sc_a = (m_all[:, 1, :] + 1.0).contiguous()
            m_gt_a = m_all[:, 2, :].tanh().contiguous()
            m_sh_m = m_all[:, 3, :].contiguous()
            m_sc_m = (m_all[:, 4, :] + 1.0).contiguous()
            m_gt_m = m_all[:, 5, :].tanh().contiguous()

            b0 = transformer.blocks[0]
            _v93_qkv = getattr(self, "_v93_qkv_pull", None)
            _v93_qkv_b = getattr(self, "_v18_qkv", None)
            _v93_can = bool(
                _v93_qkv is not None
                and _v93_qkv_b is not None
                and (getattr(_v93_qkv_b, "_supports_v93_and_shift", False) or hasattr(_v93_qkv_b, "k_shift"))
                and sp_ctx.get("use_w8_laser", False)
                and sp_ctx.get("use_hr_buf", False)
                and int(sp_ctx.get("S_fa", 0)) <= 53248
                and not (self.enable_v17_ring_sp2 and sp_ctx.get("ring_ctx") is not None and self._t13_ring_op is not None)
                and (S_local * H_dim * 2) <= int(_v93_qkv.slot_bytes)
            )
            sp_ctx["_v93_qkv_enabled"] = _v93_can
            sp_ctx["_v93_qkv_frame"] = None
            if _v93_can:
                _rx93 = sp_ctx.get("_v93_qkv_peer_rx")
                if _rx93 is None or tuple(_rx93.shape) != (S_local, H_dim):
                    _rx93 = torch.empty((S_local, H_dim), dtype=x_local.dtype, device=x_local.device)
                    sp_ctx["_v93_qkv_peer_rx"] = _rx93
                _f93_0, _tx93_0 = _v93_qkv.acquire_producer_slot(S_local, H_dim)
                attn_in_local = triton_fused_adaln(
                    x_local, b0.norm1.weight, m_sc_a[0], m_sh_a[0], eps=b0.norm1._eps, out=_tx93_0
                )
                sp_ctx["_v93_qkv_frame"] = _f93_0
            else:
                attn_in_local = triton_fused_adaln(
                    x_local, b0.norm1.weight, m_sc_a[0], m_sh_a[0], eps=b0.norm1._eps, out=sp_ctx["in_buf"]
                )
            do_prof = bool(
                getattr(self, "profile_layer", False)
                and self.rank == 0
                and self.device.type == "npu"
                and sp_ctx.get("use_w8_laser", False)
                and not sp_ctx.get("_prof_done", False)
                and sp_ctx.get("_step_cnt", 0) == 1
            )
            sp_ctx["_step_cnt"] = sp_ctx.get("_step_cnt", 0) + 1
            prof_list: list[Any] = []
            sp_ctx["_ring_qkv_ready"] = False
            sp_ctx.pop("_v154_early_p2p", None)
            trial = getattr(self, "_v15_layer_trial", None)
            for i, blk in enumerate(transformer.blocks):
                has_nxt = (i + 1) < n_blks
                nxt_blk = transformer.blocks[i + 1] if has_nxt else None
                sp_ctx["_prof"] = prof_list if (do_prof and 4 <= i < 8) else None
                if trial is not None:
                    sp_ctx["_prof"] = trial(sp_ctx, i)
                # [P0_08_LAYER_EVENT_POOL_SCOPE] Outer retirement fence AFTER Post2 & deferred work_out
                _v49_pool = getattr(self, "_v49r4_event_pool", None)
                if _v49_pool is not None:
                    _v49_pool.begin_layer()
                try:
                    x_local, attn_in_local = blk._forward_sp2_triton_w6(
                        x_local,
                        attn_in_local,
                        m_sh_a[i],
                        m_sc_a[i],
                        m_gt_a[i],
                        m_sh_m[i],
                        m_sc_m[i],
                        m_gt_m[i],
                        nxt_blk,
                        m_sh_a[i + 1] if has_nxt else None,
                        m_sc_a[i + 1] if has_nxt else None,
                        cos_in,
                        sin_in,
                        sp_ctx,
                    )
                    if _v49_pool is not None:
                        _v49_pool.end_layer(stream=torch.npu.current_stream(self.device) if self.device.type == "npu" else None)
                except BaseException:
                    _v154_leaked = sp_ctx.pop("_v154_early_p2p", None)
                    if _v154_leaked is not None:
                        from .v154_rpp_early_p2p import drain_early_p2p_state as _v154_drain_exc
                        _v154_drain_exc(_v154_leaked)
                    if _v49_pool is not None:
                        _v49_pool.abort_active_layer(sync_fn=self._sync)
                    raise
            _v49_pool_end = getattr(self, "_v49r4_event_pool", None)
            if _v49_pool_end is not None and not sp_ctx.get("_v152_defer_drain", False):
                _v49_pool_end.drain_all()
            _v92_end = getattr(self, "_v92_post_pull", None)
            if _v92_end is not None:
                _v92_end.clear_transient_refs()
            _v154_left = sp_ctx.pop("_v154_early_p2p", None)
            if _v154_left is not None:
                from .v154_rpp_early_p2p import drain_early_p2p_state as _v154_drain_end
                _v154_drain_end(_v154_left)
            _v93_end = getattr(self, "_v93_qkv_pull", None)
            if _v93_end is not None:
                _v93_end.clear_transient_refs()
            sp_ctx["_prof"] = None
            if do_prof and prof_list:
                torch.npu.synchronize(self.device)
                names = ("attn_pre", "attn_core", "attn_post", "post1", "moe_pre", "moe_gmm", "moe_rs", "post2")
                avgs = []
                for k_i in range(8):
                    vals = [evs[k_i].elapsed_time(evs[k_i + 1]) for evs in prof_list]
                    avgs.append(sum(vals) / len(vals))
                tot_l = sum(avgs)
                summary = " ".join(f"{nm}={v:.2f}" for nm, v in zip(names, avgs))
                _worker_trace(
                    f"LAYER_PROFILE S_real={sp_ctx['S_real']} S_fa={sp_ctx['S_fa']} qk_fp16={self.laser_fp16_qk} total={tot_l:.2f}ms (x384={tot_l*0.384:.2f}s) | {summary}"
                )
                sp_ctx["_prof_done"] = True

            out_mod = transformer.norm_out_modulation(t_emb).view(1, 2, H_dim)
            out_shift, out_scale = out_mod[:, 0, :], out_mod[:, 1, :]
            proj_ag_buf = sp_ctx.get("proj_ag_buf")
            if self.enable_w16_split_io and proj_ag_buf is not None:
                _v152_ret_loc = bool(sp_ctx.get("_v152_return_local_v", False) and self.world_size == 2 and 0 < S_local < n_video)
                if _v152_ret_loc:
                    _n_vid_loc = S_local if self.rank == 0 else max(0, n_video - S_local)
                    _x_vid = x_local[:_n_vid_loc]
                    _h_reuse = sp_ctx["in_buf"][:_n_vid_loc]
                    _h_out = _h_reuse if (_h_reuse.data_ptr() != _x_vid.data_ptr()) else None
                    if getattr(self, "_v29_n1_norm_out_ok", False) and os.environ.get("ENABLE_V29_N1_NORM_OUT", "0") == "1":
                        from .nonlayer_zero_drift import triton_fused_layernorm_adaln as _v29_flna
                        h_loc = _v29_flna(_x_vid, out_scale, out_shift, eps=float(getattr(transformer.norm_out, "eps", 1e-6)), out=_h_out)
                    else:
                        h_loc = (transformer.norm_out(_x_vid.float()) * (1.0 + out_scale) + out_shift).to(torch.bfloat16)
                    return transformer.proj_out(h_loc)
                if getattr(self, "_v29_n1_norm_out_ok", False) and os.environ.get("ENABLE_V29_N1_NORM_OUT", "0") == "1":
                    from .nonlayer_zero_drift import triton_fused_layernorm_adaln as _v29_flna
                    _h_reuse = sp_ctx["in_buf"]
                    _h_out = _h_reuse if (_h_reuse.data_ptr() != x_local.data_ptr()) else None
                    h_loc = _v29_flna(x_local, out_scale, out_shift, eps=float(getattr(transformer.norm_out, "eps", 1e-6)), out=_h_out)
                else:
                    h_loc = (transformer.norm_out(x_local.float()) * (1.0 + out_scale) + out_shift).to(torch.bfloat16)
                proj_loc = transformer.proj_out(h_loc)
                dist.all_gather_into_tensor(proj_ag_buf, proj_loc.contiguous(), group=self.tp_group)
                projected = proj_ag_buf[:n_video].unsqueeze(0)
            else:
                dist.all_gather_into_tensor(sp_ctx["ag_buf"], x_local, group=self.tp_group)
                video_out = sp_ctx["ag_buf"][:n_video].unsqueeze(0)
                video_out = (transformer.norm_out(video_out.float()) * (1.0 + out_scale.unsqueeze(1)) + out_shift.unsqueeze(1)).to(torch.bfloat16)
                projected = transformer.proj_out(video_out)
            return (
                projected.view(1, grid_t, grid_h, grid_w, pt, ph, pw, C)
                .permute(0, 7, 1, 4, 2, 5, 3, 6)
                .reshape(1, C, T, H, W)
                .float()
            )

        def _fast_fwd(
            hidden_states: torch.Tensor,
            timestep: torch.Tensor,
            encoder_hidden_states: torch.Tensor,
        ) -> torch.Tensor:
            B, C, T, H, W = hidden_states.shape
            pt, ph, pw = transformer.config.patch_size
            grid_t, grid_h, grid_w = T // pt, H // ph, W // pw
            n_video = grid_t * grid_h * grid_w
            text_len = encoder_hidden_states.shape[1]

            text_proj = transformer.text_embedder(encoder_hidden_states.to(torch.bfloat16))
            cache = transformer._intra_req_cache
            cache_key = (grid_t, grid_h, grid_w, text_len)
            cached_entry = cache.get(cache_key)
            if cached_entry is not None:
                rotary_emb, rotary_fa, rotary_half_fa = cached_entry
            else:
                use_half_rope = bool(
                    len(transformer.blocks) > 0
                    and getattr(transformer.blocks[0].attn, "_ascend_half_split_rope", False)
                )
                S_cur = n_video + text_len
                # [V28_P0_4_DIRECT_HR_GUARD] Require full W6 + W8-Laser preconditions so 2D rotary_emb never enters 4D fallback!
                _w6_ok_hr = bool(
                    self.enable_sp_mod
                    and self.tp_group is not None
                    and B == 1
                    and self.use_triton_fused
                    and self.enable_w6_overlap
                    and transformer._all_scale_shift is not None
                    and len(transformer.blocks) > 0
                    and int(transformer.blocks[0].attn.head_dim) == 128
                )
                _w8_backend_ok_hr = bool(
                    self._mindiesd_laser_op is not None
                    or (self.v15_laser_ok and self.enable_w10_halfrope and ((S_cur + 255) // 256) * 256 <= 53248)
                )
                _use_direct_hr = bool(
                    os.environ.get("ENABLE_V148_DIRECT_HALF_ROPE", "1") == "1"
                    and use_half_rope
                    and _w6_ok_hr
                    and self.pre_bnsd_qkv
                    and self.device.type == "npu"
                    and torch_npu is not None
                    and self.enable_w8_laser_attn
                    and self.enable_w10_halfrope
                    and _w8_backend_ok_hr
                    and S_cur >= 4000
                    and getattr(self, "_v18_qkv", None) is not None
                )
                if _use_direct_hr:
                    from .v148_direct_half_rope import build_half_rope_cpu_ordered as _v148_bhr
                    S_fa = ((S_cur + 255) // 256) * 256
                    _cs_dev = _v148_bhr(
                        transformer.rope,
                        grid_t=grid_t, grid_h=grid_h, grid_w=grid_w,
                        text_len=text_len, s_fa=S_fa, order="thw",
                    ).to(hidden_states.device, non_blocking=True)
                    rotary_half_fa = (_cs_dev[0], _cs_dev[1])
                    rotary_fa = None
                    rotary_emb = rotary_half_fa
                else:
                    tt = torch.arange(grid_t, device="cpu", dtype=torch.int64) + (text_len + 1)
                    hh = torch.arange(grid_h, device="cpu", dtype=torch.int64)
                    ww = torch.arange(grid_w, device="cpu", dtype=torch.int64)
                    grid = torch.stack(torch.meshgrid(tt, hh, ww, indexing="ij"), dim=-1).flatten(0, 2)
                    text_t = torch.arange(text_len, device="cpu", dtype=torch.int64) + 1
                    text_pos = torch.stack([text_t, torch.zeros_like(text_t), torch.zeros_like(text_t)], dim=-1)
                    pos_ids = torch.cat([grid, text_pos], dim=0)
                    freqs_cis = transformer.rope(pos_ids).unsqueeze(0)
                    if use_half_rope:
                        cos_h_cpu = freqs_cis.real[0].to(torch.bfloat16).contiguous()
                        sin_h_cpu = freqs_cis.imag[0].to(torch.bfloat16).contiguous()
                        cos_cpu = torch.cat([cos_h_cpu, cos_h_cpu], dim=-1).unsqueeze(0).unsqueeze(2).contiguous()
                        sin_cpu = torch.cat([sin_h_cpu, sin_h_cpu], dim=-1).unsqueeze(0).unsqueeze(2).contiguous()
                    else:
                        cos_h_cpu = None
                        sin_h_cpu = None
                        cos_cpu, sin_cpu = precompute_rope_cos_sin(freqs_cis, dtype=torch.bfloat16)
                    rotary_fa = None
                    rotary_half_fa = None
                    if self.pre_bnsd_qkv and self.device.type == "npu" and torch_npu is not None and (
                        hasattr(torch_npu, "npu_fusion_attention") or hasattr(torch_npu, "npu_fused_infer_attention_score_v2")
                    ):
                        if self.enable_w8_laser_attn and S_cur >= 4000:
                            S_fa = ((S_cur + 255) // 256) * 256
                        elif self.enable_w7_fa1_lse and S_cur >= 512:
                            S_fa = ((S_cur + 127) // 128) * 128
                        else:
                            S_fa = S_cur
                        if use_half_rope and cos_h_cpu is not None and sin_h_cpu is not None:
                            half_d = int(cos_h_cpu.shape[-1])
                            if S_fa > S_cur:
                                ch_pad = torch.ones((S_fa, half_d), dtype=torch.bfloat16)
                                sh_pad = torch.zeros((S_fa, half_d), dtype=torch.bfloat16)
                                ch_pad[:S_cur] = cos_h_cpu
                                sh_pad[:S_cur] = sin_h_cpu
                            else:
                                ch_pad, sh_pad = cos_h_cpu, sin_h_cpu
                            rotary_half_fa = (
                                ch_pad.to(hidden_states.device, non_blocking=True),
                                sh_pad.to(hidden_states.device, non_blocking=True),
                            )
                        if S_fa > S_cur:
                            D_r = int(cos_cpu.shape[-1])
                            cos_pad = torch.ones((1, 1, S_fa, D_r), dtype=torch.bfloat16)
                            sin_pad = torch.zeros((1, 1, S_fa, D_r), dtype=torch.bfloat16)
                            cos_pad[:, :, :S_cur, :] = cos_cpu.transpose(1, 2)
                            sin_pad[:, :, :S_cur, :] = sin_cpu.transpose(1, 2)
                            cos_fa_dev = cos_pad.to(hidden_states.device, non_blocking=True)
                            sin_fa_dev = sin_pad.to(hidden_states.device, non_blocking=True)
                            rotary_fa = (cos_fa_dev, sin_fa_dev)
                            rotary_emb = (cos_fa_dev[:, :, :S_cur, :], sin_fa_dev[:, :, :S_cur, :])
                        else:
                            cos_dev = cos_cpu.transpose(1, 2).contiguous().to(hidden_states.device, non_blocking=True)
                            sin_dev = sin_cpu.transpose(1, 2).contiguous().to(hidden_states.device, non_blocking=True)
                            rotary_emb = (cos_dev, sin_dev)
                            rotary_fa = rotary_emb
                    else:
                        rotary_emb = (
                            cos_cpu.to(hidden_states.device, non_blocking=True),
                            sin_cpu.to(hidden_states.device, non_blocking=True),
                        )
                cache[cache_key] = (rotary_emb, rotary_fa, rotary_half_fa)

            # Wave 6 Fast Path: Full-Overlap Zero-Copy SP2 + Vectorized Modulations + Optional Full-Step NPUGraph
            use_w6_path = (
                self.enable_sp_mod
                and self.tp_group is not None
                and B == 1
                and self.use_triton_fused
                and self.pre_bnsd_qkv
                and self.enable_w6_overlap
                and transformer._all_scale_shift is not None
                and int(transformer.blocks[0].attn.head_dim) == 128
            )
            if use_w6_path:
                S_real = n_video + text_len
                H_dim = int(text_proj.shape[-1])
                shape_key = (C, T, H, W, text_len)

                if self.enable_npu_graph and hasattr(torch.npu, "NPUGraph"):
                    seen_map = getattr(transformer, "_shape_seen_req", None)
                    if seen_map is None:
                        seen_map = {}
                        transformer._shape_seen_req = seen_map
                    seen_req_key = getattr(transformer, "_last_seen_req_key", None)
                    if seen_req_key != cache_key:
                        seen_map[shape_key] = seen_map.get(shape_key, 0) + 1
                        transformer._last_seen_req_key = cache_key
                    if seen_map.get(shape_key, 0) >= getattr(self, "npu_graph_min_seen", 1):
                        entry = transformer._npu_graph_entry
                        if entry is None or entry["shape_key"] != shape_key:
                            if entry is not None:
                                transformer._npu_graph_entry = None
                                del entry
                                gc.collect()
                                torch.npu.empty_cache()
                            sp_ctx = _alloc_sp_ctx(S_real, H_dim, hidden_states.device)
                            if (sp_ctx["use_w8_laser"] or sp_ctx["use_w7_fa"]) and rotary_fa is not None:
                                sp_ctx["cos_fa"] = rotary_fa[0].clone().contiguous()
                                sp_ctx["sin_fa"] = rotary_fa[1].clone().contiguous()
                            if (sp_ctx["use_w8_laser"] or sp_ctx["use_w7_fa"]) and rotary_half_fa is not None:
                                sp_ctx["cos_half_fa"] = rotary_half_fa[0].clone().contiguous()
                                sp_ctx["sin_half_fa"] = rotary_half_fa[1].clone().contiguous()
                            entry = {
                                "shape_key": shape_key,
                                "sp_ctx": sp_ctx,
                                "in_lat": hidden_states.clone().contiguous(),
                                "in_t": timestep.clone().contiguous(),
                                "in_text": text_proj.clone().contiguous(),
                                "in_cos": rotary_emb[0].clone().contiguous(),
                                "in_sin": rotary_emb[1].clone().contiguous(),
                                "graph": None,
                                "out": None,
                                "last_req_key": cache_key,
                                "warmed": False,
                            }
                            transformer._npu_graph_entry = entry
                        else:
                            entry["in_lat"].copy_(hidden_states)
                            entry["in_t"].copy_(timestep)
                            # Always refresh text_proj even for same-length different prompts (prevents stale conditioning)
                            entry["in_text"].copy_(text_proj)
                            if entry["last_req_key"] != cache_key:
                                entry["in_cos"].copy_(rotary_emb[0])
                                entry["in_sin"].copy_(rotary_emb[1])
                                sp_c = entry["sp_ctx"]
                                if (sp_c["use_w8_laser"] or sp_c["use_w7_fa"]) and rotary_fa is not None and sp_c["cos_fa"] is not None:
                                    sp_c["cos_fa"].copy_(rotary_fa[0])
                                    sp_c["sin_fa"].copy_(rotary_fa[1])
                                if (sp_c["use_w8_laser"] or sp_c["use_w7_fa"]) and rotary_half_fa is not None and sp_c["cos_half_fa"] is not None:
                                    sp_c["cos_half_fa"].copy_(rotary_half_fa[0])
                                    sp_c["sin_half_fa"].copy_(rotary_half_fa[1])
                                entry["last_req_key"] = cache_key

                        if not entry["warmed"]:
                            s_cap = torch.npu.Stream()
                            s_cap.wait_stream(torch.npu.current_stream())
                            with torch.npu.stream(s_cap):
                                out0 = _run_w6_core(
                                    entry["in_lat"], entry["in_t"], entry["in_text"],
                                    entry["in_cos"], entry["in_sin"], entry["sp_ctx"],
                                    grid_t, grid_h, grid_w, pt, ph, pw, C, T, H, W, n_video,
                                )
                            torch.npu.current_stream().wait_stream(s_cap)
                            entry["warmed"] = True
                            return out0

                        if entry["graph"] is None:
                            try:
                                dist.barrier(self.tp_group)
                                torch.npu.synchronize(self.device)
                                gc.collect()
                                torch.npu.empty_cache()
                                t_cap0 = time.perf_counter()
                                g = torch.npu.NPUGraph()
                                with torch.npu.graph(g):
                                    static_out = _run_w6_core(
                                        entry["in_lat"], entry["in_t"], entry["in_text"],
                                        entry["in_cos"], entry["in_sin"], entry["sp_ctx"],
                                        grid_t, grid_h, grid_w, pt, ph, pw, C, T, H, W, n_video,
                                    )
                                g.replay()
                                torch.npu.synchronize(self.device)
                                cap_s = time.perf_counter() - t_cap0
                                entry["graph"] = g
                                entry["out"] = static_out
                                _worker_trace(f"R{self.rank} NPUGraph CAPTURED shape={shape_key} S={S_real} in {cap_s:.2f}s")
                                logger.info("[Rank %d] Captured full 48-layer NPUGraph for shape=%s (S=%d) in %.2fs.", self.rank, shape_key, S_real, cap_s)
                                return static_out.clone()
                            except Exception as exc:
                                _worker_trace(f"R{self.rank} NPUGraph FAIL: {str(exc)[:180]}")
                                logger.warning("[Rank %d] NPUGraph capture failed (%s); falling back to eager W6.", self.rank, exc)
                                self.enable_npu_graph = False
                                transformer._npu_graph_entry = None
                                gc.collect()
                                torch.npu.empty_cache()
                        else:
                            entry["graph"].replay()
                            return entry["out"].clone()

                # Eager W6/W7/W18 path: reuse scratch workspace across back-to-back requests (freed on idle!)
                if getattr(self, "enable_w18_persistent_sp_ctx", False):
                    sp_ctx = getattr(transformer, "_persistent_sp_ctx", None)
                    if sp_ctx is None or sp_ctx["S_real"] != S_real or sp_ctx["ag_buf"].shape[1] != H_dim:
                        transformer._persistent_sp_ctx = None
                        sp_ctx = _alloc_sp_ctx(S_real, H_dim, hidden_states.device)
                        transformer._persistent_sp_ctx = sp_ctx
                    else:
                        sp_ctx["_step_cnt"] = 0
                        sp_ctx["_prof_done"] = False
                else:
                    sp_ctx = cache.get("sp_ctx")
                    if sp_ctx is None or sp_ctx["S_real"] != S_real:
                        sp_ctx = _alloc_sp_ctx(S_real, H_dim, hidden_states.device)
                        cache["sp_ctx"] = sp_ctx
                if (sp_ctx["use_w8_laser"] or sp_ctx["use_w7_fa"]) and rotary_fa is not None:
                    sp_ctx["cos_fa"], sp_ctx["sin_fa"] = rotary_fa
                if (sp_ctx["use_w8_laser"] or sp_ctx["use_w7_fa"]) and rotary_half_fa is not None:
                    sp_ctx["cos_half_fa"], sp_ctx["sin_half_fa"] = rotary_half_fa
                    _rctx = sp_ctx.get("ring_ctx")
                    if _rctx is not None:
                        _rkey = (S_real, id(rotary_half_fa[0]))
                        if sp_ctx.get("_ring_rope_key") != _rkey:
                            _rctx.cos_half_local, _rctx.sin_half_local = slice_ring_sp2_half_rope(
                                rotary_half_fa[0][:S_real], rotary_half_fa[1][:S_real], _rctx.geom, device=hidden_states.device
                            )
                            sp_ctx["_ring_rope_key"] = _rkey
                sp_ctx["_v152_defer_drain"] = bool(getattr(transformer, "_v152_defer_drain", False))
                sp_ctx["_v152_lat_loc_bf16"] = getattr(transformer, "_v152_lat_loc_bf16", None)
                sp_ctx["_v152_return_local_v"] = bool(getattr(transformer, "_v152_return_local_v", False))
                return _run_w6_core(
                    hidden_states, timestep, text_proj, rotary_emb[0], rotary_emb[1], sp_ctx,
                    grid_t, grid_h, grid_w, pt, ph, pw, C, T, H, W, n_video,
                )

            x = (
                hidden_states.view(B, C, grid_t, pt, grid_h, ph, grid_w, pw)
                .permute(0, 2, 4, 6, 3, 5, 7, 1)
                .reshape(B, n_video, pt * ph * pw * C)
            )
            x = transformer.patch_embedder(x.to(torch.bfloat16))
            joint = torch.cat([x, text_proj], dim=1)
            t_proj = transformer.time_proj(timestep.reshape(-1)).to(dtype=torch.float32)
            t_emb = transformer.time_embedder(t_proj)
            # time_modulation and norm_out_modulation are nn.Sequential(nn.SiLU(), nn.Linear(...))
            temb6 = transformer.time_modulation(t_emb)

            if self.enable_sp_mod and self.tp_group is not None and B == 1:
                S_real = joint.shape[1]
                pad_tok = S_real % 2
                S_pad = S_real + pad_tok
                S_local = S_pad // 2
                H_dim = joint.shape[2]

                # Reuse scratch buffers across the 8 steps of the same request (cleared in finally:)
                sp_ctx = cache.get("sp_ctx")
                if sp_ctx is None or sp_ctx["S_real"] != S_real:
                    sp_ctx = _alloc_sp_ctx(S_real, H_dim, x.device)
                    cache["sp_ctx"] = sp_ctx

                joint_2d = joint.squeeze(0)
                if pad_tok:
                    joint_2d = torch.cat([joint_2d, sp_ctx["pad_zero"]], dim=0)
                x_local = sp_ctx["x_ping"]
                x_local.copy_(joint_2d[self.rank * S_local : (self.rank + 1) * S_local])

                if self.use_triton_fused:
                    n_blks = len(transformer.blocks)
                    mods: list[tuple[torch.Tensor, ...]] = []
                    for blk in transformer.blocks:
                        m = (temb6 + blk.scale_shift_table).squeeze(0)  # [6*H] FP32
                        sh_a, sc_a, gt_a, sh_m, sc_m, gt_m = m.chunk(6, dim=-1)
                        mods.append((
                            sh_a.contiguous(),
                            (1.0 + sc_a).contiguous(),
                            gt_a.tanh().contiguous(),
                            sh_m.contiguous(),
                            (1.0 + sc_m).contiguous(),
                            gt_m.tanh().contiguous(),
                        ))
                    b0 = transformer.blocks[0]
                    attn_in_local = triton_fused_adaln(
                        x_local, b0.norm1.weight, mods[0][1], mods[0][0], eps=b0.norm1._eps, out=sp_ctx["in_buf"]
                    )
                    for i, blk in enumerate(transformer.blocks):
                        nxt_blk = transformer.blocks[i + 1] if i + 1 < n_blks else None
                        nxt_mod = mods[i + 1] if i + 1 < n_blks else None
                        x_local, attn_in_local = blk._forward_sp2_triton(
                            x_local, attn_in_local, mods[i], nxt_blk, nxt_mod, rotary_emb, sp_ctx
                        )
                else:
                    for blk in transformer.blocks:
                        x_local = blk._forward_sp2(x_local, temb6, rotary_emb, sp_ctx)

                dist.all_gather_into_tensor(sp_ctx["ag_buf"], x_local, group=self.tp_group)
                video_out = sp_ctx["ag_buf"][:n_video].unsqueeze(0)
            else:
                for blk in transformer.blocks:
                    joint = blk(joint, temb6, rotary_emb)
                video_out = joint[:, :n_video]

            out_mod = transformer.norm_out_modulation(t_emb).view(B, 1, -1)
            out_shift, out_scale = out_mod.chunk(2, dim=-1)
            video_out = (transformer.norm_out(video_out.float()) * (1.0 + out_scale) + out_shift).to(torch.bfloat16)
            projected = transformer.proj_out(video_out)
            return (
                projected.view(B, grid_t, grid_h, grid_w, pt, ph, pw, C)
                .permute(0, 7, 1, 4, 2, 5, 3, 6)
                .reshape(B, C, T, H, W)
                .float()
            )

        transformer.forward = _fast_fwd

    @torch.inference_mode()
    def _encode_prompt_rank0_and_bcast(self, prompt_str: str) -> torch.Tensor:
        src_rank = int(getattr(self, "qwen_owner_rank", 1 if getattr(self, "qwen_on_die1", False) else 0))
        h = None
        seq_len = 0
        err_msg = ""
        if self.rank == src_rank:
            try:
                clean = normalize_structured_prompt(prompt_str, unwrap_mode=self.unwrap_mode)
                formatted = PROMPT_TEMPLATE.format(clean)
                inputs = self.processor(text=[formatted], max_length=37698, padding="longest", return_tensors="pt")
                input_ids = inputs["input_ids"].to(self.device)
                attn_mask = inputs["attention_mask"].to(self.device)
                # Call inner .model directly to bypass unused lm_head and skip hidden_states list!
                model_core = getattr(self.text_encoder, "model", self.text_encoder)
                out = model_core(input_ids=input_ids, attention_mask=attn_mask, output_hidden_states=False, use_cache=False)
                h = out.last_hidden_state[:, self._crop_start_idx :, :].to(torch.bfloat16).contiguous()
                seq_len = int(h.shape[1])
            except Exception as exc:
                seq_len = -1
                err_msg = f"{type(exc).__name__}: {exc}"

        if self.tp_group is not None:
            meta = [seq_len, err_msg]
            self._bcast_obj(meta, src=src_rank)
            seq_len = int(meta[0])
            if seq_len < 0:
                raise RuntimeError(f"Prompt encode failed on rank {src_rank}: {meta[1]}")
            if self.rank != src_rank:
                h = torch.empty((1, seq_len, 2560), device=self.device, dtype=torch.bfloat16)
            dist.broadcast(h, src=src_rank, group=self.tp_group)
        elif seq_len < 0:
            raise RuntimeError(f"Prompt encode failed on rank {src_rank}: {err_msg}")
        return h

    @torch.inference_mode()
    def _run_collective_request(
        self,
        req: dict[str, Any],
        return_mode: str = "mp4_bytes",
    ) -> tuple[Any, dict[str, Any]]:
        self._cancel_idle_npu_cache_release()
        timer = StageTimer(sync_fn=self._sync if getattr(self, "stage_timing_sync", False) else None)
        self.transformer.clear_request_cache()

        num_frames = int(req["num_frames"])
        fps = int(req["fps"])
        steps = int(req["num_inference_steps"])
        guidance_scale = float(req.get("guidance_scale", 1.0))
        flow_shift = float(req["flow_shift"])
        width = int(req["width"])
        height = int(req["height"])
        seed = int(req["seed"])
        negative_prompt = str(req.get("negative_prompt", "") or "")
        do_cfg = guidance_scale > 1.0

        lat_t = (num_frames - 1) // 4 + 1
        lat_h = height // 8
        lat_w = width // 8
        lat_shape = (1, 16, lat_t, lat_h, lat_w)

        # Wave 14 Pure-CPU Async Background RNG Prefetch (ZERO torch_npu calls in worker thread!):
        # Runs the exact same torch.Generator(device="cpu").manual_seed(seed) sequence on an idle CPU thread
        # starting BEFORE text_encode so init_latents + all 7 DDIM step noises are pre-generated off the
        # critical path with ZERO ACL/HCCL thread lock contention (-0.27s, 100% bit-exact!).
        rng_q: Optional[queue.Queue] = None
        rng_stop: Optional[threading.Event] = None
        rng_thread: Optional[threading.Thread] = None
        v29_rng_pref: Any = None
        use_async_rng = bool(
            self.enable_w14_async_rng
            and self.device.type == "npu"
            and steps > 0
        )
        use_v29_pin_rng = bool(use_async_rng and getattr(self, "_v29_n1_rng_ok", False) and os.environ.get("ENABLE_V29_N1_PIN_RNG", "0") == "1")
        use_v29_n1_dmd = bool(getattr(self, "_v29_n1_dmd_ok", False) and os.environ.get("ENABLE_V29_N1_DMD", "0") == "1")
        if use_async_rng:
            self.scheduler.set_timesteps(steps, device=self.device, shift=flow_shift)
            n_high_steps = sum(1 for is_h, *_ in self.scheduler._step_plan if is_h)
            total_rng_draws = 1 + n_high_steps
            if use_v29_pin_rng:
                import importlib as _v29_imp_r
                try:
                    from . import v29_nonlayer_n1_bridge as _v29_n1_r
                except ImportError:
                    _v29_n1_r = _v29_imp_r.import_module("v29_nonlayer_n1_bridge")
                if not hasattr(self, "_v29_rng_pin_pool"):
                    self._v29_rng_pin_pool = []
                    self._v29_rng_dev_pool = []
                v29_rng_pref = _v29_n1_r.HardenedAsyncPinnedRngPrefetcher(
                    lat_shape=lat_shape,
                    seed=seed,
                    total_draws=total_rng_draws,
                    device=self.device,
                    dma_stream=getattr(self, "_s_d2h", None),
                    pin_pool=self._v29_rng_pin_pool,
                    dev_pool=self._v29_rng_dev_pool,
                )
            else:
                rng_q = queue.Queue(maxsize=total_rng_draws)
                rng_stop = threading.Event()

                def _rng_prefetch_worker() -> None:
                    try:
                        gen_bg = torch.Generator(device="cpu").manual_seed(seed)
                        for _ in range(total_rng_draws):
                            if rng_stop.is_set():
                                return
                            cpu_t = torch.randn(lat_shape, generator=gen_bg, dtype=torch.float32, device="cpu")
                            rng_q.put(cpu_t)
                    except BaseException as exc:
                        try:
                            rng_q.put(exc, timeout=1.0)
                        except Exception:
                            pass

                rng_thread = threading.Thread(target=_rng_prefetch_worker, daemon=True)
                rng_thread.start()

        def _pop_async_rng() -> torch.Tensor:
            assert rng_q is not None
            item = rng_q.get()
            if isinstance(item, BaseException):
                raise item
            return item.to(self.device)

        _v23_gc_was_on = False
        if os.environ.get("ENABLE_V23_GC_FREEZE", "0") == "1" and gc.isenabled():
            gc.disable()
            _v23_gc_was_on = True
        try:
            with timer.stage("text_encode"):
                prompt_embeds = self._encode_prompt_rank0_and_bcast(req["prompt"])
                neg_prompt_embeds: Optional[torch.Tensor] = None
                if do_cfg:
                    neg_prompt_embeds = self._encode_prompt_rank0_and_bcast(negative_prompt)

            with timer.stage("dit_8step"):
                if v29_rng_pref is not None:
                    latents = v29_rng_pref.pop_device_tensor(clone_out=True)
                    gen = None
                elif use_async_rng:
                    latents = _pop_async_rng()
                    gen = None
                else:
                    # Identical CPU generator on both ranks guarantees bit-identical initial noise & DDIM steps!
                    gen = torch.Generator(device="cpu").manual_seed(seed)
                    latents = torch.randn(lat_shape, generator=gen, dtype=torch.float32, device="cpu").to(self.device)
                    self.scheduler.set_timesteps(steps, device=self.device, shift=flow_shift)

                from .v152_outer_dit_zerobubble import (
                    dmd_step_local_patch as _v152_dmd_loc,
                    fast_patchify_local_slice_fp32 as _v152_fpls_f32,
                    unpatchify_patches_fp32 as _v152_unpatch_f32,
                    v152_flags as _v152_flags,
                )
                _v152_defer_drain, _v152_local_loop = _v152_flags()
                _pt_v, _ph_v, _pw_v = self.transformer.config.patch_size
                _gt_v, _gh_v, _gw_v = lat_t // _pt_v, lat_h // _ph_v, lat_w // _pw_v
                _n_vid_v = _gt_v * _gh_v * _gw_v
                _t_len_v = int(prompt_embeds.shape[1])
                _s_real_v = _n_vid_v + _t_len_v
                _s_pad_v = _s_real_v + (_s_real_v % 2)
                _s_loc_v = _s_pad_v // 2
                _use_v152_local = bool(
                    _v152_local_loop
                    and (not do_cfg)
                    and use_v29_n1_dmd
                    and self.world_size == 2
                    and self.tp_group is not None
                    and self.enable_w16_split_io
                    and self.enable_sp_mod
                    and self.use_triton_fused
                    and self.pre_bnsd_qkv
                    and self.enable_w6_overlap
                    and (not self.enable_npu_graph)
                    and getattr(self.transformer, "_all_scale_shift", None) is not None
                    and int(self.transformer.blocks[0].attn.head_dim) == 128
                    and 0 < _s_loc_v < _n_vid_v
                    and hasattr(self.scheduler, "_step_plan")
                    and bool(self.scheduler._step_plan)
                )
                self.transformer._v152_defer_drain = bool(_v152_defer_drain)
                self.transformer._v152_lat_loc_bf16 = None
                self.transformer._v152_return_local_v = False
                try:
                    if _use_v152_local:
                        _p_start = 0 if self.rank == 0 else _s_loc_v
                        _p_end = _s_loc_v if self.rank == 0 else _n_vid_v
                        _n_loc_v = _p_end - _p_start
                        _pdim = _pt_v * _ph_v * _pw_v * 16
                        _z_ping = _v152_fpls_f32(
                            latents,
                            grid_t=_gt_v, grid_h=_gh_v, grid_w=_gw_v,
                            pt=_pt_v, ph=_ph_v, pw=_pw_v, C=16,
                            start_patch=_p_start, end_patch=_p_end,
                        )
                        _z_pong = torch.empty_like(_z_ping)
                        _z_bf16 = _z_ping.to(torch.bfloat16)
                        self.transformer._v152_return_local_v = True
                        for step_i in range(steps):
                            if v29_rng_pref is not None and self.scheduler._step_plan[step_i][0]:
                                v29_rng_pref.prefetch_next_h2d()
                            t_raw = self.scheduler.timesteps[step_i]
                            sigma_bf16 = (t_raw.float() / 1000.0).to(torch.bfloat16)
                            t_in = (sigma_bf16 * 1000.0).float().unsqueeze(0)
                            self.transformer._v152_lat_loc_bf16 = _z_bf16
                            v_loc = self.transformer(latents, t_in, prompt_embeds)
                            step_noise = (
                                v29_rng_pref.pop_device_tensor(clone_out=False)
                                if (v29_rng_pref is not None and self.scheduler._step_plan[step_i][0])
                                else (
                                    _pop_async_rng()
                                    if (use_async_rng and self.scheduler._step_plan[step_i][0])
                                    else None
                                )
                            )
                            _noise_loc = None
                            if self.scheduler._step_plan[step_i][0]:
                                if step_noise is None:
                                    if gen is not None and gen.device.type != latents.device.type:
                                        step_noise = torch.randn(lat_shape, generator=gen, device=gen.device, dtype=torch.float32).to(latents.device)
                                    else:
                                        step_noise = torch.randn(lat_shape, generator=gen, device=latents.device, dtype=torch.float32)
                                _noise_loc = _v152_fpls_f32(
                                    step_noise,
                                    grid_t=_gt_v, grid_h=_gh_v, grid_w=_gw_v,
                                    pt=_pt_v, ph=_ph_v, pw=_pw_v, C=16,
                                    start_patch=_p_start, end_patch=_p_end,
                                )
                            _need_next_bf16 = (step_i + 1) < steps
                            _z_next, _ = _v152_dmd_loc(
                                self.scheduler,
                                v_loc,
                                _z_ping,
                                noise_loc=_noise_loc,
                                out_f32=_z_pong,
                                out_bf16=_z_bf16 if _need_next_bf16 else None,
                                use_triton=True,
                            )
                            _z_ping, _z_pong = _z_next, _z_ping
                            if v29_rng_pref is not None:
                                v29_rng_pref.release_active_slot()
                        # Single final gather + single 8D unpatchify into exact [1, 16, lat_t, lat_h, lat_w] FP32!
                        if _n_loc_v == _s_loc_v:
                            _lat_send = _z_ping
                        else:
                            _lat_send = torch.empty((_s_loc_v, _pdim), device=self.device, dtype=torch.float32)
                            _lat_send[:_n_loc_v].copy_(_z_ping)
                            _lat_send[_n_loc_v:].zero_()
                        _lat_ag = torch.empty((_s_pad_v, _pdim), device=self.device, dtype=torch.float32)
                        dist.all_gather_into_tensor(_lat_ag, _lat_send, group=self.tp_group)
                        latents = _v152_unpatch_f32(
                            _lat_ag[:_n_vid_v],
                            grid_t=_gt_v, grid_h=_gh_v, grid_w=_gw_v,
                            pt=_pt_v, ph=_ph_v, pw=_pw_v, C=16,
                            T=lat_t, H=lat_h, W=lat_w,
                        )
                    else:
                        for step_i in range(steps):
                            if v29_rng_pref is not None and self.scheduler._step_plan[step_i][0]:
                                v29_rng_pref.prefetch_next_h2d()
                            t_raw = self.scheduler.timesteps[step_i]
                            # Match _transformer_timestep BF16 rounding convention
                            sigma_bf16 = (t_raw.float() / 1000.0).to(torch.bfloat16)
                            t_in = (sigma_bf16 * 1000.0).float().unsqueeze(0)
                            v_pred = self.transformer(latents, t_in, prompt_embeds)
                            if do_cfg and neg_prompt_embeds is not None:
                                v_uncond = self.transformer(latents, t_in, neg_prompt_embeds)
                                v_pred = v_uncond + guidance_scale * (v_pred - v_uncond)
                            step_noise = (
                                v29_rng_pref.pop_device_tensor(clone_out=False)
                                if (v29_rng_pref is not None and self.scheduler._step_plan[step_i][0])
                                else (
                                    _pop_async_rng()
                                    if (use_async_rng and self.scheduler._step_plan[step_i][0])
                                    else None
                                )
                            )
                            if use_v29_n1_dmd:
                                from .nonlayer_zero_drift import run_fast_dmd_step as _v29_run_dmd
                                latents = _v29_run_dmd(
                                    self.scheduler, v_pred, t_raw, latents, generator=gen, noise=step_noise, use_triton=True
                                )
                            else:
                                latents = self.scheduler.step(
                                    v_pred, t_raw, latents, generator=gen, noise=step_noise, return_dict=False
                                )[0]
                            if v29_rng_pref is not None:
                                v29_rng_pref.release_active_slot()
                finally:
                    self.transformer._v152_defer_drain = False
                    self.transformer._v152_lat_loc_bf16 = None
                    self.transformer._v152_return_local_v = False
                    _v49_pool_post = getattr(self, "_v49r4_event_pool", None)
                    if _v49_pool_post is not None and _v152_defer_drain:
                        if getattr(_v49_pool_post, "_active_slot", None) is not None:
                            _v49_pool_post.abort_active_layer(sync_fn=self._sync)
                        else:
                            _v49_pool_post.drain_all()
                if v29_rng_pref is not None:
                    v29_rng_pref.close()
                    v29_rng_pref = None

            # Free DiT intra-request scratch buffers (sp_ctx, rotary_emb) before 3D VAE decode!
            self.transformer.clear_request_cache()

            payload: Any = None
            want_mp4 = return_mode == "mp4_bytes"
            use_2die_vae = (
                self.world_size == 2
                and self.vae_mode.startswith("2die")
                and (lat_w % 2 == 0)
            )
            vae_dtype = torch.bfloat16 if "bf16" in self.vae_mode else torch.float32

            if use_2die_vae and self.vae_chunk_t > 1:
                # Streaming temporal-chunked 2-Die VAE (chunk_t=5: zero quadratic torch.cat)
                # overlapped with background CPU PyAV H.264 encoder thread when returning MP4 bytes.
                # Keep allow_internal_format=False for NCDHW fallback VAE (pure aclnnConvolution, zero E49999);
                # keep True (with zero mid-decode toggling to avoid TASK_QUEUE_ENABLE=1 race) when 6-Weapon
                # NDC1HWC0/FZ3D VAE passed its pre-cast probe (both F.conv3d(FZ3D) & F.conv2d verified).
                # [P0_01_VAE_INTERNAL_FORMAT_SCOPE]
                if self.device.type == "npu" and hasattr(torch, "npu"):
                    torch.npu.config.allow_internal_format = bool(getattr(self.vae, "_v51a_ndc1hwc0_active", False))
                try:
                    with timer.stage("vae_decode"):
                        z = latents.float() * self._latents_std + self._latents_mean
                        use_exact_2die = bool(self.enable_exact_2die_vae and lat_w >= 26 and (lat_w % 2 == 0))
                        use_full_midblock = bool(
                            getattr(self, "enable_vae_full_midblock", False)
                            and (not use_exact_2die)
                            and bool(getattr(self.vae, "_v51a_ndc1hwc0_active", False))
                            and lat_w >= 32
                            and (lat_w % 2 == 0)
                        )
                        self.vae.clear_cache()
                        if use_exact_2die:
                            x_vae = self.vae.post_quant_conv(z.to(vae_dtype))
                            trim_l, trim_r = 0, 0
                        elif use_full_midblock:
                            x_vae = self.vae.post_quant_conv(z.to(vae_dtype))
                            _fm_half_px = (lat_w // 2) * 8
                            trim_l, trim_r = (0, _fm_half_px) if self.rank == 0 else (32, 32 + _fm_half_px)
                        else:
                            z_local, trim_l, trim_r = split_latent_width_for_2die(z, rank=self.rank, halo_latent=self.vae_halo)
                            x_vae = self.vae.post_quant_conv(z_local.to(vae_dtype))
                        t_lat = int(x_vae.shape[2])

                        enc_q: Optional[queue.Queue] = None
                        enc_buf = io.BytesIO()
                        enc_err: list[BaseException] = []
                        enc_thread: Optional[threading.Thread] = None
                        collected_chunks: list[np.ndarray] = []

                        use_v29_instant_d2h = bool(
                            os.environ.get("ENABLE_V29_INSTANT_D2H", "0") == "1"
                            and self.enable_vae_async_d2h
                            and self._s_d2h is not None
                            and self.tp_group is not None
                            and self.rank == 0
                        )
                        v29_d2h_pipe: Any = None
                        v29_rm_hooks: Any = None
                        v29_r0_err: Optional[BaseException] = None
                        v29_frame_pos = 0
                        if use_v29_instant_d2h:
                            try:
                                import importlib as _v29_imp_d
                                try:
                                    from . import v29_vae_instant_d2h as _v29_dmod
                                except ImportError:
                                    _v29_dmod = _v29_imp_d.import_module("v29_vae_instant_d2h")
                                v29_d2h_pipe = _v29_dmod.InstantD2HMp4Pipeline(
                                    device=self.device,
                                    dma_stream=self._s_d2h,
                                    want_mp4=want_mp4,
                                    width=int(width),
                                    height=int(height),
                                    fps=int(fps),
                                    mp4_crf=int(self.mp4_crf),
                                    mp4_preset=str(self.mp4_preset),
                                    mp4_threads=int(self.mp4_threads),
                                    num_slots=4,
                                    pin_pool=self._vae_pin_bufs,
                                )
                                v29_rm_hooks = v29_d2h_pipe.attach_decoder_hooks(self.vae)
                            except BaseException as _v29_ie:
                                # Preserve Rank-0 / Rank-1 collective lockstep; re-raise cleanly after decode loop!
                                v29_r0_err = _v29_ie
                                if v29_rm_hooks is not None:
                                    v29_rm_hooks()
                                    v29_rm_hooks = None
                                if v29_d2h_pipe is not None:
                                    try:
                                        v29_d2h_pipe.abort()
                                    except Exception:
                                        pass
                                v29_d2h_pipe = None
                        if self.rank == 0 and want_mp4 and v29_d2h_pipe is None and v29_r0_err is None:
                            enc_q = queue.Queue(maxsize=2)

                            def _mp4_worker():
                                try:
                                    with av.open(enc_buf, mode="w", format="mp4") as container:
                                        stream = container.add_stream("libx264", rate=int(fps))
                                        stream.width = int(width)
                                        stream.height = int(height)
                                        stream.pix_fmt = "yuv420p"
                                        stream.options = {
                                            "crf": str(self.mp4_crf),
                                            "preset": str(self.mp4_preset),
                                            "threads": str(self.mp4_threads),
                                        }
                                        use_borrowed = hasattr(av.VideoFrame, "from_numpy_buffer")
                                        while True:
                                            chunk_np = enc_q.get()
                                            if chunk_np is None:
                                                break
                                            for f_i in range(chunk_np.shape[0]):
                                                fr = chunk_np[f_i]
                                                vf = av.VideoFrame.from_numpy_buffer(fr, format="rgb24") if use_borrowed else av.VideoFrame.from_ndarray(fr, format="rgb24")
                                                for pkt in stream.encode(vf):
                                                    container.mux(pkt)
                                        for pkt in stream.encode():
                                            container.mux(pkt)
                                except BaseException as exc:
                                    enc_err.append(exc)

                            enc_thread = threading.Thread(target=_mp4_worker, daemon=True)
                            enc_thread.start()

                        # Chunk 0: frame 0 (first_chunk=True -> 1 RGB frame), then chunks of vae_chunk_t (4*c RGB frames)
                        slices = [(0, 1)]
                        pos = 1
                        while pos < t_lat:
                            nxt = min(t_lat, pos + self.vae_chunk_t)
                            slices.append((pos, nxt))
                            pos = nxt
                        if self.rank == 0:
                            try:
                                _v29_sched_env = os.environ.get("V29_VAE_CHUNK_SCHEDULE", "").strip()
                                if _v29_sched_env:
                                    import importlib as _v29_imp_s
                                    try:
                                        from . import v29_vae_instant_d2h as _v29_smod
                                    except ImportError:
                                        _v29_smod = _v29_imp_s.import_module("v29_vae_instant_d2h")
                                    slices = _v29_smod.parse_vae_chunk_slices(t_lat, self.vae_chunk_t, _v29_sched_env)
                                # [P0_04_TAIL_BEFORE_BCAST] Finalize ALL chunk slices on Rank 0 BEFORE broadcast!
                                _tail_t = int(os.environ.get("VAE_TAIL_CHUNK_T", "0"))
                                if _tail_t > 0 and len(slices) >= 2:
                                    _ls, _le = slices[-1]
                                    if (_le - _ls) > _tail_t + 1:
                                        slices[-1] = (_ls, _le - _tail_t)
                                        slices.append((_le - _tail_t, _le))
                            except Exception as _sl_exc:
                                logger.warning("[Rank 0] VAE chunk schedule parse failed (%s); using default slices.", _sl_exc)
                        if self.tp_group is not None and dist.is_available() and dist.is_initialized():
                            _v29_sbox = [slices if self.rank == 0 else None]
                            self._bcast_obj(_v29_sbox, src=0)
                            if isinstance(_v29_sbox[0], list) and _v29_sbox[0]:
                                slices = _v29_sbox[0]

                        use_async_d2h = bool(self.enable_vae_async_d2h and self._s_d2h is not None and self.rank == 0)
                        pending_d2h: Optional[tuple[torch.Tensor, Any, torch.Tensor]] = None
                        pin_slot = 0

                        def _get_vae_pin_buf(shape: tuple[int, ...]) -> torch.Tensor:
                            nonlocal pin_slot
                            need_elems = int(math.prod(shape))
                            _pin_min_f = 20 if os.environ.get("ENABLE_V25_VAE_PIN40", "1") == "0" else 40
                            while len(self._vae_pin_bufs) < 4:
                                try:
                                    b = torch.empty((max(need_elems, _pin_min_f * 480 * 832 * 3),), dtype=torch.uint8, pin_memory=True)
                                except RuntimeError:
                                    b = torch.empty((max(need_elems, _pin_min_f * 480 * 832 * 3),), dtype=torch.uint8)
                                self._vae_pin_bufs.append(b)
                            buf = self._vae_pin_bufs[pin_slot]
                            if buf.numel() < need_elems:
                                try:
                                    buf = torch.empty((need_elems,), dtype=torch.uint8, pin_memory=True)
                                except RuntimeError:
                                    buf = torch.empty((need_elems,), dtype=torch.uint8)
                                self._vae_pin_bufs[pin_slot] = buf
                            pin_slot = (pin_slot + 1) & 3
                            return buf[:need_elems].view(shape)

                        def _flush_pending_d2h() -> None:
                            nonlocal pending_d2h
                            if pending_d2h is None:
                                return
                            host_b, ev_d, _keep_dev = pending_d2h
                            ev_d.synchronize()
                            # When encoding to MP4 with enc_q(maxsize=2), ring of 4 pinned buffers is race-free;
                            # for ndarray return modes copy into standalone numpy array to keep buffers isolated.
                            chunk_arr = host_b.numpy() if (want_mp4 and enc_q is not None) else np.ascontiguousarray(host_b.numpy().copy())
                            pending_d2h = None
                            if want_mp4 and enc_q is not None:
                                # [P0_08_SAFE_ENC_Q_PUT]
                                while True:
                                    if enc_err:
                                        raise enc_err[0]
                                    if enc_thread is not None and not enc_thread.is_alive():
                                        raise RuntimeError("Fallback MP4 encoder thread exited unexpectedly")
                                    try:
                                        enc_q.put(chunk_arr, timeout=0.1)
                                        break
                                    except queue.Full:
                                        continue
                            else:
                                collected_chunks.append(chunk_arr)

                        for s_i, e_i in slices:
                            self.vae._conv_idx = [0]
                            if use_exact_2die:
                                with exact_2die_decode_context(rank=self.rank, w_lat_full=lat_w):
                                    dec_c = self.vae.decoder(
                                        x_vae[:, :, s_i:e_i, :, :],
                                        feat_cache=self.vae._feat_map,
                                        feat_idx=self.vae._conv_idx,
                                        first_chunk=(s_i == 0),
                                    )
                                dec_c = dec_c[0]
                            else:
                                from contextlib import ExitStack as _VaeDecStack, nullcontext as _v25_nullctx
                                from .vae_turbo_v3 import vae_chunk_context as _vae_chunk_ctx
                                _v25_ctx = _vae_chunk_ctx(is_last_chunk=(e_i == t_lat)) if os.environ.get("ENABLE_V25_VAE_LASTCTX", "1") == "1" else _v25_nullctx()
                                with _VaeDecStack() as _dstack:
                                    _dstack.enter_context(_v25_ctx)
                                    if use_full_midblock:
                                        from .vae_ndc1hwc0_turbo import full_midblock_2die_context as _fm_2die_ctx
                                        _dstack.enter_context(_fm_2die_ctx(rank=self.rank, w_lat_full=lat_w))
                                    dec_c = self.vae.decoder(
                                        x_vae[:, :, s_i:e_i, :, :],
                                        feat_cache=self.vae._feat_map,
                                        feat_idx=self.vae._conv_idx,
                                        first_chunk=(s_i == 0),
                                    )
                            # [P0_01_02_04_VAE_CONTRACT] Unified defer_conv_out_rgb8 + del dec_c + lockstep-safe comm
                            _v25_m = getattr(self, "_v25_vae_mod", None)
                            _want_fused_u8 = bool(
                                getattr(self, "_vae_defer_conv_out_rgb8", False)
                                or getattr(self.vae, "_v51e_defer_conv_out_rgb8", False)
                                or os.environ.get("ENABLE_V25_VAE_FUSED_U8", "0") == "1"
                            )
                            if _v25_m is not None and _want_fused_u8 and (not use_exact_2die):
                                local_u8 = _v25_m.triton_vae_crop_rgb_to_u8_hwc(
                                    dec_c, trim_l=trim_l, trim_r=trim_r, rank=self.rank
                                )
                            else:
                                if not use_exact_2die:
                                    if dec_c.ndim != 5 or int(dec_c.shape[1]) != 3:
                                        raise RuntimeError(f"P0-01 VAE fallback expected C=3, got {tuple(dec_c.shape)}")
                                    _cw = int(dec_c.shape[-1])
                                    _hp = trim_r - trim_l
                                    _el = (_cw - _hp) if (self.rank == 1 and _cw != trim_r) else trim_l
                                    _er = _cw if (self.rank == 1 and _cw != trim_r) else (trim_l + _hp)
                                    dec_c = dec_c[0, :, :, :, _el:_er]
                                local_u8 = (
                                    dec_c.clamp(-1.0, 1.0)
                                    .add_(1.0)
                                    .mul_(127.5)
                                    .round_()
                                    .to(torch.uint8)
                                    .permute(1, 2, 3, 0)
                                    .contiguous()
                                )
                            del dec_c  # [P0_02_DEL_DEC_C] immediately release 1.56 GiB VAE chunk buffer!
                            if local_u8.ndim != 4 or int(local_u8.shape[-1]) != 3:
                                raise RuntimeError(f"P0-01 invalid local_u8 shape {tuple(local_u8.shape)}")
                            if self.enable_vae_async_d2h and self._s_d2h is not None and self.tp_group is not None:
                                use_p2p_vae = bool(getattr(self, "enable_w18_vae_p2p", False))
                                full_u8 = None
                                if use_p2p_vae:
                                    # P0-04/P0-B: Pre-allocate ALL buffers with symmetric consensus BEFORE collective!
                                    t_c, h_c, w_c, c_c = local_u8.shape
                                    peer_u8 = empty_u8 = None
                                    _vae_p2p_alloc_ok = True
                                    try:
                                        if self.rank == 0:
                                            peer_u8 = torch.empty_like(local_u8)
                                            empty_u8 = torch.empty((0, h_c, w_c, c_c), device=local_u8.device, dtype=torch.uint8)
                                            full_u8 = torch.empty((t_c, h_c, w_c * 2, c_c), device=local_u8.device, dtype=torch.uint8)
                                        else:
                                            empty_u8 = torch.empty((0, h_c, w_c, c_c), device=local_u8.device, dtype=torch.uint8)
                                    except Exception as _ve:
                                        logger.warning("[Rank %d] VAE P2P buffer alloc failed (%s)", self.rank, _ve)
                                        _vae_p2p_alloc_ok = False
                                    if not self._sync_bool_and(_vae_p2p_alloc_ok):
                                        raise RuntimeError("VAE P2P buffer allocation failed on >=1 rank")
                                    if self.rank == 0:
                                        work_v = dist.all_to_all_single(
                                            peer_u8, empty_u8,
                                            output_split_sizes=[0, t_c], input_split_sizes=[0, 0],
                                            group=self.tp_group, async_op=True,
                                        )
                                        full_u8[:, :, :w_c, :].copy_(local_u8)
                                        work_v.wait()
                                        full_u8[:, :, w_c:, :].copy_(peer_u8)
                                        del peer_u8, empty_u8
                                    else:
                                        work_v = dist.all_to_all_single(
                                            empty_u8, local_u8,
                                            output_split_sizes=[0, 0], input_split_sizes=[t_c, 0],
                                            group=self.tp_group, async_op=True,
                                        )
                                        work_v.wait()
                                        del empty_u8
                                else:
                                    gathered = [torch.empty_like(local_u8) for _ in range(2)]
                                    dist.all_gather(gathered, local_u8, group=self.tp_group)
                                    full_u8 = torch.cat(gathered, dim=2).contiguous() if use_async_d2h else None
                                    del gathered
                                if use_async_d2h and full_u8 is not None:
                                    if v29_r0_err is not None:
                                        pass
                                    elif v29_d2h_pipe is not None:
                                        try:
                                            _v29_acc = v29_d2h_pipe.submit(full_u8, frame_start=v29_frame_pos)
                                            if not _v29_acc:
                                                v29_r0_err = v29_d2h_pipe.first_error() or RuntimeError("V29 InstantD2H submit rejected")
                                            else:
                                                v29_frame_pos += int(full_u8.shape[0])
                                        except BaseException as _v29_se:
                                            v29_r0_err = _v29_se
                                    else:
                                        _flush_pending_d2h()
                                        ev_r = torch.npu.Event()
                                        ev_r.record()
                                        with torch.npu.stream(self._s_d2h):
                                            self._s_d2h.wait_event(ev_r)
                                            host_b = _get_vae_pin_buf(tuple(full_u8.shape))
                                            host_b.copy_(full_u8, non_blocking=True)
                                            ev_d = torch.npu.Event()
                                            ev_d.record()
                                        pending_d2h = (host_b, ev_d, full_u8)
                            else:
                                chunk_np = stitch_2die_width_frames_u8(local_u8, rank=self.rank, group=self.tp_group)
                                if self.rank == 0 and chunk_np is not None:
                                    if want_mp4 and enc_q is not None:
                                        enc_q.put(chunk_np)
                                    else:
                                        collected_chunks.append(chunk_np)

                        _flush_pending_d2h()
                        if v29_d2h_pipe is not None and v29_r0_err is None:
                            try:
                                v29_d2h_pipe.drain_inflight()
                            except BaseException as _v29_de:
                                v29_r0_err = _v29_de
                except BaseException:
                    _v29_p_ab = locals().get("v29_d2h_pipe")
                    if _v29_p_ab is not None:
                        _v29_p_ab.abort()
                    raise
                finally:
                    try:
                        self.vae.clear_cache()
                    except Exception:
                        pass
                    _v29_rm_h = locals().get("v29_rm_hooks")
                    if _v29_rm_h is not None:
                        _v29_rm_h()
                    if self.device.type == "npu" and hasattr(torch, "npu"):
                        torch.npu.config.allow_internal_format = True

                if self.rank == 0:
                    if v29_r0_err is not None:
                        if v29_d2h_pipe is not None:
                            v29_d2h_pipe.abort()
                        raise v29_r0_err
                    if v29_d2h_pipe is not None:
                        if want_mp4:
                            with timer.stage("mp4_encode"):
                                mp4_bytes, _v29_st = v29_d2h_pipe.finish()
                                if not verify_mp4_ftyp(mp4_bytes):
                                    raise RuntimeError(f"V29 Streamed MP4 failed ftyp box check (len={len(mp4_bytes)})")
                                _worker_trace(
                                    f"V29_D2H_PIPE_R3 chunks={_v29_st['num_chunks']} borrow={_v29_st['borrow_frame']} "
                                    f"hooks={_v29_st.get('hooks', 0)} poll_nb={_v29_st.get('poll_nb', 0)} poll_blk={_v29_st.get('poll_blk', 0)} "
                                    f"slot_wait={_v29_st['slot_wait_ms']}ms ready_wait={_v29_st['total_ready_to_enc_wait_ms']}ms "
                                    f"enc={_v29_st['total_enc_dur_ms']}ms flush={_v29_st['enc_flush_ms']}ms"
                                )
                                payload = mp4_bytes
                        else:
                            collected_chunks, _v29_st = v29_d2h_pipe.finish()
                            frames_u8_np = (
                                collected_chunks[0]
                                if len(collected_chunks) == 1
                                else np.ascontiguousarray(np.concatenate(collected_chunks, axis=0))
                            )
                            payload = (
                                frames_u8_np.astype(np.float32) / 255.0
                                if return_mode == "float32_ndarray"
                                else frames_u8_np
                            )
                    elif want_mp4 and enc_q is not None and enc_thread is not None:
                        with timer.stage("mp4_encode"):
                            enc_q.put(None)
                            enc_thread.join()
                            if enc_err:
                                raise enc_err[0]
                            mp4_bytes = enc_buf.getvalue()
                            if not verify_mp4_ftyp(mp4_bytes):
                                raise RuntimeError(f"Streamed MP4 failed ftyp box check (len={len(mp4_bytes)})")
                            payload = mp4_bytes
                    else:
                        frames_u8_np = (
                            collected_chunks[0]
                            if len(collected_chunks) == 1
                            else np.ascontiguousarray(np.concatenate(collected_chunks, axis=0))
                        )
                        payload = (
                            frames_u8_np.astype(np.float32) / 255.0
                            if return_mode == "float32_ndarray"
                            else frames_u8_np
                        )
            else:
                if self.device.type == "npu" and hasattr(torch, "npu"):
                    torch.npu.config.allow_internal_format = False
                try:
                    with timer.stage("vae_decode"):
                        frames_u8_np: Optional[np.ndarray] = None
                        if use_2die_vae:
                            z = latents.float() * self._latents_std + self._latents_mean
                            z_local, trim_l, trim_r = split_latent_width_for_2die(z, rank=self.rank, halo_latent=self.vae_halo)
                            dec = self.vae.decode(z_local.to(vae_dtype)).sample  # [1, 3, T, H, W_sub]
                            _cw_ns = int(dec.shape[-1])
                            _hp_ns = trim_r - trim_l
                            _el_ns = (_cw_ns - _hp_ns) if (self.rank == 1 and _cw_ns != trim_r) else trim_l
                            _er_ns = _cw_ns if (self.rank == 1 and _cw_ns != trim_r) else (trim_l + _hp_ns)
                            dec = dec[0, :, :, :, _el_ns:_er_ns]  # [3, T, H, W/2]
                            local_u8 = dec.clamp(-1.0, 1.0).add_(1.0).mul_(127.5).round_().to(torch.uint8).permute(1, 2, 3, 0).contiguous()
                            frames_u8_np = stitch_2die_width_frames_u8(local_u8, rank=self.rank, group=self.tp_group)
                        elif self.rank == 0:
                            z = latents.float() * self._latents_std + self._latents_mean
                            dec = self.vae.decode(z.to(vae_dtype)).sample[0]  # [3, T, H, W]
                            frames_u8 = dec.clamp(-1.0, 1.0).add_(1.0).mul_(127.5).round_().to(torch.uint8).permute(1, 2, 3, 0).contiguous()
                            frames_u8_np = frames_u8.cpu().numpy()
                finally:
                    if self.device.type == "npu" and hasattr(torch, "npu"):
                        torch.npu.config.allow_internal_format = True

                if self.rank == 0:
                    assert frames_u8_np is not None
                    if want_mp4:
                        with timer.stage("mp4_encode"):
                            payload = encode_rgb_frames_to_mp4_bytes(
                                frames_u8_np,
                                fps=fps,
                                crf=self.mp4_crf,
                                preset=self.mp4_preset,
                                threads=self.mp4_threads,
                            )
                    elif return_mode == "float32_ndarray":
                        payload = frames_u8_np.astype(np.float32) / 255.0
                    else:
                        payload = np.ascontiguousarray(frames_u8_np)
        finally:
            if _v23_gc_was_on:
                gc.enable()
            if v29_rng_pref is not None:
                v29_rng_pref.close()
            if rng_stop is not None:
                rng_stop.set()
            if rng_q is not None:
                while not rng_q.empty():
                    try:
                        rng_q.get_nowait()
                    except queue.Empty:
                        break
            if rng_thread is not None:
                rng_thread.join(timeout=5.0)
            self.transformer.clear_request_cache()
            with self._idle_cache_lock:
                self._idle_cache_in_request = False

        profile = timer.finish()
        return payload, profile

    def _cancel_idle_npu_cache_release(self) -> None:
        """Clear pending main-thread idle cache flush flag (0.000 ms, lock-free)."""
        self._idle_cache_pending = False
        self._idle_cache_in_request = True

    def _flush_idle_npu_cache_main_thread(self) -> None:
        """Run idle NPUCachingAllocator cleanup strictly on the WorkerProc main thread (ZERO deadlock!)."""
        self._idle_cache_pending = False
        if not self.enable_post_req_empty_cache:
            return
        if self.device.type == "npu" and torch_npu is not None and hasattr(torch, "npu"):
            try:
                torch.npu.set_device(self.device)
                if getattr(self, "transformer", None) is not None and hasattr(self.transformer, "_persistent_sp_ctx"):
                    self.transformer._persistent_sp_ctx = None
                _v18_m = getattr(self, "_v18_moe", None)
                if _v18_m is not None:
                    _v18_rt = getattr(_v18_m, "_rt", None)
                    if _v18_rt is not None and hasattr(_v18_rt, "clear_transient_refs"):
                        _v18_rt.clear_transient_refs()
                    if hasattr(_v18_m, "clear_transient_bufs"):
                        _v18_m.clear_transient_bufs()
                    else:
                        _v18_m._dn_all = None
                        if hasattr(_v18_m, "_w19_out_a"):
                            _v18_m._w19_out_a = None
                        if hasattr(_v18_m, "_w19_out_b"):
                            _v18_m._w19_out_b = None
                if getattr(self, "vae", None) is not None and hasattr(self.vae, "clear_cache"):
                    try:
                        self.vae.clear_cache()
                    except Exception:
                        pass
                import gc as _idle_gc
                _idle_gc.collect()
                torch.npu.synchronize(self.device)
                torch.npu.empty_cache()
                _worker_trace(f"R{self.rank} MAINTHREAD_IDLE_RELEASE_OK delay={self.idle_empty_cache_delay_s:.1f}s")
                logger.info(
                    "[Rank %d] Released idle NPU cache on main thread after %.1fs idle",
                    self.rank,
                    self.idle_empty_cache_delay_s,
                )
            except Exception as exc:
                logger.warning("Main-thread idle NPU empty_cache failed: %s", exc)

    def release_idle_npu_cache(self) -> None:
        """Arm main-thread idle NPU cache flush (ZERO background threads ever touch torch.npu.*!)."""
        self._idle_cache_in_request = False
        if not self.enable_post_req_empty_cache:
            self._idle_cache_pending = False
            return
        if self.idle_empty_cache_delay_s <= 0.0:
            self._flush_idle_npu_cache_main_thread()
            return
        self._idle_cache_pending = True

    def generate_sync_mp4(
        self,
        prompt: str,
        num_frames: int,
        fps: int,
        num_inference_steps: int,
        guidance_scale: float,
        flow_shift: float,
        width: int,
        height: int,
        seed: int,
    ) -> tuple[bytes, dict[str, Any]]:
        if not self.ready:
            raise RuntimeError("DualDieLingBotEngine not ready")
        with self._lock:
            self._req_counter += 1
            req = {
                "cmd": "generate",
                "req_id": self._req_counter,
                "prompt": prompt,
                "num_frames": num_frames,
                "fps": fps,
                "num_inference_steps": num_inference_steps,
                "guidance_scale": guidance_scale,
                "flow_shift": flow_shift,
                "width": width,
                "height": height,
                "seed": seed,
            }
            if self.tp_group is not None:
                self._bcast_obj([req], src=0)
            mp4_bytes, profile = self._run_collective_request(req)
            self.release_idle_npu_cache()
            assert mp4_bytes is not None
            rec = {
                "ts_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "req_id": self._req_counter,
                "vae_mode": self.vae_mode,
                "world_size": self.world_size,
                "mp4_bytes": len(mp4_bytes),
                **profile,
            }
            logger.info("REQ #%d done: %s", self._req_counter, json.dumps(rec, ensure_ascii=False))
            with (self.logs_dir / "requests.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            return mp4_bytes, profile

    def run_worker_forever(self) -> None:
        """Rank 1 worker loop: waits on Rank 0 broadcasts and participates in collectives."""
        assert self.rank != 0 and self.tp_group is not None
        logger.info("[Rank %d] Entering worker loop waiting for Rank 0 requests...", self.rank)
        while True:
            payload = [None]
            self._bcast_obj(payload, src=0)
            req = payload[0]
            if not isinstance(req, dict) or req.get("cmd") == "shutdown":
                logger.info("[Rank %d] Received shutdown signal.", self.rank)
                break
            self._run_collective_request(req)
            self.release_idle_npu_cache()
