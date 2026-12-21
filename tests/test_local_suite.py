"""Comprehensive local verification suite for LingBot-Video Ascend A3 toolkit & Wave 1 patches.

Verifies without NPU hardware:
  1. FastDMDStudentScheduler exact 8-step sigma grid & DDIM/Euler numerics
  2. temb6 broadcast optimization bitwise/exact equivalence
  3. Fused MoE w13/w2_t math equivalence against 128-expert reference loop
  4. Interleaved real 3D RoPE math equivalence against FP32 complex64 RoPE
  5. Design C2 TP=2 Attention + MoE sharding exact mathematical equivalence (Rank 0 + Rank 1)
  6. Official example_1/2/3 prompt.json normalization + real PyAV MP4 encode/decode round-trip
  7. Full FastAPI /health, /v1/models, /v1/videos/sync + bench_sync_api.py end-to-end contract test
"""

from __future__ import annotations

import copy
import csv
import io
import json
import pathlib
import socket
import sys
import threading
import time

import av
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import uvicorn

COMP_ROOT = pathlib.Path(__file__).resolve().parent.parent
SUBMISSION_ROOT = COMP_ROOT / "submission" / "LingBot-Video"
TOOLS_ROOT = COMP_ROOT / "tools"
OFFICIAL_CASES = COMP_ROOT / "resources" / "lingbot-video" / "assets" / "cases" / "t2v"

for p in (str(SUBMISSION_ROOT), str(TOOLS_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from bench_sync_api import is_valid_mp4_ftyp, run_benchmark  # noqa: E402
from day1_op_microbench import (  # noqa: E402
    _ref_group_limited_router,
    _ref_moe_loop,
    _ref_rope_complex,
    bench_temb_broadcast,
)
from inference import VideoGenerationEngine, create_app  # noqa: E402
from src.distributed_tp2_engine import DualDieLingBotEngine, split_latent_width_for_2die  # noqa: E402
from src.dmd_scheduler import FastDMDStudentScheduler  # noqa: E402
from src.lingbot_ascend_patches import (  # noqa: E402
    AscendPatchConfig,
    _make_fused_moe_forward,
    apply_rope_fast,
    patch_attention_module,
    precompute_rope_cos_sin,
    shard_transformer_tp2,
)
from src.prompt_and_mp4_utils import (  # noqa: E402
    encode_rgb_frames_to_mp4_bytes,
    normalize_structured_prompt,
    verify_mp4_ftyp,
)


def test_dmd_scheduler_exact_8step_geometry():
    sched = FastDMDStudentScheduler(num_train_timesteps=1000, flow_shift=3.0)
    sched.set_timesteps(8, device="cpu", shift=3.0)
    expected = np.array(
        [0.99999899, 0.95459503, 0.90011996, 0.83355546, 0.75037479, 0.64346898, 0.50099897, 0.30167764, 0.0],
        dtype=np.float32,
    )
    assert np.allclose(sched.sigmas.numpy(), expected, atol=1e-6)
    # Steps 1..7 stochastic (sigma >= 0.5), step 8 deterministic Euler
    assert [step[0] for step in sched._step_plan] == [True, True, True, True, True, True, True, False]

    torch.manual_seed(123)
    z = torch.randn(1, 16, 2, 4, 4, dtype=torch.float32)
    v = torch.randn_like(z)
    gen = torch.Generator(device="cpu").manual_seed(999)
    for i in range(8):
        out = sched.step(v, sched.timesteps[i], z, generator=gen)
        z = out.prev_sample
        assert torch.isfinite(z).all()
    assert sched.step_index == 8


def test_temb_broadcast_exact_equivalence():
    res = bench_temb_broadcast(torch.device("cpu"), seq_len=128, hidden=128)
    # M=1 vs M=S SGEMM reduction order can differ by ~1e-7 in FP32, flipping at most 1 BF16 ULP (~4.9e-4)
    assert res["mean_abs"] < 1e-5, f"Unexpected temb broadcast drift: {res}"
    assert res["max_abs"] < 1e-3, f"Unexpected temb broadcast max_abs: {res}"
    assert res["cosine"] > 0.999999


def test_rope_interleave_parity():
    torch.manual_seed(7)
    x = torch.randn(1, 64, 4, 128, dtype=torch.bfloat16)
    angles = torch.randn(1, 64, 64, dtype=torch.float32)
    freqs_cis = torch.polar(torch.ones_like(angles), angles).to(torch.complex64)
    ref = _ref_rope_complex(x, freqs_cis)
    cos, sin = precompute_rope_cos_sin(freqs_cis, dtype=torch.bfloat16)
    cand = apply_rope_fast(x, (cos, sin), use_npu_rope=False)
    cos_sim = F.cosine_similarity(ref.float().reshape(1, -1), cand.float().reshape(1, -1)).item()
    assert cos_sim > 0.9999, f"RoPE interleave mismatch: cosine={cos_sim}"


class _MiniRMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))
        self.variance_epsilon = 1e-6

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (self.weight * xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)).to(x.dtype)


class _MiniRouter(nn.Module):
    def __init__(self, hidden: int, num_experts: int):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = 8
        self.n_group = 4
        self.topk_group = 2
        self.score_func = "sigmoid"
        self.route_scale = 2.5
        self.weight = nn.Parameter(torch.randn(num_experts, hidden, dtype=torch.float32) * 0.05)
        self.register_buffer("e_score_correction_bias", torch.randn(num_experts, dtype=torch.float32) * 0.05)

    def forward(self, tokens: torch.Tensor):
        return _ref_group_limited_router(
            tokens, self.weight, self.e_score_correction_bias, top_k=self.top_k, n_group=self.n_group, topk_group=self.topk_group, route_scale=self.route_scale
        )


class _MiniExperts(nn.Module):
    def __init__(self, num_experts: int, hidden: int, inter: int):
        super().__init__()
        self.w1 = nn.Parameter(torch.randn(num_experts, inter, hidden, dtype=torch.bfloat16) * 0.05)
        self.w2 = nn.Parameter(torch.randn(num_experts, hidden, inter, dtype=torch.bfloat16) * 0.05)
        self.w3 = nn.Parameter(torch.randn(num_experts, inter, hidden, dtype=torch.bfloat16) * 0.05)


class _MiniShared(nn.Module):
    def __init__(self, hidden: int, inter: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False).to(torch.bfloat16)
        self.up_proj = nn.Linear(hidden, inter, bias=False).to(torch.bfloat16)
        self.down_proj = nn.Linear(inter, hidden, bias=False).to(torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _MiniMoeBlock(nn.Module):
    def __init__(self, hidden: int = 64, num_experts: int = 16, inter: int = 32):
        super().__init__()
        self.hidden_size = hidden
        self.router = _MiniRouter(hidden, num_experts)
        self.experts = _MiniExperts(num_experts, hidden, inter)
        self.shared_experts = _MiniShared(hidden, inter)

    def forward(self, x: torch.Tensor, padding_mask=None) -> torch.Tensor:
        b = x.shape[0]
        toks = x.reshape(-1, self.hidden_size)
        idx, sc = self.router(toks)
        out = _ref_moe_loop(toks, idx, sc, self.experts.w1, self.experts.w2, self.experts.w3).reshape(b, -1, self.hidden_size)
        return out + self.shared_experts(x)


class _MiniAttn(nn.Module):
    def __init__(self, hidden: int = 64, num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden // num_heads
        self.to_q = nn.Linear(hidden, hidden, bias=False).to(torch.bfloat16)
        self.to_k = nn.Linear(hidden, hidden, bias=False).to(torch.bfloat16)
        self.to_v = nn.Linear(hidden, hidden, bias=False).to(torch.bfloat16)
        self.norm_q = _MiniRMSNorm(self.head_dim)
        self.norm_k = _MiniRMSNorm(self.head_dim)
        self.to_out = nn.Linear(hidden, hidden, bias=True).to(torch.bfloat16)


class _MiniBlock(nn.Module):
    def __init__(self, hidden: int = 64, num_heads: int = 4, num_experts: int = 16, inter: int = 32):
        super().__init__()
        self.attn = _MiniAttn(hidden, num_heads)
        self.ffn = _MiniMoeBlock(hidden, num_experts, inter)


class _MiniTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([_MiniBlock()])


def test_fused_moe_and_tp2_sharding_exact_equivalence():
    torch.manual_seed(2026)
    x = torch.randn(1, 32, 64, dtype=torch.bfloat16) * 0.5
    angles = torch.randn(1, 32, 8, dtype=torch.float32)
    freqs_cis = torch.polar(torch.ones_like(angles), angles).to(torch.complex64)
    rotary = precompute_rope_cos_sin(freqs_cis, dtype=torch.bfloat16)

    full = _MiniTransformer()
    ref_moe_out = full.blocks[0].ffn(x)

    # 1) Unsharded fused MoE parity
    fused_copy = copy.deepcopy(full)
    cfg = AscendPatchConfig(patch_fused_qkv=True, patch_fused_moe_npu=True, patch_weight_nz=False, attn_backend="sdpa")
    fused_copy.blocks[0].ffn.forward = _make_fused_moe_forward(fused_copy.blocks[0].ffn, cfg, tp_group=None)
    fused_moe_out = fused_copy.blocks[0].ffn(x)
    cos_moe = F.cosine_similarity(ref_moe_out.float().reshape(1, -1), fused_moe_out.float().reshape(1, -1)).item()
    assert cos_moe > 0.9999, f"Fused MoE mismatch: cosine={cos_moe}"

    # 2) Full Attention reference vs TP=2 (Rank 0 + Rank 1 sum)
    ref_attn_copy = copy.deepcopy(full)
    patch_attention_module(ref_attn_copy.blocks[0].attn, cfg, tp_group=None)
    ref_attn_out = ref_attn_copy.blocks[0].attn(x, rotary)

    r0 = copy.deepcopy(full)
    r1 = copy.deepcopy(full)
    shard_transformer_tp2(r0, tp_rank=0, tp_size=2)
    shard_transformer_tp2(r1, tp_rank=1, tp_size=2)
    patch_attention_module(r0.blocks[0].attn, cfg, tp_group=None)
    patch_attention_module(r1.blocks[0].attn, cfg, tp_group=None)
    tp2_attn_out = r0.blocks[0].attn(x, rotary) + r1.blocks[0].attn(x, rotary)
    cos_attn = F.cosine_similarity(ref_attn_out.float().reshape(1, -1), tp2_attn_out.float().reshape(1, -1)).item()
    assert cos_attn > 0.9999, f"TP=2 Attention mismatch: cosine={cos_attn}"

    # 3) TP=2 MoE (routed split across Rank 0 + Rank 1, shared replicated once)
    r0.blocks[0].ffn.shared_experts = None
    r1.blocks[0].ffn.shared_experts = None
    r0.blocks[0].ffn.forward = _make_fused_moe_forward(r0.blocks[0].ffn, cfg, tp_group=None)
    r1.blocks[0].ffn.forward = _make_fused_moe_forward(r1.blocks[0].ffn, cfg, tp_group=None)
    tp2_routed = r0.blocks[0].ffn(x) + r1.blocks[0].ffn(x)
    tp2_moe_out = tp2_routed + full.blocks[0].ffn.shared_experts(x)
    cos_tp2_moe = F.cosine_similarity(ref_moe_out.float().reshape(1, -1), tp2_moe_out.float().reshape(1, -1)).item()
    assert cos_tp2_moe > 0.9999, f"TP=2 MoE mismatch: cosine={cos_tp2_moe}"


def test_official_prompts_and_mp4_roundtrip():
    for case in ("example_1", "example_2", "example_3"):
        p = OFFICIAL_CASES / case / "prompt.json"
        assert p.is_file(), f"Official prompt missing: {p}"
        raw = p.read_text(encoding="utf-8")
        # Default mode must match official vLLM-Omni v0.34.0 string passthrough verbatim
        assert normalize_structured_prompt(raw) == raw
        assert normalize_structured_prompt(raw, unwrap_mode="auto") == raw
        assert normalize_structured_prompt(raw, unwrap_mode="passthrough") == raw
        unwrapped = normalize_structured_prompt(raw, unwrap_mode="unwrap")
        parsed = json.loads(unwrapped)
        assert "comprehensive_description" in parsed
        assert "caption" not in parsed

    # Real PyAV encode & decode round-trip (16 frames, 832x480, 24 fps)
    frames = np.zeros((16, 480, 832, 3), dtype=np.uint8)
    for i in range(16):
        frames[i, :, :, 0] = (i * 15) % 256
    mp4 = encode_rgb_frames_to_mp4_bytes(frames, fps=24, crf="18", preset="ultrafast", threads="4")
    assert verify_mp4_ftyp(mp4)
    assert is_valid_mp4_ftyp(mp4)

    with av.open(io.BytesIO(mp4)) as container:
        vstream = container.streams.video[0]
        assert vstream.width == 832
        assert vstream.height == 480
        decoded = sum(1 for _ in container.decode(video=0))
        assert decoded == 16


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_2die_vae_width_halo_split_geometry():
    z = torch.arange(1 * 16 * 2 * 4 * 104, dtype=torch.float32).view(1, 16, 2, 4, 104)
    for halo, exp_w, exp_l1, exp_r1 in [(4, 56, 32, 448), (8, 60, 64, 480)]:
        z0, l0, r0 = split_latent_width_for_2die(z, rank=0, halo_latent=halo)
        z1, l1, r1 = split_latent_width_for_2die(z, rank=1, halo_latent=halo)
        assert z0.shape[-1] == exp_w and z1.shape[-1] == exp_w
        assert (l0, r0) == (0, 416) and (l1, r1) == (exp_l1, exp_r1)
        assert (r0 - l0) + (r1 - l1) == 832


def test_vbench_total_formula():
    from run_vbench_mini import ALL_16_DIMS, NORMALIZE_DIC, compute_vbench_total

    # Verify exact boundary invariants: all dims at Max -> 1.0, all dims at Min -> 0.0
    max_scores = {d: NORMALIZE_DIC[d][1] for d in ALL_16_DIMS}
    min_scores = {d: NORMALIZE_DIC[d][0] for d in ALL_16_DIMS}
    res_max = compute_vbench_total(max_scores)
    res_min = compute_vbench_total(min_scores)
    assert abs(res_max["vbench_total"] - 1.0) < 1e-6
    assert abs(res_min["vbench_total"] - 0.0) < 1e-6


def test_streaming_safetensors_tp2_loader(tmp_path: pathlib.Path):
    from safetensors.torch import save_file

    tf_dir = tmp_path / "transformer"
    tf_dir.mkdir(parents=True)
    full = _MiniTransformer()
    # Save into 2 shards + index.json just like real 13-shard checkpoint
    sd = full.state_dict()
    keys = sorted(sd.keys())
    mid = len(keys) // 2
    s1 = {k: sd[k].cpu() for k in keys[:mid]}
    s2 = {k: sd[k].cpu() for k in keys[mid:]}
    save_file(s1, str(tf_dir / "diffusion_pytorch_model-00001-of-00002.safetensors"))
    save_file(s2, str(tf_dir / "diffusion_pytorch_model-00002-of-00002.safetensors"))
    wmap = {k: "diffusion_pytorch_model-00001-of-00002.safetensors" for k in keys[:mid]}
    wmap.update({k: "diffusion_pytorch_model-00002-of-00002.safetensors" for k in keys[mid:]})
    (tf_dir / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({"weight_map": wmap}), encoding="utf-8"
    )
    (tf_dir / "config.json").write_text(json.dumps({"_class_name": "_MiniTransformer"}), encoding="utf-8")

    eng0 = DualDieLingBotEngine(model_dir=str(tmp_path), output_dir=str(tmp_path / "o0"))
    eng0.rank, eng0.world_size, eng0.device = 0, 2, torch.device("cpu")
    tf0 = eng0._load_transformer_streaming_tp2(_MiniTransformer)

    eng1 = DualDieLingBotEngine(model_dir=str(tmp_path), output_dir=str(tmp_path / "o1"))
    eng1.rank, eng1.world_size, eng1.device = 1, 2, torch.device("cpu")
    tf1 = eng1._load_transformer_streaming_tp2(_MiniTransformer)

    assert tf0.blocks[0].attn.num_heads == 2 and tf1.blocks[0].attn.num_heads == 2
    assert tf0.blocks[0].attn.to_q.weight.shape == (32, 64)
    assert tf0.blocks[0].ffn.experts.w1.shape == (16, 16, 64)
    assert tf0.blocks[0].ffn.experts.w2.shape == (16, 64, 16)
    assert torch.allclose(tf1.blocks[0].attn.to_out.bias, torch.zeros_like(tf1.blocks[0].attn.to_out.bias))
    assert tf0.blocks[0].ffn.router.weight.dtype == torch.float32
    assert tf0.blocks[0].ffn.experts.w1.dtype == torch.bfloat16


def test_e2e_mock_server_and_bench_sync_api(tmp_path: pathlib.Path):
    port = _find_free_port()
    engine = VideoGenerationEngine(
        model_dir="",
        output_dir=str(tmp_path / "server_out"),
        mock_mode=True,
        mp4_threads="4",
    )
    engine.load()
    app = create_app(engine)

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    th = threading.Thread(target=server.run, daemon=True)
    th.start()

    # Wait until listening
    deadline = time.time() + 10.0
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    assert server.started, "Mock uvicorn server failed to start"

    try:
        bench_out = tmp_path / "bench_out"
        summary = run_benchmark(
            base_url=f"http://127.0.0.1:{port}",
            cases_dir=OFFICIAL_CASES,
            out_dir=bench_out,
            cases=("example_1", "example_2"),
            runs_per_case=2,
            warmup_runs=1,
            seed=2,
            timeout=60.0,
            save_videos=True,
        )
        assert summary["all_cases_passed"] is True
        assert summary["grand_e2e_avg_seconds"] is not None

        # Verify competition results.csv schema
        rows = list(csv.DictReader((bench_out / "results.csv").open(encoding="utf-8")))
        assert len(rows) == 2
        assert rows[0]["model"] == "lingbot-video-moe-dmd-30b-a3b"
        assert rows[0]["precision"] == "bfloat16"
        assert rows[0]["case"] == "example_1"
        assert float(rows[0]["e2e_latency_seconds"]) > 0.0
        assert (bench_out / "logs" / "e2e_benchmark.json").is_file()
        assert (bench_out / "logs" / "e2e_benchmark.log").is_file()
        assert (bench_out / "videos" / "example_1_run2.mp4").is_file()
    finally:
        server.should_exit = True
        th.join(timeout=5.0)


def test_vllm_omni_plugin_request_parsing_and_modes():
    from types import SimpleNamespace

    from src.vllm_omni_lingbot_plugin import parse_omni_diffusion_request

    od_cfg = SimpleNamespace(flow_shift=3.0)
    sp = SimpleNamespace(
        width=None,
        height=None,
        num_frames=1,
        fps=None,
        frame_rate=None,
        resolved_frame_rate=None,
        num_inference_steps=None,
        guidance_scale=6.0,
        guidance_scale_provided=False,
        seed=2,
        extra_args={"size": "832x480", "seconds": 5.04, "flow_shift": 3.0},
    )
    req = SimpleNamespace(prompt={"prompt": '{"caption":"a golden retriever running"}', "modalities": ["video"]}, sampling_params=sp)
    batch = SimpleNamespace(requests=[req], num_reqs=1)

    _, parsed = parse_omni_diffusion_request(batch, od_cfg)
    assert parsed["mode"] == "t2v"
    assert (parsed["width"], parsed["height"]) == (832, 480)
    assert parsed["num_frames"] == 121
    assert parsed["fps"] == 24
    assert parsed["num_inference_steps"] == 8
    assert parsed["guidance_scale"] == 1.0  # DMD default when not explicitly provided
    assert parsed["flow_shift"] == 3.0
    assert parsed["seed"] == 2
    assert sp.width == 832 and sp.height == 480 and sp.num_frames == 121

    # Explicit guidance_scale + single OmniDiffusionRequest (unbatched) + T2I mode
    sp_t2i = SimpleNamespace(
        width=320,
        height=192,
        num_frames=1,
        fps=24,
        frame_rate=24.0,
        num_inference_steps=4,
        guidance_scale=3.5,
        guidance_scale_provided=True,
        seed=42,
        extra_args={},
    )
    req_t2i = SimpleNamespace(prompt={"prompt": "a red cube", "modalities": ["image"]}, sampling_params=sp_t2i)
    _, parsed_t2i = parse_omni_diffusion_request(req_t2i, od_cfg)
    assert parsed_t2i["mode"] == "t2i"
    assert parsed_t2i["num_frames"] == 1
    assert parsed_t2i["guidance_scale"] == 3.5
    assert parsed_t2i["num_inference_steps"] == 4


def test_vllm_omni_sitecustomize_hook_and_patched_pipeline(tmp_path: pathlib.Path, monkeypatch):
    import importlib
    import types

    import src.distributed_tp2_engine as dte
    from src.vllm_omni_lingbot_plugin import patch_lingbot_pipeline_module

    # Create a fake importable vllm_omni package tree on sys.path to test omni_patch/sitecustomize.py hook
    fake_pkg_root = tmp_path / "fake_site"
    pkg_dir = fake_pkg_root / "vllm_omni" / "diffusion" / "models" / "lingbot_video"
    pkg_dir.mkdir(parents=True)
    for rel in [
        "vllm_omni",
        "vllm_omni/diffusion",
        "vllm_omni/diffusion/models",
        "vllm_omni/diffusion/models/lingbot_video",
    ]:
        (fake_pkg_root / rel / "__init__.py").write_text("", encoding="utf-8")

    (fake_pkg_root / "vllm_omni" / "diffusion" / "data.py").write_text(
        "class DiffusionOutput:\n"
        "    def __init__(self, output=None, stage_durations=None):\n"
        "        self.output = output\n"
        "        self.stage_durations = stage_durations or {}\n",
        encoding="utf-8",
    )
    (pkg_dir / "pipeline_lingbot_video.py").write_text(
        "import torch\n"
        "from torch import nn\n"
        "PROMPT_TEMPLATE = '{}'\n"
        "IMG_PROMPT_TEMPLATE = ''\n"
        "DEFAULT_NEGATIVE_PROMPT = ''\n"
        "DEFAULT_NEGATIVE_PROMPT_IMAGE = ''\n"
        "def get_lingbot_video_post_process_func(od_config):\n"
        "    def post_process_func(frames, sampling_params=None):\n"
        "        if isinstance(frames, dict) and 'video' in frames and isinstance(frames['video'], torch.Tensor):\n"
        "            return {'video': frames['video'].float().cpu().numpy()}\n"
        "        return frames\n"
        "    return post_process_func\n"
        "class LingBotVideoPipeline(nn.Module):\n"
        "    _dit_modules = ['transformer']\n"
        "    @property\n"
        "    def stage_durations(self):\n"
        "        with self._profiler_lock:\n"
        "            return self._stage_durations.copy()\n"
        "    def __init__(self, *, od_config, prefix=''):\n"
        "        super().__init__()\n"
        "        raise AssertionError('unpatched __init__ should not run')\n"
        "    def forward(self, req):\n"
        "        raise AssertionError('unpatched forward should not run')\n",
        encoding="utf-8",
    )

    # Stub DualDieLingBotEngine so we test the full patched lifecycle without 65 GB weights
    frames_u8 = np.zeros((5, 64, 64, 3), dtype=np.uint8)
    frames_u8[:, :, :, 1] = 128
    sample_mp4 = encode_rgb_frames_to_mp4_bytes(frames_u8, fps=24, crf="18", preset="ultrafast", threads="2")

    class _FakeEngine:
        def __init__(self, model_dir, output_dir, **kwargs):
            self.model_dir = model_dir
            self.output_dir = pathlib.Path(output_dir)
            self.logs_dir = self.output_dir / "logs"
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            self.rank = 0
            self.world_size = 1
            self.device = torch.device("cpu")
            self.tp_group = None
            self.vae_mode = "2die_bf16"
            self.transformer = nn.Linear(4, 4)
            self.text_encoder = nn.Linear(4, 4)
            self.vae = nn.Linear(4, 4)
            self.processor = object()
            self.scheduler = object()

        def load(self):
            # Confirm default device was reset to CPU even if loader entered another device context
            assert torch.empty(1).device.type == "cpu"

        def _run_collective_request(self, req, return_mode="mp4_bytes"):
            if return_mode == "mp4_bytes":
                return sample_mp4, {"e2e_s": 1.23, "dit_8step_s": 1.0}
            if return_mode == "uint8_ndarray":
                return frames_u8, {"e2e_s": 1.23}
            return frames_u8.astype(np.float32) / 255.0, {"e2e_s": 1.23}

    monkeypatch.setattr(dte, "DualDieLingBotEngine", _FakeEngine)
    monkeypatch.setenv("ENABLE_LINGBOT_ASCEND_PLUGIN", "1")
    monkeypatch.setenv("LINGBOT_OUTPUT_DIR", str(tmp_path / "plugin_out"))

    # Remove any prior vllm_omni modules and load via sitecustomize meta_path finder
    saved_modules = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "vllm_omni" or k.startswith("vllm_omni.")}
    saved_meta_path = list(sys.meta_path)
    monkeypatch.syspath_prepend(str(fake_pkg_root))
    try:
        sc_spec = importlib.util.spec_from_file_location(
            "_test_omni_sitecustomize", str(SUBMISSION_ROOT / "omni_patch" / "sitecustomize.py")
        )
        assert sc_spec is not None and sc_spec.loader is not None
        sc_mod = importlib.util.module_from_spec(sc_spec)
        sc_spec.loader.exec_module(sc_mod)

        mod = importlib.import_module("vllm_omni.diffusion.models.lingbot_video.pipeline_lingbot_video")
        assert getattr(mod.LingBotVideoPipeline, "_ascend_a3_patched", False) is True
        # Idempotent second call
        assert patch_lingbot_pipeline_module(mod) is True

        od_cfg = types.SimpleNamespace(model=str(tmp_path), flow_shift=3.0, enable_diffusion_pipeline_profiler=True)
        for out_mode, expected_type in [
            ("mp4_bytes", bytes),
            ("uint8_ndarray", np.ndarray),
            ("float32_ndarray", np.ndarray),
        ]:
            monkeypatch.setenv("LINGBOT_OMNI_OUTPUT_MODE", out_mode)
            pipe = mod.LingBotVideoPipeline(od_config=od_cfg)
            assert pipe.to("cpu", dtype=torch.bfloat16) is pipe
            loaded = pipe.load_weights([])
            assert loaded == {n for n, _ in pipe.named_parameters()}
            sp = types.SimpleNamespace(
                width=64,
                height=64,
                num_frames=5,
                fps=24,
                frame_rate=24.0,
                num_inference_steps=8,
                guidance_scale=1.0,
                guidance_scale_provided=True,
                seed=2,
                extra_args={},
            )
            batch = types.SimpleNamespace(
                requests=[types.SimpleNamespace(prompt={"prompt": "test prompt", "modalities": ["video"]}, sampling_params=sp)],
                num_reqs=1,
            )
            out = pipe.forward(batch)
            assert pipe.stage_durations.get("e2e_s") == 1.23
            post_fn = mod.get_lingbot_video_post_process_func(od_cfg)
            post_out = post_fn(out.output, sp)
            val = post_out["video"]
            assert isinstance(val, expected_type)
            if out_mode == "mp4_bytes":
                assert verify_mp4_ftyp(val)
            elif out_mode == "uint8_ndarray":
                assert val.dtype == np.uint8 and val.shape == (5, 64, 64, 3)
            else:
                assert val.dtype == np.float32 and val.shape == (5, 64, 64, 3)
    finally:
        for k in list(sys.modules):
            if k == "vllm_omni" or k.startswith("vllm_omni."):
                sys.modules.pop(k, None)
        sys.modules.update(saved_modules)
        sys.meta_path[:] = saved_meta_path


def test_start_sh_vllm_omni_contract_and_lf():
    raw = (SUBMISSION_ROOT / "start.sh").read_bytes()
    assert b"\r\n" not in raw, "start.sh must use LF line endings"
    text = raw.decode("utf-8")
    for token in (
        "exec vllm",
        "--omni",
        "--model-class-name LingBotVideoPipeline",
        "--served-model-name lingbot-video-moe-dmd-30b-a3b",
        "--tensor-parallel-size",
        "--enable-layerwise-offload",
        "--enforce-eager",
        "omni_patch",
        "TOKENIZERS_PARALLELISM",
        "TRITON_CACHE_DIR",
        "LINGBOT_WORKER_TRACE_FILE",
    ):
        assert token in text, f"Missing expected vLLM-Omni launch token in start.sh: {token}"


def test_v12_post_request_release_idle_npu_cache_and_layerwise_offload(tmp_path: pathlib.Path, monkeypatch):
    import types
    import src.distributed_tp2_engine as dte
    from src.vllm_omni_lingbot_plugin import patch_lingbot_pipeline_module

    calls: list[str] = []

    class _FakeEngine:
        def __init__(self, model_dir, output_dir, **kwargs):
            calls.append(f"init:on_cpu={kwargs.get('text_encoder_on_cpu')}")
            self.logs_dir = tmp_path / "logs"
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            self.rank = 0
            self.world_size = 2
            self.device = torch.device("cpu")
            self.tp_group = None
            self.vae_mode = "2die_bf16"
            self.transformer = torch.nn.Linear(4, 4)
            self.text_encoder = torch.nn.Linear(4, 4)
            self.processor = None
            self.vae = torch.nn.Linear(4, 4)
            self.scheduler = None

        def load(self):
            calls.append("load")

        def _run_collective_request(self, req_dict, return_mode="mp4_bytes"):
            calls.append("run")
            return b"\x00\x00\x00\x18ftypmp42", {"e2e_s": 0.5}

        def release_idle_npu_cache(self):
            calls.append("release_idle_npu_cache")

    mod = types.ModuleType("_fake_v12_pipe")
    mod.PROMPT_TEMPLATE = "{}"
    mod.IMG_PROMPT_TEMPLATE = ""
    mod.DEFAULT_NEGATIVE_PROMPT = ""
    mod.DEFAULT_NEGATIVE_PROMPT_IMAGE = ""

    class LingBotVideoPipeline(torch.nn.Module):
        def __init__(self, *, od_config, prefix=""):
            super().__init__()
            raise AssertionError("unpatched")

        def forward(self, req):
            raise AssertionError("unpatched")

    mod.LingBotVideoPipeline = LingBotVideoPipeline
    monkeypatch.setattr(dte, "DualDieLingBotEngine", _FakeEngine)
    monkeypatch.setenv("LINGBOT_OMNI_OUTPUT_MODE", "mp4_bytes")
    assert patch_lingbot_pipeline_module(mod) is True

    od_cfg = types.SimpleNamespace(
        model=str(tmp_path),
        flow_shift=3.0,
        enable_diffusion_pipeline_profiler=False,
        enable_layerwise_offload=True,
    )
    pipe = mod.LingBotVideoPipeline(od_config=od_cfg)
    assert getattr(pipe.transformer, "_ascend_tp2_resident", False) is True
    sp = types.SimpleNamespace(
        width=64, height=64, num_frames=5, fps=24, frame_rate=24.0,
        num_inference_steps=8, guidance_scale=1.0, guidance_scale_provided=True, seed=2, extra_args={},
    )
    batch = types.SimpleNamespace(
        requests=[types.SimpleNamespace(prompt={"prompt": "hi", "modalities": ["video"]}, sampling_params=sp)],
        num_reqs=1,
    )
    pipe.forward(batch)
    assert calls == ["init:on_cpu=True", "load", "run", "release_idle_npu_cache"]


def test_v12_deferred_idle_empty_cache_cancels_on_b2b_and_fires_on_idle(monkeypatch):
    import threading
    import time
    import types
    import src.distributed_tp2_engine as dte

    ev = threading.Event()
    calls: list[str] = []

    class _FakeNpuMod:
        @staticmethod
        def set_device(dev):
            calls.append(f"set_device:{dev}")

        @staticmethod
        def synchronize():
            calls.append("sync")

        @staticmethod
        def empty_cache():
            calls.append("empty_cache")
            ev.set()

    monkeypatch.setattr(dte, "torch_npu", object())
    monkeypatch.setattr(torch, "npu", _FakeNpuMod, raising=False)

    eng = object.__new__(dte.DualDieLingBotEngine)
    eng.rank = 0
    eng.device = types.SimpleNamespace(type="npu")
    eng.enable_post_req_empty_cache = True
    eng.idle_empty_cache_delay_s = 0.08
    eng._idle_cache_lock = threading.Lock()
    eng._idle_cache_timer = None
    eng._idle_cache_gen = 0
    eng._idle_cache_in_request = False

    # Request 1 finishes -> schedules timer; Request 2 starts within 20ms -> cancels timer cleanly!
    eng.release_idle_npu_cache()
    time.sleep(0.02)
    eng._cancel_idle_npu_cache_release()
    time.sleep(0.12)
    assert calls == [], f"Back-to-back request should cancel deferred empty_cache, got {calls}"

    # Request 2 finishes and stays idle -> timer fires once!
    eng.release_idle_npu_cache()
    assert ev.wait(timeout=1.5), "Deferred idle empty_cache did not fire after idle delay"
    assert calls == ["set_device:namespace(type='npu')", "sync", "empty_cache"]


def test_v12_1_mp4_ipc_cap_avoids_64m_shm_sigbus(monkeypatch):
    import src.vllm_omni_lingbot_plugin as plugin

    monkeypatch.delenv("LINGBOT_OMNI_OUTPUT_MODE", raising=False)
    monkeypatch.delenv("LINGBOT_MAX_MP4_IPC_BYTES", raising=False)
    monkeypatch.setattr(plugin, "_message_queue_supports_zmq_overflow", lambda: True)
    _, cap = plugin.detect_vllm_omni_video_output_mode()
    # Must comfortably pass >6 MiB (e.g. 11.25 MiB high-detail VBench MP4) via MessageQueue ZMQ overflow
    # rather than decoding to a 145 MiB uint8 ndarray that triggers SIGBUS (-7) on 64 MiB /dev/shm.
    assert cap >= 64 * 1024 * 1024


def test_parse_omni_diffusion_dummy_run_preserves_small_frames():
    import types
    from src.vllm_omni_lingbot_plugin import parse_omni_diffusion_request

    class _DummyReq:
        request_id = "__dummy_diffusion_request__"
        prompt = {"prompt": "dummy run", "modalities": ["video"]}
        sampling_params = types.SimpleNamespace(
            width=512,
            height=512,
            num_frames=1,
            fps=24,
            num_inference_steps=2,
            guidance_scale=0.0,
            guidance_scale_provided=True,
            seed=2,
            extra_args={"cfg_text_scale": 1.0, "cfg_img_scale": 1.0},
        )

        def is_dummy_run(self):
            return True

    batch = types.SimpleNamespace(requests=[_DummyReq()], num_reqs=1)
    _, parsed = parse_omni_diffusion_request(batch, types.SimpleNamespace(flow_shift=3.0))
    assert parsed["is_dummy"] is True
    assert parsed["num_frames"] == 1
    assert parsed["width"] == 512 and parsed["height"] == 512
    assert parsed["num_inference_steps"] == 2
    assert parsed["guidance_scale"] == 1.0


def test_sitecustomize_hooks_executor_worker_and_registry(tmp_path: Path, monkeypatch):
    import importlib
    import importlib.util
    import types

    fake_pkg_root = tmp_path / "fake_site_v6"
    for rel in (
        "vllm_omni/__init__.py",
        "vllm_omni/diffusion/__init__.py",
        "vllm_omni/diffusion/executor/__init__.py",
        "vllm_omni/diffusion/worker/__init__.py",
        "vllm_omni/diffusion/models/__init__.py",
        "vllm_omni/diffusion/models/alt_lingbot/__init__.py",
    ):
        p = fake_pkg_root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("", encoding="utf-8")

    (fake_pkg_root / "vllm_omni/diffusion/models/alt_lingbot/custom_pipe.py").write_text(
        "from torch import nn\n"
        "class LingBotVideoPipeline(nn.Module):\n"
        "    @property\n"
        "    def stage_durations(self):\n"
        "        return dict(getattr(self, '_stage_durations', {}))\n"
        "    def __init__(self, *, od_config, prefix=''):\n"
        "        raise RuntimeError('unpatched alt')\n"
        "    def forward(self, req):\n"
        "        raise RuntimeError('unpatched alt')\n",
        encoding="utf-8",
    )
    (fake_pkg_root / "vllm_omni/diffusion/registry.py").write_text(
        "import importlib\n"
        "_DIFFUSION_MODELS = {'LingBotVideoPipeline': ('alt_lingbot', 'custom_pipe', 'LingBotVideoPipeline')}\n"
        "class _Reg:\n"
        "    @staticmethod\n"
        "    def _try_load_model_cls(name):\n"
        "        m = importlib.import_module('vllm_omni.diffusion.models.alt_lingbot.custom_pipe')\n"
        "        return getattr(m, name)\n"
        "DiffusionModelRegistry = _Reg()\n"
        "def initialize_model(od_config, model_init_kwargs=None):\n"
        "    return DiffusionModelRegistry._try_load_model_cls(od_config.model_class_name)\n",
        encoding="utf-8",
    )
    (fake_pkg_root / "vllm_omni/diffusion/executor/multiproc_executor.py").write_text(
        "import logging\n"
        "logger = logging.getLogger('test.multiproc_executor')\n"
        "class MultiprocDiffusionExecutor:\n"
        "    def _launch_workers(self):\n"
        "        logger.error('Rank 0 scheduler is dead. Please check if there are relevant logs.')\n"
        "        logger.error('Exit code: -9')\n"
        "        raise EOFError()\n",
        encoding="utf-8",
    )
    (fake_pkg_root / "vllm_omni/diffusion/worker/diffusion_worker.py").write_text(
        "class WorkerProc:\n"
        "    def __init__(self, od_config, gpu_id=0):\n"
        "        raise ValueError('simulated worker boom')\n"
        "    @staticmethod\n"
        "    def worker_main(rank):\n"
        "        return WorkerProc(None, gpu_id=rank)\n",
        encoding="utf-8",
    )

    trace_file = tmp_path / "worker_trace.log"
    monkeypatch.setenv("LINGBOT_WORKER_TRACE_FILE", str(trace_file))
    monkeypatch.setenv("ENABLE_LINGBOT_ASCEND_PLUGIN", "1")
    saved_modules = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "vllm_omni" or k.startswith("vllm_omni.")}
    saved_meta_path = list(sys.meta_path)
    monkeypatch.syspath_prepend(str(fake_pkg_root))
    try:
        sc_spec = importlib.util.spec_from_file_location(
            "_test_omni_sitecustomize_v6", str(SUBMISSION_ROOT / "omni_patch" / "sitecustomize.py")
        )
        assert sc_spec is not None and sc_spec.loader is not None
        sc_mod = importlib.util.module_from_spec(sc_spec)
        sc_spec.loader.exec_module(sc_mod)

        # 1. Registry dynamic discovery patches alt module path automatically
        reg_mod = importlib.import_module("vllm_omni.diffusion.registry")
        cls = reg_mod.initialize_model(types.SimpleNamespace(model_class_name="LingBotVideoPipeline"))
        assert getattr(cls, "_ascend_a3_patched", False) is True
        assert getattr(cls, "diffusion_lora_defer_moe_wrap", False) is True

        # 2. WorkerProc.worker_main MUST stay spawn-picklable and WorkerProc.__init__ records exceptions
        import pickle

        worker_mod = importlib.import_module("vllm_omni.diffusion.worker.diffusion_worker")
        assert pickle.loads(pickle.dumps(worker_mod.WorkerProc.worker_main)) is worker_mod.WorkerProc.worker_main
        with pytest.raises(ValueError, match="simulated worker boom"):
            worker_mod.WorkerProc.worker_main(0)
        assert "simulated worker boom" in trace_file.read_text(encoding="utf-8")

        # 3. MultiprocDiffusionExecutor._launch_workers surfaces exitcode + trace tail on EOFError
        exec_mod = importlib.import_module("vllm_omni.diffusion.executor.multiproc_executor")
        with pytest.raises(RuntimeError) as exc_info:
            exec_mod.MultiprocDiffusionExecutor()._launch_workers()
        msg = str(exc_info.value)
        assert "LINGBOT_WORKER_STARTUP_FAILED" in msg
        assert "Exit code: -9" in msg
        assert "simulated worker boom" in msg
    finally:
        for k in list(sys.modules):
            if k == "vllm_omni" or k.startswith("vllm_omni."):
                sys.modules.pop(k, None)
        sys.modules.update(saved_modules)
        sys.meta_path[:] = saved_meta_path


def test_attn_probe_isolates_ez1009_and_selects_working_fa_bnsd(monkeypatch):
    import types
    import torch.nn.functional as F
    import src.distributed_tp2_engine as dte

    class _FakeNpu:
        @staticmethod
        def npu_fused_infer_attention_score_v2(*args, **kwargs):
            raise RuntimeError("Execution_Error(EZ1009): Failed to execute operator EagleFusedInferAttentionScore_0")

        @staticmethod
        def npu_fusion_attention(q, k, v, *, head_num, input_layout, scale, keep_prob, inner_precise):
            assert input_layout == "BNSD"
            return (F.scaled_dot_product_attention(q, k, v, is_causal=False, scale=scale),)

    eng = object.__new__(dte.DualDieLingBotEngine)
    eng._selected_attn_kernel = "auto"
    eng.device = types.SimpleNamespace(type="npu")
    eng.rank = 0
    eng.tp_group = None
    eng._sync = lambda: None

    # Redirect tensor creation on fake "npu" device to CPU for pure logic test
    orig_randn = torch.randn

    def _cpu_randn(*args, **kwargs):
        kwargs["device"] = "cpu"
        return orig_randn(*args, **kwargs)

    monkeypatch.setattr(dte, "torch_npu", _FakeNpu)
    monkeypatch.setattr(torch, "randn", _cpu_randn)
    monkeypatch.setattr(torch, "npu", types.SimpleNamespace(empty_cache=lambda: None), raising=False)

    chosen = eng._select_best_bf16_attn_kernel()
    assert chosen == "fa_bnsd", f"Expected fa_bnsd fallback after EZ1009, got {chosen}"


def test_streaming_tp2_rank0_broadcast_matches_direct_sharding(tmp_path: Path, monkeypatch):
    import json
    import queue
    import threading
    from safetensors.torch import save_file
    import src.distributed_tp2_engine as dte

    tf_dir = tmp_path / "transformer"
    tf_dir.mkdir(parents=True)
    torch.manual_seed(123)
    ref_model = _MiniTransformer()
    sd = ref_model.state_dict()
    keys = sorted(sd.keys())
    mid = len(keys) // 2
    save_file({k: sd[k].detach().cpu().contiguous() for k in keys[:mid]}, str(tf_dir / "diffusion_pytorch_model-00001-of-00002.safetensors"))
    save_file({k: sd[k].detach().cpu().contiguous() for k in keys[mid:]}, str(tf_dir / "diffusion_pytorch_model-00002-of-00002.safetensors"))
    wmap = {k: "diffusion_pytorch_model-00001-of-00002.safetensors" for k in keys[:mid]}
    wmap.update({k: "diffusion_pytorch_model-00002-of-00002.safetensors" for k in keys[mid:]})
    (tf_dir / "diffusion_pytorch_model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}), encoding="utf-8")
    (tf_dir / "config.json").write_text(json.dumps({}), encoding="utf-8")

    # Reference direct per-rank load (LINGBOT_SHARD_HCCL_EXCHANGE=0)
    monkeypatch.setenv("LINGBOT_SHARD_HCCL_EXCHANGE", "0")
    ref_ranks = {}
    for rk in (0, 1):
        e = object.__new__(dte.DualDieLingBotEngine)
        e.model_dir = str(tmp_path)
        e.rank = rk
        e.world_size = 2
        e.device = torch.device("cpu")
        e.tp_group = None
        e.cpu_group = None
        ref_ranks[rk] = e._load_transformer_streaming_tp2(_MiniTransformer)

    # Now run Rank 0 + Rank 1 concurrently with LINGBOT_SHARD_HCCL_EXCHANGE=1 via threaded queues
    monkeypatch.setenv("LINGBOT_SHARD_HCCL_EXCHANGE", "1")
    obj_q: queue.Queue = queue.Queue()
    ten_q: queue.Queue = queue.Queue()
    fake_group = object()

    def _fake_broadcast(tensor, src=0, group=None):
        assert src == 0 and group is fake_group
        if threading.current_thread().name == "rank0":
            ten_q.put(tensor.clone())
        else:
            tensor.copy_(ten_q.get(timeout=5.0))

    monkeypatch.setattr(dte.dist, "broadcast", _fake_broadcast)

    out_ranks: dict[int, nn.Module] = {}
    errs: list[BaseException] = []

    def _worker(rk: int):
        try:
            e = object.__new__(dte.DualDieLingBotEngine)
            e.model_dir = str(tmp_path)
            e.rank = rk
            e.world_size = 2
            e.device = torch.device("cpu")
            e.tp_group = fake_group
            e.cpu_group = fake_group

            def _bcast_obj(lst, src=0):
                assert src == 0
                if rk == 0:
                    obj_q.put(lst[0])
                else:
                    lst[0] = obj_q.get(timeout=5.0)

            e._bcast_obj = _bcast_obj
            out_ranks[rk] = e._load_transformer_streaming_tp2(_MiniTransformer)
        except BaseException as exc:
            errs.append(exc)

    t0 = threading.Thread(target=_worker, args=(0,), name="rank0")
    t1 = threading.Thread(target=_worker, args=(1,), name="rank1")
    t0.start(); t1.start()
    t0.join(timeout=15.0); t1.join(timeout=15.0)
    assert not errs, f"Exchange worker error: {errs}"
    for rk in (0, 1):
        sd_ref = ref_ranks[rk].state_dict()
        sd_new = out_ranks[rk].state_dict()
        assert set(sd_ref.keys()) == set(sd_new.keys())
        for k in sd_ref:
            assert sd_ref[k].dtype == sd_new[k].dtype, f"dtype mismatch on rank {rk} key {k}"
            assert torch.equal(sd_ref[k], sd_new[k]), f"value mismatch on rank {rk} key {k}"


def test_wave7_algebraic_lse_depadding_exact_math():
    """Verify Wave 7 exact algebraic LSE de-padding: O_exact = O_pad * U / (U - r * exp(-M))."""
    torch.manual_seed(777)
    N, S_real, D = 4, 250, 128
    S_fa = ((S_real + 127) // 128) * 128  # 256 -> r = 6
    r_pad = float(S_fa - S_real)
    scale = D ** -0.5

    q = torch.randn(1, N, S_real, D, dtype=torch.bfloat16)
    k = torch.randn(1, N, S_real, D, dtype=torch.bfloat16)
    v = torch.randn(1, N, S_real, D, dtype=torch.bfloat16)
    ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=False, scale=scale)

    qp = torch.zeros(1, N, S_fa, D, dtype=torch.bfloat16); qp[:, :, :S_real] = q
    kp = torch.zeros(1, N, S_fa, D, dtype=torch.bfloat16); kp[:, :, :S_real] = k
    vp = torch.zeros(1, N, S_fa, D, dtype=torch.bfloat16); vp[:, :, :S_real] = v

    # Exact FP32 padded softmax matching npu_fusion_attention outputs (o_pad, softmax_max, softmax_sum)
    scores = torch.matmul(qp.float(), kp.float().transpose(-2, -1)) * scale
    m = scores.max(dim=-1, keepdim=True).values
    exp_s = torch.exp(scores - m)
    u = exp_s.sum(dim=-1, keepdim=True)
    o_pad = torch.matmul(exp_s / u, vp.float())

    corr = u[:, :, :S_real, :] / torch.clamp(u[:, :, :S_real, :] - r_pad * torch.exp(-m[:, :, :S_real, :]), min=1e-12)
    o_exact = o_pad[:, :, :S_real, :] * corr

    max_err = (o_exact - ref).abs().max().item()
    assert max_err < 1e-5, f"Algebraic LSE de-padding error too large: {max_err}"


def test_wave7_select_attn_prefers_fa1_s128_lse_without_calling_fias2(monkeypatch):
    """Verify Wave 7 startup probe selects fa1_s128_lse cleanly without ever invoking EZ1009 fias2."""
    import types
    import src.distributed_tp2_engine as dte

    class _FakeNpuW7:
        @staticmethod
        def npu_fused_infer_attention_score_v2(*args, **kwargs):
            raise AssertionError("Wave 7 should NOT invoke EZ1009-prone fias2 when fa1_s128_lse succeeds!")

        @staticmethod
        def npu_fusion_attention(q, k, v, *, head_num, input_layout, scale, keep_prob, inner_precise):
            assert input_layout == "BNSD"
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
            m = scores.max(dim=-1, keepdim=True).values
            exp_s = torch.exp(scores - m)
            u = exp_s.sum(dim=-1, keepdim=True)
            o = torch.matmul(exp_s / u, v.float()).to(q.dtype)
            m8 = m.expand(-1, -1, -1, 8).contiguous()
            u8 = u.expand(-1, -1, -1, 8).contiguous()
            return (o, m8, u8)

    eng = object.__new__(dte.DualDieLingBotEngine)
    eng._selected_attn_kernel = "auto"
    eng.enable_w7_fa1_lse = True
    eng.device = types.SimpleNamespace(type="npu")
    eng.rank = 0
    eng.tp_group = None
    eng._sync = lambda: None

    orig_randn, orig_zeros = torch.randn, torch.zeros
    monkeypatch.setattr(dte, "torch_npu", _FakeNpuW7)
    monkeypatch.setattr(torch, "randn", lambda *a, **kw: orig_randn(*a, **{**kw, "device": "cpu"}))
    monkeypatch.setattr(torch, "zeros", lambda *a, **kw: orig_zeros(*a, **{**kw, "device": "cpu"}))
    monkeypatch.setattr(torch, "npu", types.SimpleNamespace(empty_cache=lambda: None), raising=False)

    chosen = eng._select_best_bf16_attn_kernel()
    assert chosen == "fa_bnsd"
    assert eng.enable_w7_fa1_lse is True


def test_sitecustomize_patches_vllm_omni_health_with_model_id(monkeypatch):
    """Verify sitecustomize enriches vLLM-Omni GET /health 200 with model id while preserving 503."""
    import importlib.util
    import types
    from fastapi import APIRouter, FastAPI, Request
    from fastapi.responses import JSONResponse, Response
    from fastapi.testclient import TestClient

    sc_path = SUBMISSION_ROOT / "omni_patch" / "sitecustomize.py"
    spec = importlib.util.spec_from_file_location("_test_sc_health", str(sc_path))
    sc_mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    monkeypatch.setenv("ENABLE_LINGBOT_ASCEND_PLUGIN", "0")
    spec.loader.exec_module(sc_mod)

    monkeypatch.setenv("LINGBOT_SERVED_MODEL_NAME", "lingbot-video-moe-dmd-30b-a3b")
    state = {"mode": "ok"}
    fake_api = types.ModuleType("vllm_omni.entrypoints.openai.api_server")
    router = APIRouter()

    @router.get("/health")
    async def health(raw_request: Request) -> Response:
        del raw_request
        if state["mode"] == "ok":
            return JSONResponse(content={"status": "healthy"}, status_code=200)
        if state["mode"] == "empty200":
            return Response(status_code=200)
        return JSONResponse(content={"status": "unhealthy"}, status_code=503)

    fake_api.router = router
    fake_api.health = health

    sc_mod._patch_api_server_module(fake_api)

    app = FastAPI()
    app.include_router(fake_api.router)
    client = TestClient(app)

    r_ok = client.get("/health")
    assert r_ok.status_code == 200
    assert r_ok.json() == {"status": "healthy", "model": "lingbot-video-moe-dmd-30b-a3b"}

    state["mode"] = "empty200"
    r_empty = client.get("/health")
    assert r_empty.status_code == 200
    assert r_empty.json() == {"status": "healthy", "model": "lingbot-video-moe-dmd-30b-a3b"}

    state["mode"] = "unhealthy"
    r_bad = client.get("/health")
    assert r_bad.status_code == 503
    assert r_bad.json() == {"status": "unhealthy"}


def test_triton_subprocess_probe_skips_unused_post_res3_by_default(monkeypatch):
    """Verify cold subprocess Triton probe skips inactive post_res3 kernels by default and uses 240s timeout."""
    import types
    import src.distributed_tp2_engine as dte

    captured: list[tuple[str, int]] = []

    def _fake_run(cmd, env=None, capture_output=True, text=True, timeout=None):
        captured.append((cmd[2], int(timeout)))
        return types.SimpleNamespace(
            returncode=0,
            stdout="TRITON_STAGE dit=1\nTRITON_STAGE vae=1\nTRITON_ALL_RESULT dit=1 laser=0 halfrope=0 vae=1\n",
            stderr="",
        )

    monkeypatch.setattr(dte.subprocess, "run", _fake_run)
    dit_ok, laser_ok, hr_ok, vae_ok, _ = dte._probe_triton_all_subprocess("npu:0", "/tmp/proj", include_post_res3=False)
    assert dit_ok and vae_ok and not laser_ok and not hr_ok
    assert "triton_fused_post_res3(" not in captured[0][0]
    assert "triton_bnsd_depad_to_2d(" in captured[0][0]
    assert captured[0][1] == 240

    dit_ok2, laser_ok2, hr_ok2, vae_ok2, _ = dte._probe_triton_all_subprocess("npu:0", "/tmp/proj", include_post_res3=True)
    assert dit_ok2 and vae_ok2 and not laser_ok2 and not hr_ok2
    assert "triton_fused_post_res3(" in captured[1][0]


def test_wave8_opp_preservation_and_laser_probe_math(monkeypatch):
    """Verify Wave 8 MindIE-SD aie_ascendc OPP handling, Triton W8 probe warmup, and exact power-of-two pre-scaling."""
    import math
    import os
    import types
    import torch.nn.functional as F
    import src.distributed_tp2_engine as dte
    from src.lingbot_ascend_patches import strip_aie_ascendc_from_env

    sample_opp = "/opt/mindiesd/ops/vendors/customize_transformer:/opt/mindiesd/ops/vendors/aie_ascendc:/opt/eagle/opp"
    monkeypatch.setenv("ENABLE_W8_LASER_ATTN", "1")
    monkeypatch.setenv("ASCEND_CUSTOM_OPP_PATH", sample_opp)
    strip_aie_ascendc_from_env()
    assert "aie_ascendc" in os.environ["ASCEND_CUSTOM_OPP_PATH"]
    assert "eagle" not in os.environ["ASCEND_CUSTOM_OPP_PATH"]

    monkeypatch.setenv("ENABLE_W8_LASER_ATTN", "0")
    monkeypatch.setenv("ASCEND_CUSTOM_OPP_PATH", sample_opp)
    strip_aie_ascendc_from_env()
    assert "aie_ascendc" not in os.environ["ASCEND_CUSTOM_OPP_PATH"]
    assert "eagle" not in os.environ["ASCEND_CUSTOM_OPP_PATH"]

    captured: list[str] = []

    def _fake_run(cmd, env=None, capture_output=True, text=True, timeout=None):
        captured.append(cmd[2])
        return types.SimpleNamespace(
            returncode=0,
            stdout="TRITON_STAGE dit=1\nTRITON_STAGE laser=1\nTRITON_STAGE vae=1\nTRITON_ALL_RESULT dit=1 laser=1 halfrope=0 vae=1\n",
            stderr="",
        )

    monkeypatch.setattr(dte.subprocess, "run", _fake_run)
    dit_ok, laser_ok, hr_ok, vae_ok, _ = dte._probe_triton_all_subprocess("npu:0", "/tmp/proj", include_w8_laser=True)
    assert dit_ok and laser_ok and vae_ok and not hr_ok
    assert "triton_bnsd_scale_to_2d(o_b16" in captured[0]
    assert "triton_bnsd_scale_to_2d(o_f16" in captured[0]
    assert "inv_scale=0.25" in captured[0]

    # Exact algebraic invariance of power-of-two input pre-scaling (input_scale=4.0)
    torch.manual_seed(7)
    q = torch.randn(1, 4, 32, 64, dtype=torch.bfloat16)
    k = torch.randn(1, 4, 32, 64, dtype=torch.bfloat16)
    v = torch.randn(1, 4, 32, 64, dtype=torch.bfloat16)
    sc = 1.0 / math.sqrt(64)
    in_sc = 4.0
    inv_sc = 1.0 / in_sc
    ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), scale=sc)
    scaled = (
        F.scaled_dot_product_attention(
            (q.float() * inv_sc).to(torch.bfloat16).float(),
            (k.float() * inv_sc).to(torch.bfloat16).float(),
            (v.float() * inv_sc).to(torch.float16).float(),
            scale=sc * (in_sc * in_sc),
        )
        * in_sc
    )
    assert (scaled - ref).abs().max().item() < 2e-2


def test_wave10_halfsplit_rope_p2p_out_and_vae_upsample(monkeypatch):
    """Verify Wave 10 Half-Split orthogonal RoPE invariance, P2P OutProj bias-once parity, and VAE 2x2 nearest parity."""
    import types
    import torch.nn.functional as F
    import src.distributed_tp2_engine as dte

    # 1. Exact mathematical invariance of Half-Split orthogonal channel permutation [0,2,...,D-2, 1,3,...,D-1]
    torch.manual_seed(17)
    S, N, D, H = 64, 4, 128, 256
    x = torch.randn(1, S, H, dtype=torch.float32)
    wq = torch.randn(N * D, H, dtype=torch.float32) * 0.1
    wk = torch.randn(N * D, H, dtype=torch.float32) * 0.1
    nq = torch.randn(D, dtype=torch.float32).abs() + 0.5
    nk = torch.randn(D, dtype=torch.float32).abs() + 0.5
    theta = torch.randn(S, D // 2, dtype=torch.float32)
    c_h, s_h = torch.cos(theta), torch.sin(theta)

    # Interleaved reference
    q0 = F.linear(x, wq).view(1, S, N, D).transpose(1, 2)
    k0 = F.linear(x, wk).view(1, S, N, D).transpose(1, 2)
    q0 = q0 * torch.rsqrt(q0.pow(2).mean(-1, keepdim=True) + 1e-6) * nq
    k0 = k0 * torch.rsqrt(k0.pow(2).mean(-1, keepdim=True) + 1e-6) * nk
    qe, qo = q0[..., 0::2], q0[..., 1::2]
    ke, ko = k0[..., 0::2], k0[..., 1::2]
    q_ref = torch.stack([qe * c_h - qo * s_h, qo * c_h + qe * s_h], dim=-1).flatten(-2)
    k_ref = torch.stack([ke * c_h - ko * s_h, ko * c_h + ke * s_h], dim=-1).flatten(-2)
    dot_ref = torch.matmul(q_ref, k_ref.transpose(-1, -2))

    # Half-split permuted weights & norms
    perm = torch.cat([torch.arange(0, D, 2), torch.arange(1, D, 2)])
    wq_p = wq.view(N, D, H)[:, perm, :].reshape(N * D, H)
    wk_p = wk.view(N, D, H)[:, perm, :].reshape(N * D, H)
    nq_p, nk_p = nq[perm], nk[perm]
    qp = F.linear(x, wq_p).view(1, S, N, D).transpose(1, 2)
    kp = F.linear(x, wk_p).view(1, S, N, D).transpose(1, 2)
    qp = qp * torch.rsqrt(qp.pow(2).mean(-1, keepdim=True) + 1e-6) * nq_p
    kp = kp * torch.rsqrt(kp.pow(2).mean(-1, keepdim=True) + 1e-6) * nk_p
    q_hs = torch.cat([qp[..., : D // 2] * c_h - qp[..., D // 2 :] * s_h, qp[..., D // 2 :] * c_h + qp[..., : D // 2] * s_h], dim=-1)
    k_hs = torch.cat([kp[..., : D // 2] * c_h - kp[..., D // 2 :] * s_h, kp[..., D // 2 :] * c_h + kp[..., : D // 2] * s_h], dim=-1)
    dot_hs = torch.matmul(q_hs, k_hs.transpose(-1, -2))
    assert (dot_hs - dot_ref).abs().max().item() < 1e-4

    # 2. P2P50MB OutProj exact bias-once parity vs full linear
    out_full = torch.randn(S, 2 * N * D, dtype=torch.float32)
    w_out = torch.randn(H, 2 * N * D, dtype=torch.float32) * 0.1
    b_out = torch.randn(H, dtype=torch.float32) * 0.1
    y_full = F.linear(out_full, w_out, b_out)
    w0, w1 = w_out[:, : N * D], w_out[:, N * D :]
    y_p2p = F.linear(out_full[:, : N * D], w0, b_out) + F.linear(out_full[:, N * D :], w1)
    assert (y_p2p - y_full).abs().max().item() < 1e-4

    # 3. Bit-exact parity of 2x2 nearest vs nearest-exact for WanUpsample
    u = torch.randn(2, 16, 12, 14, dtype=torch.bfloat16)
    u_ex = F.interpolate(u, scale_factor=(2.0, 2.0), mode="nearest-exact")
    u_nr = F.interpolate(u, scale_factor=(2.0, 2.0), mode="nearest")
    assert torch.equal(u_ex, u_nr)

    # 4. Triton subprocess probe warms up HalfRope kernel independently
    captured: list[str] = []

    def _fake_run(cmd, env=None, capture_output=True, text=True, timeout=None):
        captured.append(cmd[2])
        return types.SimpleNamespace(
            returncode=0,
            stdout=(
                "TRITON_STAGE dit=1\nTRITON_STAGE laser=1\nTRITON_STAGE vae=1\n"
                "TRITON_STAGE halfrope=1\nTRITON_ALL_RESULT dit=1 laser=1 halfrope=1 vae=1\n"
            ),
            stderr="",
        )

    monkeypatch.setattr(dte.subprocess, "run", _fake_run)
    dit_ok, laser_ok, hr_ok, vae_ok, _ = dte._probe_triton_all_subprocess(
        "npu:0", "/tmp/proj", include_w8_laser=True, include_halfrope=True
    )
    assert dit_ok and laser_ok and hr_ok and vae_ok
    assert "triton_fused_qkv_qknorm_halfrope_offset_pad_fp32(" in captured[0]


def test_wave11_split_shared_moe_p2p_and_postres3_probe(monkeypatch):
    """Verify Wave 11 split-Shared MoE algebra, P2P sum parity vs ReduceScatter, and PostRes3 warmup probe."""
    import types
    import torch.nn.functional as F
    import src.distributed_tp2_engine as dte

    torch.manual_seed(23)
    S_local, H, I = 16, 64, 32
    x = torch.randn(S_local, H, dtype=torch.float32)
    r0_full = torch.randn(2 * S_local, H, dtype=torch.float32)
    r1_full = torch.randn(2 * S_local, H, dtype=torch.float32)
    wg = torch.randn(I, H, dtype=torch.float32) * 0.1
    wu = torch.randn(I, H, dtype=torch.float32) * 0.1
    wd = torch.randn(H, I, dtype=torch.float32) * 0.1

    # Split-shared matches fused shared bit-for-bit
    w_gu = torch.cat([wg, wu], dim=0)
    gu = F.linear(x, w_gu)
    g, u = gu.chunk(2, dim=-1)
    sh_split = F.linear(F.silu(g) * u, wd)
    sh_ref = F.linear(F.silu(F.linear(x, wg)) * F.linear(x, wu), wd)
    assert (sh_split - sh_ref).abs().max().item() < 1e-5

    # Pure-SDMA P2P sum (sub1 + sub2 + sub3) matches ReduceScatter + shared on both ranks
    rs_r0 = (r0_full[:S_local] + r1_full[:S_local]) + sh_ref
    rs_r1 = (r0_full[S_local:] + r1_full[S_local:]) + sh_ref
    p2p_r0 = r0_full[:S_local] + r1_full[:S_local] + sh_split
    p2p_r1 = r1_full[S_local:] + r0_full[S_local:] + sh_split
    assert (p2p_r0 - rs_r0).abs().max().item() < 1e-5
    assert (p2p_r1 - rs_r1).abs().max().item() < 1e-5

    # Probe with include_post_res3=True (required for Wave 11 Split-Shared P2P MoE) warms PostRes3 kernels
    captured: list[str] = []

    def _fake_run(cmd, env=None, capture_output=True, text=True, timeout=None):
        captured.append(cmd[2])
        return types.SimpleNamespace(
            returncode=0,
            stdout="TRITON_STAGE dit=1\nTRITON_STAGE laser=1\nTRITON_STAGE vae=1\nTRITON_ALL_RESULT dit=1 laser=1 halfrope=0 vae=1\n",
            stderr="",
        )

    monkeypatch.setattr(dte.subprocess, "run", _fake_run)
    dit_ok, laser_ok, hr_ok, vae_ok, _ = dte._probe_triton_all_subprocess("npu:0", "/tmp/proj", include_post_res3=True, include_w8_laser=True)
    assert dit_ok and laser_ok and vae_ok and not hr_ok
    assert "triton_fused_post_res3_and_adaln(" in captured[0]
    assert "triton_fused_post_res3(" in captured[0]


def test_cross_cann_triton_probe_isolation_and_sigsegv_survival(monkeypatch):
    """Verify stage-isolated Triton probe protects v8 core/Laser/VAE even if HalfRope throws or SIGSEGVs."""
    import types
    import src.distributed_tp2_engine as dte

    # 1. HalfRope is STILL probed in isolated child even when include_w8_laser=False (prevents unprotected in-worker compile)
    seen_scripts: list[str] = []

    def _fake_no_laser(cmd, env=None, capture_output=True, text=True, timeout=None):
        seen_scripts.append(cmd[2])
        return types.SimpleNamespace(
            returncode=0,
            stdout="TRITON_STAGE dit=1\nTRITON_STAGE vae=1\nTRITON_STAGE halfrope=1\nTRITON_ALL_RESULT dit=1 laser=0 halfrope=1 vae=1\n",
            stderr="",
        )

    monkeypatch.setattr(dte.subprocess, "run", _fake_no_laser)
    dit_ok, laser_ok, hr_ok, vae_ok, _ = dte._probe_triton_all_subprocess(
        "npu:0", "/tmp/proj", include_w8_laser=False, include_halfrope=True
    )
    assert (dit_ok, laser_ok, hr_ok, vae_ok) == (True, False, True, True)
    assert "triton_fused_qkv_qknorm_halfrope_offset_pad_fp32(" in seen_scripts[0]
    assert seen_scripts[0].index("TRITON_STAGE vae=1") < seen_scripts[0].index("TRITON_STAGE halfrope=1")

    # 2. Hard C++ SIGSEGV (rc=-11) during Stage 4 HalfRope preserves already-verified Stage 1/2/3 (dit/laser/vae)!
    def _fake_sigsegv_halfrope(cmd, env=None, capture_output=True, text=True, timeout=None):
        return types.SimpleNamespace(
            returncode=-11,
            stdout="TRITON_STAGE dit=1\nTRITON_STAGE laser=1\nTRITON_STAGE vae=1\n",
            stderr="Segmentation fault (core dumped)",
        )

    monkeypatch.setattr(dte.subprocess, "run", _fake_sigsegv_halfrope)
    dit_ok, laser_ok, hr_ok, vae_ok, _ = dte._probe_triton_all_subprocess(
        "npu:0", "/tmp/proj", include_w8_laser=True, include_halfrope=True
    )
    assert (dit_ok, laser_ok, hr_ok, vae_ok) == (True, True, False, True)

    # 3. _warmup_triton_fused disables ONLY HalfRope when halfrope probe fails, keeping core + LaserAttention live!
    hr_called = {"count": 0}
    monkeypatch.setattr(dte, "TRITON_AVAILABLE", True)
    monkeypatch.setattr(dte, "_probe_triton_all_subprocess", lambda *a, **kw: (True, True, False, True, True))
    monkeypatch.setattr(dte, "triton_fused_adaln", lambda *a, **kw: None)
    monkeypatch.setattr(dte, "triton_fused_post_res", lambda *a, **kw: None)
    monkeypatch.setattr(dte, "triton_fused_post_res_and_adaln", lambda *a, **kw: (None, None))
    monkeypatch.setattr(dte, "triton_fused_qkv_bnsd_qknorm_fp32", lambda *a, **kw: (None, None, None))
    monkeypatch.setattr(dte, "triton_fused_qkv_bnsd_qknorm_packed_offset_pad_fp32", lambda *a, **kw: None)
    monkeypatch.setattr(dte, "triton_bnsd_depad_to_2d", lambda *a, **kw: None)
    monkeypatch.setattr(dte, "triton_bnsd_scale_to_2d", lambda *a, **kw: None)
    monkeypatch.setattr(dte, "triton_bnsd_scale_slice_to_2d", lambda *a, **kw: None)

    def _boom_hr(*a, **kw):
        hr_called["count"] += 1
        raise AssertionError("HalfRope must NOT be invoked in main worker after subprocess probe failed!")

    monkeypatch.setattr(dte, "triton_fused_qkv_qknorm_halfrope_offset_pad_fp32", _boom_hr)

    orig_randn, orig_ones, orig_empty = torch.randn, torch.ones, torch.empty
    monkeypatch.setattr(torch, "randn", lambda *a, **kw: orig_randn(*a, **{**kw, "device": "cpu"}))
    monkeypatch.setattr(torch, "ones", lambda *a, **kw: orig_ones(*a, **{**kw, "device": "cpu"}))
    monkeypatch.setattr(torch, "empty", lambda *a, **kw: orig_empty(*a, **{**kw, "device": "cpu"}))

    class _NoopDevCtx:
        def __init__(self, *_a, **_kw):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *_a):
            return False

    monkeypatch.setattr(torch, "device", _NoopDevCtx)

    eng = object.__new__(dte.DualDieLingBotEngine)
    eng.rank = 0
    eng.world_size = 2
    eng.device = types.SimpleNamespace(type="npu")
    eng.tp_group = None
    eng.cpu_group = None
    eng.enable_sp_mod = True
    eng.enable_w7_moe_2stream = False
    eng.enable_w8_laser_attn = True
    eng.enable_w10_halfrope = True
    eng.laser_input_scale = 4.0
    eng.use_triton_fused = False
    eng._vae_triton_probe_ok = None
    eng._sync = lambda: None
    eng._barrier = lambda: None
    eng._sync_bool_and = lambda flag: bool(flag)

    eng._warmup_triton_fused()
    assert eng.use_triton_fused is True
    assert eng.enable_w8_laser_attn is True
    assert eng.enable_w10_halfrope is False
    assert eng._vae_triton_probe_ok is True
    assert hr_called["count"] == 0


def test_p2p_out_comm_probe_ok_and_graceful_reduce_scatter_fallback(monkeypatch):
    """Verify startup 3-tier HCCL OutProj probe: all_reduce warmup -> p2p -> all_to_all_single -> ReduceScatter."""
    import types
    import src.distributed_tp2_engine as dte

    orig_zeros, orig_ones = torch.zeros, torch.ones
    monkeypatch.setattr(torch, "zeros", lambda *a, **kw: orig_zeros(*a, **{**kw, "device": "cpu"}))
    monkeypatch.setattr(torch, "ones", lambda *a, **kw: orig_ones(*a, **{**kw, "device": "cpu"}))
    monkeypatch.setattr(torch, "npu", types.SimpleNamespace(empty_cache=lambda: None), raising=False)

    class _NoopDevCtx:
        def __init__(self, *_a, **_kw):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *_a):
            return False

    monkeypatch.setattr(torch, "device", _NoopDevCtx)

    ar_calls = {"n": 0}

    def _ok_ar(t, group=None):
        ar_calls["n"] += 1
        return None

    monkeypatch.setattr(dte.dist, "all_reduce", _ok_ar)

    class _FakeWork:
        def wait(self):
            return None

    def _make_eng():
        eng = object.__new__(dte.DualDieLingBotEngine)
        eng.rank = 0
        eng.world_size = 2
        eng.device = types.SimpleNamespace(type="npu")
        eng.tp_group = object()
        eng.cpu_group = None
        eng._p2p_peer_rank = 1
        eng._p2p_out_mode = "p2p"
        eng._static_moe_p2p_cap = 32
        eng._static_out2d_pad = None
        eng._static_peer_out_recv = None
        eng.use_triton_fused = True
        eng.enable_w8_laser_attn = True
        eng.enable_w7_fa1_lse = True
        eng.enable_w10_p2p_out = True
        eng._sync = lambda: None
        eng._sync_bool_and = lambda flag: bool(flag)
        return eng

    class _FakeP2POp:
        def __init__(self, op, tensor, peer, group=None):
            self.op = op
            self.tensor = tensor
            self.peer = peer
            self.group = group

    monkeypatch.setattr(dte.dist, "P2POp", _FakeP2POp)

    # 1. Healthy P2P exchange after mandatory all_reduce warmup -> mode="p2p"
    def _ok_batch(ops):
        assert ar_calls["n"] >= 1, "all_reduce warmup must run BEFORE batch_isend_irecv!"
        assert len(ops) == 2 and ops[0].peer == 1 and ops[1].peer == 1
        assert float(ops[0].tensor.float().mean().item()) == 1.0
        ops[1].tensor.fill_(2.0)
        return [_FakeWork(), _FakeWork()]

    monkeypatch.setattr(dte.dist, "batch_isend_irecv", _ok_batch)
    eng_ok = _make_eng()
    eng_ok._probe_p2p_out_comm()
    assert eng_ok.enable_w10_p2p_out is True and eng_ok._p2p_out_mode == "p2p"
    assert eng_ok._static_out2d_pad is not None and eng_ok._static_peer_out_recv is not None
    assert float(eng_ok._static_out2d_pad.abs().max().item()) == 0.0
    assert float(eng_ok._static_peer_out_recv.abs().max().item()) == 0.0

    # 2. batch_isend_irecv fails -> cascades cleanly to Tier-2 async all_to_all_single (mode="a2a")
    def _fail_batch(ops):
        raise RuntimeError("EI0020: port 16666 already bound")

    def _ok_a2a(recv, send, output_split_sizes=None, input_split_sizes=None, group=None, async_op=False):
        assert output_split_sizes == [0, 16] and input_split_sizes == [0, 16] and async_op is True
        recv.fill_(2.0)
        return _FakeWork()

    monkeypatch.setattr(dte.dist, "batch_isend_irecv", _fail_batch)
    monkeypatch.setattr(dte.dist, "all_to_all_single", _ok_a2a)
    eng_a2a = _make_eng()
    eng_a2a._probe_p2p_out_comm()
    assert eng_a2a.enable_w10_p2p_out is True and eng_a2a._p2p_out_mode == "a2a"
    assert eng_a2a._static_out2d_pad is not None and float(eng_a2a._static_peer_out_recv.abs().max().item()) == 0.0

    # 3. Both p2p and a2a fail -> disables P2P OutProj and releases static pool (mode="rs")
    def _fail_a2a(*a, **kw):
        raise RuntimeError("all_to_all_single unavailable")

    monkeypatch.setattr(dte.dist, "all_to_all_single", _fail_a2a)
    eng_fail = _make_eng()
    eng_fail._probe_p2p_out_comm()
    assert eng_fail.enable_w10_p2p_out is False and eng_fail._p2p_out_mode == "rs"
    assert eng_fail._static_out2d_pad is None and eng_fail._static_peer_out_recv is None


def test_sitecustomize_adaptive_shm_guard_only_shrinks_on_tight_dev_shm(monkeypatch):
    """Verify vLLM 0.34 MessageQueue SHM guard is a no-op on >=1GiB /dev/shm and fits 64MiB /dev/shm cleanly."""
    import importlib.util
    import types

    sc_path = SUBMISSION_ROOT / "omni_patch" / "sitecustomize.py"
    spec = importlib.util.spec_from_file_location("_test_sc_shm", str(sc_path))
    sc_mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    monkeypatch.setenv("ENABLE_LINGBOT_ASCEND_PLUGIN", "0")
    spec.loader.exec_module(sc_mod)

    seen: list[tuple[int, int]] = []

    class _FakeMQ:
        def __init__(self, n_reader, n_local_reader, local_reader_ranks=None, max_chunk_bytes=24 * 1024 * 1024, max_chunks=10):
            seen.append((max_chunk_bytes, max_chunks))

    fake_mod = types.SimpleNamespace(MessageQueue=_FakeMQ)
    sc_mod._patch_shm_broadcast_module(fake_mod)

    monkeypatch.setattr(sc_mod.os.path, "isdir", lambda p: p == "/dev/shm")

    # 1. Large /dev/shm (16 GiB) -> untouched 24 MiB x 10
    monkeypatch.setattr(sc_mod.shutil, "disk_usage", lambda p: types.SimpleNamespace(total=16 * 1024**3, free=16 * 1024**3))
    _FakeMQ(2, 2, [0, 1])
    assert seen[-1] == (24 * 1024 * 1024, 10)

    # 2. Tight 64 MiB /dev/shm -> 8 MiB x 2 = 16 MiB/queue (3 queues = 48 MiB <= 64 MiB)
    monkeypatch.setattr(sc_mod.shutil, "disk_usage", lambda p: types.SimpleNamespace(total=64 * 1024**2, free=64 * 1024**2))
    _FakeMQ(2, 2, [0, 1])
    assert seen[-1] == (8 * 1024 * 1024, 2)


def test_wave13_bias_snake_ep2_exact_mathematical_parity():
    """Verify Wave 13 Bias-Snake EP=2 permutation preserves 4 groups and matches full 128-expert MoE exactly."""
    import types
    import torch.nn.functional as F
    from src.distributed_tp2_engine import _compute_bias_snake_perm, _run_grouped_experts_only

    torch.manual_seed(2026)
    E, H, I_dim, S, top_k, n_group, topk_group = 16, 32, 16, 12, 4, 4, 2
    bias = torch.randn(E, dtype=torch.float32)
    perm = _compute_bias_snake_perm(bias, n_groups=n_group)
    assert sorted(perm) == list(range(E))
    for g in range(n_group):
        assert set(perm[g * 4 : (g + 1) * 4]) == set(range(g * 4, (g + 1) * 4))

    def _route(x_in: torch.Tensor, rw: torch.Tensor, rb: torch.Tensor):
        scores = torch.sigmoid(F.linear(x_in, rw))
        s_bias = scores + rb.unsqueeze(0)
        g_scores = s_bias.view(S, n_group, E // n_group).topk(2, dim=-1).values.sum(dim=-1)
        g_idx = g_scores.topk(topk_group, dim=-1).indices
        g_mask = torch.zeros_like(g_scores, dtype=torch.bool).scatter_(1, g_idx, True)
        mask = g_mask.unsqueeze(-1).expand(S, n_group, E // n_group).reshape(S, E)
        sel_idx = s_bias.masked_fill(~mask, -1e9).topk(top_k, dim=-1).indices
        sel_sc = scores.gather(1, sel_idx) * 2.5
        return sel_idx.to(torch.int32), sel_sc

    rw = torch.randn(E, H, dtype=torch.float32) * 0.1
    x = torch.randn(S, H, dtype=torch.float32)
    idx_ref, sc_ref = _route(x, rw, bias)
    idx_ep, sc_ep = _route(x, rw[perm], bias[perm])

    w1 = torch.randn(E, I_dim, H, dtype=torch.float32) * 0.1
    w3 = torch.randn(E, I_dim, H, dtype=torch.float32) * 0.1
    w2 = torch.randn(E, H, I_dim, dtype=torch.float32) * 0.1

    r_stub = types.SimpleNamespace(num_experts=E, top_k=top_k)

    class _DummyMoE:
        pass

    m_full = _DummyMoE()
    m_full.router = r_stub
    m_full._ascend_w13_t = torch.cat([w1, w3], dim=1).transpose(-2, -1).contiguous()
    m_full._ascend_w2_t = w2.transpose(-2, -1).contiguous()
    m_full._ascend_ep2 = False
    y_ref = _run_grouped_experts_only(x, idx_ref, sc_ref, m_full, split_item=2)

    y_ep_sum = torch.zeros_like(y_ref)
    for rk in (0, 1):
        sel = perm[rk::2]
        m_rk = _DummyMoE()
        m_rk.router = r_stub
        m_rk._ascend_w13_t = torch.cat([w1[sel], w3[sel]], dim=1).transpose(-2, -1).contiguous()
        m_rk._ascend_w2_t = w2[sel].transpose(-2, -1).contiguous()
        m_rk._ascend_ep2 = True
        m_rk._ascend_ep2_rank = rk
        y_ep_sum = y_ep_sum + _run_grouped_experts_only(x, idx_ep, sc_ep, m_rk, split_item=2)

    max_diff = (y_ep_sum - y_ref).abs().max().item()
    cos = F.cosine_similarity(y_ep_sum.flatten(), y_ref.flatten(), dim=0).item()
    assert max_diff < 1e-5 and cos > 0.999999, f"EP=2 parity mismatch: max={max_diff} cos={cos}"


def test_wave14_async_rng_scheduler_bit_exact_parity():
    """Verify pre-generated async CPU RNG stream matches synchronous FastDMDStudentScheduler bit-for-bit."""
    from src.dmd_scheduler import FastDMDStudentScheduler

    shape = (1, 16, 4, 8, 8)
    seed = 2

    # Reference synchronous path
    sched_ref = FastDMDStudentScheduler(num_train_timesteps=1000, flow_shift=3.0)
    sched_ref.set_timesteps(8, device="cpu", shift=3.0)
    gen_ref = torch.Generator(device="cpu").manual_seed(seed)
    z_ref = torch.randn(shape, generator=gen_ref, dtype=torch.float32)
    v_preds = [torch.full(shape, 0.1 * (i + 1), dtype=torch.float32) for i in range(8)]
    for i in range(8):
        z_ref = sched_ref.step(v_preds[i], sched_ref.timesteps[i], z_ref, generator=gen_ref, return_dict=False)[0]

    # Wave 14 pre-generated stream path (exact same generator order)
    sched_new = FastDMDStudentScheduler(num_train_timesteps=1000, flow_shift=3.0)
    sched_new.set_timesteps(8, device="cpu", shift=3.0)
    n_high = sum(1 for is_h, *_ in sched_new._step_plan if is_h)
    gen_bg = torch.Generator(device="cpu").manual_seed(seed)
    draws = [torch.randn(shape, generator=gen_bg, dtype=torch.float32) for _ in range(1 + n_high)]
    z_new = draws[0]
    di = 1
    for i in range(8):
        n_arg = draws[di] if sched_new._step_plan[i][0] else None
        if n_arg is not None:
            di += 1
        z_new = sched_new.step(v_preds[i], sched_new.timesteps[i], z_new, generator=None, noise=n_arg, return_dict=False)[0]

    assert torch.equal(z_new, z_ref), f"Expected bit-exact equality, max_diff={(z_new - z_ref).abs().max().item()}"


def test_wave15_ep2_npu_mask_and_triton_wave_alignment(monkeypatch):
    """Verify Wave 15 EP=2 masks by idx_ep (never transposed exp_row_idx.view) and Triton wave-aligns to 2*vec_cores."""
    import src.triton_ascend_kernels as tak

    src_text = (SUBMISSION_ROOT / "src" / "distributed_tp2_engine.py").read_text(encoding="utf-8")
    assert "exp_row_idx.view(" not in src_text, "Regressed to buggy exp_row_idx.view(S, K) mask!"
    assert "(idx_ep >= e_lo) & (idx_ep < e_hi)" in src_text
    assert "in_ep_mask = (idx_full < e_hi_m) if ep_rank_m == 0 else (idx_full >= e_lo_m)" in src_text
    assert "torch.index_select(ep2_lut" in src_text

    monkeypatch.delenv("TRITON_NUM_PROGS", raising=False)
    monkeypatch.setattr(tak, "_NUM_PROGS", None)
    monkeypatch.setattr(tak, "get_ascend_vec_cores", lambda: 40)
    assert tak._get_num_progs() == 80
    monkeypatch.setattr(tak, "get_ascend_vec_cores", lambda: 48)
    assert tak._get_num_progs() == 96


def test_v13_defaults_ep2_split_unp_and_vae_head_fused(monkeypatch):
    """Verify v13 production defaults (EP=2, W17 Split-Unp A2A, EVENT_DRIVEN_ORCH=1) and VAE head_fused patch."""
    import src.vae_turbo as vt

    src_eng = (SUBMISSION_ROOT / "src" / "distributed_tp2_engine.py").read_text(encoding="utf-8")
    assert 'os.environ.get("ENABLE_W13_EP2_MOE", "1")' in src_eng
    assert 'os.environ.get("ENABLE_W17_SPLIT_MOE_UNP", "1")' in src_eng
    assert 'os.environ.get("W17_MOE_P2P_MODE", "a2a")' in src_eng
    assert "enable_w18_ep2_dblbuf" not in src_eng

    src_sh = (SUBMISSION_ROOT / "start.sh").read_text(encoding="utf-8")
    assert 'VLLM_OMNI_EVENT_DRIVEN_ORCH="${VLLM_OMNI_EVENT_DRIVEN_ORCH:-1}"' in src_sh

    # Verify patch_wan_vae_turbo attaches fused decoder head cleanly on a mini WanDecoder3d stub
    class WanRMS_norm(nn.Module):
        def __init__(self, c: int):
            super().__init__()
            self.channel_first = True
            self.scale = float(c) ** 0.5
            self.gamma = nn.Parameter(torch.ones(c, 1, 1, 1))
            self.bias = 0.0

        def forward(self, x):
            return F.normalize(x, dim=1) * self.scale * self.gamma

    class WanCausalConv3d(nn.Conv3d):
        def __init__(self, c_in: int, c_out: int):
            super().__init__(c_in, c_out, kernel_size=3, padding=0)
            self._padding = (1, 1, 1, 1, 2, 0)

        def forward(self, x, cache_x=None):
            if cache_x is not None:
                x = torch.cat([cache_x, x], dim=2)
            x = F.pad(x, (1, 1, 1, 1, 2 if cache_x is None else 0, 0))
            return super().forward(x)

    class _MiniDec(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv_in = WanCausalConv3d(4, 32)
            self.mid_block = lambda x, feat_cache=None, feat_idx=[0]: x
            self.up_blocks = []
            self.norm_out = WanRMS_norm(32)
            self.nonlinearity = nn.SiLU()
            self.conv_out = WanCausalConv3d(32, 3)

    class _MiniVae(nn.Module):
        def __init__(self):
            super().__init__()
            self.decoder = _MiniDec()

    monkeypatch.setattr(vt, "TRITON_AVAILABLE", True)
    vae = _MiniVae()
    counts = vt.patch_wan_vae_turbo(vae)
    assert counts["head_fused"] == 1
    assert counts["conv3d_hwpad"] == 2
    x = torch.randn(1, 4, 2, 4, 4)
    cache = [None, None]
    y = vae.decoder(x, feat_cache=cache, feat_idx=[0], first_chunk=True)
    assert y.shape == (1, 3, 2, 4, 4) and torch.isfinite(y).all()







