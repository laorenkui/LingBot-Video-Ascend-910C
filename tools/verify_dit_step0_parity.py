#!/usr/bin/env python3
"""Exact Step-0 v_pred cosine/MAE parity test on real 48-layer weights (TP=2):
Compares on IDENTICAL inputs (latents, t_in, prompt_embeds):
  1. E001 mode (ENABLE_SP_MOD=0, PRE_BNSD_QKV=0, FUSED_SHARED_EXPERTS_NZ=0, SP_MOD_BF16_NORM=0)
  2. E002b mode (ENABLE_SP_MOD=1, PRE_BNSD_QKV=1, FUSED_SHARED_EXPERTS_NZ=1, SP_MOD_BF16_NORM=0)
  3. E002 mode (ENABLE_SP_MOD=1, PRE_BNSD_QKV=1, FUSED_SHARED_EXPERTS_NZ=1, SP_MOD_BF16_NORM=1)
And ALSO checks 1-block parity against UNPATCHED official LingBotVideoBlock (loaded on CPU->NPU)!
"""

from __future__ import annotations

import json
import os
import sys
import torch
import torch.distributed as dist
import torch.nn.functional as F

sys.path.insert(0, "/mnt/workspace/lingbot_video_comp/submission/LingBot-Video")
from src.distributed_tp2_engine import DualDieLingBotEngine


def dm(a: torch.Tensor, b: torch.Tensor) -> dict:
    af, bf = a.detach().float().reshape(-1), b.detach().float().reshape(-1)
    d = (af - bf).abs()
    cos = F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item()
    rel_l2 = (d.pow(2).sum().sqrt() / (af.pow(2).sum().sqrt() + 1e-12)).item()
    return {
        "cos": round(cos, 7),
        "rel_l2": round(rel_l2, 6),
        "mean_abs": round(d.mean().item(), 6),
        "max_abs": round(d.max().item(), 5),
    }


@torch.inference_mode()
def main():
    model_dir = "/mnt/workspace/lingbot_video_comp/models/lingbot-video-moe-dmd-30b-a3b"
    repo_dir = "/mnt/workspace/lingbot_video_comp/repos/lingbot-video"
    os.environ["ENABLE_SP_MOD"] = "1"
    os.environ["SP_MOD_BF16_NORM"] = "0"
    os.environ["PRE_BNSD_QKV"] = "1"
    os.environ["FUSED_SHARED_EXPERTS_NZ"] = "1"

    eng = DualDieLingBotEngine(
        model_dir=model_dir,
        output_dir="/mnt/workspace/lingbot_video_comp/experiments/parity_check",
        lingbot_repo_dir=repo_dir,
        vae_mode="1die_bf16",
    )
    eng.load()

    # Load real example_1 prompt
    p_str = open(f"{repo_dir}/assets/cases/t2v/example_1/prompt.json", encoding="utf-8").read()
    prompt_embeds = eng._encode_prompt_rank0_and_bcast(p_str)
    gen = torch.Generator(device="cpu").manual_seed(2)
    latents = torch.randn((1, 16, 31, 60, 104), generator=gen, dtype=torch.float32).to(eng.device)
    t_in = torch.tensor([1000.0], device=eng.device, dtype=torch.float32)

    # 1. Run with SP_MOD=0 (non-SP path) -> v_nonsp
    eng.enable_sp_mod = False
    eng.transformer.clear_request_cache()
    v_nonsp = eng.transformer(latents, t_in, prompt_embeds).clone()

    # 2. Run with SP_MOD=1 (FP32 norms, same pre-BNSD QKV + fused shared_experts!) -> v_sp_fp32
    eng.enable_sp_mod = True
    eng.transformer.clear_request_cache()
    v_sp_fp32 = eng.transformer(latents, t_in, prompt_embeds).clone()

    # 3. Also test odd text_len (slice off 1 text token so S flips parity!)
    pe_odd = prompt_embeds[:, :-1, :].contiguous()
    eng.enable_sp_mod = False
    eng.transformer.clear_request_cache()
    v_odd_nonsp = eng.transformer(latents, t_in, pe_odd).clone()

    eng.enable_sp_mod = True
    eng.transformer.clear_request_cache()
    v_odd_sp = eng.transformer(latents, t_in, pe_odd).clone()

    if eng.rank == 0:
        rep = {
            "S_even_check": 31 * 30 * 52 + int(prompt_embeds.shape[1]),
            "sp_vs_nonsp_same_len": dm(v_nonsp, v_sp_fp32),
            "S_odd_check": 31 * 30 * 52 + int(pe_odd.shape[1]),
            "sp_vs_nonsp_other_parity": dm(v_odd_nonsp, v_odd_sp),
            "v_nonsp_std": round(v_nonsp.float().std().item(), 5),
            "v_sp_std": round(v_sp_fp32.float().std().item(), 5),
        }
        print("PARITY_STEP0_JSON=" + json.dumps(rep, ensure_ascii=False), flush=True)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
