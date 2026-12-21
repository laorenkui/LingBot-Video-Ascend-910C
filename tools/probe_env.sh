#!/usr/bin/env bash
# Day-1 Ascend A3 (910C) environment, image, weight, and vLLM-Omni trap recon script.
# Usage: bash tools/probe_env.sh [optional_model_dir]

set -uo pipefail

MODEL_DIR="${1:-}"
TS="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="${OUT_DIR:-./logs/day1_probe_${TS}}"
mkdir -p "$OUT_DIR"
LOG_FILE="${OUT_DIR}/probe_env.log"

exec > >(tee -a "$LOG_FILE") 2>&1

echo "============================================================"
echo "[1/7] HOST & OS & CPU/MEM/DISK"
echo "============================================================"
date
uname -a
lscpu | grep -E "Architecture|Model name|CPU\(s\):|Thread|Core|Socket|NUMA" || true
free -h
df -h / /home /mnt/workspace /tmp 2>/dev/null || df -h

echo ""
echo "============================================================"
echo "[2/7] ASCEND NPU TOPOLOGY & CANN"
echo "============================================================"
if command -v npu-smi >/dev/null 2>&1; then
  npu-smi info
  echo "--- npu-smi info -t topo ---"
  npu-smi info -t topo || true
  echo "--- npu-smi info -t board -i 0 ---"
  npu-smi info -t board -i 0 || true
else
  echo "[WARN] npu-smi not found"
fi

echo "--- CANN version files ---"
find /usr/local/Ascend -maxdepth 4 -name "version.info" 2>/dev/null | while read -r vf; do
  echo ">>> $vf"
  cat "$vf"
done

echo "--- Active Ascend / HCCL / VLLM env vars ---"
env | grep -E "^(ASCEND|HCCL|TASK_QUEUE|PYTORCH_NPU|VLLM|MINDIE|ATB|CPU_AFFINITY|ACLNN|MODEL_)" | sort || true

echo ""
echo "============================================================"
echo "[3/7] PYTHON / TORCH / TORCH_NPU / VLLM-OMNI / VIDEO STACK"
echo "============================================================"
which python3 python 2>/dev/null || true
python3 - <<'PY'
import importlib, os, sys
print("Python:", sys.version)
for name in [
    "torch", "torch_npu", "vllm", "vllm_ascend", "vllm_omni",
    "diffusers", "transformers", "mindiesd", "av", "imageio",
    "cv2", "fastapi", "uvicorn", "vbench", "pyiqa", "decord",
]:
    try:
        mod = importlib.import_module(name)
        ver = getattr(mod, "__version__", "installed")
        loc = getattr(mod, "__file__", "")
        print(f"  [OK]   {name:14s} ver={ver} path={loc}")
    except Exception as e:
        print(f"  [MISS] {name:14s} ({type(e).__name__}: {e})")

try:
    import torch, torch_npu  # noqa: F401
    print("NPU count:", torch.npu.device_count())
    for i in range(torch.npu.device_count()):
        p = torch.npu.get_device_properties(i)
        free_b, total_b = torch.npu.mem_get_info(i)
        print(f"  NPU:{i} name={torch.npu.get_device_name(i)} total={total_b/1024**3:.2f}GiB free={free_b/1024**3:.2f}GiB props={p}")
    for op in [
        "npu_moe_gating_top_k",
        "npu_moe_init_routing_v2",
        "npu_grouped_matmul",
        "npu_swiglu",
        "npu_moe_token_unpermute",
        "npu_moe_finalize_routing",
        "npu_fusion_attention",
        "npu_fused_infer_attention_score",
        "npu_fused_infer_attention_score_v2",
        "npu_rms_norm",
        "npu_add_rms_norm",
        "npu_rotary_mul",
        "npu_format_cast",
        "npu_all_gather_base_mm",
        "npu_mm_all_reduce_base",
    ]:
        print(f"  torch_npu.{op:36s}: {hasattr(torch_npu, op)}")
except Exception as e:
    print("[WARN] torch_npu inspection failed:", e)
PY

echo ""
echo "============================================================"
echo "[4/7] AUDIT INSTALLED vllm_omni LINGBOT-VIDEO TRAPS"
echo "============================================================"
python3 - <<'PY'
import inspect, pathlib
try:
    import vllm_omni
    root = pathlib.Path(vllm_omni.__file__).resolve().parent
    print("vllm_omni root:", root)
    targets = [
        root / "diffusion/models/lingbot_video/lingbot_video_transformer.py",
        root / "diffusion/models/lingbot_video/pipeline_lingbot_video.py",
        root / "diffusion/models/lingbot_video/request_utils.py",
        root / "diffusion/distributed/autoencoders/autoencoder_kl_wan.py",
        root / "entrypoints/openai/serving_video.py",
    ]
    for path in targets:
        print(f"\n>>> {path} exists={path.exists()}")
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for kw in [
            "DMDStudentScheduler",
            "FlowUniPCMultistepScheduler",
            "_run_experts_for_loop",
            "npu_grouped_matmul",
            "time_modulation",
            "caption_from_lingbot_prompt",
            "lm_head",
            "HIDDEN_STATE_SKIP_LAYER",
            "DistributedAutoencoderKLWan",
            "vae_dtype",
            "preencode_mp4",
            "/v1/videos/sync",
        ]:
            hits = [i + 1 for i, line in enumerate(text.splitlines()) if kw in line]
            if hits:
                print(f"    {kw:32s} -> lines {hits[:8]}")
except Exception as e:
    print("[WARN] vllm_omni audit failed:", e)
PY

echo ""
echo "============================================================"
echo "[5/7] SEARCH PRELOADED MODEL WEIGHTS & WORKSPACES"
echo "============================================================"
if [[ -n "$MODEL_DIR" && -d "$MODEL_DIR" ]]; then
  echo "Specified MODEL_DIR: $MODEL_DIR"
  ls -lh "$MODEL_DIR"
fi
for base in /models /home/model_weights /mnt/workspace /root/.cache /home /data /vllm-workspace /workspace; do
  if [[ -d "$base" ]]; then
    find "$base" -maxdepth 4 -iname "*lingbot*" 2>/dev/null || true
  fi
done

echo ""
echo "============================================================"
echo "[6/7] CHECK CONTAINER / VLLM-WORKSPACE & FFMPEG"
echo "============================================================"
ls -la /vllm-workspace 2>/dev/null || echo "/vllm-workspace not present"
which ffmpeg 2>/dev/null && ffmpeg -version | head -n 3 || echo "ffmpeg CLI not found"
which docker podman 2>/dev/null || true

echo ""
echo "============================================================"
echo "[7/7] PROBE COMPLETE -> $LOG_FILE"
echo "============================================================"
