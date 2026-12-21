#!/usr/bin/env bash
# Competition-compliant foreground launcher for LingBot-Video on Ascend 910C (A3).
# Launches genuine `vllm serve ... --omni` with our native Ascend A3 TP=2 plugin
# inside official `quay.io/ascend/vllm-omni:v0.34.0-a3`, and falls back cleanly to
# standalone `torch.distributed.run inference.py` when `vllm_omni` is not installed
# (or when `--mock-mode` / `ENGINE_MODE=standalone` is requested).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_DIR="${MODEL_DIR:-${MODEL_PATH:-/models/lingbot-video-moe-dmd-30b-a3b}}"
OUTPUT_DIR="${OUTPUT_DIR:-${SCRIPT_DIR}}"
MODEL_HOST="${MODEL_HOST:-${HOST:-127.0.0.1}}"
MODEL_PORT="${MODEL_PORT:-${PORT:-8099}}"
MOCK_MODE=0
EXTRA_ARGS=()

POSITIONAL=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-dir|--model_dir|--model-path|--model)
      MODEL_DIR="$2"; shift 2 ;;
    --model-dir=*|--model_dir=*|--model-path=*|--model=*)
      MODEL_DIR="${1#*=}"; shift ;;
    --output-dir|--output_dir|--log-dir)
      OUTPUT_DIR="$2"; shift 2 ;;
    --output-dir=*|--output_dir=*|--log-dir=*)
      OUTPUT_DIR="${1#*=}"; shift ;;
    --host)
      MODEL_HOST="$2"; shift 2 ;;
    --host=*)
      MODEL_HOST="${1#*=}"; shift ;;
    --port)
      MODEL_PORT="$2"; shift 2 ;;
    --port=*)
      MODEL_PORT="${1#*=}"; shift ;;
    --mock-mode)
      MOCK_MODE=1
      EXTRA_ARGS+=("--mock-mode"); shift ;;
    *)
      POSITIONAL+=("$1"); shift ;;
  esac
done

if [[ ${#POSITIONAL[@]} -ge 1 ]]; then
  MODEL_DIR="${POSITIONAL[0]}"
fi
if [[ ${#POSITIONAL[@]} -ge 2 ]]; then
  OUTPUT_DIR="${POSITIONAL[1]}"
fi

# ---------------------------------------------------------------------------
# Verified Ascend 910C (A3) Pure-BF16 Runtime Env Vars (v30_champ)
# Strict "0"/"1" flags; ZERO quantization, ZERO DiT sparse/approx attention,
# ZERO cross-step/cross-request caching, ZERO prompt/seed special-casing,
# ZERO SIO/IPC custom transport. Auto 20/24-AIC hardware detection.
# ---------------------------------------------------------------------------
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export TE_PARALLEL_COMPILER="${TE_PARALLEL_COMPILER:-2}"
export TASK_QUEUE_ENABLE="2"
export CPU_AFFINITY_CONF="${CPU_AFFINITY_CONF:-2}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-1200}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-3600}"
export HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-512}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export VLLM_OMNI_VIDEO_SYNC_TIMEOUT="${VLLM_OMNI_VIDEO_SYNC_TIMEOUT:-900}"
export VLLM_OMNI_EVENT_DRIVEN_ORCH="${VLLM_OMNI_EVENT_DRIVEN_ORCH:-1}"
export TRITON_HOME="${TRITON_HOME:-/tmp/lingbot_triton_home}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${TRITON_HOME}/.triton/cache}"
export LINGBOT_WORKER_TRACE_FILE="${LINGBOT_WORKER_TRACE_FILE:-/tmp/lingbot_worker_trace.log}"

# === v30_champ Authoritative Native Weapon & P0 Hardening Defaults ===
export QK_NORM_FP32="${QK_NORM_FP32:-1}"
export SP_MOD_BF16_NORM="${SP_MOD_BF16_NORM:-0}"
export ENABLE_POST_REQ_EMPTY_CACHE="${ENABLE_POST_REQ_EMPTY_CACHE:-1}"
export LINGBOT_IDLE_EMPTY_CACHE_S="${LINGBOT_IDLE_EMPTY_CACHE_S:-5.0}"
export V49_SAFE_PROB_LOCKSTEP="${V49_SAFE_PROB_LOCKSTEP:-1}"
export V41_FA_UC_LOG="${V41_FA_UC_LOG:-1}"

# Dense Exact FlashAttention (`v134_fa_release.so`: dual 20c-native + 24c-static-p20, BT3, L0A-stationary Q)
export V15_LASER_SO="${V15_LASER_SO:-${SCRIPT_DIR}/src/native/v134_fa_release.so}"
export V15_LASER_NS="${V15_LASER_NS:-d134_ctrl_d8_el1_bt3}"
export V25_FA_REF_NS="${V25_FA_REF_NS:-}"
export ENABLE_L2_ARENA="${ENABLE_L2_ARENA:-1}"
export ENABLE_V142_SAFESLOT="${ENABLE_V142_SAFESLOT:-1}"
export ENABLE_V148_DIRECT_HALF_ROPE="${ENABLE_V148_DIRECT_HALF_ROPE:-1}"
export ENABLE_V152_OUTER_ZEROBUBBLE="${ENABLE_V152_OUTER_ZEROBUBBLE:-1}"
export ENABLE_V25_CAL_V5="${ENABLE_V25_CAL_V5:-0}"
export ENABLE_V25_CAL_V7="${ENABLE_V25_CAL_V7:-0}"
export ENABLE_V25_CAL_V8="${ENABLE_V25_CAL_V8:-0}"
export ENABLE_V36_TP2_CONSENSUS="${ENABLE_V36_TP2_CONSENSUS:-1}"
export ENABLE_V36_HOT_CAL="${ENABLE_V36_HOT_CAL:-0}"
export V36_SHDN_ISOLATE_WS="${V36_SHDN_ISOLATE_WS:-1}"
export V25_CAL_SHAPES="${V25_CAL_SHAPES:-49152,49408,49664,49920,50176}"
export V25_CAL_BUDGET_S="${V25_CAL_BUDGET_S:-150}"
export V25_CAL_MAX_CALLS="${V25_CAL_MAX_CALLS:-1500}"
export V42_REQUIRE_FULL_CAL="${V42_REQUIRE_FULL_CAL:-0}"
export V42_REQUIRE_FULL_AIC="${V42_REQUIRE_FULL_AIC:-0}"

export LINGBOT_V15_LASER="${LINGBOT_V15_LASER:-1}"
export LINGBOT_V15_LASER_2D="${LINGBOT_V15_LASER_2D:-1}"
export V15_T9_QK_MODE="${V15_T9_QK_MODE:-scale1}"
export LINGBOT_LASER_INPUT_SCALE="${LINGBOT_LASER_INPUT_SCALE:-4.0}"
export LINGBOT_LASER_FP16_QK="${LINGBOT_LASER_FP16_QK:-0}"
export ENABLE_V107_FP16_QK="${ENABLE_V107_FP16_QK:-0}"
export ENABLE_V25_FA_LONG_PROBE="${ENABLE_V25_FA_LONG_PROBE:-1}"
export LINGBOT_ALLOW_DYNAMIC_SHIFT_FILE="${LINGBOT_ALLOW_DYNAMIC_SHIFT_FILE:-0}"
export V108_Q_SHIFT="${V108_Q_SHIFT:-3.0}"
export V105_K_SHIFT="${V105_K_SHIFT:-3.0}"
export V102_V_SHIFT="${V102_V_SHIFT:-5.25}"
export V121_V_POW2="1.0"
export ENABLE_VAE_FULL_MIDBLOCK="1"
export V140_BETA_CONST="${V140_BETA_CONST:-48.0}"

# Text Encoder & Serving Safety
export LINGBOT_QWEN_RESIDENT="${LINGBOT_QWEN_RESIDENT:-1}"
export LINGBOT_QWEN_ON_DIE1="${LINGBOT_QWEN_ON_DIE1:-0}"
export PROMPT_UNWRAP_MODE="${PROMPT_UNWRAP_MODE:-passthrough}"
export LINGBOT_STAGE_TIMING_SYNC="${LINGBOT_STAGE_TIMING_SYNC:-0}"
export LINGBOT_PROFILE_LAYER="${LINGBOT_PROFILE_LAYER:-0}"

# Base Dual-Die TP=2 / SP=2 / EP=2 + DBO pipeline
export ENABLE_NPU_GRAPH="${ENABLE_NPU_GRAPH:-0}"
export ENABLE_V17_RING_SP2="${ENABLE_V17_RING_SP2:-0}"
export ENABLE_W18_PERSISTENT_SP_CTX="${ENABLE_W18_PERSISTENT_SP_CTX:-0}"
export ENABLE_W10_AG_QKV_OVERLAP="${ENABLE_W10_AG_QKV_OVERLAP:-1}"
export ENABLE_W11_ATTN_2STREAM="${ENABLE_W11_ATTN_2STREAM:-1}"
export ENABLE_W14_ATTN_SPLIT_PRE="${ENABLE_W14_ATTN_SPLIT_PRE:-1}"
export ENABLE_W13_EP2_MOE="${ENABLE_W13_EP2_MOE:-1}"
export ENABLE_W19_LF_MOE_DBO="${ENABLE_W19_LF_MOE_DBO:-1}"
export ENABLE_V15_PACKED_META="${ENABLE_V15_PACKED_META:-0}"
export LINGBOT_V15_B1="${LINGBOT_V15_B1:-0}"
export V15_EP_PLAN="${V15_EP_PLAN:-v142_intrinsic}"
export V15_WS_PHASE="${V15_WS_PHASE:-1}"
export V15_PEER_SPLIT="${V15_PEER_SPLIT:-tail_wave}"
export V16_TAIL_WAVE_MID="${V16_TAIL_WAVE_MID:-8192}"
export V15_W19_ORDER="${V15_W19_ORDER:-b}"
export V16_MOE_SCHEDULE="${V16_MOE_SCHEDULE:-w19}"
export V15_SHARED_MODE="${V15_SHARED_MODE:-mid}"
export V16_OUT_POST1_STRIPES="${V16_OUT_POST1_STRIPES:-2}"
export V16_POST2_QKV_STRIPES="${V16_POST2_QKV_STRIPES:-0}"
export ENABLE_V15_SHARED_EARLY="${ENABLE_V15_SHARED_EARLY:-1}"
export ENABLE_V15_SHARED_DEFER="${ENABLE_V15_SHARED_DEFER:-1}"
export AUTO_USE_UC_MEMORY="${AUTO_USE_UC_MEMORY:-1}"
export T13_UC_BYPASS="${T13_UC_BYPASS:-1}"
export ENABLE_W14_SPLIT_P2P_OUT="${ENABLE_W14_SPLIT_P2P_OUT:-1}"
export W10_P2P_OUT_MODE="${W10_P2P_OUT_MODE:-a2a}"
export PATCH_GMM_SPLIT_ITEM="${PATCH_GMM_SPLIT_ITEM:-2}"
export TRITON_HALFROPE_BLOCK_S="${TRITON_HALFROPE_BLOCK_S:-64}"
export ENABLE_N1_TRITON_DMD="${ENABLE_N1_TRITON_DMD:-1}"

# QKV Apex (#124 Zero-BetaCopy Zero-BetaZero + BT3 Shift) + Dense Full-Res-A (#86)
export ENABLE_V124_QKV_APEX="${ENABLE_V124_QKV_APEX:-1}"
export V124_QKV_ARM="${V124_QKV_ARM:-ctrl_k256_c1_bs}"
export ENABLE_V111_QKV_BT_RESA="${ENABLE_V111_QKV_BT_RESA:-0}"
export ENABLE_V108_QKV_BT="${ENABLE_V108_QKV_BT:-0}"
export V108_K_SIGN_SPLIT="${V108_K_SIGN_SPLIT:-0}"
export V108_V_BF16R="${V108_V_BF16R:-0}"
export ENABLE_V65_QKV="${ENABLE_V65_QKV:-0}"
export V65_QKV_KVC="${V65_QKV_KVC:-2}"
export ENABLE_V20_QKV_MIX="${ENABLE_V20_QKV_MIX:-1}"
export V20_QKV_MIX_SO="${V20_QKV_MIX_SO:-${SCRIPT_DIR}/src/native/v20_qkv_qknorm_halfrope_v2.so}"
export ENABLE_V38_QKV_TAIL_N="${ENABLE_V38_QKV_TAIL_N:-0}"
export V38_QKV_TAIL_N_SPLIT="${V38_QKV_TAIL_N_SPLIT:-1}"
export V38_QKV_TAIL_N_SO="${V38_QKV_TAIL_N_SO:-${SCRIPT_DIR}/src/native/v38_qkv_tail_n_split.so}"
export V20_QKV_MIX_MODE="${V20_QKV_MIX_MODE:-nz}"
export V20_QKV_RING_DTYPE="${V20_QKV_RING_DTYPE:-bf16}"
export V20_QKV_COMM_MODE="${V20_QKV_COMM_MODE:-p2p1}"

export ENABLE_V86_DENSE="${ENABLE_V86_DENSE:-1}"
export V86_DENSE_ARM="${V86_DENSE_ARM:-resa}"
export V86_DENSE_OL_B3="${V86_DENSE_OL_B3:-1}"
export ENABLE_V21_NATIVE_WEAPONS="${ENABLE_V21_NATIVE_WEAPONS:-1}"
export ENABLE_V45_MTAIL="${ENABLE_V45_MTAIL:-1}"
export V45_MTAIL_QUANTUM="${V45_MTAIL_QUANTUM:-16}"
export ENABLE_V20_OUTP_MIX="${ENABLE_V20_OUTP_MIX:-1}"
export V20_OUTP_SO="${V20_OUTP_SO:-${SCRIPT_DIR}/src/native/v20_fused_outproj_post1_v2.so}"
export V20_OUTP_MODE="${V20_OUTP_MODE:-nz}"
export V20_OUTP_VARIANT="${V20_OUTP_VARIANT:-nz_fla}"
export ENABLE_V20_SHDN_POST2="${ENABLE_V20_SHDN_POST2:-1}"
export V20_SHDN_SO="${V20_SHDN_SO:-${SCRIPT_DIR}/src/native/v20_fused_sh_dn_post2_v2.so}"
export V20_SHDN_V2_SO="${V20_SHDN_V2_SO:-${SCRIPT_DIR}/src/native/v20_fused_sh_dn_post2_v2.so}"
export V20_SHDN_MODE="${V20_SHDN_MODE:-nz}"
export V20_SHDN_VARIANT="${V20_SHDN_VARIANT:-nz_fla}"
export ENABLE_V24_OUTPROJ_LOCAL="${ENABLE_V24_OUTPROJ_LOCAL:-1}"
export V24_OUTPROJ_LOCAL_SO="${V24_OUTPROJ_LOCAL_SO:-${SCRIPT_DIR}/src/native/v24_outproj_local_fla.so}"

# Super-Bridge CATLASS MoE (#134-MoE: v88_lazy + v114_3k_packed + v109a_idxp + v115b_3launch + v47_w4_b3_pipe)
export ENABLE_V15_POST1_ROUTER_F32="${ENABLE_V15_POST1_ROUTER_F32:-0}"
export V30_ELIDE_DEAD_ROUTER_F32="${V30_ELIDE_DEAD_ROUTER_F32:-1}"
export V25_MOE_ROUTER="${V25_MOE_ROUTER:-v88_k128_resb4}"
export V88_LAZY_MERGE="${V88_LAZY_MERGE:-1}"
export V25_MOE_G1_MODE="${V25_MOE_G1_MODE:-merged_v60}"
export V25_MOE_E_PREFIX="${V25_MOE_E_PREFIX:-0}"
export V25_MOE_UC_ACT="${V25_MOE_UC_ACT:-1}"
export ENABLE_V109A_GMM1_BF16RING="${ENABLE_V109A_GMM1_BF16RING:-1}"
export V109A_ARM="${V109A_ARM:-bf16ring_g4_idxp}"
export ENABLE_V112_GMM1_APREFIX="${ENABLE_V112_GMM1_APREFIX:-0}"
export ENABLE_V114_ULTRA_ROUTE="${ENABLE_V114_ULTRA_ROUTE:-1}"
export V114_ROUTE_ARM="${V114_ROUTE_ARM:-3k_packed}"
export ENABLE_V115_GMM2_MERGED="${ENABLE_V115_GMM2_MERGED:-1}"
export V115_SCHEDULE="${V115_SCHEDULE:-3launch}"
export V115_SPLIT_RATIO_B="${V115_SPLIT_RATIO_B:-0.72}"
export V115_SPLIT_RATIO_A="${V115_SPLIT_RATIO_A:-0.625}"
export V115B_WAVE_ALIGN="${V115B_WAVE_ALIGN:-1}"
export V115B_UC_DN_A="${V115B_UC_DN_A:--1}"
export V115B_READY_PREFIX_POST2="${V115B_READY_PREFIX_POST2:-1}"
export V115B_RPP_MODE="${V115B_RPP_MODE:-stream2}"
export ENABLE_V154_EARLY_P2P="${ENABLE_V154_EARLY_P2P:-0}"
export ENABLE_V47_GATHER8="${ENABLE_V47_GATHER8:-1}"
export V47_GATHER8_ARM="${V47_GATHER8_ARM:-w4_b3_pipe}"
export ENABLE_V48_GMM2="${ENABLE_V48_GMM2:-1}"
export V48_GMM2_MODE="${V48_GMM2_MODE:-fullA_pal}"
export V48_GMM2_UC_ACT="${V48_GMM2_UC_ACT:-1}"
export ENABLE_V49A_GMM1="${ENABLE_V49A_GMM1:-1}"
export V49A_GMM1_MODE="${V49A_GMM1_MODE:-pal_b}"
export V49A_GMM1_UC_ACT="${V49A_GMM1_UC_ACT:-1}"
export ENABLE_V109C_SHDN_G8_POST2="${ENABLE_V109C_SHDN_G8_POST2:-0}"
export ENABLE_V109CR2_PARTIAL_SHDN_G8_POST2="${ENABLE_V109CR2_PARTIAL_SHDN_G8_POST2:-0}"
export ENABLE_V110_OUTP_POST1_ROUTER="${ENABLE_V110_OUTP_POST1_ROUTER:-0}"

export ENABLE_V15_EP2_NATIVE="${ENABLE_V15_EP2_NATIVE:-1}"
export V15_EP2_GATE_BATCH="${V15_EP2_GATE_BATCH:-16}"
export ENABLE_V18_CATLASS_MOE="${ENABLE_V18_CATLASS_MOE:-1}"
export V18_MOE_MODE="${V18_MOE_MODE:-w19_p2p}"
export V18_MOE_SHARED_MODE="${V18_MOE_SHARED_MODE:-post_g2a}"
export ENABLE_V25_MOE_SUPER="${ENABLE_V25_MOE_SUPER:-1}"
export V19_SKIP_ROUTE_POOL="${V19_SKIP_ROUTE_POOL:-1}"
export V25_MOE_ROUTE="${V25_MOE_ROUTE:-v33}"
export V25_MOE_G1_VARIANT="${V25_MOE_G1_VARIANT:-preload_ord}"
export V25_MOE_G2_MODE="${V25_MOE_G2_MODE:-serial}"
export V25_MOE_G2_VARIANT="${V25_MOE_G2_VARIANT:-preload_ord}"
export V25_MOE_SH_GU_SLOT="${V25_MOE_SH_GU_SLOT:-after_router}"
export V25_MOE_SH_DN_MODE="${V25_MOE_SH_DN_MODE:-defer_post2}"
export V25_MOE_G8_STREAMS="${V25_MOE_G8_STREAMS:-2}"
export V25_MOE_UC_ROUTER_X="${V25_MOE_UC_ROUTER_X:-1}"
export V25_MOE_UC_G8="${V25_MOE_UC_G8:-1}"
export V25_MOE_UC_DN="${V25_MOE_UC_DN:-1}"
export V20_MM_ND="${V20_MM_ND:-0}"

export V30_ATTN_POST_CHUNKS="${V30_ATTN_POST_CHUNKS:-1}"
export V30_ATTN_POST_MODE="${V30_ATTN_POST_MODE:-paced}"
export V30_ATTN_POST_COMM="${V30_ATTN_POST_COMM:-a2a}"
export V30_MOE_OUT_CHUNKS="${V30_MOE_OUT_CHUNKS:-1}"
export V30_MOE_POST2_PIPE="${V30_MOE_POST2_PIPE:-1}"
export V30_SH_DECOUPLE="${V30_SH_DECOUPLE:-1}"
export ENABLE_V82_MOE_PREFIX="${ENABLE_V82_MOE_PREFIX:-1}"
export V82_MOE_PREFIX_ARM="${V82_MOE_PREFIX_ARM:-ab}"
export V82_MOE_SPLIT_RATIO="${V82_MOE_SPLIT_RATIO:-0.65}"
export V82_MOE_PALINDROME="${V82_MOE_PALINDROME:-1}"
export V82_MOE_OFFSET_DIFF="${V82_MOE_OFFSET_DIFF:-1}"
export ENABLE_V21_DBO_LAG_SYNC="${ENABLE_V21_DBO_LAG_SYNC:-0}"
export ENABLE_V94_SH_GU="${ENABLE_V94_SH_GU:-0}"
export V94_SH_UC_ACT="${V94_SH_UC_ACT:-0}"
export ENABLE_V94_GMM2="${ENABLE_V94_GMM2:-0}"

# Wan 3D VAE (#131 ZeroSkew + #133A C384 + 1,10,10,10 Zero-Recompile Schedule + MT SWS + BorrowFrame)
export ENABLE_V51_VAE_TURBO="${ENABLE_V51_VAE_TURBO:-1}"
export ENABLE_V25_VAE_FUSED_U8="${ENABLE_V25_VAE_FUSED_U8:-1}"
export ENABLE_V75_VAE_UP2="${ENABLE_V75_VAE_UP2:-1}"
export V75_VAE_UP2_ARM="${V75_VAE_UP2_ARM:-run_wide_or_db}"
export ENABLE_V75_R5_UP2="${ENABLE_V75_R5_UP2:-1}"
export V75_R5_VAE_UP2_ARM="${V75_R5_VAE_UP2_ARM:-run_direct_l1p_frame}"
export ENABLE_V87_VAE_UP1="${ENABLE_V87_VAE_UP1:-1}"
export V87_UP1_ARM="${V87_UP1_ARM:-run_frame}"
export ENABLE_V84_VAE_TRIAD="${ENABLE_V84_VAE_TRIAD:-1}"
export V84_VAE_FUSED_CACHE_OUT="${V84_VAE_FUSED_CACHE_OUT:-1}"
export V84_VAE_DUALPTR="${V84_VAE_DUALPTR:-1}"
export V84_VAE_CTRL51="${V84_VAE_CTRL51:-0}"
export V84_C384_DMA24="${V84_C384_DMA24:-1}"
export ENABLE_V51D_C384_UP0="${ENABLE_V51D_C384_UP0:-0}"
export ENABLE_VAE_TURBO="${ENABLE_VAE_TURBO:-1}"
export ENABLE_VAE_TURBO_V2="${ENABLE_VAE_TURBO_V2:-1}"
export ENABLE_VAE_TURBO_V3="${ENABLE_VAE_TURBO_V3:-1}"
export ENABLE_VAE_V3_U8="${ENABLE_VAE_V3_U8:-1}"
export ENABLE_VAE_C192_SINGLEPASS="${ENABLE_VAE_C192_SINGLEPASS:-1}"
export VAE_CHUNK_T="${VAE_CHUNK_T:-10}"
export V29_VAE_CHUNK_SCHEDULE="${V29_VAE_CHUNK_SCHEDULE:-1,10,10,10}"
export VAE_TAIL_CHUNK_T="${VAE_TAIL_CHUNK_T:-0}"
export VAE_HALO="${VAE_HALO:-4}"
export ENABLE_V25_VAE_HALO_CROP="${ENABLE_V25_VAE_HALO_CROP:-1}"
export V25_VAE_UP2_HALO_PX="${V25_VAE_UP2_HALO_PX:-8}"
export ENABLE_V25_VAE_C192_2P="${ENABLE_V25_VAE_C192_2P:-1}"
export ENABLE_V25_VAE_PIN40="${ENABLE_V25_VAE_PIN40:-0}"
export ENABLE_V25_VAE_LASTCTX="${ENABLE_V25_VAE_LASTCTX:-1}"
export ENABLE_V35_VAE_CACHE_FUSION="${ENABLE_V35_VAE_CACHE_FUSION:-0}"
export ENABLE_W18_VAE_P2P="${ENABLE_W18_VAE_P2P:-1}"

export ENABLE_V29_INSTANT_D2H="${ENABLE_V29_INSTANT_D2H:-1}"
export ENABLE_V29_BORROW_FRAME="${ENABLE_V29_BORROW_FRAME:-1}"
export ENABLE_V29_MT_SWS="${ENABLE_V29_MT_SWS:-1}"
export V29_SWS_THREADS="${V29_SWS_THREADS:-2}"
export MP4_THREADS="${MP4_THREADS:-4}"
export V29_VAE_PIN_MIN_FRAMES="${V29_VAE_PIN_MIN_FRAMES:-48}"
export ENABLE_V29_N1_PIN_RNG="${ENABLE_V29_N1_PIN_RNG:-1}"
export ENABLE_V29_N1_NORM_OUT="${ENABLE_V29_N1_NORM_OUT:-1}"
export ENABLE_V29_N1_PATCHIFY="${ENABLE_V29_N1_PATCHIFY:-1}"
export ENABLE_V29_N1_DMD="${ENABLE_V29_N1_DMD:-1}"
export ENABLE_V23_GC_FREEZE="${ENABLE_V23_GC_FREEZE:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export V97_DUMP_QKV_STATS="${V97_DUMP_QKV_STATS:-0}"

mkdir -p "${TRITON_HOME}" "${TRITON_CACHE_DIR}"

# Strip eagle custom opp path if injected (prevents EZ1009 on fias2 while preserving mindiesd LaserAttention OPP)
if [[ -n "${ASCEND_CUSTOM_OPP_PATH:-}" ]]; then
  ASCEND_CUSTOM_OPP_PATH="$(printf '%s' "$ASCEND_CUSTOM_OPP_PATH" | tr ':' '\n' | grep -Ev 'eagle' | paste -sd ':' - || true)"
  export ASCEND_CUSTOM_OPP_PATH
fi

# Pre-register MindIE-SD vendor OPP paths BEFORE Python/torch_npu initializes CANN ACL
MINDIESD_OPP_PATHS="$(python3 - <<'PY' 2>/dev/null || true
import importlib.util, pathlib
spec = importlib.util.find_spec("mindiesd")
if spec is not None and getattr(spec, "origin", None):
    vendors = pathlib.Path(spec.origin).parent / "ops" / "vendors"
    if vendors.is_dir():
        found = [str(vendors / d) for d in ("customize_transformer", "aie_ascendc", "customize") if (vendors / d).is_dir()]
        if found:
            print(":".join(found))
PY
)"
if [[ -n "${MINDIESD_OPP_PATHS}" ]]; then
  export ASCEND_CUSTOM_OPP_PATH="${MINDIESD_OPP_PATHS}${ASCEND_CUSTOM_OPP_PATH:+:${ASCEND_CUSTOM_OPP_PATH}}"
fi

# Ensure vllm / vllm-omni inside official container are on PYTHONPATH (without shadowing an active venv)
if [[ -f /vllm-workspace/vllm/vllm/__init__.py ]]; then
  if ! python3 -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('vllm') else 1)" >/dev/null 2>&1; then
    export PYTHONPATH="/vllm-workspace/vllm${PYTHONPATH:+:$PYTHONPATH}"
  fi
fi
if [[ -f /vllm-workspace/vllm-omni/vllm_omni/__init__.py ]]; then
  if ! python3 -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('vllm_omni') else 1)" >/dev/null 2>&1; then
    export PYTHONPATH="/vllm-workspace/vllm-omni${PYTHONPATH:+:$PYTHONPATH}"
  fi
fi

# Prepend our lightweight sitecustomize hook & project root for all spawned vLLM-Omni workers
export PYTHONPATH="${SCRIPT_DIR}/omni_patch:${SCRIPT_DIR}${PYTHONPATH:+:$PYTHONPATH}"
export ENABLE_LINGBOT_ASCEND_PLUGIN="${ENABLE_LINGBOT_ASCEND_PLUGIN:-1}"
export LINGBOT_OUTPUT_DIR="${OUTPUT_DIR}"

mkdir -p "${OUTPUT_DIR}/logs"

NPROC="${NPROC:-2}"
MASTER_PORT="${MASTER_PORT:-29589}"
ENGINE_MODE="${ENGINE_MODE:-auto}"

# ---------------------------------------------------------------------------
# Primary path: Genuine vLLM-Omni (`vllm serve ... --omni`) with Ascend A3 TP=2 plugin
# ---------------------------------------------------------------------------
USE_VLLM_OMNI=0
if [[ "${MOCK_MODE}" -eq 0 && "${ENGINE_MODE}" != "standalone" && "${ENGINE_MODE}" != "tp2" ]]; then
  if python3 -c "import importlib.util, sys; sys.exit(0 if (importlib.util.find_spec('vllm') and importlib.util.find_spec('vllm_omni')) else 1)" >/dev/null 2>&1; then
    USE_VLLM_OMNI=1
  fi
fi

if [[ "${USE_VLLM_OMNI}" -eq 1 ]]; then
  rm -f "${LINGBOT_WORKER_TRACE_FILE}"
  export LINGBOT_SERVED_MODEL_NAME="${LINGBOT_SERVED_MODEL_NAME:-lingbot-video-moe-dmd-30b-a3b}"
  DEFAULT_SAMPLING_JSON='{"0":{"num_frames":121,"num_inference_steps":8,"guidance_scale":1.0}}'
  VLLM_ARGS=(
    serve "${MODEL_DIR}"
    --omni
    --model-class-name LingBotVideoPipeline
    --served-model-name lingbot-video-moe-dmd-30b-a3b
    --tensor-parallel-size "${NPROC}"
    --enable-layerwise-offload
    --enforce-eager
    --flow-shift 3.0
  )
  CLI_TIMEOUT_FLAGS="$(python3 - <<'PY' 2>/dev/null || true
import importlib.util, pathlib, sys
found = ""
spec = importlib.util.find_spec("vllm_omni")
if spec is not None and getattr(spec, "origin", None):
    cand = pathlib.Path(spec.origin).parent / "entrypoints" / "cli" / "serve.py"
    if cand.is_file():
        found = cand.read_text(encoding="utf-8", errors="ignore")
if not found:
    for p in sys.path:
        if not p:
            continue
        cand = pathlib.Path(p) / "vllm_omni" / "entrypoints" / "cli" / "serve.py"
        if cand.is_file():
            found = cand.read_text(encoding="utf-8", errors="ignore")
            break
out = []
if "--init-timeout" in found:
    out.append("--init-timeout")
if "--stage-init-timeout" in found:
    out.append("--stage-init-timeout")
print(" ".join(out))
PY
)"
  if [[ " ${CLI_TIMEOUT_FLAGS} " == *" --init-timeout "* ]]; then
    VLLM_ARGS+=(--init-timeout "${VLLM_OMNI_INIT_TIMEOUT:-1800}")
  fi
  if [[ " ${CLI_TIMEOUT_FLAGS} " == *" --stage-init-timeout "* ]]; then
    VLLM_ARGS+=(--stage-init-timeout "${VLLM_OMNI_STAGE_INIT_TIMEOUT:-1800}")
  fi
  VLLM_ARGS+=(
    --default-sampling-params "${DEFAULT_SAMPLING_JSON}"
    --host "${MODEL_HOST}"
    --port "${MODEL_PORT}"
  )
  if command -v vllm >/dev/null 2>&1; then
    exec vllm "${VLLM_ARGS[@]}"
  else
    exec python3 -m vllm.entrypoints.cli.main "${VLLM_ARGS[@]}"
  fi
fi

# ---------------------------------------------------------------------------
# Fallback path: Standalone Dual-Die TP=2 / Mock server (when vllm_omni absent)
# ---------------------------------------------------------------------------
if [[ "${MOCK_MODE}" -eq 0 && "${NPROC}" -gt 1 && "${ENGINE_MODE}" != "vllm_omni_single" ]]; then
  exec python3 -m torch.distributed.run \
    --nproc_per_node="${NPROC}" \
    --master_addr=127.0.0.1 \
    --master_port="${MASTER_PORT}" \
    "${SCRIPT_DIR}/inference.py" \
    --model-dir "${MODEL_DIR}" \
    --output-dir "${OUTPUT_DIR}" \
    --host "${MODEL_HOST}" \
    --port "${MODEL_PORT}" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
else
  exec python3 "${SCRIPT_DIR}/inference.py" \
    --model-dir "${MODEL_DIR}" \
    --output-dir "${OUTPUT_DIR}" \
    --host "${MODEL_HOST}" \
    --port "${MODEL_PORT}" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
fi
