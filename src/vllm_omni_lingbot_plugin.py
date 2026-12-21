"""Native vLLM-Omni Ascend 910C (A3) integration plugin for LingBotVideoPipeline.

Upgrades ``vllm_omni.diffusion.models.lingbot_video.pipeline_lingbot_video.LingBotVideoPipeline``
in-place so genuine ``vllm serve <model> --omni --model-class-name LingBotVideoPipeline
--tensor-parallel-size 2 --enforce-eager`` launches execute our full-residency pure-BF16
(with strict FP32 on all 13 LINGBOT_VIDEO_FP32_MODULES) Ascend A3 TP=2 engine inside
vLLM-Omni's native DiffusionWorker processes with zero weight modification, zero
quantization, zero layer/step skipping, and zero cross-request caching.
"""

from __future__ import annotations

import datetime as dt
import importlib
import inspect
import io
import json
import logging
import math
import os
import pathlib
import sys
import threading
from collections.abc import Iterable, Mapping
from typing import Any, Optional

import numpy as np
import torch
import torch.distributed as dist
from torch import nn

logger = logging.getLogger("lingbot.vllm_omni_plugin")

DEFAULT_WIDTH = 832
DEFAULT_HEIGHT = 480
DEFAULT_NUM_FRAMES = 121
DEFAULT_FPS = 24
DEFAULT_NUM_INFERENCE_STEPS = 8
DEFAULT_GUIDANCE_SCALE = 1.0
DEFAULT_FLOW_SHIFT = 3.0
DEFAULT_SEED = 2

_RESOLUTION_PRESETS: dict[str, dict[str, tuple[int, int]]] = {
    "192p": {"1:1": (192, 192), "9:16": (192, 320), "16:9": (320, 192), "3:4": (192, 256), "4:3": (256, 192)},
    "480p": {"1:1": (480, 480), "9:16": (480, 832), "16:9": (832, 480), "3:4": (480, 640), "4:3": (640, 480)},
    "720p": {"1:1": (736, 736), "9:16": (736, 1280), "16:9": (1280, 736), "3:4": (736, 960), "4:3": (960, 736)},
    "1080p": {"1:1": (1088, 1088), "9:16": (1088, 1920), "16:9": (1920, 1088), "3:4": (1088, 1440), "4:3": (1440, 1088)},
}


def _first_not_none(*values: Any) -> Any:
    for v in values:
        if v is not None:
            return v
    return None


def _round_num_frames_4n_plus_1(num_frames: int) -> int:
    if num_frames <= 1:
        return 1
    return math.ceil((num_frames - 1) / 4) * 4 + 1


def _parse_size_str(size: Any) -> Optional[tuple[int, int]]:
    """Parse 'WIDTHxHEIGHT' or (width, height) -> (width, height)."""
    if isinstance(size, str) and "x" in size.lower():
        parts = size.lower().split("x", 1)
        try:
            w, h = int(float(parts[0].strip())), int(float(parts[1].strip()))
            if w > 0 and h > 0:
                return w, h
        except (TypeError, ValueError):
            return None
    if isinstance(size, (list, tuple)) and len(size) == 2:
        try:
            w, h = int(float(size[0])), int(float(size[1]))
            if w > 0 and h > 0:
                return w, h
        except (TypeError, ValueError):
            return None
    return None


def _detect_message_queue_max_chunk_bytes() -> int:
    """Inspect vLLM MessageQueue default max_chunk_bytes to size inline MP4 IPC safely."""
    default_limit = 10 * 1024 * 1024
    try:
        from vllm.distributed.device_communicators.shm_broadcast import MessageQueue

        sig = inspect.signature(MessageQueue.__init__)
        param = sig.parameters.get("max_chunk_bytes")
        if param is not None and isinstance(param.default, int) and param.default > 0:
            return int(param.default)
    except Exception:
        pass
    return default_limit


def _message_queue_supports_zmq_overflow() -> bool:
    """Return True if vLLM MessageQueue natively spills oversized payloads over local ZMQ."""
    try:
        from vllm.distributed.device_communicators import shm_broadcast

        src = inspect.getsource(shm_broadcast.MessageQueue.enqueue)
        return "local_socket" in src and "send_multipart" in src
    except Exception:
        return True


def detect_vllm_omni_video_output_mode() -> tuple[str, int]:
    """Detect the fastest video payload representation supported by the installed vLLM-Omni.

    Returns ``(mode, max_mp4_ipc_bytes)`` where ``mode`` is one of:
      - ``"mp4_bytes"``: pre-encoded MP4 bytes (0 ms API re-encode, ~3-12 MB IPC)
      - ``"uint8_ndarray"``: contiguous ``uint8`` ``(T, H, W, 3)`` via POSIX SHM
      - ``"float32_ndarray"``: contiguous ``float32`` ``[0, 1]`` ``(T, H, W, 3)`` via POSIX SHM
    """
    max_chunk = _detect_message_queue_max_chunk_bytes()
    # Modern vLLM MessageQueue natively spills > max_chunk_bytes payloads via zero-copy local ZMQ
    # without allocating /dev/shm. Converting a >6 MiB MP4 into a ~145 MiB uint8 ndarray causes
    # SIGBUS (-7) on containers with tight 64 MiB /dev/shm; keep MP4 bytes up to 64 MiB.
    if _message_queue_supports_zmq_overflow():
        max_mp4_ipc_bytes = max(64 * 1024 * 1024, int(max_chunk))
    else:
        max_mp4_ipc_bytes = max(16 * 1024 * 1024, int(max_chunk * 0.65))
    env_cap = os.environ.get("LINGBOT_MAX_MP4_IPC_BYTES", "").strip()
    if env_cap:
        try:
            max_mp4_ipc_bytes = max(1024 * 1024, int(env_cap))
        except ValueError:
            pass

    override = os.environ.get("LINGBOT_OMNI_OUTPUT_MODE", "auto").strip().lower()
    if override in {"mp4_bytes", "uint8_ndarray", "float32_ndarray"}:
        return override, max_mp4_ipc_bytes

    try:
        serving_video = importlib.import_module("vllm_omni.entrypoints.openai.serving_video")
        src = inspect.getsource(serving_video)
        if "isinstance(artifacts.videos[0], bytes)" in src or "isinstance(video, bytes)" in src:
            return "mp4_bytes", max_mp4_ipc_bytes
    except Exception:
        pass

    try:
        video_utils = importlib.import_module("vllm_omni.entrypoints.openai.video_api_utils")
        src = inspect.getsource(video_utils)
        if "np.uint8" in src and ("video.dtype == np.uint8" in src or "frame.dtype == np.uint8" in src):
            return "uint8_ndarray", max_mp4_ipc_bytes
    except Exception:
        pass

    return "float32_ndarray", max_mp4_ipc_bytes


def _decode_mp4_bytes_to_u8(mp4_bytes: bytes) -> np.ndarray:
    """Decode MP4 bytes back to contiguous uint8 (T, H, W, 3) if an output exceeds IPC chunk cap."""
    import av

    frames: list[np.ndarray] = []
    with av.open(io.BytesIO(mp4_bytes), mode="r", format="mp4") as container:
        for frame in container.decode(video=0):
            frames.append(frame.to_ndarray(format="rgb24"))
    if not frames:
        raise RuntimeError("Failed to decode fallback frames from MP4 payload")
    return np.ascontiguousarray(np.stack(frames, axis=0))


def _extract_prompt_and_fields(prompt_obj: Any) -> tuple[str, str, Mapping[str, Any], str]:
    """Extract ``(prompt_str, negative_prompt_str, prompt_fields, mode)`` from vLLM-Omni prompt."""
    envelope: Mapping[str, Any] = prompt_obj if isinstance(prompt_obj, Mapping) else {}
    raw_prompt = envelope["prompt"] if "prompt" in envelope else prompt_obj
    negative_prompt = str(envelope.get("negative_prompt") or "")

    modalities = envelope.get("modalities")
    mode = "t2i" if isinstance(modalities, (list, tuple)) and len(modalities) == 1 and modalities[0] == "image" else "t2v"

    prompt_fields: Mapping[str, Any] = {}
    if isinstance(raw_prompt, Mapping):
        prompt_fields = raw_prompt
        if "caption" in raw_prompt:
            cap = raw_prompt["caption"]
            prompt_str = cap if isinstance(cap, str) else json.dumps(cap, ensure_ascii=False, separators=(",", ":"))
        else:
            prompt_str = json.dumps(dict(raw_prompt), ensure_ascii=False, separators=(",", ":"))
    elif isinstance(raw_prompt, str):
        prompt_str = raw_prompt
    elif raw_prompt is None:
        prompt_str = ""
    else:
        prompt_str = str(raw_prompt)

    return prompt_str, negative_prompt, prompt_fields, mode


def parse_omni_diffusion_request(
    req: Any,
    od_config: Any,
    *,
    default_width: int = DEFAULT_WIDTH,
    default_height: int = DEFAULT_HEIGHT,
    default_num_frames: int = DEFAULT_NUM_FRAMES,
    default_fps: int = DEFAULT_FPS,
    default_steps: int = DEFAULT_NUM_INFERENCE_STEPS,
    default_guidance_scale: float = DEFAULT_GUIDANCE_SCALE,
    default_flow_shift: float = DEFAULT_FLOW_SHIFT,
    default_seed: int = DEFAULT_SEED,
) -> tuple[Any, dict[str, Any]]:
    """Normalize either a ``DiffusionRequestBatch`` or a single ``OmniDiffusionRequest``."""
    if hasattr(req, "requests"):
        reqs = list(req.requests)
        if len(reqs) != 1:
            raise ValueError(f"LingBotVideoPipeline only supports one request per batch, got {len(reqs)}.")
        request = reqs[0]
    else:
        request = req

    prompt_obj = getattr(request, "prompt", None)
    if prompt_obj is None:
        prompts = getattr(request, "prompts", None)
        prompt_obj = prompts[0] if isinstance(prompts, (list, tuple)) and prompts else ""

    sampling = getattr(request, "sampling_params", None)
    extra_args: dict[str, Any] = dict(getattr(sampling, "extra_args", None) or {}) if sampling is not None else {}

    is_dummy_fn = getattr(request, "is_dummy_run", None)
    req_id_str = str(getattr(request, "request_id", "") or "").lower()
    is_dummy = bool(is_dummy_fn()) if callable(is_dummy_fn) else ("dummy" in req_id_str)

    prompt_str, neg_from_prompt, prompt_fields, mode = _extract_prompt_and_fields(prompt_obj)
    negative_prompt = str(extra_args.get("negative_prompt", neg_from_prompt) or "")

    # 1. Resolve (width, height)
    width: Optional[int] = None
    height: Optional[int] = None
    req_w = _first_not_none(extra_args.get("width"), prompt_fields.get("width"))
    req_h = _first_not_none(extra_args.get("height"), prompt_fields.get("height"))
    size_val = _first_not_none(extra_args.get("size"), prompt_fields.get("size"))
    res_val = _first_not_none(extra_args.get("resolution"), prompt_fields.get("resolution"))
    ratio_val = _first_not_none(extra_args.get("ratio"), prompt_fields.get("ratio"))

    if req_w is not None and req_h is not None:
        width, height = int(float(req_w)), int(float(req_h))
    elif size_val is not None:
        parsed_size = _parse_size_str(size_val)
        if parsed_size is not None:
            width, height = parsed_size
    elif res_val is not None and ratio_val is not None:
        presets = _RESOLUTION_PRESETS.get(str(res_val).lower(), {})
        if str(ratio_val) in presets:
            width, height = presets[str(ratio_val)]

    if width is None or height is None:
        sw = getattr(sampling, "width", None) if sampling is not None else None
        sh = getattr(sampling, "height", None) if sampling is not None else None
        if sw is not None and sh is not None:
            width, height = int(float(sw)), int(float(sh))
        else:
            width, height = default_width, default_height

    # 2. Resolve fps & num_frames
    fps_raw = _first_not_none(
        extra_args.get("fps"),
        prompt_fields.get("fps"),
        getattr(sampling, "resolved_frame_rate", None) if sampling is not None else None,
        getattr(sampling, "fps", None) if sampling is not None else None,
        getattr(sampling, "frame_rate", None) if sampling is not None else None,
        default_fps,
    )
    fps = max(1, int(round(float(fps_raw))))

    explicit_nf = _first_not_none(extra_args.get("num_frames"), prompt_fields.get("num_frames"))
    sampling_nf = getattr(sampling, "num_frames", None) if sampling is not None else None
    if explicit_nf is None:
        if is_dummy and sampling_nf is not None:
            explicit_nf = sampling_nf
        elif sampling_nf not in (None, 1):
            explicit_nf = sampling_nf

    duration_raw = _first_not_none(
        extra_args.get("seconds"),
        prompt_fields.get("seconds"),
        extra_args.get("duration"),
        prompt_fields.get("duration"),
    )
    if mode == "t2i":
        num_frames = 1
    elif explicit_nf is not None:
        num_frames = _round_num_frames_4n_plus_1(int(float(explicit_nf)))
    elif duration_raw is not None:
        raw_frames = max(1, int(float(duration_raw) * fps))
        num_frames = _round_num_frames_4n_plus_1(raw_frames)
    else:
        num_frames = default_num_frames

    # 3. Resolve steps, guidance_scale, flow_shift, seed
    steps_raw = _first_not_none(
        getattr(sampling, "num_inference_steps", None) if sampling is not None else None,
        extra_args.get("num_inference_steps"),
        default_steps,
    )
    steps = max(1, int(float(steps_raw)))

    gs_provided = bool(getattr(sampling, "guidance_scale_provided", False)) if sampling is not None else False
    if gs_provided and getattr(sampling, "guidance_scale", None) is not None:
        guidance_scale = float(sampling.guidance_scale)
    elif extra_args.get("guidance_scale") is not None:
        guidance_scale = float(extra_args["guidance_scale"])
    elif sampling is not None and getattr(sampling, "guidance_scale", None) is not None and not hasattr(sampling, "guidance_scale_provided"):
        guidance_scale = float(sampling.guidance_scale)
    else:
        guidance_scale = float(default_guidance_scale)

    if is_dummy and guidance_scale <= 0.0:
        guidance_scale = 1.0

    od_shift = getattr(od_config, "flow_shift", None) if od_config is not None else None
    shift_raw = _first_not_none(
        extra_args.get("shift"),
        extra_args.get("flow_shift"),
        od_shift,
        default_flow_shift,
    )
    flow_shift = float(shift_raw)

    seed_raw = _first_not_none(
        getattr(sampling, "seed", None) if sampling is not None else None,
        extra_args.get("seed"),
        default_seed,
    )
    seed = int(float(seed_raw))

    # Write resolved geometry & sampling metadata back to sampling_params for upstream response headers/logs
    if sampling is not None:
        for attr, val in (
            ("height", height),
            ("width", width),
            ("num_frames", num_frames),
            ("fps", fps),
            ("frame_rate", float(fps)),
            ("num_inference_steps", steps),
            ("guidance_scale", guidance_scale),
        ):
            if hasattr(sampling, attr):
                try:
                    setattr(sampling, attr, val)
                except Exception:
                    pass

    req_dict = {
        "mode": mode,
        "is_dummy": is_dummy,
        "prompt": prompt_str,
        "negative_prompt": negative_prompt,
        "width": width,
        "height": height,
        "num_frames": num_frames,
        "fps": fps,
        "num_inference_steps": steps,
        "guidance_scale": guidance_scale,
        "flow_shift": flow_shift,
        "seed": seed,
    }
    return request, req_dict


def _make_diffusion_output(output_dict: dict[str, Any], stage_durations: dict[str, float]) -> Any:
    try:
        from vllm_omni.diffusion.data import DiffusionOutput

        return DiffusionOutput(output=output_dict, stage_durations=stage_durations)
    except Exception:
        from types import SimpleNamespace

        return SimpleNamespace(output=output_dict, stage_durations=stage_durations, media=None)


def _get_control_broadcast_group(fallback_group: Any) -> Any:
    """Prefer vLLM-Omni's Gloo CPU world group for metadata broadcasts when available."""
    try:
        from vllm_omni.diffusion.distributed.parallel_state import get_world_group

        cpu_group = getattr(get_world_group(), "cpu_group", None)
        if cpu_group is not None:
            return cpu_group
    except Exception:
        pass
    return fallback_group


def patch_lingbot_pipeline_module(module: Any) -> bool:
    """Patch ``LingBotVideoPipeline`` inside *module* in-place to run the Ascend A3 TP=2 engine."""
    cls = getattr(module, "LingBotVideoPipeline", None)
    if cls is None:
        return False
    if getattr(cls, "_ascend_a3_patched", False):
        return True

    orig_init = cls.__init__
    orig_forward = cls.forward

    def _ascend_init(self: Any, *, od_config: Any, prefix: str = "", **kwargs: Any) -> None:
        del prefix, kwargs
        nn.Module.__init__(self)

        self.od_config = od_config
        self.vae_scale_factor_temporal = 4
        self.vae_scale_factor_spatial = 8
        self.token_length = 37698
        self.hidden_state_skip_layer = 0
        self.prompt_template = getattr(module, "PROMPT_TEMPLATE", "")
        self.img_prompt_template = getattr(module, "IMG_PROMPT_TEMPLATE", "")
        self.default_negative_prompt = getattr(module, "DEFAULT_NEGATIVE_PROMPT", "")
        self.default_image_negative_prompt = getattr(module, "DEFAULT_NEGATIVE_PROMPT_IMAGE", "")
        self._crop_start = None
        self.enable_diffusion_pipeline_profiler = bool(getattr(od_config, "enable_diffusion_pipeline_profiler", False))
        # DiffusionPipelineProfilerMixin exposes `stage_durations` as a read-only @property backed by `_stage_durations`
        self._profiler_lock = threading.Lock()
        self._stage_durations: dict[str, float] = {}

        model_dir = str(getattr(od_config, "model", None) or os.environ.get("MODEL_DIR", "/models/lingbot-video-moe-dmd-30b-a3b"))
        default_out = str(pathlib.Path(__file__).resolve().parents[1])
        output_dir = os.environ.get("LINGBOT_OUTPUT_DIR") or os.environ.get("OUTPUT_DIR") or default_out

        from src.distributed_tp2_engine import DualDieLingBotEngine, _worker_trace

        _worker_trace(
            f"plugin_init_start rank={os.environ.get('RANK', '?')} "
            f"local_rank={os.environ.get('LOCAL_RANK', '?')} model={model_dir}"
        )

        layerwise_offload = bool(getattr(od_config, "enable_layerwise_offload", False))

        # DiffusersPipelineLoader enters `with set_default_torch_dtype(bf16):` AND `with target_device:`
        # before constructing the pipeline. Reset default dtype to float32 cleanly; keep CPU device
        # scope only around engine construction so engine.load() manages cpu vs self.device per step
        # without stacking extra TorchFunctionMode dispatch frames on every safetensor load.
        prev_default_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float32)
            with torch.device("cpu"):
                engine = DualDieLingBotEngine(
                    model_dir=model_dir,
                    output_dir=output_dir,
                    lingbot_repo_dir=os.environ.get("LINGBOT_REPO_DIR") or None,
                    unwrap_mode=os.environ.get("PROMPT_UNWRAP_MODE", "passthrough"),
                    vae_mode=os.environ.get("VAE_MODE", "2die_bf16"),
                    vae_halo=int(os.environ.get("VAE_HALO", "4")),
                    mp4_crf=os.environ.get("MP4_CRF", "18"),
                    mp4_preset=os.environ.get("MP4_PRESET", "ultrafast"),
                    mp4_threads=os.environ.get("MP4_THREADS", "8"),
                    text_encoder_on_cpu=layerwise_offload,
                )
            engine.load()
        except BaseException as exc:
            import traceback

            tb = traceback.format_exc()
            _worker_trace(f"PLUGIN_INIT_ERROR {type(exc).__name__}: {exc}\n{tb[-2000:]}")
            sys.stderr.write(f"[LINGBOT_ASCEND_PLUGIN_INIT_ERROR] {type(exc).__name__}: {exc}\n{tb}")
            sys.stderr.flush()
            raise
        finally:
            torch.set_default_dtype(prev_default_dtype)

        self.weights_sources = ()
        if layerwise_offload:
            try:
                from vllm_omni.diffusion.offloader import OffloadPlan
                from vllm_omni.diffusion.offloader.config import TEXT_ENCODER_COMPONENT

                if getattr(engine, "qwen_resident", False):
                    # Keep both TP=2 FRACTAL_NZ DiT and resident Qwen3-VL language tower untouched by
                    # LayerWiseOffloadBackend (leaving _offload_plan=None falls back to offloading transformer).
                    self._offload_plan = OffloadPlan(
                        block_attrs={"transformer": ()},
                        encoder_component_types={"text_encoder": TEXT_ENCODER_COMPONENT},
                        encoder_block_attrs={"text_encoder": ()},
                    )
                else:
                    # Keep TP=2 FRACTAL_NZ DiT resident across both Dies while letting vLLM-Omni's
                    # native LayerWiseOffloadBackend stream Qwen3-VL text_encoder layers on owner rank.
                    self._offload_plan = OffloadPlan(
                        block_attrs={"transformer": ()},
                        encoder_component_types={"text_encoder": TEXT_ENCODER_COMPONENT},
                        encoder_block_attrs={
                            "text_encoder": ("model.visual.blocks", "model.language_model.layers")
                        },
                    )
            except Exception as exc:
                logger.warning("Failed to build OffloadPlan for layerwise offload: %s", exc)
                self._offload_plan = None
        else:
            self._offload_plan = None
        self._ascend_engine = engine
        self.device = engine.device
        engine.transformer._ascend_tp2_resident = True
        self.transformer = engine.transformer
        if engine.text_encoder is not None:
            self.text_encoder = engine.text_encoder
        else:
            stub_enc = nn.Identity()
            stub_enc.is_loaded = False
            self.text_encoder = stub_enc
        self.processor = engine.processor
        self.vae = engine.vae if engine.vae is not None else nn.Identity()
        self.scheduler = engine.scheduler
        self._req_counter = 0

        self._omni_output_mode, self._max_mp4_ipc_bytes = detect_vllm_omni_video_output_mode()
        _worker_trace(
            f"R{engine.rank} plugin_init_ok ws={engine.world_size} dev={engine.device} mode={self._omni_output_mode}"
        )
        logger.info(
            "[Rank %d] Patched vLLM-Omni LingBotVideoPipeline active (world_size=%d, device=%s, output_mode=%s, max_mp4_ipc=%.2f MiB)",
            engine.rank,
            engine.world_size,
            engine.device,
            self._omni_output_mode,
            self._max_mp4_ipc_bytes / (1024 * 1024),
        )

        setup_profiler = getattr(self, "setup_diffusion_pipeline_profiler", None)
        if callable(setup_profiler):
            try:
                setup_profiler(
                    profiler_targets=["text_encoder.forward", "transformer.forward", "vae.encode", "vae.decode"],
                    enable_diffusion_pipeline_profiler=self.enable_diffusion_pipeline_profiler,
                )
            except Exception:
                pass

    def _ascend_to(self: Any, *args: Any, **kwargs: Any) -> Any:
        # Preserve exact mixed precision (FP32 on all 13 sensitive modules, BF16 + NZ bulk weights)
        # and TP=2 rank device residency across loader/runner lifecycle calls.
        del args, kwargs
        return self

    def _ascend_load_weights(
        self: Any,
        weights: Iterable[tuple[str, torch.Tensor]] = (),
        *args: Any,
        **kwargs: Any,
    ) -> set[str]:
        del weights, args, kwargs
        return {name for name, _ in self.named_parameters()}

    @torch.inference_mode()
    def _ascend_forward(self: Any, req: Any) -> Any:
        import time as _t
        _prof_ipc = os.environ.get("LINGBOT_PROFILE_IPC", "0") == "1"
        _t_fwd0 = _t.perf_counter() if _prof_ipc else 0.0
        engine = self._ascend_engine
        _, req_dict = parse_omni_diffusion_request(req, self.od_config)

        cancel_fn = getattr(engine, "_cancel_idle_npu_cache_release", None)
        if callable(cancel_fn):
            cancel_fn()

        # Ensure Rank 0 and Rank 1 execute with 100% bit-identical parameters (especially seed & geometry)
        if engine.tp_group is not None and dist.is_available() and dist.is_initialized():
            box = [req_dict if engine.rank == 0 else None]
            engine._bcast_obj(box, src=0)
            req_dict = box[0]

        mode = req_dict.get("mode", "t2v")
        if mode == "t2i":
            return_mode = "float32_ndarray"
        else:
            return_mode = self._omni_output_mode

        _t_eng0 = _t.perf_counter() if _prof_ipc else 0.0
        payload, profile = engine._run_collective_request(req_dict, return_mode=return_mode)
        _t_eng1 = _t.perf_counter() if _prof_ipc else 0.0
        release_fn = getattr(engine, "release_idle_npu_cache", None)
        if callable(release_fn):
            release_fn()

        stage_durations: dict[str, float] = {}
        if isinstance(profile, dict):
            for k, v in profile.items():
                if isinstance(v, (int, float)):
                    stage_durations[str(k)] = float(v)
        self._stage_durations = stage_durations

        if mode == "t2i":
            if engine.rank == 0 and isinstance(payload, np.ndarray) and payload.ndim == 4:
                img_out: Any = payload[0]
            elif engine.rank == 0:
                img_out = payload
            else:
                img_out = np.empty((0,), dtype=np.float32)
            return _make_diffusion_output({"image": img_out}, stage_durations if self.enable_diffusion_pipeline_profiler else {})

        if engine.rank == 0:
            if return_mode == "mp4_bytes" and isinstance(payload, bytes) and len(payload) > self._max_mp4_ipc_bytes:
                logger.warning(
                    "Pre-encoded MP4 (%d bytes) exceeded safe IPC chunk threshold (%d bytes); converting to uint8 SHM frames.",
                    len(payload),
                    self._max_mp4_ipc_bytes,
                )
                payload = _decode_mp4_bytes_to_u8(payload)

            if req_dict.get("is_dummy"):
                logger.info(
                    "vLLM-Omni dummy warmup done: shape=%dx%dx%d steps=%d mode=%s elapsed=%.3fs",
                    req_dict["num_frames"],
                    req_dict["height"],
                    req_dict["width"],
                    req_dict["num_inference_steps"],
                    type(payload).__name__,
                    float(profile.get("total_s", 0.0)),
                )
            else:
                self._req_counter += 1
                rec = {
                    "ts_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                    "req_id": self._req_counter,
                    "runtime": "vllm_omni_native",
                    "output_mode": type(payload).__name__,
                    "vae_mode": engine.vae_mode,
                    "world_size": engine.world_size,
                    "shape": f"{req_dict['num_frames']}x{req_dict['height']}x{req_dict['width']}",
                    "seed": req_dict["seed"],
                    "mp4_bytes": len(payload) if isinstance(payload, (bytes, bytearray)) else 0,
                    **profile,
                }
                logger.info("vLLM-Omni REQ #%d done: %s", self._req_counter, json.dumps(rec, ensure_ascii=False))
                try:
                    with (engine.logs_dir / "requests.jsonl").open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                except Exception as exc:
                    logger.warning("Failed to append request log: %s", exc)
            video_out = payload
        else:
            video_out = b"" if return_mode == "mp4_bytes" else np.empty((0,), dtype=np.uint8)

        out_payload: dict[str, Any] = {"video": video_out}
        if engine.rank == 0 and isinstance(video_out, (bytes, bytearray)) and len(video_out) > 0:
            out_payload["metadata"] = {"video": {"frame_counts": [int(req_dict["num_frames"])]}}
        if _prof_ipc and engine.rank == 0:
            _t_fwd1 = _t.perf_counter()
            logger.info(
                "[IPC_PROF] pre=%.1fms eng=%.1fms post=%.1fms total_fwd=%.1fms bytes=%d wall=%.3f",
                (_t_eng0 - _t_fwd0) * 1000.0,
                (_t_eng1 - _t_eng0) * 1000.0,
                (_t_fwd1 - _t_eng1) * 1000.0,
                (_t_fwd1 - _t_fwd0) * 1000.0,
                len(video_out) if isinstance(video_out, (bytes, bytearray)) else 0,
                _t.time(),
            )
        return _make_diffusion_output(
            out_payload,
            stage_durations if self.enable_diffusion_pipeline_profiler else {},
        )

    cls._orig_init = orig_init
    cls._orig_forward = orig_forward
    cls.__init__ = _ascend_init
    cls.to = _ascend_to
    cls.load_weights = _ascend_load_weights
    cls.forward = _ascend_forward
    cls.weights_sources = ()
    cls._offload_plan = None
    cls.diffusion_lora_defer_moe_wrap = True
    cls.dummy_run_num_frames = 5
    cls._ascend_a3_patched = True

    # Ensure post_process_func cleanly passes through pre-encoded bytes and uint8/float32 ndarrays
    orig_get_post = getattr(module, "get_lingbot_video_post_process_func", None)
    if callable(orig_get_post) and not getattr(orig_get_post, "_ascend_a3_wrapped", False):
        def _wrapped_get_post(od_config: Any):
            orig_fn = orig_get_post(od_config)

            def _post(frames: Any, sampling_params: Any = None):
                if isinstance(frames, dict):
                    val = frames.get("video", frames.get("image"))
                    if isinstance(val, (bytes, bytearray, np.ndarray)):
                        return frames
                elif isinstance(frames, (bytes, bytearray, np.ndarray)):
                    return frames
                return orig_fn(frames, sampling_params)

            return _post

        _wrapped_get_post._ascend_a3_wrapped = True
        module.get_lingbot_video_post_process_func = _wrapped_get_post

    logger.info("Installed Ascend A3 TP=2 optimization patch on %s.LingBotVideoPipeline", module.__name__)
    return True


def install_if_already_imported() -> bool:
    target = "vllm_omni.diffusion.models.lingbot_video.pipeline_lingbot_video"
    mod = sys.modules.get(target)
    if mod is not None:
        return patch_lingbot_pipeline_module(mod)
    return False
