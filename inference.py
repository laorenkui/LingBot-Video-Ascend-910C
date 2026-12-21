#!/usr/bin/env python3
"""Official Competition Serving Entrypoint for LingBot-Video-MoE-DMD-30B-A3B.

Exposes the exact competition HTTP contract on http://127.0.0.1:8099:
  - GET /health         -> HTTP 200 {"status":"healthy","model":"lingbot-video-moe-dmd-30b-a3b"} (503 before ready)
  - GET /v1/models      -> {"object":"list","data":[{"id":"lingbot-video-moe-dmd-30b-a3b"}]}
  - POST /v1/videos/sync -> multipart/form-data returning complete MP4 bytes starting with `ftyp`

Supports `--mock-mode` for local contract & MP4 pipeline testing without Ascend NPU hardware.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import logging
import os
import pathlib
import sys
import threading
import time
from typing import Any, Optional

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, Form, Response
from fastapi.responses import JSONResponse

# Ensure local src/ package is importable regardless of working directory
_THIS_DIR = pathlib.Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from src.lingbot_ascend_patches import (  # noqa: E402
    AscendPatchConfig,
    apply_ascend_optimizations,
    strip_aie_ascendc_from_env,
)
from src.prompt_and_mp4_utils import (  # noqa: E402
    StageTimer,
    encode_rgb_frames_to_mp4_bytes,
    normalize_structured_prompt,
)

try:
    import torch_npu  # type: ignore
except ImportError:
    torch_npu = None

MODEL_ID = "lingbot-video-moe-dmd-30b-a3b"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("lingbot.server")


class VideoGenerationEngine:
    """Encapsulates vLLM-Omni LingBotVideoPipeline + Ascend A3 patches with strict concurrency lock."""

    def __init__(
        self,
        model_dir: str,
        output_dir: str,
        mock_mode: bool = False,
        unwrap_mode: str = "passthrough",
        mp4_crf: str = "18",
        mp4_preset: str = "ultrafast",
        mp4_threads: str = "0",
    ) -> None:
        self.model_dir = model_dir
        self.output_dir = pathlib.Path(output_dir)
        self.logs_dir = self.output_dir / "logs"
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.mock_mode = mock_mode
        self.unwrap_mode = unwrap_mode
        self.mp4_crf = mp4_crf
        self.mp4_preset = mp4_preset
        self.mp4_threads = mp4_threads
        self.ready = False
        self.load_error: Optional[str] = None
        self.pipe: Any = None
        self.patch_cfg: Optional[AscendPatchConfig] = None
        self._lock = threading.Lock()
        self._req_counter = 0

    def _sync_device(self) -> None:
        if torch_npu is not None and torch.npu.is_available():
            torch.npu.synchronize()

    def load(self) -> None:
        strip_aie_ascendc_from_env()
        t0 = time.perf_counter()
        if self.mock_mode:
            logger.info("Starting VideoGenerationEngine in --mock-mode (no NPU weights loaded).")
            self.ready = True
            return

        if not self.model_dir or not os.path.isdir(self.model_dir):
            raise FileNotFoundError(f"Model directory does not exist: {self.model_dir!r}")

        logger.info("Loading LingBotVideoPipeline from %s ...", self.model_dir)
        from vllm_omni.diffusion.data import OmniDiffusionConfig
        from vllm_omni.diffusion.models.lingbot_video.pipeline_lingbot_video import LingBotVideoPipeline

        od_config = OmniDiffusionConfig(model=self.model_dir)
        self.pipe = LingBotVideoPipeline(od_config=od_config)
        self.patch_cfg = apply_ascend_optimizations(self.pipe, AscendPatchConfig.from_env())
        self.ready = True
        logger.info("Engine ready in %.2fs (model=%s).", time.perf_counter() - t0, MODEL_ID)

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
            raise RuntimeError("Service not ready yet.")

        with self._lock:
            self._req_counter += 1
            req_id = self._req_counter
            timer = StageTimer(sync_fn=self._sync_device if not self.mock_mode else None)
            clean_prompt = normalize_structured_prompt(prompt, unwrap_mode=self.unwrap_mode)

            if self.mock_mode:
                with timer.stage("mock_generate"):
                    # Deterministic synthetic RGB video matching exact competition dimensions
                    rng = np.random.default_rng(seed)
                    base = rng.integers(0, 255, size=(1, height, width, 3), dtype=np.uint8)
                    frames_u8 = np.repeat(base, num_frames, axis=0)
                    # Subtle temporal motion bar so frames are non-static
                    for f_idx in range(num_frames):
                        x0 = (f_idx * 6) % max(1, width - 32)
                        frames_u8[f_idx, 16:48, x0 : x0 + 32, :] = (255, 180, 40)
                with timer.stage("mp4_encode"):
                    mp4_bytes = encode_rgb_frames_to_mp4_bytes(
                        frames_u8,
                        fps=fps,
                        crf=self.mp4_crf,
                        preset=self.mp4_preset,
                        threads=self.mp4_threads,
                    )
                profile = timer.finish()
                self._log_request(req_id, profile, len(mp4_bytes), num_frames, width, height, seed)
                return mp4_bytes, profile

            # Real Ascend NPU vLLM-Omni pipeline execution
            transformer = getattr(self.pipe, "transformer", None)
            if transformer is not None and hasattr(transformer, "clear_request_cache"):
                transformer.clear_request_cache()

            try:
                from vllm_omni.diffusion.request import OmniDiffusionRequest
                from vllm_omni.inputs.data import OmniDiffusionSamplingParams

                sampling_params = OmniDiffusionSamplingParams(
                    height=height,
                    width=width,
                    num_frames=num_frames,
                    fps=fps,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    seed=seed,
                    extra_args={"flow_shift": flow_shift, "shift": flow_shift},
                )
                req = OmniDiffusionRequest(prompts=[clean_prompt], sampling_params=sampling_params)

                with timer.stage("pipeline_forward"):
                    output = self.pipe(req)

                frames = getattr(output, "output", output)
                if isinstance(frames, dict):
                    frames = frames.get("video", next(iter(frames.values())))
                if isinstance(frames, list):
                    frames = frames[0]

                with timer.stage("d2h_and_uint8"):
                    if isinstance(frames, torch.Tensor):
                        t = frames
                        if t.ndim == 5:
                            t = t[0]
                        if t.shape[0] == 3 and t.shape[-1] != 3:
                            t = t.permute(1, 2, 3, 0)
                        if self.patch_cfg is not None and self.patch_cfg.patch_npu_uint8_d2h and t.dtype != torch.uint8:
                            t = t.clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8)
                        frames_np = t.contiguous().cpu().numpy()
                    else:
                        frames_np = np.asarray(frames)

                with timer.stage("mp4_encode"):
                    mp4_bytes = encode_rgb_frames_to_mp4_bytes(
                        frames_np,
                        fps=fps,
                        crf=self.mp4_crf,
                        preset=self.mp4_preset,
                        threads=self.mp4_threads,
                    )
            finally:
                # Strictly clear intra-request cache so ZERO state leaks across requests!
                if transformer is not None and hasattr(transformer, "clear_request_cache"):
                    transformer.clear_request_cache()

            profile = timer.finish()
            self._log_request(req_id, profile, len(mp4_bytes), num_frames, width, height, seed)
            return mp4_bytes, profile

    def _log_request(
        self,
        req_id: int,
        profile: dict[str, Any],
        nbytes: int,
        num_frames: int,
        width: int,
        height: int,
        seed: int,
    ) -> None:
        rec = {
            "ts_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "req_id": req_id,
            "shape": f"{num_frames}x{height}x{width}",
            "seed": seed,
            "mp4_bytes": nbytes,
            **profile,
        }
        logger.info("REQ #%d done: %s", req_id, json.dumps(rec, ensure_ascii=False))
        with (self.logs_dir / "requests.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def create_app(engine: VideoGenerationEngine) -> FastAPI:
    app = FastAPI(title="LingBot-Video Ascend A3 Serving", version="1.0.0")

    @app.get("/health")
    async def health():
        if not engine.ready:
            return JSONResponse(
                status_code=503,
                content={"status": "loading", "model": MODEL_ID, "error": engine.load_error},
            )
        return {"status": "healthy", "model": MODEL_ID}

    @app.get("/v1/models")
    async def list_models():
        return {"object": "list", "data": [{"id": MODEL_ID, "object": "model"}]}

    @app.post("/v1/videos/sync")
    async def videos_sync(
        prompt: str = Form(...),
        num_frames: str = Form("121"),
        fps: str = Form("24"),
        num_inference_steps: str = Form("8"),
        guidance_scale: str = Form("1.0"),
        flow_shift: str = Form("3.0"),
        width: str = Form("832"),
        height: str = Form("480"),
        seed: Optional[str] = Form("2"),
        size: Optional[str] = Form(None),
    ):
        if not engine.ready:
            return JSONResponse(status_code=503, content={"error": "Service not ready"})
        num_frames_i = int(float(num_frames)) if num_frames and num_frames.strip() else 121
        fps_i = int(float(fps)) if fps and fps.strip() else 24
        steps_i = int(float(num_inference_steps)) if num_inference_steps and num_inference_steps.strip() else 8
        guidance_f = float(guidance_scale) if guidance_scale and guidance_scale.strip() else 1.0
        shift_f = float(flow_shift) if flow_shift and flow_shift.strip() else 3.0
        width_i = int(float(width)) if width and width.strip() else 832
        height_i = int(float(height)) if height and height.strip() else 480
        seed_i = int(float(seed)) if seed and seed.strip() else 2
        if size and "x" in size.lower():
            try:
                w_s, h_s = size.lower().split("x", 1)
                width_i, height_i = int(w_s), int(h_s)
            except ValueError:
                pass
        try:
            mp4_bytes, profile = await asyncio.to_thread(
                engine.generate_sync_mp4,
                prompt,
                num_frames_i,
                fps_i,
                steps_i,
                guidance_f,
                shift_f,
                width_i,
                height_i,
                seed_i,
            )
            return Response(
                content=mp4_bytes,
                status_code=200,
                media_type="video/mp4",
                headers={"X-E2E-Seconds": str(profile.get("e2e_s", ""))},
            )
        except Exception as exc:
            logger.exception("POST /v1/videos/sync failed")
            return JSONResponse(status_code=500, content={"error": f"{type(exc).__name__}: {exc}"})

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LingBot-Video Ascend A3 Competition Server")
    parser.add_argument("--model-dir", default=os.environ.get("MODEL_DIR", "/models/lingbot-video-moe-dmd-30b-a3b"))
    parser.add_argument("--output-dir", default=os.environ.get("OUTPUT_DIR", str(_THIS_DIR)))
    parser.add_argument("--host", default=os.environ.get("MODEL_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("MODEL_PORT", "8099")))
    parser.add_argument("--unwrap-mode", default=os.environ.get("PROMPT_UNWRAP_MODE", "passthrough"))
    parser.add_argument("--mp4-crf", default=os.environ.get("MP4_CRF", "18"))
    parser.add_argument("--mp4-preset", default=os.environ.get("MP4_PRESET", "ultrafast"))
    parser.add_argument("--mp4-threads", default=os.environ.get("MP4_THREADS", "8"))
    parser.add_argument("--vae-mode", default=os.environ.get("VAE_MODE", "2die_bf16"))
    parser.add_argument("--vae-halo", type=int, default=int(os.environ.get("VAE_HALO", "4")))
    parser.add_argument("--lingbot-repo", default=os.environ.get("LINGBOT_REPO_DIR", ""))
    parser.add_argument("--engine-mode", default=os.environ.get("ENGINE_MODE", "tp2"), choices=["tp2", "vllm_omni_single"])
    parser.add_argument("--mock-mode", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mock_mode or args.engine_mode == "vllm_omni_single":
        engine: Any = VideoGenerationEngine(
            model_dir=args.model_dir,
            output_dir=args.output_dir,
            mock_mode=args.mock_mode,
            unwrap_mode=args.unwrap_mode,
            mp4_crf=args.mp4_crf,
            mp4_preset=args.mp4_preset,
            mp4_threads=args.mp4_threads,
        )
        app = create_app(engine)
        try:
            engine.load()
        except Exception as exc:
            engine.load_error = f"{type(exc).__name__}: {exc}"
            logger.exception("Fatal error loading model engine")
            raise
        uvicorn.run(app, host=args.host, port=args.port, log_level="info", timeout_keep_alive=900)
        return

    # Production Dual-Die TP=2 Full-Residency Engine (launched via torchrun --nproc_per_node=2)
    from src.distributed_tp2_engine import DualDieLingBotEngine

    engine = DualDieLingBotEngine(
        model_dir=args.model_dir,
        output_dir=args.output_dir,
        lingbot_repo_dir=args.lingbot_repo or None,
        unwrap_mode=args.unwrap_mode,
        vae_mode=args.vae_mode,
        vae_halo=args.vae_halo,
        mp4_crf=args.mp4_crf,
        mp4_preset=args.mp4_preset,
        mp4_threads=args.mp4_threads,
    )
    engine.load()
    if engine.rank != 0:
        engine.run_worker_forever()
        return

    app = create_app(engine)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info", timeout_keep_alive=900)


if __name__ == "__main__":
    main()
