"""Prompt normalization, fast in-memory PyAV MP4 encoding, and 5-stage profiling utilities."""

from __future__ import annotations

import io
import json
import time
from contextlib import contextmanager
from typing import Any

import av
import numpy as np


def normalize_structured_prompt(raw_prompt: str, unwrap_mode: str = "passthrough") -> str:
    """Normalize structured JSON prompt received by POST /v1/videos/sync.

    unwrap_mode:
      - "passthrough" (default): preserve original string untouched (matches upstream vLLM-Omni
                                 v0.34.0 `caption_from_lingbot_prompt` str branch verbatim,
                                 avoiding pillarbox framing & short-prompt collapse).
      - "unwrap": parse JSON dict and if {"caption": {...}} is present, compact-serialize inner caption
                  (matches Robbyant/lingbot-video `runner.py` & `utils.caption_from_sample`).
      - "auto": defaults to "passthrough" (official vLLM-Omni v0.34.0 parity).
    """
    if unwrap_mode in ("passthrough", "auto"):
        return raw_prompt
    stripped = raw_prompt.strip()
    if stripped.startswith("{"):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                if "caption" in parsed and isinstance(parsed["caption"], dict):
                    return json.dumps(parsed["caption"], ensure_ascii=False, separators=(",", ":"))
                return json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))
        except json.JSONDecodeError:
            pass
    return raw_prompt


def verify_mp4_ftyp(mp4_bytes: bytes) -> bool:
    return len(mp4_bytes) >= 12 and mp4_bytes[4:8] == b"ftyp"


def encode_rgb_frames_to_mp4_bytes(
    frames: np.ndarray,
    fps: int = 24,
    crf: str = "18",
    preset: str = "ultrafast",
    threads: str = "0",
) -> bytes:
    """Encode [T, H, W, 3] RGB frames (uint8 preferred, or float32 in [0, 1]) to in-memory MP4 bytes.

    Uses standard non-fragmented MP4 container starting with an `ftyp` box (compatible with
    OpenCV/VBench readers and the competition /v1/videos/sync validator).
    """
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"Expected [T, H, W, 3] RGB frames, got shape={frames.shape}")

    if frames.dtype != np.uint8:
        arr = np.clip(frames, 0.0, 1.0)
        frames_u8 = np.ascontiguousarray(np.rint(arr * 255.0).astype(np.uint8))
    else:
        frames_u8 = np.ascontiguousarray(frames)

    num_frames, height, width, _ = frames_u8.shape
    buf = io.BytesIO()
    with av.open(buf, mode="w", format="mp4") as container:
        stream = container.add_stream("libx264", rate=int(fps))
        stream.width = int(width)
        stream.height = int(height)
        stream.pix_fmt = "yuv420p"
        stream.options = {
            "crf": str(crf),
            "preset": str(preset),
            "threads": str(threads),
        }
        use_borrowed = hasattr(av.VideoFrame, "from_numpy_buffer")
        for idx in range(num_frames):
            frame_rgb = frames_u8[idx]
            if use_borrowed:
                vf = av.VideoFrame.from_numpy_buffer(frame_rgb, format="rgb24")
            else:
                vf = av.VideoFrame.from_ndarray(frame_rgb, format="rgb24")
            for packet in stream.encode(vf):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)

    out = buf.getvalue()
    if not verify_mp4_ftyp(out):
        raise RuntimeError(f"Generated MP4 failed ftyp box check (len={len(out)}, head={out[:12]!r})")
    return out


class StageTimer:
    """Lightweight wall-clock profiler for the 5-stage E2E video generation breakdown."""

    def __init__(self, sync_fn=None) -> None:
        self._sync_fn = sync_fn
        self.stages: dict[str, float] = {}
        self._t_total_start = time.perf_counter()

    @contextmanager
    def stage(self, name: str):
        if self._sync_fn is not None:
            self._sync_fn()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            if self._sync_fn is not None:
                self._sync_fn()
            self.stages[name] = round(self.stages.get(name, 0.0) + (time.perf_counter() - t0), 4)

    def finish(self) -> dict[str, Any]:
        if self._sync_fn is not None:
            self._sync_fn()
        total = round(time.perf_counter() - self._t_total_start, 4)
        return {**self.stages, "e2e_s": total}
