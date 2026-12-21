"""Long-Sequence (`S=49408, pad=195, scale=1.0, out_scale=4.0`) FA Startup Self-Test (`probe_fa_long_exact`).

Why required (GPT Turn 8 Section 5.1):
  - Legacy `_load_v15_laser()` only probed `S_test=4352` (< `shortRing=8192`) with `scale=16/sqrt(128)=1.414`,
    which NEVER enters `PhaseMap` (`V25_SP_PHASE_MAP`), `R8_DMA` (`SCALE==1.0f && section_block_nums==32`),
    or long-ring `V-NZ16`!
  - `probe_fa_long_exact()` verifies:
      1. Exact 0.0 RAW-INT16 equality vs same-pack `ref_nd` at real `S=49408, pad=195, scale=1.0, out_scale=4.0`.
      2. Strict `isfinite` on all outputs.
      3. Poison-V tail leak check (`v_poison[:, :, real:] = 100.0` applied in ND BEFORE `pack_v_nz16`!).
      4. 64 KiB `0xA5` / `0x5A` WS guard sentinels before AND after the `108 MiB` workspace.
      5. Uses an independent CPU `torch.Generator(seed=260831)` so global RNG state is never mutated!
"""
from __future__ import annotations

from typing import Callable, Optional

import torch


def pack_v_nz16(v: torch.Tensor) -> torch.Tensor:
    """Pack logical ND `[1, H, S, 128]` into exact V-NZ16 `[1, H, S/16, d1=8, s0=16, d0=16]` viewed as `[1, H, S, 128]`."""
    b, h, s, d = v.shape
    if b != 1 or d != 128 or (s % 16) != 0:
        raise ValueError(f"pack_v_nz16 expects [1, H, S%16==0, 128], got {tuple(v.shape)}")
    return (
        v.reshape(b, h, s // 16, 16, 8, 16)
        .permute(0, 1, 2, 4, 3, 5)
        .contiguous()
        .view(b, h, s, d)
    )


def unpack_v_nz16(v_packed: torch.Tensor) -> torch.Tensor:
    """Inverse of `pack_v_nz16` for offline verification."""
    b, h, s, d = v_packed.shape
    if b != 1 or d != 128 or (s % 16) != 0:
        raise ValueError(f"unpack_v_nz16 expects [1, H, S%16==0, 128], got {tuple(v_packed.shape)}")
    return (
        v_packed.view(b, h, s // 16, 8, 16, 16)
        .permute(0, 1, 2, 4, 3, 5)
        .contiguous()
        .view(b, h, s, d)
    )


@torch.inference_mode()
def probe_fa_long_exact(
    *,
    device: torch.device,
    candidate: Callable,
    ref_nd: Callable,
    packed: bool = False,
    s: int = 49408,
    pad: int = 195,
    ws_nbytes: int = 108 * 1024 * 1024,
    guard_bytes: int = 65536,
    scale: float = 1.0,
    out_scale: float = 4.0,
    seed: int = 260831,
    sync_fn: Optional[Callable[[], None]] = None,
) -> bool:
    """Run exact raw-int16 + poison-V + WS guard startup self-test at production long-ring shape."""
    if (s % 256) != 0 or not (0 <= pad <= 255) or s <= pad:
        raise ValueError(f"Illegal FA probe shape s={s}, pad={pad}")

    real = s - pad
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    def _make_input(dtype: torch.dtype) -> torch.Tensor:
        # P0-S3: Explicit device="cpu" so outer `with torch.device(self.device):` never conflicts with CPU generator!
        x = torch.randn((1, 8, s, 128), generator=gen, dtype=torch.float32, device="cpu")
        return x.mul_(0.25).to(dtype).to(device).contiguous()

    q = _make_input(torch.bfloat16)
    k = _make_input(torch.bfloat16)
    v = _make_input(torch.float16)
    q[:, :, real:].zero_()
    k[:, :, real:].zero_()
    v[:, :, real:].zero_()

    def _make_ws() -> tuple[torch.Tensor, torch.Tensor]:
        full = torch.empty((ws_nbytes + 2 * guard_bytes,), dtype=torch.uint8, device=device)
        full[:guard_bytes].fill_(0xA5)
        full[-guard_bytes:].fill_(0x5A)
        ws = full[guard_bytes : guard_bytes + ws_nbytes]
        return full, ws

    ref_full, ref_ws = _make_ws()
    got_full, got_ws = _make_ws()
    ref = torch.empty((s, 1024), dtype=torch.bfloat16, device=device)
    got = torch.empty_like(ref)
    poisoned = torch.empty_like(ref)

    try:
        ref_nd(q, k, v, ref, ref_ws, pad, float(scale), float(out_scale), True)
        v_in = pack_v_nz16(v) if packed else v
        candidate(q, k, v_in, got, got_ws, pad, float(scale), float(out_scale), True)

        # Poison V tail in logical ND space BEFORE packing to V-NZ16!
        v_poison = v.clone()
        v_poison[:, :, real:] = 100.0
        v_poison_in = pack_v_nz16(v_poison) if packed else v_poison
        candidate(q, k, v_poison_in, poisoned, got_ws, pad, float(scale), float(out_scale), True)

        if sync_fn is not None:
            sync_fn()
        elif device.type == "npu":
            torch.npu.synchronize(device)

        def _guards_ok(full: torch.Tensor) -> bool:
            return bool((full[:guard_bytes] == 0xA5).all().item() and (full[-guard_bytes:] == 0x5A).all().item())

        return bool(
            torch.isfinite(ref).all().item()
            and torch.isfinite(got).all().item()
            and torch.isfinite(poisoned[:real]).all().item()
            and torch.equal(got.view(torch.int16), ref.view(torch.int16))
            and torch.equal(poisoned[:real].view(torch.int16), got[:real].view(torch.int16))
            and _guards_ok(ref_full)
            and _guards_ok(got_full)
        )
    finally:
        del q, k, v, ref_full, ref_ws, got_full, got_ws, ref, got, poisoned
        if device.type == "npu":
            torch.npu.empty_cache()
