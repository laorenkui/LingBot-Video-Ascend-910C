"""Weapon #28/#29 R2 Non-Layer N1-A/B/C/D Hardened Bridge & Strict Startup RAW-BIT Gates.

R2 Hardening (closes GPT-6.3 Astra Ultra Turn 10 P0-V29-03 + P1s):
  1. `HardenedAsyncPinnedRngPrefetcher` (N1-A):
     - When `dma_stream is None` on NPU: uses synchronous `non_blocking=False` (eliminates P0-V29-03 pinned
       source overwrite before H2D finishes!).
     - Bounded `timeout` polling on `_ready_q.get()` checking `_stop` (zero infinite hang).
     - `close()` drains `_ev_consume` events, verifies worker exit, and clears `pin_pool` on zombie worker!
     - Checks contiguity & storage uniqueness when reusing `pin_pool` / `dev_pool`.
  2. Strict Startup RAW-BIT Gates:
     - `verify_n1_rng_raw_bit_gate(...)`     : N1-A startup RAW-INT32 gate across 8 draws!
     - `verify_n1_dmd_raw_bit_gate(...)`     : N1-B 8-step RAW-INT32 gate (also checks real Triton active on NPU!).
     - `verify_n1_norm_out_raw_bit_gate(...)`: N1-C RAW-INT16 gate (tests odd rows=65, verifies non-affine norm_out + real Triton active on NPU!).
     - `verify_n1_patchify_raw_bit_gate(...)`: N1-D RAW-INT16 gate (R0 + R1 mid-frame non-aligned split).
"""
from __future__ import annotations

import queue
import threading
from typing import Any, Optional

import torch
import torch.nn.functional as F


def _valid_pool(pool: Optional[list[torch.Tensor]], n_slots: int, shape: tuple[int, ...], device: torch.device) -> bool:
    if pool is None or len(pool) < n_slots:
        return False
    ptrs: set[int] = set()
    for b in pool[:n_slots]:
        if not (
            isinstance(b, torch.Tensor)
            and tuple(b.shape) == shape
            and b.dtype == torch.float32
            and b.device == device
            and b.is_contiguous()
            and not b.is_inference()
        ):
            return False
        ptr = int(b.untyped_storage().data_ptr())
        if ptr in ptrs:
            return False
        ptrs.add(ptr)
    return True


class HardenedAsyncPinnedRngPrefetcher:
    """Zero-deadlock 3-slot pinned CPU RNG + async H2D DMA prefetcher (100% bit-exact vs stock CPU RNG)."""

    def __init__(
        self,
        *,
        lat_shape: tuple[int, ...],
        seed: int,
        total_draws: int,
        device: torch.device,
        dma_stream: Any = None,
        pin_pool: Optional[list[torch.Tensor]] = None,
        dev_pool: Optional[list[torch.Tensor]] = None,
        poll_timeout_s: float = 0.05,
        shutdown_timeout_s: float = 2.0,
    ) -> None:
        self.lat_shape = tuple(int(x) for x in lat_shape)
        self.seed = int(seed)
        self.total_draws = int(total_draws)
        self.device = device
        self.dma_stream = dma_stream
        self._is_npu = device.type == "npu"
        self._poll_timeout_s = float(poll_timeout_s)
        self._shutdown_timeout_s = float(shutdown_timeout_s)
        self._pin_pool = pin_pool
        self._dev_pool = dev_pool

        n_slots = 3
        with torch.inference_mode(False):
            if _valid_pool(pin_pool, n_slots, self.lat_shape, torch.device("cpu")):
                assert pin_pool is not None
                self._pin_bufs = pin_pool[:n_slots]
            else:
                self._pin_bufs = []
                for _ in range(n_slots):
                    try:
                        b = torch.empty(self.lat_shape, dtype=torch.float32, device="cpu", pin_memory=self._is_npu)
                    except RuntimeError:
                        b = torch.empty(self.lat_shape, dtype=torch.float32, device="cpu")
                    self._pin_bufs.append(b)
                if pin_pool is not None:
                    pin_pool.clear()
                    pin_pool.extend(self._pin_bufs)

            if _valid_pool(dev_pool, n_slots, self.lat_shape, self.device):
                assert dev_pool is not None
                self._dev_bufs = dev_pool[:n_slots]
            else:
                self._dev_bufs = [torch.empty(self.lat_shape, device=self.device, dtype=torch.float32) for _ in range(n_slots)]
                if dev_pool is not None:
                    dev_pool.clear()
                    dev_pool.extend(self._dev_bufs)

        self._free_q: queue.Queue[int] = queue.Queue(maxsize=n_slots)
        self._ready_q: queue.Queue[Any] = queue.Queue(maxsize=n_slots)
        self._stop = threading.Event()
        self._ev_consume: list[Any] = [None] * n_slots
        for slot in range(n_slots):
            self._free_q.put(slot)

        self._inflight: Optional[tuple[int, Any]] = None
        self._active_slot: Optional[int] = None
        self._released_draws = 0
        self._h2d_prefetched_draws = 0
        self._thread = threading.Thread(target=self._worker, name="v29_rng_pin", daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        try:
            with torch.inference_mode(False):
                gen_bg = torch.Generator(device="cpu").manual_seed(self.seed)
                for _ in range(self.total_draws):
                    slot: Optional[int] = None
                    while not self._stop.is_set():
                        try:
                            slot = self._free_q.get(timeout=self._poll_timeout_s)
                            break
                        except queue.Empty:
                            continue
                    if slot is None or self._stop.is_set():
                        return
                    torch.randn(self.lat_shape, generator=gen_bg, dtype=torch.float32, device="cpu", out=self._pin_bufs[slot])
                    while not self._stop.is_set():
                        try:
                            self._ready_q.put(slot, timeout=self._poll_timeout_s)
                            break
                        except queue.Full:
                            continue
                    if self._stop.is_set():
                        return
        except BaseException as exc:
            while not self._stop.is_set():
                try:
                    self._ready_q.put(exc, timeout=self._poll_timeout_s)
                    break
                except queue.Full:
                    try:
                        self._ready_q.get_nowait()
                    except queue.Empty:
                        pass

    def release_active_slot(self) -> None:
        if self._active_slot is None:
            return
        slot = self._active_slot
        self._active_slot = None
        if self._is_npu and self.dma_stream is not None and hasattr(torch, "npu"):
            ev_c = torch.npu.Event()
            ev_c.record()
            self._ev_consume[slot] = ev_c
        try:
            self._free_q.put_nowait(slot)
        except queue.Full:
            pass

    def _get_ready_slot(self) -> int:
        while not self._stop.is_set():
            try:
                item = self._ready_q.get(timeout=self._poll_timeout_s)
                if isinstance(item, BaseException):
                    raise item
                return int(item)
            except queue.Empty:
                if not self._thread.is_alive():
                    try:
                        item = self._ready_q.get_nowait()
                        if isinstance(item, BaseException):
                            raise item
                        return int(item)
                    except queue.Empty:
                        raise RuntimeError("V29 RNG worker terminated unexpectedly before delivering draw")
                continue
        raise RuntimeError("V29 RNG prefetcher stopped while awaiting draw")

    def prefetch_next_h2d(self) -> bool:
        if self._inflight is not None or self._released_draws >= self.total_draws:
            return False
        slot = self._get_ready_slot()
        if self._is_npu and self.dma_stream is not None and hasattr(torch, "npu"):
            ev_c = self._ev_consume[slot]
            with torch.npu.stream(self.dma_stream):
                if ev_c is not None:
                    self.dma_stream.wait_event(ev_c)
                    self._ev_consume[slot] = None
                self._dev_bufs[slot].copy_(self._pin_bufs[slot], non_blocking=True)
                ev = torch.npu.Event()
                ev.record()
            self._inflight = (slot, ev)
        else:
            # P0-V29-03 fix: without an explicit DMA stream + event, MUST copy synchronously so CPU RNG
            # worker cannot overwrite self._pin_bufs[slot] while an untracked async H2D is still reading it!
            self._dev_bufs[slot].copy_(self._pin_bufs[slot], non_blocking=False)
            self._inflight = (slot, None)
        self._h2d_prefetched_draws += 1
        return True

    def pop_device_tensor(self, *, clone_out: bool = False) -> torch.Tensor:
        if self._inflight is None:
            self.prefetch_next_h2d()
        assert self._inflight is not None
        slot, ev = self._inflight
        self._inflight = None
        self._released_draws += 1

        if self._is_npu and ev is not None and hasattr(torch, "npu"):
            cur_s = torch.npu.current_stream(self.device)
            cur_s.wait_event(ev)
            ev.synchronize()

        t = self._dev_bufs[slot]
        if clone_out:
            out = t.clone()
            self._active_slot = slot
            self.release_active_slot()
            return out
        self._active_slot = slot
        return t

    def close(self) -> None:
        self._stop.set()
        if self._active_slot is not None:
            self.release_active_slot()
        if self._inflight is not None:
            _, ev = self._inflight
            if self._is_npu and ev is not None:
                try:
                    ev.synchronize()
                except Exception:
                    pass
            self._inflight = None
        if self._is_npu:
            for idx, ev_c in enumerate(self._ev_consume):
                if ev_c is not None:
                    try:
                        ev_c.synchronize()
                    except Exception:
                        pass
                    self._ev_consume[idx] = None
        while True:
            try:
                self._ready_q.get_nowait()
            except queue.Empty:
                break
        self._thread.join(timeout=self._shutdown_timeout_s)
        if self._thread.is_alive():
            if self._pin_pool is not None:
                self._pin_pool.clear()
            if self._dev_pool is not None:
                self._dev_pool.clear()


def verify_n1_rng_raw_bit_gate(
    device: torch.device,
    *,
    dma_stream: Any = None,
    lat_shape: tuple[int, ...] = (1, 16, 4, 8, 8),
    draws: int = 8,
    seed: int = 2900,
) -> tuple[bool, str]:
    """Verify N1-A HardenedAsyncPinnedRngPrefetcher is 0.0 RAW-INT32 bit-exact vs stock CPU Generator."""
    pref: Optional[HardenedAsyncPinnedRngPrefetcher] = None
    try:
        ref_gen = torch.Generator(device="cpu").manual_seed(seed)
        ref_draws = [torch.randn(lat_shape, generator=ref_gen, dtype=torch.float32, device="cpu") for _ in range(draws)]
        pref = HardenedAsyncPinnedRngPrefetcher(
            lat_shape=lat_shape, seed=seed, total_draws=draws, device=device, dma_stream=dma_stream,
        )
        t0 = pref.pop_device_tensor(clone_out=True).detach().cpu()
        if not torch.equal(ref_draws[0].view(torch.int32), t0.contiguous().view(torch.int32)):
            return False, "draw=0_mismatch"
        for i in range(1, draws):
            pref.prefetch_next_h2d()
            ti = pref.pop_device_tensor(clone_out=False).detach().cpu()
            if not torch.equal(ref_draws[i].view(torch.int32), ti.contiguous().view(torch.int32)):
                return False, f"draw={i}_mismatch"
            pref.release_active_slot()
        return True, f"{draws}/{draws}_draws_0.0_RAW_INT32_EXACT"
    except Exception as exc:
        return False, f"exc={type(exc).__name__}:{exc}"
    finally:
        if pref is not None:
            pref.close()


def verify_n1_dmd_raw_bit_gate(
    scheduler_cls: Any,
    run_fast_dmd_step_fn: Any,
    device: torch.device,
    *,
    steps: int = 8,
    flow_shift: float = 3.0,
    lat_shape: tuple[int, ...] = (1, 16, 4, 16, 16),
    seed: int = 2901,
    require_triton_on_npu: bool = True,
) -> tuple[bool, str]:
    """Verify ALL 8 DMD steps (high-noise ancestral + low-noise Euler) for 0.0 RAW-INT32 bit parity."""
    try:
        if device.type == "npu" and require_triton_on_npu:
            mod = __import__(run_fast_dmd_step_fn.__module__, fromlist=["_HAS_TRITON", "_N1_DMD_OK"])
            if not (getattr(mod, "_HAS_TRITON", False) and getattr(mod, "_N1_DMD_OK", False)):
                return False, "triton_dmd_not_active_on_npu"

        sch_ref = scheduler_cls()
        sch_tst = scheduler_cls()
        sch_ref.set_timesteps(steps, device=device, shift=flow_shift)
        sch_tst.set_timesteps(steps, device=device, shift=flow_shift)

        g_ref = torch.Generator(device="cpu").manual_seed(seed)
        z_ref = torch.randn(lat_shape, generator=g_ref, dtype=torch.float32, device="cpu").to(device)
        z_tst = z_ref.clone()
        g_v = torch.Generator(device="cpu").manual_seed(seed + 77)

        for i in range(steps):
            t_raw = sch_ref.timesteps[i]
            _sigma_bf16 = (t_raw.float() / 1000.0).to(torch.bfloat16)
            _ = (_sigma_bf16 * 1000.0).float().unsqueeze(0)
            v_pred = (torch.randn(lat_shape, generator=g_v, dtype=torch.float32, device="cpu") * 0.5).to(device)
            is_high = bool(sch_ref._step_plan[i][0])
            noise_ref = torch.randn(lat_shape, generator=g_ref, dtype=torch.float32, device="cpu").to(device) if is_high else None
            noise_tst = noise_ref.clone() if noise_ref is not None else None

            z_ref = sch_ref.step(v_pred, t_raw, z_ref, generator=None, noise=noise_ref, return_dict=False)[0]
            z_tst = run_fast_dmd_step_fn(sch_tst, v_pred, t_raw, z_tst, generator=None, noise=noise_tst, use_triton=True)
            if device.type == "npu" and hasattr(torch, "npu"):
                torch.npu.synchronize(device)
            if not (
                torch.isfinite(z_tst).all().item()
                and torch.equal(z_ref.contiguous().view(torch.int32), z_tst.contiguous().view(torch.int32))
            ):
                mx = float((z_ref - z_tst).abs().max().item())
                diff_cnt = int((z_ref.contiguous().view(torch.int32) != z_tst.contiguous().view(torch.int32)).sum().item())
                return False, f"step={i} high={is_high} raw_int32_diffs={diff_cnt} max_abs={mx:.3e}"
        return True, "8/8_steps_0.0_RAW_INT32_EXACT"
    except Exception as exc:
        return False, f"exc={type(exc).__name__}:{exc}"


def verify_n1_norm_out_raw_bit_gate(
    triton_fused_layernorm_adaln_fn: Any,
    device: torch.device,
    *,
    norm_out_module: Any = None,
    row_cases: tuple[int, ...] = (63, 64, 65),
    H: int = 2048,
    eps: float = 1e-6,
    seed: int = 2902,
    require_triton_on_npu: bool = True,
) -> tuple[bool, str]:
    """Verify N1-C Triton no-affine LayerNorm + AdaLN -> BF16 for 0.0 RAW-INT16 parity (incl. odd rows & real norm_out check)."""
    try:
        if norm_out_module is not None:
            if getattr(norm_out_module, "elementwise_affine", False) or getattr(norm_out_module, "weight", None) is not None or getattr(norm_out_module, "bias", None) is not None:
                return False, "norm_out_is_affine_not_supported"
            eps = float(getattr(norm_out_module, "eps", eps))
        if device.type == "npu" and require_triton_on_npu:
            mod = __import__(triton_fused_layernorm_adaln_fn.__module__, fromlist=["_HAS_TRITON", "_N1_NORM_OUT_OK"])
            if not (getattr(mod, "_HAS_TRITON", False) and getattr(mod, "_N1_NORM_OUT_OK", False)):
                return False, "triton_norm_out_not_active_on_npu"

        for rows in row_cases:
            g = torch.Generator(device="cpu").manual_seed(seed + rows)
            x = (torch.randn((rows, H), generator=g, dtype=torch.float32, device="cpu") * 0.5).to(torch.bfloat16).to(device)
            sc = (torch.randn((1, H), generator=g, dtype=torch.float32, device="cpu") * 0.25).to(device)
            sh = (torch.randn((1, H), generator=g, dtype=torch.float32, device="cpu") * 0.25).to(device)

            ref = (F.layer_norm(x.float(), (H,), weight=None, bias=None, eps=eps) * (1.0 + sc) + sh).to(torch.bfloat16)
            tst = triton_fused_layernorm_adaln_fn(x, sc, sh, eps=eps)
            if device.type == "npu" and hasattr(torch, "npu"):
                torch.npu.synchronize(device)
            if not (
                torch.isfinite(tst).all().item()
                and torch.equal(ref.contiguous().view(torch.int16), tst.contiguous().view(torch.int16))
            ):
                mx = float((ref.float() - tst.float()).abs().max().item())
                diff_cnt = int((ref.contiguous().view(torch.int16) != tst.contiguous().view(torch.int16)).sum().item())
                return False, f"rows={rows} raw_int16_diffs={diff_cnt} max_abs={mx:.3e}"
        return True, f"rows={row_cases}_0.0_RAW_INT16_EXACT"
    except Exception as exc:
        return False, f"exc={type(exc).__name__}:{exc}"


def verify_n1_patchify_raw_bit_gate(
    fast_patchify_local_slice_fn: Any,
    device: torch.device,
    *,
    C: int = 16,
    grid_t: int = 7,
    grid_h: int = 6,
    grid_w: int = 8,
    pt: int = 1,
    ph: int = 2,
    pw: int = 2,
    seed: int = 2903,
) -> tuple[bool, str]:
    """Verify N1-D temporal-pre-sliced local patchify for 0.0 RAW-INT16 parity on BOTH ranks (incl. mid-frame split!)."""
    try:
        g = torch.Generator(device="cpu").manual_seed(seed)
        lat = torch.randn((1, C, grid_t * pt, grid_h * ph, grid_w * pw), generator=g, dtype=torch.float32, device="cpu").to(device)
        n_video = grid_t * grid_h * grid_w
        s_local = (n_video // 2) + 7
        ref_all = (
            lat.view(1, C, grid_t, pt, grid_h, ph, grid_w, pw)
            .permute(0, 2, 4, 6, 3, 5, 7, 1)
            .reshape(n_video, pt * ph * pw * C)
            .to(torch.bfloat16)
        )
        r0_ref = ref_all[:s_local].contiguous()
        r1_ref = ref_all[s_local:n_video].contiguous()

        r0_tst = fast_patchify_local_slice_fn(
            lat, grid_t=grid_t, grid_h=grid_h, grid_w=grid_w, pt=pt, ph=ph, pw=pw, C=C,
            start_patch=0, end_patch=s_local,
        ).contiguous()
        r1_tst = fast_patchify_local_slice_fn(
            lat, grid_t=grid_t, grid_h=grid_h, grid_w=grid_w, pt=pt, ph=ph, pw=pw, C=C,
            start_patch=s_local, end_patch=n_video,
        ).contiguous()

        ok0 = torch.equal(r0_ref.view(torch.int16), r0_tst.view(torch.int16))
        ok1 = torch.equal(r1_ref.view(torch.int16), r1_tst.view(torch.int16))
        if not (ok0 and ok1):
            return False, f"ok0={ok0} ok1={ok1}"
        return True, "R0+R1_0.0_RAW_INT16_EXACT"
    except Exception as exc:
        return False, f"exc={type(exc).__name__}:{exc}"
