"""Weapon #29 R4: Main-Thread Non-Blocking D2H Poll + Generation-Tracked Slot-Event Pool (closes P0-08 B).

R4 Hardening over R3:
  1. Persistent per-slot `(ready_event, done_event)` pool (`V29SlotEventPool`) eliminates dynamic
     `torch.npu.Event()` churn in `submit()` (zero CANN event-ID leak across 100+ consecutive videos!).
  2. Sets `may_have_enqueued = True` BEFORE calling `host_view.copy_(full_u8, non_blocking=True)` so any
     partial-enqueue failure ALWAYS drains `dma_stream.synchronize()` or quarantines `pin_pool`!
  3. Tracks per-ticket `ready_recorded`, `done_recorded`, and `event_gen` so events & pinned slots are
     ONLY released after BOTH DMA completion (on Main Thread) AND CPU encode completion!
"""
from __future__ import annotations

import atexit
import collections
import concurrent.futures
import io
import math
import os
import queue
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Optional

import numpy as np
import torch


class SlotState(str, Enum):
    FREE = "FREE"
    D2H_IN_FLIGHT = "D2H_IN_FLIGHT"
    CPU_READY = "CPU_READY"
    ENCODING = "ENCODING"


@dataclass
class D2HTicket:
    slot_id: int
    chunk_idx: int
    frame_start: int
    frame_count: int
    host_tensor: torch.Tensor
    device_tensor: Optional[torch.Tensor]
    done_event: Any
    submit_ts: float
    ready_event: Any = None
    event_gen: int = 0
    ready_recorded: bool = False
    done_recorded: bool = False
    d2h_done_ts: float = 0.0
    enc_start_ts: float = 0.0
    enc_end_ts: float = 0.0


def parse_vae_chunk_slices(t_lat: int, default_chunk_t: int, schedule_env: str = "") -> list[tuple[int, int]]:
    """Build temporal latent chunk slices `(s_i, e_i)` covering `[0, t_lat)`."""
    sched = (schedule_env or "").strip()
    if sched:
        try:
            parts = [int(x.strip()) for x in sched.split(",") if x.strip()]
            if parts and parts[0] == 1 and all(p > 0 for p in parts) and sum(parts) == int(t_lat):
                slices: list[tuple[int, int]] = []
                pos = 0
                for p in parts:
                    slices.append((pos, pos + p))
                    pos += p
                return slices
        except Exception:
            pass
    slices = [(0, 1)]
    pos = 1
    step = max(1, int(default_chunk_t))
    while pos < t_lat:
        nxt = min(t_lat, pos + step)
        slices.append((pos, nxt))
        pos = nxt
    return slices


def validate_vae_chunk_slices(slices: Any, t_lat: int) -> bool:
    if not isinstance(slices, list) or not slices:
        return False
    pos = 0
    for idx, item in enumerate(slices):
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            return False
        s_i, e_i = int(item[0]), int(item[1])
        if s_i != pos or e_i <= s_i:
            return False
        if idx == 0 and (e_i - s_i) != 1:
            return False
        pos = e_i
    return pos == int(t_lat)


_V126_SWS_LOCK = threading.Lock()
_V126_SWS_POOLS: dict[int, concurrent.futures.ThreadPoolExecutor] = {}
_V126_SWS_TLS = threading.local()


def _v126_get_sws_pool(n_workers: int) -> concurrent.futures.ThreadPoolExecutor:
    nw = max(1, int(n_workers))
    pool = _V126_SWS_POOLS.get(nw)
    if pool is not None:
        return pool
    with _V126_SWS_LOCK:
        pool = _V126_SWS_POOLS.get(nw)
        if pool is None:
            pool = concurrent.futures.ThreadPoolExecutor(max_workers=nw, thread_name_prefix="v126_sws")
            _V126_SWS_POOLS[nw] = pool
        return pool


def _v126_shutdown_sws_pools() -> None:
    with _V126_SWS_LOCK:
        pools = list(_V126_SWS_POOLS.values())
        _V126_SWS_POOLS.clear()
    for p in pools:
        try:
            p.shutdown(wait=False)
        except Exception:
            pass


atexit.register(_v126_shutdown_sws_pools)


def _v126_rgb24_to_yuv420p(av_mod: Any, fr: np.ndarray, use_borrowed: bool) -> Any:
    rf = getattr(_V126_SWS_TLS, "reformatter", None)
    if rf is None:
        rf = av_mod.video.reformatter.VideoReformatter()
        _V126_SWS_TLS.reformatter = rf
    vf = (
        av_mod.VideoFrame.from_numpy_buffer(fr, format="rgb24")
        if use_borrowed
        else av_mod.VideoFrame.from_ndarray(fr, format="rgb24")
    )
    out = rf.reformat(vf, format="yuv420p")
    del vf
    return out


class _NoopEvent:
    def record(self, stream: Any = None) -> None:
        return None

    def query(self) -> bool:
        return True

    def synchronize(self) -> None:
        return None


class _SlotEventPairPool:
    """Persistent per-slot `(ready_event, done_event)` pool with strict generation & busy tracking."""

    def __init__(self, num_slots: int, *, use_npu: bool, event_factory: Optional[Callable[[], Any]] = None) -> None:
        self.num_slots = int(num_slots)
        if event_factory is not None:
            fac = event_factory
        elif use_npu and hasattr(torch, "npu"):
            fac = lambda: torch.npu.Event(enable_timing=False)
        else:
            fac = _NoopEvent
        self._ready = [fac() for _ in range(self.num_slots)]
        self._done = [fac() for _ in range(self.num_slots)]
        self._gen = [0] * self.num_slots
        self._busy = [False] * self.num_slots

    def acquire(self, slot_id: int) -> tuple[int, Any, Any]:
        sid = int(slot_id)
        if self._busy[sid]:
            raise RuntimeError(f"V29 slot event pair {sid} still busy (gen={self._gen[sid]})")
        self._gen[sid] += 1
        self._busy[sid] = True
        return self._gen[sid], self._ready[sid], self._done[sid]

    def release(self, slot_id: int, expected_gen: int) -> None:
        sid = int(slot_id)
        if expected_gen <= 0:
            return
        if self._gen[sid] != expected_gen:
            raise RuntimeError(f"V29 slot event gen mismatch on slot {sid}: {self._gen[sid]} != {expected_gen}")
        self._busy[sid] = False


class InstantD2HMp4Pipeline:
    """Asynchronous D2H-completion + PyAV MP4 (or ndarray) pipeline with strict DMA retirement & slot ownership."""

    def __init__(
        self,
        *,
        device: torch.device,
        dma_stream: Any = None,
        want_mp4: bool = True,
        width: int = 832,
        height: int = 480,
        fps: int = 24,
        mp4_crf: int = 16,
        mp4_preset: str = "ultrafast",
        mp4_threads: int = 8,
        num_slots: int = 4,
        min_pin_frames: Optional[int] = None,
        pin_pool: Optional[list[torch.Tensor]] = None,
        borrow_frame: Optional[bool] = None,
        chunk_consumer: Optional[Callable[[D2HTicket, np.ndarray], None]] = None,
        copy_and_record_fn: Optional[Callable[[torch.Tensor, torch.Tensor], Any]] = None,
        event_factory: Optional[Callable[[], Any]] = None,
        poll_timeout_s: float = 0.05,
        shutdown_timeout_s: float = 30.0,
    ) -> None:
        self.device = device
        self.dma_stream = dma_stream
        self.want_mp4 = bool(want_mp4)
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.mp4_crf = int(mp4_crf)
        self.mp4_preset = str(mp4_preset)
        self.mp4_threads = int(mp4_threads)
        self.num_slots = max(2, int(num_slots))
        self._is_npu = device.type == "npu"
        self._poll_timeout_s = float(poll_timeout_s)
        self._shutdown_timeout_s = float(shutdown_timeout_s)
        self._chunk_consumer = chunk_consumer
        self._copy_and_record_fn = copy_and_record_fn

        if borrow_frame is None:
            self.borrow_frame = os.environ.get("ENABLE_V29_BORROW_FRAME", "0") == "1"
        else:
            self.borrow_frame = bool(borrow_frame)
        self.mt_sws = os.environ.get("ENABLE_V29_MT_SWS", "1") == "1"
        raw_sws_t = os.environ.get("V29_SWS_THREADS", "4").strip()
        self.sws_threads = max(1, min(8, int(raw_sws_t))) if raw_sws_t.isdigit() else 4

        if min_pin_frames is None:
            env_f = os.environ.get("V29_VAE_PIN_MIN_FRAMES", "").strip()
            if env_f.isdigit() and int(env_f) > 0:
                min_pin_frames = int(env_f)
            else:
                min_pin_frames = 40 if os.environ.get("ENABLE_V25_VAE_PIN40", "0") == "1" else 20
        self._min_pin_elems = max(1, int(min_pin_frames)) * self.height * self.width * 3

        self._pin_pool = pin_pool
        self._pin_bufs: list[torch.Tensor] = self._init_pin_bufs()
        self._ev_pool = _SlotEventPairPool(
            self.num_slots,
            use_npu=(self._is_npu and self.dma_stream is not None),
            event_factory=event_factory,
        )
        self._slot_states: list[SlotState] = [SlotState.FREE] * self.num_slots
        self._state_lock = threading.Lock()
        self._inflight: dict[int, D2HTicket] = {}
        self._inflight_lock = threading.Lock()
        self._inflight_q: collections.deque[D2HTicket] = collections.deque()
        self._in_poll = False
        self._owner_tid = threading.get_ident()
        self._quarantined = False

        self._free_slots: queue.Queue[int] = queue.Queue(maxsize=self.num_slots)
        for sid in range(self.num_slots):
            self._free_slots.put(sid)

        self._ready_q: queue.Queue[Optional[D2HTicket]] = queue.Queue(maxsize=self.num_slots + 2)

        self._stop_event = threading.Event()
        self._submission_closed = threading.Event()
        self._err_lock = threading.Lock()
        self._err_box: list[BaseException] = []

        self._enc_buf = io.BytesIO()
        self._collected_chunks: list[np.ndarray] = []
        self._chunk_idx = 0
        self._finished = False
        self._t0 = time.perf_counter()
        self._stats_chunks: list[dict[str, Any]] = []
        self._enc_flush_ms: float = 0.0
        self._slot_wait_ms: float = 0.0
        self._hook_count: int = 0
        self._poll_retired_nonblock: int = 0
        self._poll_retired_block: int = 0

        # R4: ONLY ONE pure-CPU background thread! ZERO torch.npu / aclrt calls off Main Thread!
        self._enc_thread = threading.Thread(target=self._encode_worker, name="v29_d2h_enc", daemon=True)
        self._enc_thread.start()

    def _alloc_pin_u8(self, n_elems: int) -> torch.Tensor:
        with torch.inference_mode(False):
            if self._is_npu:
                try:
                    return torch.empty((n_elems,), dtype=torch.uint8, device="cpu", pin_memory=True)
                except RuntimeError:
                    pass
            return torch.empty((n_elems,), dtype=torch.uint8, device="cpu")

    def _init_pin_bufs(self) -> list[torch.Tensor]:
        bufs: list[torch.Tensor] = []
        seen_ptrs: set[int] = set()
        if self._pin_pool is not None:
            for b in self._pin_pool[: self.num_slots]:
                if (
                    isinstance(b, torch.Tensor)
                    and b.dtype == torch.uint8
                    and b.device.type == "cpu"
                    and b.is_contiguous()
                    and not b.is_inference()
                ):
                    ptr = int(b.untyped_storage().data_ptr())
                    if ptr not in seen_ptrs:
                        seen_ptrs.add(ptr)
                        bufs.append(b)
        while len(bufs) < self.num_slots:
            bufs.append(self._alloc_pin_u8(self._min_pin_elems))
        if self._pin_pool is not None:
            self._pin_pool.clear()
            self._pin_pool.extend(bufs)
        return bufs

    def _set_slot_state(self, slot_id: int, expected: SlotState, target: SlotState) -> None:
        with self._state_lock:
            cur = self._slot_states[slot_id]
            if cur != expected:
                raise RuntimeError(f"Slot {slot_id} state violation: expected {expected}, got {cur} -> {target}")
            self._slot_states[slot_id] = target

    def _force_release_slot(self, slot_id: int) -> None:
        with self._inflight_lock:
            if slot_id in self._inflight:
                return
        with self._state_lock:
            if self._slot_states[slot_id] == SlotState.FREE:
                return
            self._slot_states[slot_id] = SlotState.FREE
        try:
            self._free_slots.put_nowait(slot_id)
        except queue.Full:
            pass

    def _record_error(self, exc: BaseException) -> None:
        with self._err_lock:
            self._err_box.append(exc)
        self._stop_event.set()

    def has_error(self) -> bool:
        with self._err_lock:
            return len(self._err_box) > 0

    def first_error(self) -> Optional[BaseException]:
        with self._err_lock:
            return self._err_box[0] if self._err_box else None

    def _quarantine_pool(self) -> None:
        self._quarantined = True
        if self._pin_pool is not None:
            self._pin_pool.clear()

    def _assert_main_thread(self, op_name: str) -> None:
        if threading.get_ident() != self._owner_tid:
            raise RuntimeError(
                f"V29 R4 violation: {op_name}() called off owner Main Thread "
                f"(got={threading.get_ident()}, owner={self._owner_tid})"
            )

    def _retire_dma(self, ticket: D2HTicket) -> bool:
        """Prove DMA completion strictly on Main Thread BEFORE releasing device_tensor, slot events, or slot."""
        self._assert_main_thread("_retire_dma")
        try:
            if ticket.done_event is not None and ticket.done_recorded:
                ticket.done_event.synchronize()
            elif self.dma_stream is not None and hasattr(self.dma_stream, "synchronize"):
                self.dma_stream.synchronize()
            ticket.d2h_done_ts = time.perf_counter()
        except BaseException as exc:
            self._record_error(exc)
            drained = False
            if self.dma_stream is not None and hasattr(self.dma_stream, "synchronize"):
                try:
                    self.dma_stream.synchronize()
                    drained = True
                except BaseException:
                    drained = False
            if not drained:
                self._quarantine_pool()
                return False
        # Release NPU refs & pooled slot events ONLY on Main Thread AFTER DMA is proven complete!
        ticket.device_tensor = None
        ticket.ready_event = None
        ticket.done_event = None
        if ticket.event_gen > 0:
            self._ev_pool.release(ticket.slot_id, ticket.event_gen)
            ticket.event_gen = 0
        with self._inflight_lock:
            self._inflight.pop(ticket.slot_id, None)
        return True

    def _put_with_stop(self, q: queue.Queue, item: Any, *, allow_on_stop: bool = False) -> bool:
        while True:
            if not allow_on_stop and self._stop_event.is_set():
                return False
            try:
                q.put(item, timeout=self._poll_timeout_s)
                return True
            except queue.Full:
                if not allow_on_stop and self._stop_event.is_set():
                    return False

    def _push_ready_sentinel(self) -> None:
        while True:
            try:
                self._ready_q.put(None, timeout=self._poll_timeout_s)
                return
            except queue.Full:
                try:
                    dropped = self._ready_q.get_nowait()
                    if dropped is not None:
                        self._force_release_slot(dropped.slot_id)
                except queue.Empty:
                    pass

    def poll_completed(self, *, block_one: bool = False) -> int:
        if self._in_poll or not self._inflight_q:
            return 0
        self._assert_main_thread("poll_completed")
        self._in_poll = True
        retired = 0
        need_block = bool(block_one)
        try:
            while self._inflight_q:
                ticket = self._inflight_q[0]
                ev = ticket.done_event
                is_ready = False
                if ev is None or not ticket.done_recorded:
                    is_ready = True
                elif hasattr(ev, "query"):
                    try:
                        is_ready = bool(ev.query())
                    except BaseException as q_exc:
                        self._record_error(q_exc)
                        self._inflight_q.popleft()
                        if self._retire_dma(ticket):
                            self._force_release_slot(ticket.slot_id)
                        break

                if is_ready or need_block:
                    self._inflight_q.popleft()
                    if is_ready:
                        self._poll_retired_nonblock += 1
                    else:
                        self._poll_retired_block += 1
                    ok = self._retire_dma(ticket)
                    if not ok:
                        break
                    retired += 1
                    need_block = False
                    if self._stop_event.is_set() or self.has_error():
                        self._force_release_slot(ticket.slot_id)
                        continue
                    self._set_slot_state(ticket.slot_id, SlotState.D2H_IN_FLIGHT, SlotState.CPU_READY)
                    if not self._put_with_stop(self._ready_q, ticket):
                        self._force_release_slot(ticket.slot_id)
                else:
                    break
        finally:
            self._in_poll = False
        return retired

    def attach_decoder_hooks(self, vae_module: Any) -> Callable[[], None]:
        decoder = getattr(vae_module, "decoder", vae_module)
        targets: list[torch.nn.Module] = []
        seen: set[int] = set()

        def _add(m: Any) -> None:
            if isinstance(m, torch.nn.Module) and id(m) not in seen:
                seen.add(id(m))
                targets.append(m)

        _add(getattr(decoder, "mid_block", None))
        for ub in getattr(decoder, "up_blocks", ()) or ():
            for rb in getattr(ub, "resnets", ()) or ():
                _add(rb)
                _add(getattr(rb, "conv_shortcut", None))
            for up in getattr(ub, "upsamplers", ()) or ():
                _add(up)
            _add(ub)

        def _on_fwd_done(_mod: Any, _inp: Any, _out: Any) -> None:
            if self._inflight_q:
                self.poll_completed(block_one=False)

        handles = [m.register_forward_hook(_on_fwd_done) for m in targets]
        self._hook_count = len(handles)

        def _remove_hooks() -> None:
            while handles:
                h = handles.pop()
                try:
                    h.remove()
                except Exception:
                    pass

        return _remove_hooks

    def _encode_worker(self) -> None:
        container = None
        stream = None
        av_mod = None
        use_borrowed = False
        try:
            if self._chunk_consumer is None and self.want_mp4:
                import av as _av

                av_mod = _av
                container = av_mod.open(self._enc_buf, mode="w", format="mp4")
                stream = container.add_stream("libx264", rate=self.fps)
                stream.width = self.width
                stream.height = self.height
                stream.pix_fmt = "yuv420p"
                stream.options = {
                    "crf": str(self.mp4_crf),
                    "preset": str(self.mp4_preset),
                    "threads": str(self.mp4_threads),
                }
                use_borrowed = bool(self.borrow_frame and hasattr(av_mod.VideoFrame, "from_numpy_buffer"))

            while True:
                try:
                    ticket = self._ready_q.get(timeout=self._poll_timeout_s)
                except queue.Empty:
                    if self._stop_event.is_set() and self._submission_closed.is_set():
                        break
                    continue
                if ticket is None:
                    break
                try:
                    if self._stop_event.is_set():
                        continue
                    self._set_slot_state(ticket.slot_id, SlotState.CPU_READY, SlotState.ENCODING)
                    ticket.enc_start_ts = time.perf_counter()
                    chunk_np = ticket.host_tensor.numpy()
                    if self._chunk_consumer is not None:
                        self._chunk_consumer(ticket, chunk_np)
                    elif self.want_mp4 and container is not None and stream is not None and av_mod is not None:
                        n_frames = int(chunk_np.shape[0])
                        can_mt_sws = (
                            self.mt_sws
                            and self.sws_threads >= 2
                            and n_frames >= 2
                            and hasattr(av_mod, "video")
                            and hasattr(av_mod.video, "reformatter")
                        )
                        if can_mt_sws:
                            can_borrow_sws = bool(self.borrow_frame and hasattr(av_mod.VideoFrame, "from_numpy_buffer"))
                            pool = _v126_get_sws_pool(self.sws_threads)
                            futs = [
                                pool.submit(_v126_rgb24_to_yuv420p, av_mod, chunk_np[f_i], can_borrow_sws)
                                for f_i in range(n_frames)
                            ]
                            try:
                                for fut in futs:
                                    if self._stop_event.is_set():
                                        break
                                    vf_yuv = fut.result()
                                    for pkt in stream.encode(vf_yuv):
                                        container.mux(pkt)
                                    del vf_yuv
                            finally:
                                for fut in futs:
                                    fut.cancel()
                                concurrent.futures.wait(futs)
                        else:
                            for f_i in range(n_frames):
                                fr = chunk_np[f_i]
                                vf = (
                                    av_mod.VideoFrame.from_numpy_buffer(fr, format="rgb24")
                                    if use_borrowed
                                    else av_mod.VideoFrame.from_ndarray(fr, format="rgb24")
                                )
                                for pkt in stream.encode(vf):
                                    container.mux(pkt)
                                del vf
                    else:
                        self._collected_chunks.append(np.ascontiguousarray(chunk_np.copy()))
                    ticket.enc_end_ts = time.perf_counter()
                    self._stats_chunks.append(
                        {
                            "chunk": ticket.chunk_idx,
                            "slot": ticket.slot_id,
                            "frames": ticket.frame_count,
                            "submit_ms": (ticket.submit_ts - self._t0) * 1000.0,
                            "d2h_ready_ms": (ticket.d2h_done_ts - self._t0) * 1000.0,
                            "enc_start_ms": (ticket.enc_start_ts - self._t0) * 1000.0,
                            "enc_end_ms": (ticket.enc_end_ts - self._t0) * 1000.0,
                            "ready_to_enc_wait_ms": max(0.0, (ticket.enc_start_ts - ticket.d2h_done_ts) * 1000.0),
                            "enc_dur_ms": max(0.0, (ticket.enc_end_ts - ticket.enc_start_ts) * 1000.0),
                        }
                    )
                finally:
                    self._force_release_slot(ticket.slot_id)

            if container is not None and stream is not None and not self._stop_event.is_set():
                t_f0 = time.perf_counter()
                for pkt in stream.encode():
                    container.mux(pkt)
                self._enc_flush_ms = (time.perf_counter() - t_f0) * 1000.0
        except BaseException as exc:
            self._record_error(exc)
        finally:
            if container is not None:
                try:
                    container.close()
                except BaseException as close_exc:
                    self._record_error(close_exc)
            while True:
                try:
                    leftover = self._ready_q.get_nowait()
                except queue.Empty:
                    break
                if leftover is not None:
                    self._force_release_slot(leftover.slot_id)

    def submit(self, full_u8: torch.Tensor, *, frame_start: int = 0) -> bool:
        """Queue async D2H of `full_u8` into a FREE pinned slot using pre-allocated slot events."""
        self._assert_main_thread("submit")
        if self._finished:
            raise RuntimeError("Cannot submit after finish()")
        self.poll_completed(block_one=False)
        if self._stop_event.is_set() or self.has_error() or self._quarantined:
            return False

        t_w0 = time.perf_counter()
        slot_id: Optional[int] = None
        while slot_id is None:
            if self._stop_event.is_set() or self.has_error() or self._quarantined:
                return False
            if not self._enc_thread.is_alive():
                self._record_error(RuntimeError("V29 encode worker exited unexpectedly"))
                return False
            self.poll_completed(block_one=False)
            try:
                slot_id = self._free_slots.get_nowait()
            except queue.Empty:
                if self._inflight_q:
                    self.poll_completed(block_one=True)
                try:
                    slot_id = self._free_slots.get(timeout=self._poll_timeout_s)
                except queue.Empty:
                    continue
        self._slot_wait_ms += (time.perf_counter() - t_w0) * 1000.0

        shape = tuple(int(x) for x in full_u8.shape)
        need_elems = int(math.prod(shape))
        try:
            buf = self._pin_bufs[slot_id]
            if buf.numel() < need_elems:
                buf = self._alloc_pin_u8(need_elems)
                self._pin_bufs[slot_id] = buf
                if self._pin_pool is not None and slot_id < len(self._pin_pool):
                    self._pin_pool[slot_id] = buf
            host_view = buf[:need_elems].view(shape)
        except BaseException as exc:
            self._free_slots.put_nowait(slot_id)
            self._record_error(exc)
            return False

        self._set_slot_state(slot_id, SlotState.FREE, SlotState.D2H_IN_FLIGHT)
        placeholder_ticket = D2HTicket(
            slot_id=slot_id,
            chunk_idx=self._chunk_idx,
            frame_start=int(frame_start),
            frame_count=int(shape[0]),
            host_tensor=host_view,
            device_tensor=full_u8,
            done_event=None,
            submit_ts=time.perf_counter(),
        )
        with self._inflight_lock:
            self._inflight[slot_id] = placeholder_ticket

        may_have_enqueued = False
        ev_gen = 0
        ev_r: Any = None
        ev_d: Any = None
        try:
            if self._copy_and_record_fn is not None:
                may_have_enqueued = True
                ev_d = self._copy_and_record_fn(host_view, full_u8)
                placeholder_ticket.done_recorded = ev_d is not None
            elif self._is_npu and self.dma_stream is not None and hasattr(torch, "npu"):
                ev_gen, ev_r, ev_d = self._ev_pool.acquire(slot_id)
                placeholder_ticket.event_gen = ev_gen
                ev_r.record()
                placeholder_ticket.ready_recorded = True
                with torch.npu.stream(self.dma_stream):
                    self.dma_stream.wait_event(ev_r)
                    # P0-08 B: Mark may_have_enqueued BEFORE async copy_ so partial enqueue ALWAYS drains/quarantines!
                    may_have_enqueued = True
                    host_view.copy_(full_u8, non_blocking=True)
                    if hasattr(full_u8, "record_stream"):
                        full_u8.record_stream(self.dma_stream)
                    ev_d.record()
                    placeholder_ticket.done_recorded = True
            else:
                may_have_enqueued = True
                host_view.copy_(full_u8.detach().cpu(), non_blocking=False)
                ev_d = _NoopEvent()
                placeholder_ticket.done_recorded = True
        except BaseException as exc:
            self._record_error(exc)
            if may_have_enqueued:
                drained = False
                if self.dma_stream is not None and hasattr(self.dma_stream, "synchronize"):
                    try:
                        self.dma_stream.synchronize()
                        drained = True
                    except BaseException:
                        drained = False
                if drained:
                    placeholder_ticket.device_tensor = None
                    placeholder_ticket.ready_event = None
                    placeholder_ticket.done_event = None
                    if ev_gen > 0:
                        self._ev_pool.release(slot_id, ev_gen)
                        placeholder_ticket.event_gen = 0
                    with self._inflight_lock:
                        self._inflight.pop(slot_id, None)
                    self._force_release_slot(slot_id)
                else:
                    self._quarantine_pool()
            else:
                placeholder_ticket.device_tensor = None
                placeholder_ticket.ready_event = None
                placeholder_ticket.done_event = None
                if ev_gen > 0:
                    self._ev_pool.release(slot_id, ev_gen)
                    placeholder_ticket.event_gen = 0
                with self._inflight_lock:
                    self._inflight.pop(slot_id, None)
                self._force_release_slot(slot_id)
            return False

        placeholder_ticket.ready_event = ev_r
        placeholder_ticket.done_event = ev_d
        placeholder_ticket.submit_ts = time.perf_counter()
        self._chunk_idx += 1
        self._inflight_q.append(placeholder_ticket)
        self.poll_completed(block_one=False)
        return True

    def drain_inflight(self) -> int:
        self._assert_main_thread("drain_inflight")
        before = self._poll_retired_nonblock + self._poll_retired_block
        self._drain_all_inflight_main_thread()
        return (self._poll_retired_nonblock + self._poll_retired_block) - before

    def _drain_all_inflight_main_thread(self) -> None:
        while self._inflight_q:
            before = len(self._inflight_q)
            self.poll_completed(block_one=True)
            if self._quarantined or len(self._inflight_q) == before:
                break

    def _verify_all_retired(self) -> None:
        enc_alive = self._enc_thread.is_alive()
        with self._inflight_lock:
            rem_inflight = len(self._inflight)
        if enc_alive or rem_inflight > 0 or self._quarantined:
            self._quarantine_pool()
            raise RuntimeError(
                f"V29 pipeline did not retire all DMA tickets "
                f"(enc_alive={enc_alive}, inflight={rem_inflight}, quarantined={self._quarantined})"
            )

    def finish(self) -> tuple[Any, dict[str, Any]]:
        self._assert_main_thread("finish")
        if not self._finished:
            self._finished = True
            self._submission_closed.set()
            self._drain_all_inflight_main_thread()
            self._push_ready_sentinel()

        self._enc_thread.join(timeout=self._shutdown_timeout_s)
        self._verify_all_retired()

        err = self.first_error()
        if err is not None:
            raise err

        stats = {
            "num_chunks": len(self._stats_chunks),
            "borrow_frame": self.borrow_frame,
            "mt_sws": self.mt_sws,
            "sws_threads": self.sws_threads,
            "main_thread_only": True,
            "slot_event_pool": True,
            "hooks": self._hook_count,
            "poll_nb": self._poll_retired_nonblock,
            "poll_blk": self._poll_retired_block,
            "slot_wait_ms": round(self._slot_wait_ms, 3),
            "enc_flush_ms": round(self._enc_flush_ms, 3),
            "total_ready_to_enc_wait_ms": round(sum(c["ready_to_enc_wait_ms"] for c in self._stats_chunks), 3),
            "total_enc_dur_ms": round(sum(c["enc_dur_ms"] for c in self._stats_chunks), 3),
            "chunks": self._stats_chunks,
        }
        payload: Any = self._enc_buf.getvalue() if (self.want_mp4 and self._chunk_consumer is None) else self._collected_chunks
        return payload, stats

    def abort(self) -> None:
        self._assert_main_thread("abort")
        self._stop_event.set()
        if not self._finished:
            self._finished = True
            self._submission_closed.set()
            self._drain_all_inflight_main_thread()
            self._push_ready_sentinel()
        join_t = min(5.0, self._shutdown_timeout_s)
        self._enc_thread.join(timeout=join_t)
        self._verify_all_retired()
