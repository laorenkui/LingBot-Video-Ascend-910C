"""Lightweight startup hook for vLLM-Omni LingBot-Video Ascend 910C (A3) optimization.

Loaded automatically via PYTHONPATH when ``start.sh`` launches genuine ``vllm serve --omni``.
Chains any pre-existing container ``sitecustomize`` first, avoids importing PyTorch during
CLI parsing, upgrades ``LingBotVideoPipeline`` in-place the moment vLLM-Omni imports it
(via either direct module path or ``vllm_omni.diffusion.registry``), and ensures any
worker startup failure surfaces its exit code and diagnostic trace cleanly.
"""

from __future__ import annotations

import importlib.abc
import importlib.util
import logging
import multiprocessing
import os
import pathlib
import shutil
import signal
import sys
import time
import traceback
from typing import Any

_DEFAULT_PIPELINE_MODULE = "vllm_omni.diffusion.models.lingbot_video.pipeline_lingbot_video"
_REGISTRY_MODULE = "vllm_omni.diffusion.registry"
_EXECUTOR_MODULE = "vllm_omni.diffusion.executor.multiproc_executor"
_WORKER_MODULE = "vllm_omni.diffusion.worker.diffusion_worker"
_API_SERVER_MODULE = "vllm_omni.entrypoints.openai.api_server"
_VLLM_API_SERVER_MODULE = "vllm.entrypoints.openai.api_server"
_SERVING_VIDEO_MODULE = "vllm_omni.entrypoints.openai.serving_video"
_OMNI_STATS_MODULE = "vllm_omni.metrics.stats"
_OMNI_BASE_MODULE = "vllm_omni.entrypoints.omni_base"
_SHM_BROADCAST_MODULE = "vllm.distributed.device_communicators.shm_broadcast"
_THIS_DIR = pathlib.Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent

_PIPELINE_MODULES: set[str] = {_DEFAULT_PIPELINE_MODULE}


def _trace_path() -> str:
    return os.environ.get("LINGBOT_WORKER_TRACE_FILE", "/tmp/lingbot_worker_trace.log")


def _trace(msg: str) -> None:
    try:
        ts = time.strftime("%H:%M:%S")
        with open(_trace_path(), "a", encoding="utf-8") as f:
            f.write(f"[{ts} pid={os.getpid()}] {msg}\n")
    except Exception:
        pass


def _read_trace_tail(max_chars: int = 2800) -> str:
    try:
        path = _trace_path()
        if not os.path.isfile(path):
            return "<no worker trace file>"
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            data = f.read()
        return data[-max_chars:] if len(data) > max_chars else data
    except Exception as exc:
        return f"<failed to read worker trace: {exc}>"


def _chain_other_sitecustomize() -> None:
    """Execute any downstream sitecustomize.py on sys.path so container hooks stay intact."""
    for entry in list(sys.path):
        if not entry:
            continue
        try:
            cand = pathlib.Path(entry).resolve() / "sitecustomize.py"
        except Exception:
            continue
        if cand == (_THIS_DIR / "sitecustomize.py") or not cand.is_file():
            continue
        try:
            spec = importlib.util.spec_from_file_location("_upstream_sitecustomize", str(cand))
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
        except Exception:
            pass
        break


def _ensure_project_src_importable() -> None:
    if str(_PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(_PROJECT_ROOT))
    # Guard against a foreign top-level `src` package shadowing our project's `src/`
    existing_src = sys.modules.get("src")
    if existing_src is not None:
        src_file = getattr(existing_src, "__file__", "") or ""
        try:
            if not str(pathlib.Path(src_file).resolve()).startswith(str(_PROJECT_ROOT.resolve())):
                sys.modules.pop("src", None)
        except Exception:
            pass


def _apply_pipeline_patch(module: Any) -> None:
    _ensure_project_src_importable()
    from src.vllm_omni_lingbot_plugin import patch_lingbot_pipeline_module

    patched = patch_lingbot_pipeline_module(module)
    _trace(f"[sitecustomize] patched {getattr(module, '__name__', '?')} -> {patched}")


def _patch_registry_module(module: Any) -> None:
    """Discover LingBotVideoPipeline's exact module path and guard initialize_model."""
    diff_models = getattr(module, "_DIFFUSION_MODELS", None)
    if isinstance(diff_models, dict) and "LingBotVideoPipeline" in diff_models:
        entry = diff_models["LingBotVideoPipeline"]
        if isinstance(entry, tuple) and len(entry) >= 2:
            mod_folder, mod_relname = entry[0], entry[1]
            mod_name = mod_folder if mod_relname == "" else f"vllm_omni.diffusion.models.{mod_folder}.{mod_relname}"
            _PIPELINE_MODULES.add(mod_name)
            if mod_name in sys.modules:
                _apply_pipeline_patch(sys.modules[mod_name])

    orig_init_model = getattr(module, "initialize_model", None)
    if callable(orig_init_model) and not getattr(orig_init_model, "_lingbot_guarded", False):
        def _guarded_initialize_model(od_config: Any, *args: Any, **kwargs: Any) -> Any:
            cls_name = getattr(od_config, "model_class_name", None)
            if cls_name == "LingBotVideoPipeline":
                registry = getattr(module, "DiffusionModelRegistry", None)
                try_load = getattr(registry, "_try_load_model_cls", None)
                if callable(try_load):
                    model_cls = try_load(cls_name)
                    if model_cls is not None and not getattr(model_cls, "_ascend_a3_patched", False):
                        target_mod = sys.modules.get(getattr(model_cls, "__module__", ""))
                        if target_mod is not None:
                            _apply_pipeline_patch(target_mod)
            return orig_init_model(od_config, *args, **kwargs)

        _guarded_initialize_model._lingbot_guarded = True
        module.initialize_model = _guarded_initialize_model


def _patch_executor_module(module: Any) -> None:
    """Surface dead-worker exitcode and trace tail concisely on startup EOFError."""
    exec_cls = getattr(module, "MultiprocDiffusionExecutor", None)
    if exec_cls is None:
        return
    orig_launch = getattr(exec_cls, "_launch_workers", None)
    if not callable(orig_launch) or getattr(orig_launch, "_lingbot_diag_wrapped", False):
        return

    def _diag_launch_workers(self: Any, *args: Any, **kwargs: Any) -> Any:
        captured_errors: list[str] = []

        class _ErrCap(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                if record.levelno >= logging.ERROR:
                    try:
                        captured_errors.append(record.getMessage())
                    except Exception:
                        pass

        mod_logger = getattr(module, "logger", None)
        handler = _ErrCap() if isinstance(mod_logger, logging.Logger) else None
        if handler is not None and mod_logger is not None:
            mod_logger.addHandler(handler)
        try:
            return orig_launch(self, *args, **kwargs)
        except EOFError:
            # Give sibling workers a brief window to flush trace/exitcode
            time.sleep(0.5)
            codes: list[str] = []
            for p in multiprocessing.active_children():
                code = getattr(p, "exitcode", None)
                if isinstance(code, int) and code < 0:
                    try:
                        sig_name = signal.Signals(-code).name
                    except Exception:
                        sig_name = f"SIG{-code}"
                    codes.append(f"{getattr(p, 'name', 'worker')}={code}({sig_name})")
                else:
                    codes.append(f"{getattr(p, 'name', 'worker')}={code}")
            tail = _read_trace_tail(2800)
            err_lines = " | ".join(captured_errors[-6:]) if captured_errors else "none"
            summary = (
                f"[LINGBOT_WORKER_STARTUP_FAILED] executor_errors=[{err_lines}] active_children={codes}\n"
                f"--- worker_trace_tail ({_trace_path()}) ---\n{tail}"
            )
            sys.stderr.write("\n" + summary + "\n")
            sys.stderr.flush()
            raise RuntimeError(summary) from None
        finally:
            if handler is not None and mod_logger is not None:
                try:
                    mod_logger.removeHandler(handler)
                except Exception:
                    pass

    _diag_launch_workers._lingbot_diag_wrapped = True
    exec_cls._launch_workers = _diag_launch_workers


def _patch_worker_module(module: Any) -> None:
    """Record any unhandled WorkerProc.__init__ exception into the diagnostic trace file.

    IMPORTANT: Never replace ``WorkerProc.worker_main`` because multiprocessing ``spawn``
    pickles ``target=WorkerProc.worker_main`` by qualname. Wrapping ``WorkerProc.__init__``
    is 100% pickle-safe and captures every startup error (init_device, load_model, LoRA).
    """
    worker_proc = getattr(module, "WorkerProc", None)
    if worker_proc is None:
        return
    orig_init = getattr(worker_proc, "__init__", None)
    if not callable(orig_init) or getattr(orig_init, "_lingbot_trace_wrapped", False):
        return

    def _traced_worker_init(self: Any, *args: Any, **kwargs: Any) -> None:
        gpu_id = kwargs.get("gpu_id", args[1] if len(args) > 1 else "?")
        _trace(f"worker_init_start gpu_id={gpu_id}")
        try:
            orig_init(self, *args, **kwargs)
            _trace(f"worker_init_ok gpu_id={gpu_id}")
        except SystemExit as exc:
            _trace(f"worker_init_sysexit gpu_id={gpu_id} code={exc.code}")
            raise
        except BaseException as exc:
            tb = traceback.format_exc()
            _trace(f"WORKER_INIT_ERROR gpu_id={gpu_id} {type(exc).__name__}: {exc}\n{tb[-2200:]}")
            sys.stderr.write(f"[LINGBOT_WORKER_INIT_ERROR gpu_id={gpu_id}] {type(exc).__name__}: {exc}\n{tb}")
            sys.stderr.flush()
            raise

    _traced_worker_init._lingbot_trace_wrapped = True
    worker_proc.__init__ = _traced_worker_init

    # [P0_V28_MAINTHREAD_IDLE_RELEASE] Run idle NPU cache flush strictly on WorkerProc main thread
    # via shm_broadcast.MessageQueue.dequeue(timeout=delay_s, indefinite=True) — ZERO background threads!
    orig_recv = getattr(worker_proc, "recv_message", None)
    if callable(orig_recv) and not getattr(orig_recv, "_lingbot_idle_wrapped", False):
        def _idle_aware_recv(self: Any) -> Any:
            eng = None
            for _mname in ("src.distributed_tp2_engine", "distributed_tp2_engine"):
                _m = sys.modules.get(_mname)
                if _m is not None:
                    eng = getattr(_m, "_ACTIVE_ENGINE", None)
                    if eng is not None:
                        break
            if eng is not None and getattr(eng, "_idle_cache_pending", False):
                delay_s = float(getattr(eng, "idle_empty_cache_delay_s", 10.0) or 0.0)
                if delay_s > 0.0:
                    try:
                        return self.mq.dequeue(timeout=delay_s, indefinite=True)
                    except TimeoutError:
                        try:
                            eng._flush_idle_npu_cache_main_thread()
                        except Exception as _fexc:
                            _trace(f"mainthread_idle_flush_err {type(_fexc).__name__}: {_fexc}")
                        return orig_recv(self)
            return orig_recv(self)

        _idle_aware_recv._lingbot_idle_wrapped = True
        worker_proc.recv_message = _idle_aware_recv


def _patch_api_server_module(module: Any) -> None:
    """Ensure vLLM-Omni GET /health includes the competition-required `model` identifier on HTTP 200."""
    import inspect
    import json as _json

    model_id = os.environ.get("LINGBOT_SERVED_MODEL_NAME", "lingbot-video-moe-dmd-30b-a3b")

    def _enrich_health_resp(resp: Any) -> Any:
        try:
            if getattr(resp, "status_code", None) == 200 and hasattr(resp, "body"):
                raw_body = resp.body.decode("utf-8").strip() if isinstance(resp.body, (bytes, bytearray)) else str(resp.body).strip()
                if not raw_body:
                    from starlette.responses import JSONResponse as _JSONResponse

                    return _JSONResponse(content={"status": "healthy", "model": model_id}, status_code=200)
                payload = _json.loads(raw_body)
                if isinstance(payload, dict) and "model" not in payload:
                    payload["model"] = model_id
                    return type(resp)(content=payload, status_code=200)
        except Exception:
            pass
        return resp

    def _wrap_health_fn(orig_fn: Any) -> Any:
        if not callable(orig_fn) or getattr(orig_fn, "_lingbot_health_wrapped", False):
            return orig_fn
        params = list(inspect.signature(orig_fn).parameters.values())
        if len(params) == 0:
            async def _wrapped() -> Any:
                return _enrich_health_resp(await orig_fn())

            _wrapped.__annotations__ = {}
        else:
            try:
                from starlette.requests import Request as _StarletteRequest
            except Exception:
                _StarletteRequest = Any

            async def _wrapped(raw_request) -> Any:
                return _enrich_health_resp(await orig_fn(raw_request))

            _wrapped.__annotations__ = {"raw_request": _StarletteRequest}
        _wrapped.__name__ = getattr(orig_fn, "__name__", "health")
        _wrapped._lingbot_health_wrapped = True
        return _wrapped

    def _patch_routes_container(container: Any) -> int:
        return 0  # Handled by Pure ASGI _LingBotHealthJSONMiddleware (FastAPI 0.135+ safe)
        patched_n = 0
        for route in getattr(container, "routes", ()) or ():
            if getattr(route, "path", None) == "/health":
                ep = getattr(route, "endpoint", None)
                if callable(ep) and not getattr(ep, "_lingbot_health_wrapped", False):
                    wrapped_ep = _wrap_health_fn(ep)
                    route.endpoint = wrapped_ep
                    dependant = getattr(route, "dependant", None)
                    if dependant is not None and getattr(dependant, "call", None) is ep:
                        dependant.call = wrapped_ep
                    pass  # FastAPI 0.135+ safe: handled by _LingBotHealthJSONMiddleware
                    patched_n += 1
        return patched_n

    orig_health = getattr(module, "health", None)
    if callable(orig_health) and not getattr(orig_health, "_lingbot_health_wrapped", False):
        module.health = _wrap_health_fn(orig_health)

    n_patched = 0
    router = getattr(module, "router", None)
    if router is not None:
        n_patched += _patch_routes_container(router)
    app_obj = getattr(module, "app", None)
    if app_obj is not None:
        n_patched += _patch_routes_container(app_obj)

    class _LingBotHealthJSONMiddleware:
        """Pure ASGI middleware: zero-overhead pass-through for all routes except GET /health.

        Preserves non-200 status codes (e.g. 503 EngineDeadError) untouched, and guarantees
        HTTP 200 GET /health ALWAYS returns valid JSON with {"status": "healthy", "model": model_id}
        even when an upstream vLLM route returned an empty 0-byte body.
        """

        def __init__(self, app: Any) -> None:
            self.app = app

        async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
            if scope.get("type") != "http" or scope.get("path") != "/health" or scope.get("method", "GET") != "GET":
                await self.app(scope, receive, send)
                return

            start_msg: dict[str, Any] | None = None
            body_chunks: list[bytes] = []

            async def _capture_send(message: dict[str, Any]) -> None:
                nonlocal start_msg
                mtype = message.get("type")
                if mtype == "http.response.start":
                    start_msg = message
                elif mtype == "http.response.body":
                    chunk = message.get("body", b"")
                    if chunk:
                        body_chunks.append(bytes(chunk))
                    if not message.get("more_body", False):
                        if start_msg is None:
                            return
                        status = int(start_msg.get("status", 200))
                        raw_body = b"".join(body_chunks)
                        if status == 200:
                            try:
                                text = raw_body.decode("utf-8").strip()
                                if not text:
                                    payload: dict[str, Any] = {"status": "healthy", "model": model_id}
                                else:
                                    parsed = _json.loads(text)
                                    if isinstance(parsed, dict):
                                        parsed.setdefault("status", "healthy")
                                        parsed.setdefault("model", model_id)
                                        payload = parsed
                                    else:
                                        payload = {"status": "healthy", "model": model_id}
                            except Exception:
                                payload = {"status": "healthy", "model": model_id}
                            new_body = _json.dumps(payload, separators=(",", ":")).encode("utf-8")
                            hdrs = [
                                (k, v)
                                for (k, v) in (start_msg.get("headers") or [])
                                if k.lower() not in (b"content-length", b"content-type")
                            ]
                            hdrs.append((b"content-type", b"application/json"))
                            hdrs.append((b"content-length", str(len(new_body)).encode("ascii")))
                            await send({**start_msg, "headers": hdrs})
                            await send({"type": "http.response.body", "body": new_body, "more_body": False})
                        else:
                            await send(start_msg)
                            await send({"type": "http.response.body", "body": raw_body, "more_body": False})
                else:
                    await send(message)

            await self.app(scope, receive, _capture_send)

    def _attach_health_asgi_mw(built_app: Any) -> Any:
        _patch_routes_container(built_app)
        if not getattr(built_app, "_lingbot_health_asgi_attached", False) and hasattr(built_app, "add_middleware"):
            # Upstream vLLM build_app may have already cached middleware_stack (cf. vllm_omni api_server.py:442)
            if hasattr(built_app, "middleware_stack"):
                built_app.middleware_stack = None
            built_app.add_middleware(_LingBotHealthJSONMiddleware)
            built_app._lingbot_health_asgi_attached = True
        return built_app

    orig_build_app = getattr(module, "build_app", None)
    if callable(orig_build_app) and not getattr(orig_build_app, "_lingbot_health_app_wrapped", False):
        import functools as _ft

        @_ft.wraps(orig_build_app)
        def _wrapped_build_app(*args: Any, **kwargs: Any) -> Any:
            return _attach_health_asgi_mw(orig_build_app(*args, **kwargs))

        _wrapped_build_app._lingbot_health_app_wrapped = True
        module.build_app = _wrapped_build_app

    orig_build_openai = getattr(module, "build_openai_app", None)
    if callable(orig_build_openai) and not getattr(orig_build_openai, "_lingbot_health_openai_wrapped", False):
        import functools as _ft

        @_ft.wraps(orig_build_openai)
        def _wrapped_build_openai_app(*args: Any, **kwargs: Any) -> Any:
            return _attach_health_asgi_mw(orig_build_openai(*args, **kwargs))

        _wrapped_build_openai_app._lingbot_health_openai_wrapped = True
        module.build_openai_app = _wrapped_build_openai_app

    orig_remove = getattr(module, "remove_route_from_app", None)
    if callable(orig_remove) and not getattr(orig_remove, "_lingbot_health_rm_wrapped", False):
        import functools as _ft

        @_ft.wraps(orig_remove)
        def _wrapped_remove(app_arg: Any, path_arg: Any, methods_arg: Any = None, *args: Any, **kwargs: Any) -> Any:
            if path_arg == "/health" and hasattr(app_arg, "routes"):
                app_arg.routes[:] = [r for r in app_arg.routes if getattr(r, "path", None) != "/health"]
            return orig_remove(app_arg, path_arg, methods_arg, *args, **kwargs)

        _wrapped_remove._lingbot_health_rm_wrapped = True
        module.remove_route_from_app = _wrapped_remove

    if n_patched > 0 or callable(orig_health) or callable(orig_build_app) or callable(orig_build_openai):
        _trace(f"[sitecustomize] patched {getattr(module, '__name__', '?')} /health (routes={n_patched}, model={model_id})")

    # Optional millisecond-level /v1/videos/sync HTTP/IPC profiler (strict no-op unless LINGBOT_PROFILE_IPC=1)
    if os.environ.get("LINGBOT_PROFILE_IPC", "0") == "1":
        orig_sync = getattr(module, "create_video_sync", None)
        if callable(orig_sync) and not getattr(orig_sync, "_lingbot_ipc_wrapped", False):
            import functools as _ft

            @_ft.wraps(orig_sync)
            async def _profiled_create_video_sync(*args: Any, **kwargs: Any) -> Any:
                _ipc_events.clear()
                t_enter_ns = time.monotonic_ns()
                _ipc_events.append(("api_enter", t_enter_ns))
                t_enter = time.time()
                t0 = time.perf_counter()
                resp = await orig_sync(*args, **kwargs)
                t1 = time.perf_counter()
                t_exit_ns = time.monotonic_ns()
                _ipc_events.append(("api_exit", t_exit_ns))
                t_exit = time.time()
                ev_str = " ".join(
                    f"{k}={(ns - t_enter_ns) / 1e6:.1f}ms"
                    for k, ns in _ipc_events[-16:]
                )
                _trace(
                    f"[API_SYNC_PROF] enter={t_enter:.3f} exit={t_exit:.3f} "
                    f"api_ms={(t1 - t0) * 1000.0:.1f} x_inf={resp.headers.get('X-Inference-Time-S', '') if hasattr(resp, 'headers') else ''} | {ev_str}"
                )
                return resp

            _profiled_create_video_sync._lingbot_ipc_wrapped = True
            module.create_video_sync = _profiled_create_video_sync
            for route in getattr(router, "routes", ()) or ():
                if getattr(route, "path", None) == "/v1/videos/sync" and getattr(route, "endpoint", None) is orig_sync:
                    route.endpoint = _profiled_create_video_sync
                    dependant = getattr(route, "dependant", None)
                    if dependant is not None and getattr(dependant, "call", None) is orig_sync:
                        dependant.call = _profiled_create_video_sync
                    if hasattr(route, "app") and hasattr(route, "get_route_handler"):
                        try:
                            from starlette.routing import request_response

                            route.app = request_response(route.get_route_handler())
                        except Exception:
                            pass


_ipc_events: list[tuple[str, int]] = []


def _fast_count_mp4_video_frames(data: bytes | bytearray | memoryview) -> int | None:
    """Exact O(1) ISO-BMFF MP4 video sample count parser (moov/trak[vide]/mdia/minf/stbl/stsz).

    Avoids PyAV container demuxing (~280 ms per request on Kunpeng CPU) when vLLM-Omni
    computes response video metadata on pre-encoded MP4 bytes. Returns None on any
    unexpected layout so caller cleanly falls back to upstream count_mp4_frames.
    """
    import struct

    mv = memoryview(data)
    n = len(mv)

    def _iter_boxes_strict(start: int, end: int):
        """Yield (btype, payload_start, payload_end); returns False if any box boundary is malformed."""
        pos = start
        boxes = []
        while pos < end:
            if pos + 8 > end:
                return None
            sz, btype = struct.unpack_from(">I4s", mv, pos)
            hdr = 8
            if sz == 1:
                if pos + 16 > end:
                    return None
                sz = struct.unpack_from(">Q", mv, pos + 8)[0]
                hdr = 16
            elif sz == 0:
                sz = end - pos
            if sz < hdr or pos + sz > end:
                return None
            boxes.append((btype, pos + hdr, pos + sz))
            pos += sz
        return boxes

    top_boxes = _iter_boxes_strict(0, n)
    if not top_boxes:
        return None

    found_moov = False
    vide_count: int | None = None
    for btype, s0, e0 in top_boxes:
        if btype == b"moof":
            return None
        if btype != b"moov":
            continue
        if found_moov:
            return None
        found_moov = True
        moov_boxes = _iter_boxes_strict(s0, e0)
        if not moov_boxes:
            return None
        for ttype, ts, te in moov_boxes:
            if ttype == b"mvex":
                return None
            if ttype != b"trak":
                continue
            trak_boxes = _iter_boxes_strict(ts, te)
            if not trak_boxes:
                return None
            for mtype, ms, me in trak_boxes:
                if mtype != b"mdia":
                    continue
                mdia_boxes = _iter_boxes_strict(ms, me)
                if not mdia_boxes:
                    return None
                is_vide = False
                minf_rng = None
                for ctype, cs, ce in mdia_boxes:
                    if ctype == b"hdlr" and ce - cs >= 12 and bytes(mv[cs + 8 : cs + 12]) == b"vide":
                        is_vide = True
                    elif ctype == b"minf":
                        minf_rng = (cs, ce)
                if not is_vide or minf_rng is None:
                    continue
                if vide_count is not None:
                    return None
                minf_boxes = _iter_boxes_strict(*minf_rng)
                if not minf_boxes:
                    return None
                for stype, ss, se in minf_boxes:
                    if stype != b"stbl":
                        continue
                    stbl_boxes = _iter_boxes_strict(ss, se)
                    if not stbl_boxes:
                        return None
                    for xtype, xs, xe in stbl_boxes:
                        if xtype == b"stsz" and xe - xs >= 12:
                            ver_flags, sample_size, sample_count = struct.unpack_from(">III", mv, xs)
                            if ver_flags != 0 or sample_count == 0:
                                return None
                            if sample_size == 0 and xe - xs < 12 + 4 * sample_count:
                                return None
                            vide_count = int(sample_count)
    return vide_count


def _patch_serving_video_fast_mp4_count(module: Any) -> None:
    """Replace slow PyAV count_mp4_frames in serving_video with exact 0.05 ms ISO-BMFF stsz reader."""
    if os.environ.get("ENABLE_FAST_MP4_FRAME_COUNT", "1") != "1":
        return
    orig_cnt = getattr(module, "count_mp4_frames", None)
    if not callable(orig_cnt) or getattr(orig_cnt, "_lingbot_fast_mp4_cnt", False):
        return
    import functools as _ft

    @_ft.wraps(orig_cnt)
    def _fast_cnt(video_bytes: Any) -> Any:
        try:
            if isinstance(video_bytes, (bytes, bytearray, memoryview)):
                n_frames = _fast_count_mp4_video_frames(video_bytes)
                if n_frames is not None:
                    return n_frames
        except Exception:
            pass
        return orig_cnt(video_bytes)

    _fast_cnt._lingbot_fast_mp4_cnt = True
    module.count_mp4_frames = _fast_cnt
    _trace("[sitecustomize] patched serving_video.count_mp4_frames with exact ISO-BMFF stsz parser")


def _patch_aft_profile_module(fullname: str, module: Any) -> None:
    """Apply fast exact MP4 frame counter and optional AFT profiler (no-op unless LINGBOT_PROFILE_IPC=1)."""
    if fullname == _SERVING_VIDEO_MODULE:
        _patch_serving_video_fast_mp4_count(module)
    if os.environ.get("LINGBOT_PROFILE_IPC", "0") != "1":
        return
    import functools as _ft

    if fullname == _OMNI_STATS_MODULE:
        agg_cls = getattr(module, "OrchestratorAggregator", None)
        orig_log = getattr(agg_cls, "_log_omni_timing", None) if agg_cls is not None else None
        if callable(orig_log) and not getattr(orig_log, "_lingbot_aft_wrapped", False):
            @_ft.wraps(orig_log)
            def _wrapped_log_timing(self: Any, *args: Any, **kwargs: Any) -> Any:
                _ipc_events.append(("t957_in", time.monotonic_ns()))
                res = orig_log(self, *args, **kwargs)
                _ipc_events.append(("t957_out", time.monotonic_ns()))
                return res

            _wrapped_log_timing._lingbot_aft_wrapped = True
            agg_cls._log_omni_timing = _wrapped_log_timing

    elif fullname == _OMNI_BASE_MODULE:
        base_cls = getattr(module, "OmniBase", None)
        orig_clean = getattr(base_cls, "_log_summary_and_cleanup", None) if base_cls is not None else None
        if callable(orig_clean) and not getattr(orig_clean, "_lingbot_aft_wrapped", False):
            @_ft.wraps(orig_clean)
            def _wrapped_cleanup(self: Any, *args: Any, **kwargs: Any) -> Any:
                _ipc_events.append(("clean_in", time.monotonic_ns()))
                res = orig_clean(self, *args, **kwargs)
                _ipc_events.append(("clean_out", time.monotonic_ns()))
                return res

            _wrapped_cleanup._lingbot_aft_wrapped = True
            base_cls._log_summary_and_cleanup = _wrapped_cleanup

    elif fullname == _SERVING_VIDEO_MODULE:
        sv_cls = getattr(module, "OmniOpenAIServingVideo", None)
        if sv_cls is not None:
            for mname, tag in (
                ("_run_generation", "run_gen"),
                ("_run_and_extract", "extract"),
                ("generate_video_bytes", "gen_bytes"),
            ):
                orig_m = getattr(sv_cls, mname, None)
                if callable(orig_m) and not getattr(orig_m, "_lingbot_aft_wrapped", False):
                    @_ft.wraps(orig_m)
                    async def _wrapped_async(self: Any, *args: Any, _orig=orig_m, _tag=tag, **kwargs: Any) -> Any:
                        res = await _orig(self, *args, **kwargs)
                        _ipc_events.append((f"{_tag}_out", time.monotonic_ns()))
                        return res

                    _wrapped_async._lingbot_aft_wrapped = True
                    setattr(sv_cls, mname, _wrapped_async)

        orig_meta = getattr(module, "_video_metadata_from_artifacts", None)
        if callable(orig_meta) and not getattr(orig_meta, "_lingbot_aft_wrapped", False):
            @_ft.wraps(orig_meta)
            def _wrapped_meta(*args: Any, **kwargs: Any) -> Any:
                _ipc_events.append(("meta_in", time.monotonic_ns()))
                res = orig_meta(*args, **kwargs)
                _ipc_events.append(("meta_out", time.monotonic_ns()))
                return res

            _wrapped_meta._lingbot_aft_wrapped = True
            module._video_metadata_from_artifacts = _wrapped_meta

        orig_cnt = getattr(module, "count_mp4_frames", None)
        if callable(orig_cnt) and not getattr(orig_cnt, "_lingbot_aft_wrapped", False):
            @_ft.wraps(orig_cnt)
            def _wrapped_cnt(*args: Any, **kwargs: Any) -> Any:
                _ipc_events.append(("cnt_mp4_in", time.monotonic_ns()))
                res = orig_cnt(*args, **kwargs)
                _ipc_events.append(("cnt_mp4_out", time.monotonic_ns()))
                return res

            _wrapped_cnt._lingbot_aft_wrapped = True
            module.count_mp4_frames = _wrapped_cnt


def _patch_shm_broadcast_module(module: Any) -> None:
    """Adapt vLLM MessageQueue SHM ring size ONLY when container /dev/shm is smaller than 1 GiB.

    vLLM 0.34.0 raised MessageQueue defaults to 24 MiB x 10 = 240 MiB per queue (~720 MiB for
    TP=2 diffusion executor + 2 worker result queues), which fails immediately inside containers
    with default 64 MiB /dev/shm. On standard containers (>= 1 GiB /dev/shm), this hook is a
    complete no-op; on tight /dev/shm containers, it caps each queue to total_shm // 4 so all 3
    queues fit cleanly while keeping >= 8 MiB chunk size for inline pre-encoded MP4 IPC.
    """
    mq_cls = getattr(module, "MessageQueue", None)
    if mq_cls is None:
        return
    orig_init = getattr(mq_cls, "__init__", None)
    if not callable(orig_init) or getattr(orig_init, "_lingbot_shm_guarded", False):
        return

    import inspect

    sig = inspect.signature(orig_init)
    def_chunk_bytes = sig.parameters.get("max_chunk_bytes")
    def_chunks = sig.parameters.get("max_chunks")
    default_cb = int(def_chunk_bytes.default) if (def_chunk_bytes and isinstance(def_chunk_bytes.default, int)) else (24 * 1024 * 1024)
    default_nc = int(def_chunks.default) if (def_chunks and isinstance(def_chunks.default, int)) else 10

    def _adaptive_mq_init(self: Any, *args: Any, **kwargs: Any) -> None:
        try:
            if os.path.isdir("/dev/shm"):
                du = shutil.disk_usage("/dev/shm")
                total_shm = int(du.total)
                free_shm = int(du.free)
                bound = sig.bind_partial(self, *args, **kwargs)
                cur_cb = int(bound.arguments.get("max_chunk_bytes", default_cb))
                cur_nc = int(bound.arguments.get("max_chunks", default_nc))
                # Adapt when /dev/shm < 1 GiB or free space cannot safely hold 3 default rings
                if total_shm < (1024 * 1024 * 1024) or (cur_cb * cur_nc * 3 > min(total_shm, free_shm)):
                    n_reader = int(bound.arguments.get("n_reader", 1) or 1)
                    gpu_id = None
                    try:
                        fr = sys._getframe(1)
                        c_self = fr.f_locals.get("self")
                        if c_self is not None and hasattr(c_self, "gpu_id"):
                            gpu_id = getattr(c_self, "gpu_id", None)
                    except Exception:
                        gpu_id = None
                    # Asymmetric role budgets on tight /dev/shm (e.g., 64 MiB default container):
                    #   - broadcast_mq (n_reader>=2) & non-primary result_mq (gpu_id>0): KB metadata only -> 2x2 MiB
                    #   - primary Rank 0 result_mq (gpu_id==0): carries inline MP4 bytes -> up to 2x16 MiB
                    #     so <=16 MiB MP4 stays 100% in SHM (zero ZMQ XPUB overflow / 1s timeout hang!)
                    #   - Total on 64 MiB /dev/shm: 4 + 32 + 4 = 40 MiB (24 MiB spare headroom)
                    new_nc = 2
                    if n_reader >= 2:
                        role = "broadcast"
                        target_budget = min(4 * 1024 * 1024, max(2 * 1024 * 1024, free_shm // 4))
                    elif gpu_id == 0:
                        role = "result_r0"
                        max_safe = max(4 * 1024 * 1024, free_shm - 12 * 1024 * 1024)
                        target_budget = min(32 * 1024 * 1024, total_shm // 2, max_safe)
                    elif isinstance(gpu_id, int) and gpu_id > 0:
                        role = f"result_r{gpu_id}"
                        target_budget = min(4 * 1024 * 1024, max(2 * 1024 * 1024, free_shm // 4))
                    else:
                        role = "generic"
                        target_budget = min(total_shm // 4, max(2 * 1024 * 1024, free_shm // 2))
                    if cur_cb * cur_nc > target_budget and target_budget >= 2 * 1024 * 1024:
                        new_cb = max(1024 * 1024, min(cur_cb, (target_budget // new_nc) & ~4095))
                        bound.arguments["max_chunk_bytes"] = new_cb
                        bound.arguments["max_chunks"] = new_nc
                        _trace(
                            f"[sitecustomize] tight /dev/shm (total={total_shm // (1024 * 1024)} MiB, "
                            f"free={free_shm // (1024 * 1024)} MiB, role={role}): "
                            f"sized MessageQueue to {new_nc}x{new_cb // (1024 * 1024)} MiB"
                        )
                        orig_init(*bound.args, **bound.kwargs)
                        return
        except Exception:
            pass
        orig_init(self, *args, **kwargs)

    _adaptive_mq_init.__signature__ = sig
    _adaptive_mq_init._lingbot_shm_guarded = True
    mq_cls.__init__ = _adaptive_mq_init


def _apply_hook_for_module(fullname: str, module: Any) -> None:
    if fullname in _PIPELINE_MODULES:
        _apply_pipeline_patch(module)
    elif fullname == _REGISTRY_MODULE:
        _patch_registry_module(module)
    elif fullname == _EXECUTOR_MODULE:
        _patch_executor_module(module)
    elif fullname == _WORKER_MODULE:
        _patch_worker_module(module)
    elif fullname in (_API_SERVER_MODULE, _VLLM_API_SERVER_MODULE):
        _patch_api_server_module(module)
    elif fullname in (_SERVING_VIDEO_MODULE, _OMNI_STATS_MODULE, _OMNI_BASE_MODULE):
        _patch_aft_profile_module(fullname, module)
    elif fullname == _SHM_BROADCAST_MODULE:
        _patch_shm_broadcast_module(module)


class _PatchingLoader(importlib.abc.Loader):
    """Wraps the real module loader and applies our hook right after exec_module."""

    def __init__(self, fullname: str, wrapped_loader: Any) -> None:
        self._fullname = fullname
        self._wrapped = wrapped_loader

    def create_module(self, spec: Any) -> Any:
        create = getattr(self._wrapped, "create_module", None)
        return create(spec) if callable(create) else None

    def exec_module(self, module: Any) -> None:
        self._wrapped.exec_module(module)
        _apply_hook_for_module(self._fullname, module)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._wrapped, name)


class _LingBotOmniPatchFinder(importlib.abc.MetaPathFinder):
    """Intercepts only LingBotVideoPipeline, registry, executor, and worker imports."""

    def __init__(self) -> None:
        self._in_find = False

    def _is_target(self, fullname: str) -> bool:
        return (
            fullname in _PIPELINE_MODULES
            or fullname == _REGISTRY_MODULE
            or fullname == _EXECUTOR_MODULE
            or fullname == _WORKER_MODULE
            or fullname in (_API_SERVER_MODULE, _VLLM_API_SERVER_MODULE)
            or fullname in (_SERVING_VIDEO_MODULE, _OMNI_STATS_MODULE, _OMNI_BASE_MODULE)
            or fullname == _SHM_BROADCAST_MODULE
        )

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
        if self._in_find or not self._is_target(fullname):
            return None
        self._in_find = True
        try:
            for finder in list(sys.meta_path):
                if finder is self:
                    continue
                find_spec = getattr(finder, "find_spec", None)
                if not callable(find_spec):
                    continue
                spec = find_spec(fullname, path, target)
                if spec is not None and spec.loader is not None:
                    spec.loader = _PatchingLoader(fullname, spec.loader)
                    return spec
            return None
        finally:
            self._in_find = False


def _preregister_mindiesd_opp_path() -> None:
    """Prepend MindIE-SD vendor OPP dirs before torch_npu snapshots ASCEND_CUSTOM_OPP_PATH."""
    if os.environ.get("ENABLE_W8_LASER_ATTN", "1") != "1":
        return
    try:
        spec = importlib.util.find_spec("mindiesd")
        if spec is None or not getattr(spec, "origin", None):
            return
        vendors = pathlib.Path(spec.origin).parent / "ops" / "vendors"
        if not vendors.is_dir():
            return
        cur_raw = os.environ.get("ASCEND_CUSTOM_OPP_PATH", "")
        cur_parts = [p for p in cur_raw.split(":") if p]
        add = [
            str(vendors / sub)
            for sub in ("customize_transformer", "aie_ascendc", "customize")
            if (vendors / sub).is_dir() and str(vendors / sub) not in cur_parts
        ]
        if add:
            os.environ["ASCEND_CUSTOM_OPP_PATH"] = ":".join(add + cur_parts)
    except Exception:
        pass


def _install_hook() -> None:
    if os.environ.get("ENABLE_LINGBOT_ASCEND_PLUGIN", "1") != "1":
        return
    _preregister_mindiesd_opp_path()
    for name in list(_PIPELINE_MODULES) + [
        _REGISTRY_MODULE,
        _EXECUTOR_MODULE,
        _WORKER_MODULE,
        _API_SERVER_MODULE,
        _VLLM_API_SERVER_MODULE,
        _SERVING_VIDEO_MODULE,
        _OMNI_STATS_MODULE,
        _OMNI_BASE_MODULE,
        _SHM_BROADCAST_MODULE,
    ]:
        if name in sys.modules:
            _apply_hook_for_module(name, sys.modules[name])
    if not any(isinstance(f, _LingBotOmniPatchFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _LingBotOmniPatchFinder())


_chain_other_sitecustomize()
_install_hook()
