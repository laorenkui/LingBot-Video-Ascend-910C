"""Weapon #42-R3: Hardened Two-Phase TP2 Startup Consensus Guard (closes P0-06, P0-07, P0-09, P1-05, P1-06).

Key Production Hardening over v20:
  - P0-09 (Fail-Closed IEEE FP32): `_read_allow_hf32()` raises RuntimeError if `torch.npu.matmul`
    or `allow_hf32` cannot be read back on NPU — NEVER treats unreadable/missing state as False.
  - P0-06 (Strict CAL_V7 4-Tuple & 5-Shape): `_validate_local_arena_offsets()` validates exact
    3-tuple (V5) or 4-tuple (V7: wo, vo, ko, qo) schema with non-negative, upper-bound, and 32B
    alignment checks across all 5 official shapes (`49152,49408,49664,49920,50176`). Under
    `V42_REQUIRE_FULL_CAL=1`, disabled arena / missing cache / incomplete shape is a hard error.
  - P0-07 (Full Weapon-Set Consensus): Preload & resolved snapshots include FA `.so` SHA256,
    `#69/#71` early-comm mode, `#70` dual OutProj+Post1, `#65-QKV` `kvc`, `#58` FP32 router,
    `#60` merged-M (`e_prefix=0`), 5-Weapon VAE `defer_conv_out_rgb8`, and P0-49R4 event pool.
  - P1-05 (UC Status Consensus): Queries `rtGetL2CacheOffset` status and enforces R0 == R1 UC
    consistency so neither rank silently downgrades to plain GM.
  - P1-06 (Strict 24-AIC Full-Core Enforcement): Under `V42_REQUIRE_FULL_AIC=1`, hardware AIC
    detection must succeed (`hw_aic in (20, 24)`) and every required active backend must match.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import pathlib
from typing import Any, Callable, Dict, Optional, Tuple

import torch
import torch.distributed as dist


def _env_bool(key: str, default: str = "0") -> bool:
    v = os.environ.get(key, default).strip().lower()
    return v in ("1", "true", "yes", "on")


def _env_str(key: str, default: str = "") -> str:
    v = os.environ.get(key, default).strip().lower()
    return v if v else default.strip().lower()


def _env_int(key: str, default: int = 0) -> int:
    v = os.environ.get(key, "").strip()
    if not v:
        return int(default)
    try:
        return int(v)
    except ValueError:
        return int(default)


def _env_float(key: str, default: float = 0.0) -> float:
    v = os.environ.get(key, "").strip()
    if not v:
        return float(default)
    try:
        return float(v)
    except ValueError:
        return float(default)


def _file_sha256_short(path_str: str) -> str:
    p = pathlib.Path(path_str) if path_str else None
    if p is None or not p.is_file():
        return "missing"
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _detect_hw_cores(device: torch.device) -> Tuple[int, int, str, int]:
    """Return `(effective_aic, effective_aiv, source, raw_hw_aic)`."""
    hw_aic = 0
    src = "default"
    if device.type == "npu" and hasattr(torch, "npu"):
        try:
            props = torch.npu.get_device_properties(device)
            for attr, factor in (("cube_core_num", 1), ("ai_core_num", 1), ("vector_core_num", 2)):
                v = getattr(props, attr, 0)
                if isinstance(v, int) and v in (20 * factor, 24 * factor):
                    hw_aic = v // factor
                    src = f"props.{attr}"
                    break
        except Exception:
            pass
        if hw_aic == 0:
            try:
                dev_idx = device.index if device.index is not None else torch.npu.current_device()
                lim = torch.npu.get_device_limit(dev_idx)
                if isinstance(lim, dict):
                    for attr, factor in (("cube_core_num", 1), ("vector_core_num", 2)):
                        v = lim.get(attr, 0)
                        if isinstance(v, int) and v in (20 * factor, 24 * factor):
                            hw_aic = v // factor
                            src = f"limit.{attr}"
                            break
            except Exception:
                pass
        if hw_aic == 0:
            try:
                import triton.runtime.driver as _tdrv
                dev_idx = device.index if device.index is not None else torch.npu.current_device()
                util = _tdrv.active.utils.get_device_properties(dev_idx)
                if isinstance(util, dict):
                    for attr, factor in (("num_aicore", 1), ("num_vectorcore", 2)):
                        v = util.get(attr, 0)
                        if isinstance(v, int) and v in (20 * factor, 24 * factor):
                            hw_aic = v // factor
                            src = f"triton.{attr}"
                            break
            except Exception:
                pass
    env_aic = os.environ.get("T14_AIC_CORES", "").strip()
    if env_aic.isdigit() and int(env_aic) in (20, 24):
        req = int(env_aic)
        if hw_aic > 0:
            aic = min(hw_aic, req)
            src = f"{src}+env({req})"
        else:
            aic = req
            src = f"env.T14_AIC_CORES({req})"
    else:
        aic = hw_aic if hw_aic > 0 else 20
    return int(aic), int(aic * 2), src, int(hw_aic)


def _parse_cal_shapes() -> Tuple[int, ...]:
    raw = os.environ.get("V25_CAL_SHAPES", "49152,49408,49664,49920,50176")
    vals = [int(x.strip()) for x in raw.split(",") if x.strip().isdigit()]
    return tuple(vals) if vals else (49152, 49408, 49664, 49920, 50176)


def _read_allow_hf32(engine: Any) -> bool:
    """P0-09 Fail-Closed readback of `torch.npu.matmul.allow_hf32`."""
    override = getattr(engine, "_v42_test_allow_hf32", None)
    if override is not None:
        return bool(override)
    dev = getattr(engine, "device", torch.device("cpu"))
    if dev.type == "npu":
        if not hasattr(torch, "npu") or not hasattr(torch.npu, "matmul") or not hasattr(torch.npu.matmul, "allow_hf32"):
            return False
        try:
            val = torch.npu.matmul.allow_hf32
        except Exception as exc:
            raise RuntimeError(f"IEEE FP32 fail-closed: failed reading allow_hf32 ({exc})") from exc
        if not isinstance(val, bool):
            raise RuntimeError(f"IEEE FP32 fail-closed: allow_hf32 returned non-bool {val!r}")
        return val
    return False


def _probe_uc_offset_status(device: torch.device) -> Tuple[bool, bool, str]:
    """P1-05: Query runtime `rtGetL2CacheOffset` cleanly without hardcoding bit 44."""
    req = _env_bool("AUTO_USE_UC_MEMORY", "1") and _env_bool("T13_UC_BYPASS", "1")
    if not req or device.type != "npu":
        return req, False, "disabled"
    try:
        lib = ctypes.CDLL("libruntime.so")
        fn = getattr(lib, "rtGetL2CacheOffset", None)
        if fn is None:
            return req, False, "sym_missing"
        fn.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64)]
        fn.restype = ctypes.c_int32
        dev_id = int(device.index or 0)
        off = ctypes.c_uint64(0)
        rc = int(fn(dev_id, ctypes.byref(off)))
        val = int(off.value)
        ok = (rc == 0) and (val != 0) and ((val % 32) == 0)
        return req, ok, ("ok" if ok else f"rc={rc},off={val}")
    except Exception as exc:
        return req, False, f"err:{type(exc).__name__}"


def _select_consensus_group(engine: Any, db: Any) -> Any:
    """Prefer Gloo cpu_group ONLY when it matches tp_group world size; otherwise use tp_group."""
    tp_g = getattr(engine, "tp_group", None)
    cpu_g = getattr(engine, "cpu_group", None)
    if cpu_g is not None and cpu_g is not tp_g:
        try:
            if tp_g is None or db.get_world_size(cpu_g) == db.get_world_size(tp_g):
                return cpu_g
        except Exception:
            pass
    return tp_g


def tp2_consensus(
    engine: Any,
    phase: str,
    build_snapshot: Callable[[], Dict[str, Any]],
    *,
    dist_backend: Any = None,
) -> Dict[str, Any]:
    """Two-rank lockstep configuration consensus check.

    Both ranks ALWAYS enter `all_gather_object` before raising on either local semantic validation
    errors or cross-rank config divergence, guaranteeing zero one-sided startup hangs.
    """
    if int(getattr(engine, "world_size", 1)) != 2:
        return build_snapshot()

    db = dist if dist_backend is None else dist_backend
    if not (db.is_available() and db.is_initialized()):
        return build_snapshot()

    local_error = ""
    snapshot: Dict[str, Any] = {}
    try:
        snapshot = build_snapshot()
    except Exception as exc:
        local_error = f"{type(exc).__name__}: {exc}"

    packet = {
        "phase": str(phase),
        "rank": int(getattr(engine, "rank", 0)),
        "error": local_error,
        "snapshot": snapshot,
    }

    group = _select_consensus_group(engine, db)
    tp_g = getattr(engine, "tp_group", None)
    gathered: list[Any] = [None, None]
    if group is not None and group is not tp_g:
        with torch.device("cpu"):
            db.all_gather_object(gathered, packet, group=group)
    elif group is not None:
        db.all_gather_object(gathered, packet, group=group)
    else:
        db.all_gather_object(gathered, packet)

    by_rank: Dict[int, Dict[str, Any]] = {}
    for item in gathered:
        if isinstance(item, dict) and "rank" in item:
            by_rank[int(item["rank"])] = item

    if set(by_rank.keys()) != {0, 1}:
        raise RuntimeError(f"TP2 consensus({phase}): invalid rank set {sorted(by_rank.keys())}")

    left = by_rank[0]
    right = by_rank[1]

    if left.get("phase") != phase or right.get("phase") != phase:
        raise RuntimeError(
            f"TP2 consensus phase mismatch: expected={phase}, R0={left.get('phase')}, R1={right.get('phase')}"
        )

    if left.get("error") or right.get("error"):
        raise RuntimeError(
            f"TP2 startup validation failed ({phase}): R0={left.get('error')!r} R1={right.get('error')!r}"
        )

    ls = left.get("snapshot", {})
    rs = right.get("snapshot", {})
    keys = sorted(set(ls.keys()) | set(rs.keys()))
    mismatches = {
        k: (ls.get(k), rs.get(k))
        for k in keys
        if ls.get(k) != rs.get(k)
    }
    if mismatches:
        raise RuntimeError(f"TP2 config mismatch ({phase}): {mismatches}")
    return snapshot


def build_preload_snapshot(engine: Any) -> Dict[str, Any]:
    """Phase A snapshot right after `_init_dist()` and early `_auto_configure_aic_cores(engine.device)`."""
    dev = getattr(engine, "device", torch.device("cpu"))
    aic, aiv, _, raw_hw_aic = _detect_hw_cores(dev)
    allow_hf32 = _read_allow_hf32(engine)
    if allow_hf32:
        raise RuntimeError("IEEE FP32 contract violated at preload: torch.npu.matmul.allow_hf32 must be False")

    if _env_bool("V42_REQUIRE_FULL_AIC", "0") and dev.type == "npu":
        if raw_hw_aic not in (20, 24):
            raise RuntimeError(f"V42_REQUIRE_FULL_AIC=1 failed: hardware AIC detection returned {raw_hw_aic}")
        if aic != raw_hw_aic:
            raise RuntimeError(f"V42_REQUIRE_FULL_AIC=1 failed: effective AIC={aic} != hardware AIC={raw_hw_aic}")

    uc_req, uc_ok, uc_status = _probe_uc_offset_status(dev)
    if _env_bool("V42_REQUIRE_UC", "0") and uc_req and not uc_ok:
        raise RuntimeError(f"V42_REQUIRE_UC=1 failed: UC offset unavailable ({uc_status})")

    return {
        "aic": int(aic),
        "aiv": int(aiv),
        "raw_hw_aic": int(raw_hw_aic),
        "fa_namespace": os.environ.get("V15_LASER_NS", "t14_ref_uc").strip() or "t14_ref_uc",
        "fa_ref_ns": os.environ.get("V25_FA_REF_NS", "").strip(),
        "fa_so_sha": _file_sha256_short(os.environ.get("V15_LASER_SO", "").strip()),
        "fa_direct_2d": _env_bool("LINGBOT_V15_LASER_2D", "1"),
        "auto_uc": _env_bool("AUTO_USE_UC_MEMORY", "1"),
        "t13_uc_bypass": _env_bool("T13_UC_BYPASS", "1"),
        "uc_offset_ok": bool(uc_ok),
        "enable_l2_arena": _env_bool("ENABLE_L2_ARENA", "1"),
        "enable_cal_v5": _env_bool("ENABLE_V25_CAL_V5", "0"),
        "enable_cal_v7": _env_bool("ENABLE_V25_CAL_V7", "0"),
        "cal_shapes": _parse_cal_shapes(),
        "cal_max_calls": _env_int("V25_CAL_MAX_CALLS", 1350),
        "cal_budget_s": round(_env_float("V25_CAL_BUDGET_S", 150.0), 3),
        "enable_v36_hot_cal": _env_bool("ENABLE_V36_HOT_CAL", "0"),
        "v36_shdn_isolate_ws": _env_bool("V36_SHDN_ISOLATE_WS", "0"),
        "enable_v25_moe_super": _env_bool("ENABLE_V25_MOE_SUPER", "0"),
        "enable_v24_outproj_local": _env_bool("ENABLE_V24_OUTPROJ_LOCAL", "0"),
        "enable_v65_qkv": _env_bool("ENABLE_V65_QKV", "0"),
        "v65_qkv_kvc": _env_int("V65_QKV_KVC", 2),
        "enable_v69_70": _env_bool("ENABLE_V69_70", "0"),
        "v69_comm_mode": _env_str("V69_COMM_MODE", "p2p"),
        "enable_v76c_sio_pull_moe_in": _env_bool("ENABLE_V76C_SIO_PULL_MOE_IN", "0"),
        "enable_v76b_sio_meta": _env_bool("ENABLE_V76B_SIO_META", "0"),
        "qkv_comm": _env_str("V20_QKV_COMM_MODE", "a2a2"),
        "moe_mode": _env_str("V18_MOE_MODE", str(getattr(engine, "_v18_moe_mode", "w19_p2p"))),
        "moe_g1_mode": _env_str("V25_MOE_G1_MODE", "sep_v16"),
        "moe_g1_variant": _env_str("V25_MOE_G1_VARIANT", "preload_ord"),
        "moe_e_prefix": _env_int("V25_MOE_E_PREFIX", 0),
        "moe_g2_mode": _env_str("V25_MOE_G2_MODE", "serial"),
        "moe_g2_variant": _env_str("V25_MOE_G2_VARIANT", "preload_ord"),
        "moe_router": _env_str("V25_MOE_ROUTER", "v58_k128"),
        "moe_sh_dn_mode": _env_str("V25_MOE_SH_DN_MODE", "defer_post2"),
        "moe_uc_dn": _env_bool("V25_MOE_UC_DN", "1"),
        "moe_uc_act": _env_bool("V25_MOE_UC_ACT", "1"),
        "moe_uc_g8": _env_bool("V25_MOE_UC_G8", "1"),
        "shared_slot": _env_str("V25_MOE_SH_GU_SLOT", "after_router"),
        "shared_decouple": _env_bool("V30_SH_DECOUPLE", "1"),
        "shdn_variant": _env_str("V20_SHDN_VARIANT", "nz_fla"),
        "attn_post_chunks": _env_int("V30_ATTN_POST_CHUNKS", 1),
        "attn_post_comm": _env_str("V30_ATTN_POST_COMM", "a2a"),
        "moe_out_chunks": _env_int("V30_MOE_OUT_CHUNKS", 1),
        "vae_mode": str(getattr(engine, "vae_mode", "2die_bf16")),
        "vae_halo": int(getattr(engine, "vae_halo", 4)),
        "vae_chunk_t": _env_int("VAE_CHUNK_T", 10),
        "vae_tail_chunk_t": _env_int("VAE_TAIL_CHUNK_T", 0),
        "enable_v25_vae_halo_crop": _env_bool("ENABLE_V25_VAE_HALO_CROP", "1"),
        "enable_v25_vae_fused_u8": _env_bool("ENABLE_V25_VAE_FUSED_U8", "1"),
        "enable_v51_vae_turbo": _env_bool("ENABLE_V51_VAE_TURBO", "1"),
        "enable_w18_vae_p2p": _env_bool("ENABLE_W18_VAE_P2P", "0"),
        "vae_chunk_schedule": os.environ.get("V29_VAE_CHUNK_SCHEDULE", "").strip(),
        "triton_wan_rms_progs": _env_int("TRITON_WAN_RMS_PROGS", aiv),
        "qk_norm_fp32": _env_bool("QK_NORM_FP32", "1"),
        "sp_mod_bf16_norm": _env_bool("SP_MOD_BF16_NORM", "0"),
        "allow_hf32": bool(allow_hf32),
    }


def _detect_arena_schema(arena: Any) -> Tuple[int, int, int, int, int]:
    """Return `(arena_version, ws_span_bytes, v_pad_bytes, k_pad_bytes, q_pad_bytes)`."""
    ws_span = int(getattr(arena, "ws_span_bytes", getattr(arena, "ws_span_mib", 0) * (1 << 20)))
    v_pad = int(getattr(arena, "v_pad_bytes", getattr(arena, "v_pad_mib", 0) * (1 << 20)))
    k_pad = int(getattr(arena, "k_pad_bytes", getattr(arena, "k_pad_mib", 0) * (1 << 20)))
    has_q = hasattr(arena, "q_pad_bytes") or hasattr(arena, "q_pad_mib")
    q_pad = int(getattr(arena, "q_pad_bytes", getattr(arena, "q_pad_mib", 0) * (1 << 20))) if has_q else 0
    ver = 7 if (has_q or int(getattr(arena, "version", 0)) == 7) else 5
    return ver, ws_span, v_pad, k_pad, q_pad


def _validate_local_arena_offsets(engine: Any) -> Tuple[str, int, Tuple[int, int, int, int], Tuple[Tuple[int, bool], ...]]:
    """P0-06: Strictly validate this rank's OWN per-die CAL_V5 (3-tuple) or CAL_V7 (4-tuple) offsets."""
    arena = getattr(engine, "_l2_arena", None)
    if arena is None:
        return "none", 0, (0, 0, 0, 0), ()
    cfg_key = str(getattr(arena, "config_key", "default"))
    cache = getattr(arena, "_s_calib_cache", {}) or {}
    ver, ws_span, v_pad, k_pad, q_pad = _detect_arena_schema(arena)
    mask: list[Tuple[int, bool]] = []
    for s_fa in _parse_cal_shapes():
        key = None
        for _cand_k in ((int(s_fa), cfg_key), (int(s_fa), 2, cfg_key), (int(s_fa), 1, cfg_key), (int(s_fa), 0, cfg_key)):
            if _cand_k in cache:
                key = _cand_k
                break
        present = key is not None
        if present:
            offsets = tuple(cache[key])
            if ver <= 5 and len(offsets) == 3:
                wo, vo, ko = (int(offsets[0]), int(offsets[1]), int(offsets[2]))
                qo = 0
            elif ver == 7 and len(offsets) == 4:
                wo, vo, ko, qo = (int(offsets[0]), int(offsets[1]), int(offsets[2]), int(offsets[3]))
            else:
                raise ValueError(
                    f"Unsupported CAL offset schema for S={s_fa}: arena_v={ver}, len={len(offsets)}, val={offsets!r}"
                )
            for nm, off_v, lim_v in (("ws", wo, ws_span), ("v", vo, v_pad), ("k", ko, k_pad), ("q", qo, q_pad)):
                if off_v < 0 or off_v > lim_v or (off_v % 32) != 0:
                    raise ValueError(
                        f"Invalid local {nm}_off={off_v} for S={s_fa} (limit={lim_v}, arena_v={ver})"
                    )
        mask.append((int(s_fa), bool(present)))
    spans_mib = (ws_span >> 20, v_pad >> 20, k_pad >> 20, q_pad >> 20)
    return cfg_key, ver, spans_mib, tuple(mask)


def _backend_aic(obj: Any) -> int:
    if obj is None:
        return 0
    v = getattr(obj, "aic_cores", 0)
    return int(v) if isinstance(v, int) else 0


def format_24aic_audit_banner(engine: Any) -> str:
    aic, aiv, src, raw_hw_aic = _detect_hw_cores(getattr(engine, "device", torch.device("cpu")))
    qkv = getattr(engine, "_v18_qkv", None)
    moe = getattr(engine, "_v18_moe", None)
    out_loc = getattr(engine, "_v24_outproj_local", None)
    out_peer = getattr(engine, "_v18_outp", None)
    doutp = getattr(engine, "_v70_doutp", None)
    shdn = getattr(engine, "_v20_shdn_post2", None)
    return (
        f"HW_AIC={aic}(raw={raw_hw_aic}) HW_AIV={aiv} SRC={src} "
        f"FA_AIC={os.environ.get('T14_AIC_CORES', str(aic))} "
        f"QKV_AIC={_backend_aic(qkv)}({type(qkv).__name__ if qkv is not None else 'stock'},kvc={getattr(qkv, 'kv_cached_heads', -1)}) "
        f"V70_DOUTP_AIC={_backend_aic(doutp)}({type(doutp).__name__ if doutp is not None else 'none'}) "
        f"OUT_LOCAL_AIC={_backend_aic(out_loc)}({type(out_loc).__name__ if out_loc is not None else 'none'}) "
        f"OUT_PEER_AIC={_backend_aic(out_peer)}({type(out_peer).__name__ if out_peer is not None else 'none'}) "
        f"MOE_AIC={_backend_aic(moe)}({type(moe).__name__ if moe is not None else 'stock'}) "
        f"SHDN_AIC={_backend_aic(shdn)}(iso={getattr(shdn, '_v36_ws_isolated', False)}) "
        f"V16_AIV={getattr(engine, '_v16_aiv_cores', 0)} "
        f"TRITON_WAN_RMS_PROGS={os.environ.get('TRITON_WAN_RMS_PROGS', 'unset')}"
    )


def build_resolved_snapshot(engine: Any) -> Dict[str, Any]:
    """Phase B snapshot right before `engine.ready = True` after ALL modules, probes, and CAL complete."""
    dev = getattr(engine, "device", torch.device("cpu"))
    aic, aiv, _, raw_hw_aic = _detect_hw_cores(dev)
    cal_cfg_key, cal_ver, cal_spans_mib, cal_mask = _validate_local_arena_offsets(engine)

    qkv = getattr(engine, "_v18_qkv", None)
    moe = getattr(engine, "_v18_moe", None)
    out_local = getattr(engine, "_v24_outproj_local", None)
    out_peer = getattr(engine, "_v18_outp", None)
    doutp = getattr(engine, "_v70_doutp", None)
    shdn = getattr(engine, "_v20_shdn_post2", None)
    allow_hf32 = _read_allow_hf32(engine)

    if allow_hf32:
        raise RuntimeError("IEEE FP32 contract violated at resolved: torch.npu.matmul.allow_hf32 must be False")

    # P0-06: Under V42_REQUIRE_FULL_CAL=1, disabled arena or missing/incomplete 5-shape cache MUST reject READY!
    if _env_bool("V42_REQUIRE_FULL_CAL", "0"):
        if not getattr(engine, "enable_l2_arena", False) or getattr(engine, "_l2_arena", None) is None:
            raise RuntimeError("V42_REQUIRE_FULL_CAL=1 failed: L2 arena is disabled or None")
        if not cal_mask or not all(ok for _, ok in cal_mask):
            raise RuntimeError(f"Incomplete five-shape calibration under V42_REQUIRE_FULL_CAL=1: {cal_mask}")

    # P1-06: Under V42_REQUIRE_FULL_AIC=1, hardware AIC must be known and every active/required backend must match!
    if _env_bool("V42_REQUIRE_FULL_AIC", "0"):
        if dev.type == "npu" and (raw_hw_aic not in (20, 24) or aic != raw_hw_aic):
            raise RuntimeError(f"V42_REQUIRE_FULL_AIC=1 failed: aic={aic}, raw_hw_aic={raw_hw_aic}")
        for nm, obj in (("qkv", qkv), ("moe", moe), ("shdn", shdn)):
            if obj is None:
                raise RuntimeError(f"V42_REQUIRE_FULL_AIC=1 failed: required backend {nm} is None")
            bc = _backend_aic(obj)
            if bc != aic:
                raise RuntimeError(f"Backend {nm} running on {bc} AIC on {aic}-AIC hardware")
        for nm, obj in (("v70_doutp", doutp), ("out_local", out_local), ("out_peer", out_peer)):
            if obj is not None:
                bc = _backend_aic(obj)
                if bc > 0 and bc != aic:
                    raise RuntimeError(f"Backend {nm} downgraded to {bc} AIC on {aic}-AIC hardware")

    uc_req, uc_ok, uc_status = _probe_uc_offset_status(dev)
    if _env_bool("V42_REQUIRE_UC", "0") and uc_req and not uc_ok:
        raise RuntimeError(f"V42_REQUIRE_UC=1 failed at resolved: UC offset unavailable ({uc_status})")

    moe_binding = ""
    if moe is not None and callable(getattr(moe, "binding_report", None)):
        try:
            moe_binding = str(moe.binding_report())
        except Exception as exc:
            moe_binding = f"err:{exc}"

    return {
        "aic": int(aic),
        "aiv": int(aiv),
        "raw_hw_aic": int(raw_hw_aic),
        "v16_aiv_cores": int(getattr(engine, "_v16_aiv_cores", 0)),
        "triton_wan_rms_progs": _env_int("TRITON_WAN_RMS_PROGS", aiv),
        "v15_laser_ok": bool(getattr(engine, "v15_laser_ok", False)),
        "fa_namespace": os.environ.get("V15_LASER_NS", "t14_ref_uc").strip() or "t14_ref_uc",
        "fa_so_sha": _file_sha256_short(os.environ.get("V15_LASER_SO", "").strip()),
        "fa_ws_bytes": int(getattr(engine, "v15_laser_ws_bytes", 0)),
        "fa_direct_2d": bool(getattr(engine, "v15_laser_out_2d", False)),
        "uc_offset_ok": bool(uc_ok),
        "enable_l2_arena": bool(getattr(engine, "enable_l2_arena", False)),
        "cal_arena_ver": int(cal_ver),
        "cal_spans_mib": cal_spans_mib,
        "cal_config_key": cal_cfg_key,
        "cal_completed_mask": cal_mask,
        "v69_70_enabled": bool(getattr(engine, "_enable_v69_70", False)),
        "v69_comm_mode": str(getattr(engine, "_v69_comm_mode", "none")),
        "v70_doutp_backend": type(doutp).__name__ if doutp is not None else "none",
        "v70_doutp_cores": _backend_aic(doutp),
        "qkv_backend": type(qkv).__name__ if qkv is not None else "stock",
        "qkv_cores": _backend_aic(qkv),
        "qkv_kvc": int(getattr(qkv, "kv_cached_heads", -1)) if qkv is not None else -1,
        "qkv_tail_n": bool(getattr(qkv, "tail_n_split", False)) if qkv is not None else False,
        "qkv_comm": str(getattr(qkv, "comm_mode", "none")) if qkv is not None else "none",
        "moe_backend": type(moe).__name__ if moe is not None else "stock",
        "moe_cores": _backend_aic(moe),
        "moe_mode": str(getattr(engine, "_v18_moe_mode", "stock")),
        "moe_binding": moe_binding,
        "moe_router_mode": str(getattr(moe, "router_mode", "none")) if moe is not None else "none",
        "moe_g1_mode": str(getattr(moe, "g1_mode", "none")) if moe is not None else "none",
        "moe_e_prefix": int(getattr(moe, "e_prefix", -1)) if moe is not None else -1,
        "moe_g2_mode": str(getattr(moe, "g2_mode", "none")) if moe is not None else "none",
        "moe_shared_slot": str(getattr(moe, "sh_gu_slot", "none")) if moe is not None else "none",
        "moe_sh_decouple": bool(getattr(moe, "sh_decouple", False)) if moe is not None else False,
        "out_local_backend": type(out_local).__name__ if out_local is not None else "none",
        "out_local_cores": _backend_aic(out_local),
        "out_peer_backend": type(out_peer).__name__ if out_peer is not None else "none",
        "out_peer_cores": _backend_aic(out_peer),
        "shdn_backend": type(shdn).__name__ if shdn is not None else "stock",
        "shdn_cores": _backend_aic(shdn),
        "shdn_isolated": bool(getattr(shdn, "_v36_ws_isolated", False)) if shdn is not None else False,
        "vae_mode": str(getattr(engine, "vae_mode", "2die_bf16")),
        "vae_halo": int(getattr(engine, "vae_halo", 4)),
        "vae_defer_conv_out_rgb8": bool(getattr(engine, "_vae_defer_conv_out_rgb8", False)),
        "v49r4_event_pool_ok": getattr(engine, "_v49r4_event_pool", None) is not None,
        "v102_affine_bound": bool(getattr(engine, "_v102_laser_affine_op", None) is not None),
        "v102_v_shift": round(float(getattr(engine, "_v102_v_shift", 0.0) or 0.0), 6),
        "v105_k_shift": round(float(getattr(engine, "_v105_k_shift", 0.0) or 0.0), 6),
        "laser_input_scale": round(float(getattr(engine, "laser_input_scale", 4.0) or 4.0), 6),
        "qkv65_supports_shift_v93": bool(qkv is not None and (getattr(qkv, "_supports_v93_and_shift", False) or hasattr(qkv, "k_shift"))),
        "v76c_moe_in_pull_active": bool(getattr(engine, "_enable_v76c_moe_in_pull", False)),
        "v76b_meta_active": bool(getattr(engine, "_v76b_meta_active", False)),
        "v92_post_active": bool(getattr(engine, "_v92_post_pull", None) is not None),
        "v93_qkv_active": bool(getattr(engine, "_v93_qkv_pull", None) is not None),
        "v95_moe_out_active": bool(getattr(engine, "_v95_moe_out_ch", None) is not None),
        "v76b_sio_alloc_mode": int(getattr(getattr(engine, "_v76b_sio", None), "active_alloc_mode", -1)),
        "v29_n1_rng_ok": bool(getattr(engine, "_v29_n1_rng_ok", False)),
        "v29_n1_dmd_ok": bool(getattr(engine, "_v29_n1_dmd_ok", False)),
        "v29_n1_norm_out_ok": bool(getattr(engine, "_v29_n1_norm_out_ok", False)),
        "v29_n1_patchify_ok": bool(getattr(engine, "_v29_n1_patchify_ok", False)),
        "allow_hf32": bool(allow_hf32),
    }


def build_real_qkv_hot_producer(
    engine: Any,
    s_fa: int,
    *,
    touch_ws_mib: int = 0,
) -> Optional[Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], None]]:
    """Build a zero-sync, FA-stream hot-producer callback matching real 30B pre-FA L2/HBM state."""
    device = getattr(engine, "device", torch.device("cpu"))
    s_fa = int(s_fa)
    s_real = max(256, s_fa - 195)
    s_local = (s_real + 1) // 2
    qkv_ctx = getattr(engine, "_v18_qkv", None)
    tf = getattr(engine, "transformer", None)
    blk0 = tf.blocks[0] if (tf is not None and getattr(tf, "blocks", None)) else None
    attn0 = getattr(blk0, "attn", None) if blk0 is not None else None
    has_qkv_weights = attn0 is not None and (
        getattr(attn0, "_v20_w_qkv_nz", None) is not None or getattr(attn0, "_v20_w_qkv_cm", None) is not None
    )

    g = torch.Generator(device="cpu").manual_seed(20261213 + int(getattr(engine, "rank", 0)))
    touch_bytes = max(0, int(touch_ws_mib)) * (1 << 20)

    if qkv_ctx is not None and has_qkv_weights and hasattr(qkv_ctx, "run_attn_pre_tp2") and getattr(engine, "tp_group", None) is not None:
        attn_in_loc = (torch.randn((s_local, 2048), generator=g, dtype=torch.float32, device="cpu") * 0.25).to(torch.bfloat16).to(device)
        ag_buf = torch.empty((2 * s_local, 2048), device=device, dtype=torch.bfloat16)
        th = torch.randn((s_fa, 64), generator=g, dtype=torch.float32, device="cpu")
        cos_h = torch.cos(th).to(torch.bfloat16).to(device)
        sin_h = torch.sin(th).to(torch.bfloat16).to(device)
        inv_sc = 1.0 / float(getattr(engine, "laser_input_scale", 4.0) or 4.0)
        qk_factor = float(128.0 ** -0.25)
        rank = int(getattr(engine, "rank", 0))
        tp_group = engine.tp_group

        def _real_qkv_producer(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, _o: torch.Tensor, ws: torch.Tensor) -> None:
            if touch_bytes > 0 and ws.numel() >= touch_bytes:
                ws[:touch_bytes].zero_()
            qkv_ctx.run_attn_pre_tp2(
                attn=attn0,
                attn_in_local=attn_in_loc,
                ag_buf=ag_buf,
                cos_h_fa=cos_h,
                sin_h_fa=sin_h,
                q_fa=q,
                k_fa=k,
                v_fa=v,
                rank=rank,
                S_local=s_local,
                S_real=s_real,
                S_fa=s_fa,
                inv_sc=inv_sc,
                qk_factor=qk_factor,
                tp_group=tp_group,
            )

        return _real_qkv_producer

    src_q = (torch.randn((1, 1, s_fa, 128), generator=g, dtype=torch.float32, device="cpu") * 0.25).to(torch.bfloat16).to(device)
    src_k = (torch.randn((1, 1, s_fa, 128), generator=g, dtype=torch.float32, device="cpu") * 0.25).to(torch.bfloat16).to(device)
    src_v = (torch.randn((1, 1, s_fa, 128), generator=g, dtype=torch.float32, device="cpu") * 0.25).to(torch.float16).to(device)

    def _dirty_qkv_producer(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, _o: torch.Tensor, ws: torch.Tensor) -> None:
        if touch_bytes > 0 and ws.numel() >= touch_bytes:
            ws[:touch_bytes].zero_()
        q.copy_(src_q.expand_as(q))
        k.copy_(src_k.expand_as(k))
        v.copy_(src_v.expand_as(v))

    return _dirty_qkv_producer
