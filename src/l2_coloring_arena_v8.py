"""Per-Die Persistent L2-Coloring Arena v8.4 (`CAL_V8.4`) — Uniform-Hot 750 W Zero-Copy Calibration.

Drop-in upgrade over `l2_coloring_arena_v8_3.py` closing the Wave 100C 5/5 fallback root cause:
  8. **Uniform-Hot Gap Override (Fixes `distributed_tp2_engine.py:2271` Legacy `gap_ms=12.0` Cliff)**:
     Legacy `distributed_tp2_engine.py` explicitly passes `gap_ms=12.0, preheat_iters=4, recheck_pairs=4`,
     which ran Stages 1-6 ICE-COLD (`12 ms` sleep -> `40.8-42.8 ms`) and then slammed Stage 7 (`hot_gap_ms=0.0`)
     into a `+2.5..+3.8 ms` thermal ramp cliff on EVERY shape!
     `CAL_V8.4` enforces uniform `eff_gap_ms = hot_gap_ms` (`0.0 ms`, unless `V25_CAL_V8_HONOR_CALLER_GAP=1`),
     24-iter continuous 750 W steady-state preheat on Shape 0 (`2` on Shapes 1..N-1), and `recheck_pairs >= 6`
     with 2-finalist call reservation — eliminating both the Stage-7 thermal cliff and ~14 s of boot sleeps!
  9. **Periodic Zero-Copy 64 KiB Arena + Realistic 30B Q/K/V Stimulus + Diagnostic Fields**:
     Preserves `CAL_V8.3`'s 0-copy bit-exact 64 KiB periodic arena + 2-iter min-filter on Stages 1/3/4/5,
     matches Wave 100C 30B `Q/K/V` distributions (`std=0.35 / 0.15 + v_shift`), and records `eff_gap_ms`,
     `best_cand_gain_ms`, and `best_cand_pos_pairs` on `L2CalibrationReport`.

Drop-in upgrade over `l2_coloring_arena_v8.py` closing BOTH Wave 91A cold-start collapse bugs observed on live 30B
(`p1` cold start collapsed `S=49408/49920/50176` to `(0,0,0,0)` while hot `p2` found `-1.57 ms/L` on `S=50176`):
  6. **Thermal-Drift-Proof Finalist Ranking**: Ranks Stage 1-6 finalists by relative gain vs stage anchor
     (`a0_obj - adj_obj`, higher is better) + preserves per-stage multi-axis incumbents, so cold Stage-1 `(ws,0,0,0)`
     absolute timings can NEVER crowd out warmer Stage 2-6 `(ws,v,k,q)` winners!
  7. **Hot-State Default Alignment (`gap_ms=0.0`, `preheat_iters=6` on shape 0 / `1` thereafter, `max_finalists=5`)**:
     Aligns Stages 1-6 directly with the live 750 W continuous TDP regime (`hot_gap_ms=0.0`), eliminating cold-vs-hot
     L2 winner inversions while preserving full backward compatibility for explicit caller kwargs.

Drop-in upgrade over `l2_coloring_arena_v7.py` closing ALL 5 Wave 85B live-silicon bugs that caused
`CAL_V7` to collapse to `off=(0,0,0,0)` on `S=49408/49664` (`p2`, losing `-101/-82 ms`!) and `S=50176` (`p1`):
  1. **Sync-Before-Sleep Ordering Fix**: `_timed_once()` now calls `sync_fn()` BEFORE `sleep_fn(gap_ms)`
     so prior `q/k/v.copy_()` DMA transfers NEVER overlap the idle gap or distort per-iter thermal/L2 state!
  2. **100% Symmetric L2 Refill (`refill_mode`)**: Eliminates the Stage 7 ABBA asymmetry where `base_pair`
     triggered 150 MiB `copy_()` on 3/4 iterations while `cand_pair` triggered it on only 2/4 iterations!
     Under `refill_mode="symmetric_always"` (or `"hot_producer"` with a real `#65 QKV` producer callback),
     EVERY timed candidate executes the exact same Q/K/V write sequence immediately before FA.
  3. **Multi-Finalist Hot Runoff (No Single-Point Collapse)**: Retains up to `max_finalists=4` unique top
     candidates across Stages 1-6 (`base_pair`, `v7_winner`, best coarse/fine runner-up, best independent
     per-die pair) and runs a zero-gap (`hot_gap_ms=0.0`) symmetric interleaved ABBA Hot Runoff!
     If the #1 single-shot candidate was noisy, Finalist #2 rescues the shape instead of collapsing to `(0,0,0,0)`.
  4. **Paired-Difference Acceptance Gate**: Scores every finalist against `base_pair` by exact paired
     `median(base_max - cand_max)` AND `positive_pairs >= min_positive_pairs` (default `3/4` pairs!).
  5. **Pad-Class Keying (`0` / `1..127` / `128..255`) + Production Arena Spans (`192/64/64/32 MiB`)**:
     Separates `V50_SKIP_DEAD_K` (`pad >= 128`) from partial-tail (`1..127`) and exact-zero (`pad == 0`)
     while remaining 100% backward-compatible with all `CAL_V7` callers (`offsets4_for(s_fa)` still works!).

NOTE: Zero bare/side-effecting `assert` statements anywhere (safe under `python -O`).
"""
from __future__ import annotations

import os
import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import torch
import torch.distributed as dist

KIB = 1024
MIB = 1024 * 1024
ALIGN_BYTES = 32 * KIB
MAX_PLAN_CANDS = 64

OffsetTriple = Tuple[int, int, int]
OffsetQuad = Tuple[int, int, int, int]
PairPlan = Tuple[OffsetQuad, OffsetQuad]


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def _align_up(n: int, align: int = ALIGN_BYTES) -> int:
    return ((n + align - 1) // align) * align


def _dtype_nbytes(dt: torch.dtype) -> int:
    return int(torch.empty((), dtype=dt).element_size())


def _clamp_aligned(val: int, lo: int, hi: int, align: int = 32) -> int:
    c = max(lo, min(hi, int(val)))
    return (c // align) * align


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return int(default)
    try:
        return int(raw)
    except ValueError:
        return int(default)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return float(default)
    try:
        return float(raw)
    except ValueError:
        return float(default)


def pad_to_class(pad: Optional[int]) -> int:
    """Map physical FA `pad = S_fa - S_real` to canonical padding class (`0`, `1..127`, `128..255`)."""
    if pad is None:
        return 2  # Legacy default (matches pad=195 V50_SKIP_DEAD_K regime)
    p = int(pad)
    if p <= 0:
        return 0
    if p < 128:
        return 1
    return 2


def representative_pad_for_class(pad_class: int) -> int:
    pc = int(pad_class)
    if pc == 0:
        return 0
    if pc == 1:
        return 64
    return 195


def build_paired_runoff_plan(
    current: PairPlan,
    local_best: PairPlan,
    local_second: PairPlan,
) -> List[PairPlan]:
    a0, a1 = current
    b0, b1 = local_best
    c0, c1 = local_second
    return list(dict.fromkeys([(a0, a1), (b0, a1), (a0, b1), (b0, b1), (c0, b1), (b0, c1)]))


@dataclass
class L2CalibrationReport:
    rank: int
    ws_bytes: int
    arena_span_mib: int
    v_pad_mib: int
    best_ws_off_bytes: int
    best_v_off_bytes: int
    default_ms: float
    best_ms: float
    worst_ms: float
    gain_vs_default_ms: float
    gain_vs_worst_ms: float
    coarse_ms: Dict[int, float] = field(default_factory=dict)
    fine_ms: Dict[int, float] = field(default_factory=dict)
    v_sweep_ms: Dict[int, float] = field(default_factory=dict)
    s_cal: int = 0
    best_k_off_bytes: int = 0
    peer_ws_off_bytes: int = 0
    peer_v_off_bytes: int = 0
    peer_k_off_bytes: int = 0
    joint_obj_ms: float = 0.0
    recheck_baseline_ms: float = 0.0
    recheck_best_ms: float = 0.0
    total_fa_calls: int = 0
    elapsed_s: float = 0.0
    budget_stopped: bool = False
    paired_independent: bool = False
    completed: bool = True
    recheck_completed: bool = False
    stop_reason: str = "completed"
    k_pad_mib: int = 0
    q_pad_mib: int = 0
    best_q_off_bytes: int = 0
    peer_q_off_bytes: int = 0
    k_sweep_ms: Dict[int, float] = field(default_factory=dict)
    q_sweep_ms: Dict[int, float] = field(default_factory=dict)
    # v8 extended hot-runoff fields
    pad_class: int = 2
    hot_runoff_finalists: int = 0
    hot_paired_gain_ms: float = 0.0
    hot_positive_pairs: int = 0
    hot_total_pairs: int = 0
    hot_winner_rank: int = 0  # 0=base, 1=v7_winner, 2+=rescued by runner-up finalist!
    refill_mode: str = "periodic_zero_copy"
    eff_gap_ms: float = 0.0
    best_cand_gain_ms: float = 0.0
    best_cand_pos_pairs: int = 0

    @property
    def baseline_ms(self) -> float:
        return self.default_ms

    @property
    def ws_offset_bytes(self) -> int:
        return self.best_ws_off_bytes

    @property
    def v_offset_bytes(self) -> int:
        return self.best_v_off_bytes

    @property
    def k_offset_bytes(self) -> int:
        return self.best_k_off_bytes

    @property
    def q_offset_bytes(self) -> int:
        return self.best_q_off_bytes


CalibrationReportV5 = L2CalibrationReport
CalibrationReportV7 = L2CalibrationReport
CalibrationReportV8 = L2CalibrationReport


class PerDieL2ColoringArena:
    """Persistent per-die FA buffer arena (`CAL_V8`) — drop-in compatible with `CAL_V7`."""

    def __init__(
        self,
        device: torch.device,
        local_n_heads: int,
        local_head_dim: int,
        ws_bytes: int,
        s_max: int = 53248,
        q_dtype: torch.dtype = torch.bfloat16,
        v_dtype: torch.dtype = torch.float16,
        ws_span_mib: int = 192,
        v_pad_mib: int = 64,
        k_pad_mib: int = 64,
        q_pad_mib: int = 32,
        rank: int = 0,
        external_out_buf: Optional[torch.Tensor] = None,
        config_key: str = "default",
        honor_env_pads: bool = False,
    ) -> None:
        self.device = device
        self.local_n_heads = int(local_n_heads)
        self.local_head_dim = int(local_head_dim)
        self.ws_bytes = int(ws_bytes)
        self.s_max = int(s_max)
        self.q_dtype = q_dtype
        self.v_dtype = v_dtype

        if honor_env_pads:
            ws_span_mib = _env_int("V27_CAL_WS_SPAN_MIB", ws_span_mib)
            v_pad_mib = _env_int("V27_CAL_V_PAD_MIB", v_pad_mib)
            k_pad_mib = _env_int("V27_CAL_K_PAD_MIB", k_pad_mib)
            q_pad_mib = _env_int("V27_CAL_Q_PAD_MIB", q_pad_mib)

        self.ws_span_mib = max(0, int(ws_span_mib))
        self.v_pad_mib = max(0, int(v_pad_mib))
        self.k_pad_mib = max(0, int(k_pad_mib))
        self.q_pad_mib = max(0, int(q_pad_mib))
        self.ws_span_bytes = self.ws_span_mib * MIB
        self.v_pad_bytes = self.v_pad_mib * MIB
        self.k_pad_bytes = self.k_pad_mib * MIB
        self.q_pad_bytes = self.q_pad_mib * MIB
        self.rank = int(rank)
        self.config_key = str(config_key)

        if external_out_buf is not None:
            self._validate_external_out(external_out_buf)

        elem_max = self.local_n_heads * self.s_max * self.local_head_dim
        q_bytes = _align_up(elem_max * _dtype_nbytes(self.q_dtype), MIB)
        v_bytes = _align_up(elem_max * _dtype_nbytes(self.v_dtype), MIB)

        self._q_raw = torch.empty((q_bytes + self.q_pad_bytes,), device=device, dtype=torch.uint8)
        self._k_raw = torch.empty((q_bytes + self.k_pad_bytes,), device=device, dtype=torch.uint8)
        self._v_raw = torch.empty((v_bytes + self.v_pad_bytes,), device=device, dtype=torch.uint8)
        self._external_out_buf = external_out_buf
        self._out_raw = None if external_out_buf is not None else torch.empty((q_bytes,), device=device, dtype=torch.uint8)
        self._ws_raw = torch.empty((self.ws_bytes + self.ws_span_bytes,), device=device, dtype=torch.uint8)

        self.best_ws_off: int = 0
        self.best_v_off: int = 0
        self.best_k_off: int = 0
        self.best_q_off: int = 0
        self.ws_offset_bytes: int = 0
        self.v_offset_bytes: int = 0
        self.k_offset_bytes: int = 0
        self.q_offset_bytes: int = 0
        self.calibrated: bool = False
        self._s_calib_cache: Dict[Tuple[int, int, str], OffsetQuad] = {}
        self.report: Optional[L2CalibrationReport] = None
        self.last_report: Optional[L2CalibrationReport] = None

    def _validate_external_out(self, buf: torch.Tensor) -> None:
        if buf.device != self.device:
            raise ValueError(f"external_out_buf device {buf.device} != {self.device}")
        if buf.dtype != self.q_dtype:
            raise ValueError(f"external_out_buf dtype {buf.dtype} != {self.q_dtype}")
        if buf.dim() != 2 or int(buf.shape[1]) != self.local_n_heads * self.local_head_dim:
            raise ValueError(
                f"external_out_buf shape {tuple(buf.shape)} != [>=s, {self.local_n_heads * self.local_head_dim}]"
            )
        if not buf.is_contiguous():
            raise ValueError("external_out_buf must be contiguous")
        if (buf.data_ptr() % 32) != 0:
            raise ValueError("external_out_buf must be 32B aligned")

    def _cache_key(
        self, s_fa: int, config_key: Optional[str] = None, pad_class: Optional[int] = None
    ) -> Tuple[int, int, str]:
        pc = 2 if pad_class is None else int(pad_class)
        return (int(s_fa), pc, str(self.config_key if config_key is None else config_key))

    def offsets4_for(
        self,
        s_fa: int,
        config_key: Optional[str] = None,
        *,
        pad: Optional[int] = None,
        pad_class: Optional[int] = None,
    ) -> OffsetQuad:
        pc = pad_to_class(pad) if pad_class is None else int(pad_class)
        ck = str(self.config_key if config_key is None else config_key)
        exact = self._s_calib_cache.get((int(s_fa), pc, ck))
        if exact is not None:
            return exact
        # Graceful fallback across pad classes if caller only calibrated default pad_class=2
        for alt_pc in (2, 1, 0):
            cand = self._s_calib_cache.get((int(s_fa), alt_pc, ck))
            if cand is not None:
                return cand
        return (0, 0, 0, 0)

    def offsets_for(
        self,
        s_fa: int,
        config_key: Optional[str] = None,
        *,
        pad: Optional[int] = None,
        pad_class: Optional[int] = None,
    ) -> OffsetTriple:
        wo, vo, ko, _qo = self.offsets4_for(s_fa, config_key, pad=pad, pad_class=pad_class)
        return (wo, vo, ko)

    def has_calibrated(
        self,
        s_fa: int,
        config_key: Optional[str] = None,
        *,
        pad: Optional[int] = None,
        pad_class: Optional[int] = None,
    ) -> bool:
        pc = pad_to_class(pad) if pad_class is None else int(pad_class)
        return self._cache_key(s_fa, config_key, pc) in self._s_calib_cache

    def precheck_for_calibration(
        self,
        shapes: Iterable[int],
        *,
        joint_dual_die: bool = True,
        dist_backend: Any = None,
    ) -> None:
        local_err: Optional[str] = None
        try:
            for s_fa in shapes:
                s_val = int(s_fa)
                if s_val <= 0 or s_val > self.s_max:
                    raise ValueError(f"s_fa={s_val} out of range (1..{self.s_max})")
                if self._external_out_buf is not None:
                    self._validate_external_out(self._external_out_buf)
                    if int(self._external_out_buf.shape[0]) < s_val:
                        raise ValueError(
                            f"external_out_buf rows={self._external_out_buf.shape[0]} < s_val={s_val}"
                        )
        except Exception as exc:
            local_err = str(exc)

        db = dist if dist_backend is None else dist_backend
        use_dist = (
            bool(joint_dual_die)
            and db.is_available()
            and db.is_initialized()
            and db.get_world_size() == 2
        )
        ok = 1 if local_err is None else 0
        if use_dist:
            ok_t = torch.tensor([ok], dtype=torch.int32, device=self.device)
            db.all_reduce(ok_t, op=db.ReduceOp.MIN)
            ok = int(ok_t.item())
        if not ok:
            raise ValueError(local_err or "Peer rank failed CAL_V8 precheck validation")

    def views_for(
        self,
        s_fa: int,
        ws_offset_bytes: Optional[int] = None,
        v_offset_bytes: Optional[int] = None,
        k_offset_bytes: Optional[int] = None,
        q_offset_bytes: Optional[int] = None,
        *,
        ws_off: Optional[int] = None,
        v_off: Optional[int] = None,
        k_off: Optional[int] = None,
        q_off: Optional[int] = None,
        config_key: Optional[str] = None,
        pad: Optional[int] = None,
        pad_class: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s_fa = int(s_fa)
        if s_fa > self.s_max:
            raise ValueError(f"s_fa={s_fa} exceeds persistent L2 arena s_max={self.s_max}")

        c_ws, c_v, c_k, c_q = self.offsets4_for(s_fa, config_key, pad=pad, pad_class=pad_class)
        wo = ws_off if ws_off is not None else (ws_offset_bytes if ws_offset_bytes is not None else c_ws)
        vo = v_off if v_off is not None else (v_offset_bytes if v_offset_bytes is not None else c_v)
        ko = k_off if k_off is not None else (k_offset_bytes if k_offset_bytes is not None else c_k)
        qo = q_off if q_off is not None else (q_offset_bytes if q_offset_bytes is not None else c_q)
        wo, vo, ko, qo = int(wo), int(vo), int(ko), int(qo)

        n_elem = self.local_n_heads * s_fa * self.local_head_dim
        q_nbytes = n_elem * _dtype_nbytes(self.q_dtype)
        v_nbytes = n_elem * _dtype_nbytes(self.v_dtype)

        if wo < 0 or wo + self.ws_bytes > self._ws_raw.numel() or (wo % 32) != 0:
            raise ValueError(f"invalid ws_off={wo} (raw={self._ws_raw.numel()}, ws={self.ws_bytes})")
        if vo < 0 or vo + v_nbytes > self._v_raw.numel() or (vo % 32) != 0:
            raise ValueError(f"invalid v_off={vo} (raw={self._v_raw.numel()}, v={v_nbytes})")
        if ko < 0 or ko + q_nbytes > self._k_raw.numel() or (ko % 32) != 0:
            raise ValueError(f"invalid k_off={ko} (raw={self._k_raw.numel()}, k={q_nbytes})")
        if qo < 0 or qo + q_nbytes > self._q_raw.numel() or (qo % 32) != 0:
            raise ValueError(f"invalid q_off={qo} (raw={self._q_raw.numel()}, q={q_nbytes})")

        q_fa = self._q_raw[qo : qo + q_nbytes].view(self.q_dtype).view(1, self.local_n_heads, s_fa, self.local_head_dim)
        k_fa = self._k_raw[ko : ko + q_nbytes].view(self.q_dtype).view(1, self.local_n_heads, s_fa, self.local_head_dim)
        v_fa = self._v_raw[vo : vo + v_nbytes].view(self.v_dtype).view(1, self.local_n_heads, s_fa, self.local_head_dim)
        if self._external_out_buf is not None:
            if int(self._external_out_buf.shape[0]) < s_fa:
                raise ValueError(f"external_out_buf rows={self._external_out_buf.shape[0]} < s_fa={s_fa}")
            out2d = self._external_out_buf[:s_fa]
        else:
            _require(self._out_raw is not None, "CAL_V8 internal _out_raw is None")
            out2d = self._out_raw[:q_nbytes].view(self.q_dtype).view(s_fa, self.local_n_heads * self.local_head_dim)
        ws = self._ws_raw[wo : wo + self.ws_bytes]
        return q_fa, k_fa, v_fa, out2d, ws

    def _build_stimulus(self, s_cal: int, seed_base: int = 20260413) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        g = torch.Generator(device="cpu").manual_seed(int(seed_base) + self.rank)
        shape_1h = (1, 1, s_cal, self.local_head_dim)
        _qs = float(os.environ.get("V108_Q_SHIFT", "0.0") or "0.0")
        _ks = float(os.environ.get("V108_K_SHIFT", os.environ.get("V105_K_SHIFT", "0.0")) or "0.0")
        _ksp = os.environ.get("V108_K_SIGN_SPLIT", "0") == "1"
        _vs = float(os.environ.get("V102_V_SHIFT", "0.0") or "0.0") if self.v_dtype == torch.float16 else 0.0
        _ksgn = torch.ones((1, 1, 1, self.local_head_dim), dtype=torch.float32)
        if _ksp:
            _ksgn[..., 64:] = -1.0
        hq = (torch.randn(shape_1h, generator=g, dtype=torch.float32, device="cpu") * 0.42 + _qs).to(self.q_dtype)
        hk = (torch.randn(shape_1h, generator=g, dtype=torch.float32, device="cpu") * 0.42 + _ks * _ksgn).to(self.q_dtype)
        hv = (torch.randn(shape_1h, generator=g, dtype=torch.float32, device="cpu") * 0.14 + _vs).to(self.v_dtype)
        qs = [hq for _ in range(self.local_n_heads)]
        ks = [hk for _ in range(self.local_n_heads)]
        vs = [hv for _ in range(self.local_n_heads)]
        stim_q = torch.cat(qs, dim=1).contiguous().to(self.device)
        stim_k = torch.cat(ks, dim=1).contiguous().to(self.device)
        stim_v = torch.cat(vs, dim=1).contiguous().to(self.device)
        return stim_q, stim_k, stim_v

    def _prefill_periodic_arena(self, seed_base: int = 20260413, tile_bytes: int = 65536) -> int:
        """CAL_V8.3: Tile a deterministic 64 KiB stimulus ONCE across _q_raw/_k_raw/_v_raw.

        Guarantees 100.000% BIT-EXACT identical Q, K, V tensor values at EVERY 64 KiB-aligned
        offset (wo, vo, ko, qo) with ZERO copy_() anywhere in Stages 1-7 -> eliminates:
          1) asymmetric 2-3 ms DMA cooling between AB and BA pairs (Wave 100B 5/5 rejection bug!),
          2) Stage 1-6 vs Stage 7 L2 state mismatch, and
          3) 1-2 s inter-shape CPU _build_stimulus cooling gaps!
        """
        tb = int(tile_bytes)
        _require(tb >= 4096 and (tb % 4096) == 0, f"CAL_V8.3 invalid tile_bytes={tb}")
        q_eb = _dtype_nbytes(self.q_dtype)
        v_eb = _dtype_nbytes(self.v_dtype)
        _require((tb % q_eb) == 0 and (tb % v_eb) == 0, "CAL_V8.3 tile_bytes not aligned to dtype")
        g = torch.Generator(device="cpu").manual_seed(int(seed_base) + self.rank)
        # [V130_CAL_BT_STIM_V8] Include V108_Q_SHIFT, V105_K_SHIFT, V102_V_SHIFT & out_scale in periodic arena!
        use_bt_stim = os.environ.get("ENABLE_V130_CAL_BT", "1") == "1"
        q_shift = float(os.environ.get("V108_Q_SHIFT", "0.0") or "0.0") if use_bt_stim else 0.0
        k_shift = float(os.environ.get("V105_K_SHIFT", os.environ.get("V108_K_SHIFT", "0.0")) or "0.0") if use_bt_stim else 0.0
        out_sc = max(0.0625, float(os.environ.get("LINGBOT_LASER_INPUT_SCALE", "2.0") or "2.0")) if use_bt_stim else 2.0
        tq = (torch.randn((tb // q_eb,), generator=g, dtype=torch.float32) * 0.416 + q_shift).to(self.q_dtype).view(torch.uint8).to(self.device)
        tk = (torch.randn((tb // q_eb,), generator=g, dtype=torch.float32) * 0.416 + k_shift).to(self.q_dtype).view(torch.uint8).to(self.device)
        v_shift = 0.0
        if self.v_dtype == torch.float16:
            try:
                v_shift = float(os.environ.get("V102_V_SHIFT", os.environ.get("V65_QKV_V_SHIFT", "0.0")) or "0.0")
            except ValueError:
                v_shift = 0.0
        tv = (torch.randn((tb // v_eb,), generator=g, dtype=torch.float32) * (0.28 / out_sc) + v_shift).to(self.v_dtype).view(torch.uint8).to(self.device)

        def _tile_into(raw_u8: torch.Tensor, tile_u8: torch.Tensor) -> None:
            n = int(raw_u8.numel())
            tlen = int(tile_u8.numel())
            n_full = n // tlen
            if n_full > 0:
                raw_u8[: n_full * tlen].view(n_full, tlen).copy_(tile_u8.unsqueeze(0).expand(n_full, tlen))
            rem = n - n_full * tlen
            if rem > 0:
                raw_u8[n_full * tlen :].copy_(tile_u8[:rem])

        _tile_into(self._q_raw, tq)
        _tile_into(self._k_raw, tk)
        _tile_into(self._v_raw, tv)
        return tb

    def calibrate(
        self,
        arg0: Any,
        arg1: Any = None,
        *,
        s_cal: Optional[int] = None,
        config_key: Optional[str] = None,
        pad: Optional[int] = None,
        pad_class: Optional[int] = None,
        coarse_step_mib: int = 8,
        fine_step_mib: int = 2,
        fine_radius_mib: int = 4,
        fine_top_k_valleys: int = 2,
        v_step_mib: int = 8,
        k_step_mib: int = 8,
        q_step_mib: int = 4,
        fine_v_kib_deltas: Tuple[int, ...] = (-64, 0, 64),
        fine_ws_kib_deltas: Tuple[int, ...] = (-256, -64, 0, 64, 256),
        fine_k_kib_cands: Tuple[int, ...] = (0, 64, 256),
        preheat_iters: int = 12,
        warmup_iters: int = 0,
        measure_iters: int = 2,
        coarse_measure_iters: int = 1,
        recheck_pairs: int = 6,
        min_gain_ms: float = 0.05,
        min_positive_pairs: int = 4,
        gap_ms: float = 0.0,
        hot_gap_ms: float = 0.0,
        max_finalists: int = 4,
        refill_mode: str = "periodic_zero_copy",
        qkv_producer_fn: Optional[Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None]] = None,
        joint_dual_die: bool = True,
        enable_paired_independent: bool = True,
        skew_lambda: float = 0.10,
        budget_s: Optional[float] = None,
        max_fa_calls: Optional[int] = None,
        event_factory: Optional[Callable[[], Any]] = None,
        sync_fn: Optional[Callable[[], None]] = None,
        sleep_fn: Optional[Callable[[float], None]] = None,
        dist_backend: Any = None,
        _shared_stimulus: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        _deadline_mono: Optional[float] = None,
        _is_followup_shape: bool = False,
    ) -> L2CalibrationReport:
        """Calibrate per-die `(ws, v, k, q)` with CAL_V7 sweeps + CAL_V8 Symmetric Hot Finalist Runoff."""
        if callable(arg0):
            fa_runner = arg0
            s_val = int(s_cal if s_cal is not None else (arg1 if arg1 is not None else 49408))
        else:
            s_val = int(arg0)
            if not callable(arg1):
                raise TypeError("calibrate expects (fa_runner, s_cal=...) or (s_cal, fa_runner, ...)")
            fa_runner = arg1

        eff_pad_class = pad_to_class(pad) if pad_class is None else int(pad_class)
        self.precheck_for_calibration([s_val], joint_dual_die=joint_dual_die, dist_backend=dist_backend)

        t_start = time.perf_counter()
        deadline = _deadline_mono if _deadline_mono is not None else (
            (t_start + float(budget_s)) if budget_s is not None and budget_s > 0 else None
        )

        is_npu = self.device.type == "npu"
        if event_factory is None:
            if is_npu:
                event_factory = lambda: torch.npu.Event(enable_timing=True)
            else:
                raise RuntimeError("event_factory required for non-NPU mock calibration")
        if sync_fn is None:
            sync_fn = torch.npu.synchronize if is_npu else (lambda: None)
        if sleep_fn is None:
            sleep_fn = lambda ms: (time.sleep(ms / 1000.0) if ms > 0.0 else None)

        db = dist if dist_backend is None else dist_backend
        use_dist = (
            bool(joint_dual_die)
            and db.is_available()
            and db.is_initialized()
            and db.get_world_size() == 2
        )
        my_rank = int(db.get_rank()) if use_dist else 0
        paired_mode = bool(use_dist and enable_paired_independent)

        comm_t = torch.empty((1,), dtype=torch.float32, device=self.device) if use_dist else None
        comm_g = [torch.empty_like(comm_t) for _ in range(2)] if use_dist else None
        flag_t = torch.zeros((1,), dtype=torch.int32, device=self.device) if use_dist else None
        plan_t = torch.zeros((MAX_PLAN_CANDS, 2, 4), dtype=torch.int64, device=self.device) if use_dist else None
        plan_n = torch.zeros((1,), dtype=torch.int64, device=self.device) if use_dist else None

        total_fa_calls = 0
        budget_stopped = False
        stop_reason = "completed"
        hard_call_cap = int(max_fa_calls) if (max_fa_calls is not None and int(max_fa_calls) > 0) else None
        est_call_s: float = 0.0
        sweep_iters = max(1, min(int(measure_iters), int(coarse_measure_iters)))
        runoff_iters = max(1, int(measure_iters))
        eff_max_finalists = max(2, int(max_finalists))
        honor_caller_gap = (_env_int("V25_CAL_V8_HONOR_CALLER_GAP", 0) == 1)
        eff_hot_gap_ms = float(hot_gap_ms)
        if honor_caller_gap:
            eff_gap_ms = float(gap_ms)
            requested_pairs = max(0, int(recheck_pairs))
        else:
            # CAL_V8.4: Override legacy `distributed_tp2_engine.py:2271` gap_ms=12.0 & recheck_pairs=4
            # so Stages 1-6 and Stage 7 run at the EXACT same steady 750 W thermal state!
            eff_gap_ms = _env_float("V25_CAL_V8_GAP_MS", eff_hot_gap_ms)
            min_pairs_env = max(0, _env_int("V25_CAL_V8_RECHECK_PAIRS", 6))
            requested_pairs = max(int(recheck_pairs), min_pairs_env) if int(recheck_pairs) > 0 else 0
        # Reserve enough calls for at least 2 finalists (or 1 under tight call caps)
        reserve_finalists = 2 if (hard_call_cap is None or hard_call_cap >= 160) else 1
        min_recheck_reserve = 2 * requested_pairs * min(reserve_finalists, eff_max_finalists - 1)

        def _pair_cost(n_iters: Optional[int] = None) -> int:
            return max(0, int(warmup_iters)) + max(1, int(runoff_iters if n_iters is None else n_iters))

        def _pair_est_s(n_iters: Optional[int] = None) -> float:
            return float(_pair_cost(n_iters)) * est_call_s

        def _budget_expired(need_calls: int = 0, reserve_s: float = 0.0) -> bool:
            nonlocal budget_stopped, stop_reason
            over_calls = (hard_call_cap is not None and (total_fa_calls + int(need_calls)) > hard_call_cap)
            over_time = (deadline is not None and (time.perf_counter() + float(reserve_s)) >= deadline)
            ok_code = 0 if over_time else (1 if over_calls else 2)
            if use_dist:
                _require(flag_t is not None, "CAL_V8 flag_t missing")
                flag_t.fill_(ok_code)
                db.all_reduce(flag_t, op=db.ReduceOp.MIN)
                ok_code = int(flag_t.item())
            if ok_code != 2:
                budget_stopped = True
                if stop_reason == "completed":
                    stop_reason = "deadline" if ok_code == 0 else "call_cap"
                return True
            return False

        def _trim_stage_cands(
            anchor: PairPlan,
            cands: List[PairPlan],
            *,
            reserve_calls: int,
            n_iters: int,
            allow_anchor_only: bool = False,
        ) -> List[PairPlan]:
            nonlocal budget_stopped, stop_reason
            uniq_new = list(dict.fromkeys(c for c in cands if c != anchor))
            if len(uniq_new) > MAX_PLAN_CANDS - 1:
                step_idxs = sorted({
                    int(round(i * (len(uniq_new) - 1) / float(MAX_PLAN_CANDS - 2)))
                    for i in range(MAX_PLAN_CANDS - 1)
                })
                uniq_new = [uniq_new[i] for i in step_idxs]
            if _budget_expired(need_calls=0, reserve_s=0.0):
                return []
            if not uniq_new:
                if not allow_anchor_only:
                    return []
                if _budget_expired(need_calls=_pair_cost(n_iters), reserve_s=_pair_est_s(n_iters)):
                    return []
                return [anchor]
            if hard_call_cap is None:
                return [anchor] + uniq_new

            pcost = _pair_cost(n_iters)
            rem_calls = hard_call_cap - total_fa_calls - int(reserve_calls)
            if rem_calls < pcost:
                rem_no_res = hard_call_cap - total_fa_calls
                if allow_anchor_only and rem_no_res >= pcost:
                    budget_stopped = True
                    if stop_reason == "completed":
                        stop_reason = "call_cap"
                    return [anchor]
                budget_stopped = True
                if stop_reason == "completed":
                    stop_reason = "call_cap"
                return []

            max_k = (rem_calls // pcost) - 2
            if max_k >= len(uniq_new):
                return [anchor] + uniq_new
            if max_k >= 1:
                budget_stopped = True
                if stop_reason == "completed":
                    stop_reason = "call_cap"
                if max_k == 1:
                    chosen = [uniq_new[len(uniq_new) // 2]]
                else:
                    idxs = sorted({
                        int(round(i * (len(uniq_new) - 1) / float(max_k - 1)))
                        for i in range(max_k)
                    })
                    chosen = [uniq_new[i] for i in idxs[:max_k]]
                return [anchor] + chosen
            budget_stopped = True
            if stop_reason == "completed":
                stop_reason = "call_cap"
            return [anchor] if allow_anchor_only else []

        def _broadcast_plan(cands_from_r0: List[PairPlan]) -> List[PairPlan]:
            if not use_dist:
                return cands_from_r0[:MAX_PLAN_CANDS]
            _require(plan_t is not None and plan_n is not None, "CAL_V8 plan buffers missing")
            if my_rank == 0:
                clipped = cands_from_r0[:MAX_PLAN_CANDS]
                plan_n.fill_(len(clipped))
                plan_t.zero_()
                for idx, (p0, p1) in enumerate(clipped):
                    plan_t[idx, 0, 0], plan_t[idx, 0, 1], plan_t[idx, 0, 2], plan_t[idx, 0, 3] = p0
                    plan_t[idx, 1, 0], plan_t[idx, 1, 1], plan_t[idx, 1, 2], plan_t[idx, 1, 3] = p1
            db.broadcast(plan_n, src=0)
            db.broadcast(plan_t, src=0)
            cnt = int(plan_n.item())
            rows = plan_t[:cnt].cpu().tolist()
            return [
                (
                    (int(r[0][0]), int(r[0][1]), int(r[0][2]), int(r[0][3])),
                    (int(r[1][0]), int(r[1][1]), int(r[1][2]), int(r[1][3])),
                )
                for r in rows
            ]

        periodic_tile_bytes = 0
        owns_stim = False
        stim_q = stim_k = stim_v = None
        if refill_mode == "periodic_zero_copy":
            if int(getattr(self, "_cal83_periodic_tile_bytes", 0)) <= 0:
                self._cal83_periodic_tile_bytes = self._prefill_periodic_arena()
            periodic_tile_bytes = int(self._cal83_periodic_tile_bytes)
        else:
            owns_stim = _shared_stimulus is None
            stim_q, stim_k, stim_v = self._build_stimulus(s_val) if owns_stim else _shared_stimulus
        last_q_off: Optional[int] = None
        last_k_off: Optional[int] = None
        last_v_off: Optional[int] = None

        def _ensure_stim() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            nonlocal stim_q, stim_k, stim_v, owns_stim
            if stim_q is None or stim_k is None or stim_v is None:
                owns_stim = _shared_stimulus is None
                stim_q, stim_k, stim_v = self._build_stimulus(s_val) if owns_stim else _shared_stimulus
            return stim_q, stim_k, stim_v

        def _prep_views(
            off: OffsetQuad, *, force_refill: bool = False
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            nonlocal last_q_off, last_k_off, last_v_off
            wo, vo, ko, qo = off
            q, k, v, o, ws = self.views_for(s_val, ws_off=wo, v_off=vo, k_off=ko, q_off=qo)
            if (
                periodic_tile_bytes > 0
                and not force_refill
                and (vo % periodic_tile_bytes) == 0
                and (ko % periodic_tile_bytes) == 0
                and (qo % periodic_tile_bytes) == 0
            ):
                return q, k, v, o, ws
            if force_refill and qkv_producer_fn is not None and refill_mode == "hot_producer":
                qkv_producer_fn(q, k, v)
                last_q_off, last_k_off, last_v_off = qo, ko, vo
            elif force_refill:
                sq, sk, sv = _ensure_stim()
                q.copy_(sq)
                k.copy_(sk)
                v.copy_(sv)
                last_q_off, last_k_off, last_v_off = qo, ko, vo
            else:
                sq, sk, sv = _ensure_stim()
                if last_q_off != qo:
                    q.copy_(sq)
                    last_q_off = qo
                if last_k_off != ko:
                    k.copy_(sk)
                    last_k_off = ko
                if last_v_off != vo:
                    v.copy_(sv)
                    last_v_off = vo
            return q, k, v, o, ws

        def _timed_once(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            o: torch.Tensor,
            ws: torch.Tensor,
            *,
            cur_gap_ms: float,
        ) -> Tuple[float, float, float, float]:
            nonlocal total_fa_calls, est_call_s
            t_c0 = time.perf_counter()
            # BUG FIX #1: ALWAYS finish copy_/producer DMA BEFORE sleeping so gap_ms is pure idle cooling!
            sync_fn()
            if cur_gap_ms > 0.0:
                sleep_fn(cur_gap_ms)
            if use_dist:
                db.barrier()
            e0 = event_factory()
            e1 = event_factory()
            e0.record()
            fa_runner(q, k, v, o, ws)
            e1.record()
            sync_fn()
            total_fa_calls += 1
            local_ms = float(e0.elapsed_time(e1))
            dt_wall = max(0.0, time.perf_counter() - t_c0)
            est_call_s = max(est_call_s, dt_wall)
            if not use_dist:
                return local_ms, local_ms, local_ms, 0.0
            _require(comm_t is not None and comm_g is not None, "CAL_V8 comm_t missing")
            comm_t[0] = local_ms
            db.all_gather(comm_g, comm_t)
            t0_v, t1_v = float(comm_g[0].item()), float(comm_g[1].item())
            return t0_v, t1_v, max(t0_v, t1_v), abs(t0_v - t1_v)

        def _measure_pair(
            pair: PairPlan,
            n_iters: Optional[int] = None,
            *,
            cur_gap_ms: Optional[float] = None,
            force_refill: bool = False,
            use_min_filter: bool = False,
        ) -> Tuple[bool, float, float, float]:
            nonlocal total_fa_calls, est_call_s
            g_ms = float(eff_gap_ms if cur_gap_ms is None else cur_gap_ms)
            my_off = pair[my_rank] if use_dist else pair[0]
            q, k, v, o, ws = _prep_views(my_off, force_refill=force_refill)
            for _ in range(max(0, int(warmup_iters))):
                if _budget_expired(need_calls=1, reserve_s=est_call_s):
                    return False, 0.0, 0.0, 0.0
                t_w0 = time.perf_counter()
                fa_runner(q, k, v, o, ws)
                sync_fn()
                total_fa_calls += 1
                est_call_s = max(est_call_s, max(0.0, time.perf_counter() - t_w0))
            iters = max(1, int(runoff_iters if n_iters is None else n_iters))
            t0s: List[float] = []
            t1s: List[float] = []
            mxs: List[float] = []
            for it_i in range(iters):
                if it_i > 0 and force_refill:
                    q, k, v, o, ws = _prep_views(my_off, force_refill=True)
                if _budget_expired(need_calls=1, reserve_s=est_call_s):
                    return False, 0.0, 0.0, 0.0
                t0_v, t1_v, mx_v, _sk_v = _timed_once(q, k, v, o, ws, cur_gap_ms=g_ms)
                t0s.append(t0_v)
                t1s.append(t1_v)
                mxs.append(mx_v)
            if use_min_filter and len(t0s) >= 2:
                med_t0 = float(min(t0s))
                med_t1 = float(min(t1s))
                if not use_dist:
                    return True, med_t0, med_t0, med_t0
                mins = [min(a, b) for a, b in zip(t0s, t1s)]
                obj = float(min(mxs)) + 0.02 * float(min(mins))
                return True, med_t0, med_t1, obj
            med_t0 = float(statistics.median(t0s))
            med_t1 = float(statistics.median(t1s))
            if not use_dist:
                return True, med_t0, med_t0, med_t0
            mins = [min(a, b) for a, b in zip(t0s, t1s)]
            obj = float(statistics.median(mxs)) + 0.02 * float(statistics.median(mins))
            return True, med_t0, med_t1, obj

        if honor_caller_gap:
            eff_preheat = max(0, int(preheat_iters))
        elif _is_followup_shape:
            eff_preheat = max(0, _env_int("V25_CAL_V8_PREHEAT_NEXT", 2))
        else:
            p0_floor = max(0, _env_int("V25_CAL_V8_PREHEAT0", 24))
            eff_preheat = max(int(preheat_iters), p0_floor)
            if hard_call_cap is not None and hard_call_cap < 170:
                eff_preheat = min(eff_preheat, 12)
        if hard_call_cap is not None:
            eff_preheat = min(eff_preheat, max(0, hard_call_cap - _pair_cost(sweep_iters) - min_recheck_reserve))
        if eff_preheat > 0:
            qp, kp, vp, op, wsp = _prep_views((0, 0, 0, 0), force_refill=(periodic_tile_bytes == 0))
            ran_preheat = False
            for _ in range(eff_preheat):
                if _budget_expired(
                    need_calls=1 + _pair_cost(sweep_iters),
                    reserve_s=est_call_s + _pair_est_s(sweep_iters),
                ):
                    break
                t_p0 = time.perf_counter()
                fa_runner(qp, kp, vp, op, wsp)
                sync_fn()
                total_fa_calls += 1
                est_call_s = max(est_call_s, max(0.0, time.perf_counter() - t_p0))
                ran_preheat = True
            if ran_preheat:
                sync_fn()

        base_pair: PairPlan = ((0, 0, 0, 0), (0, 0, 0, 0))
        inc_pair: PairPlan = base_pair
        coarse_ms: Dict[int, float] = {}
        fine_ms: Dict[int, float] = {}
        v_sweep_ms: Dict[int, float] = {}
        k_sweep_ms: Dict[int, float] = {}
        q_sweep_ms: Dict[int, float] = {}
        worst_ms = 0.0
        baseline_measured = False
        r0_coarse_top_ws: List[int] = [0]
        r1_coarse_top_ws: List[int] = [0]
        # Track top unique finalist pairs seen across Stages 1-6 by RELATIVE gain vs stage anchor
        # (higher is better — immune to cold->hot thermal drift across stages!)
        finalist_gains: Dict[PairPlan, float] = {}
        stage_incumbents: List[PairPlan] = []

        def _record_finalist(p: PairPlan, rel_gain_ms: float) -> None:
            if p == base_pair:
                return
            prev = finalist_gains.get(p)
            if prev is None or rel_gain_ms > prev:
                finalist_gains[p] = float(rel_gain_ms)

        def _record_stage_winner(p: PairPlan) -> None:
            if p != base_pair and p not in stage_incumbents:
                stage_incumbents.append(p)

        def _run_bracketed_pair_stage(
            anchor: PairPlan,
            cands: List[PairPlan],
            *,
            n_iters: int,
            record_dict: Optional[Dict[int, float]] = None,
            key_fn: Optional[Callable[[PairPlan], int]] = None,
            do_paired_runoff: bool = False,
            reserve_calls: int = 0,
            capture_top_ws: bool = False,
            use_min_filter: bool = False,
        ) -> Tuple[bool, PairPlan, float, float, float, float]:
            nonlocal worst_ms, r0_coarse_top_ws, r1_coarse_top_ws
            if _budget_expired(need_calls=_pair_cost(n_iters), reserve_s=_pair_est_s(n_iters)):
                return False, anchor, 0.0, 0.0, 0.0, 0.0
            ok_a0, a0_t0, a0_t1, a0_obj = _measure_pair(anchor, n_iters=n_iters, use_min_filter=use_min_filter)
            if not ok_a0:
                return False, anchor, 0.0, 0.0, 0.0, 0.0
            worst_ms = max(worst_ms, a0_t0 if my_rank == 0 else a0_t1)

            eval_list = [c for c in cands if c != anchor]
            raw: List[Tuple[int, PairPlan, float, float, float]] = [(0, anchor, a0_t0, a0_t1, a0_obj)]
            recheck_s = float(min_recheck_reserve) * est_call_s
            for idx, c in enumerate(eval_list, start=1):
                if _budget_expired(
                    need_calls=2 * _pair_cost(n_iters) + int(reserve_calls),
                    reserve_s=2.0 * _pair_est_s(n_iters) + recheck_s,
                ):
                    break
                ok_c, t0_v, t1_v, obj_v = _measure_pair(c, n_iters=n_iters, use_min_filter=use_min_filter)
                if not ok_c:
                    break
                worst_ms = max(worst_ms, t0_v if my_rank == 0 else t1_v)
                raw.append((idx, c, t0_v, t1_v, obj_v))

            n_eval_done = len(raw) - 1
            if n_eval_done > 0:
                if _budget_expired(need_calls=_pair_cost(n_iters), reserve_s=_pair_est_s(n_iters)):
                    anc_loc = a0_t0 if my_rank == 0 else a0_t1
                    return False, anchor, anc_loc, a0_obj, anc_loc, a0_obj
                ok_a1, a1_t0, a1_t1, a1_obj = _measure_pair(anchor, n_iters=n_iters, use_min_filter=use_min_filter)
                if not ok_a1:
                    anc_loc = a0_t0 if my_rank == 0 else a0_t1
                    return False, anchor, anc_loc, a0_obj, anc_loc, a0_obj
                worst_ms = max(worst_ms, a1_t0 if my_rank == 0 else a1_t1)
                n_steps = float(n_eval_done + 1)
                slope_obj = (a1_obj - a0_obj) / n_steps
                slope_t0 = (a1_t0 - a0_t0) / n_steps
                slope_t1 = (a1_t1 - a0_t1) / n_steps
                anc_mid_loc = 0.5 * ((a0_t0 + a1_t0) if my_rank == 0 else (a0_t1 + a1_t1))
                anc_mid_obj = 0.5 * (a0_obj + a1_obj)
            else:
                slope_obj = slope_t0 = slope_t1 = 0.0
                anc_mid_loc = a0_t0 if my_rank == 0 else a0_t1
                anc_mid_obj = a0_obj

            best_p = anchor
            best_adj = a0_obj
            best_loc = anc_mid_loc
            best_obj = anc_mid_obj
            r0_ranked: List[Tuple[float, OffsetQuad]] = []
            r1_ranked: List[Tuple[float, OffsetQuad]] = []

            for idx, p, t0_v, t1_v, obj_v in raw:
                adj_obj = obj_v - idx * slope_obj
                adj_t0 = t0_v - idx * slope_t0
                adj_t1 = t1_v - idx * slope_t1
                if record_dict is not None and key_fn is not None:
                    record_dict[key_fn(p)] = adj_obj
                _record_finalist(p, a0_obj - adj_obj)
                r0_ranked.append((adj_t0, p[0]))
                r1_ranked.append((adj_t1, p[1]))
                if adj_obj < best_adj - 1e-6:
                    best_adj = adj_obj
                    best_p = p
                    best_loc = adj_t0 if my_rank == 0 else adj_t1
                    best_obj = obj_v

            r0_ranked.sort(key=lambda x: (x[0], x[1]))
            r1_ranked.sort(key=lambda x: (x[0], x[1]))
            r0_uniq = list(dict.fromkeys([off for _, off in r0_ranked]))
            r1_uniq = list(dict.fromkeys([off for _, off in r1_ranked]))

            if capture_top_ws:
                topk = max(1, int(fine_top_k_valleys))
                r0_coarse_top_ws = list(dict.fromkeys([off[0] for off in r0_uniq]))[:topk]
                r1_coarse_top_ws = list(dict.fromkeys([off[0] for off in r1_uniq]))[:topk]

            if do_paired_runoff and paired_mode and len(raw) >= 2 and not budget_stopped:
                b0 = r0_uniq[0]
                s0 = r0_uniq[1] if len(r0_uniq) > 1 else b0
                b1 = r1_uniq[0]
                s1 = r1_uniq[1] if len(r1_uniq) > 1 else b1
                _record_finalist((b0, b1), a0_obj - best_adj)
                plan_raw = build_paired_runoff_plan(best_p, (b0, b1), (s0, s1))
                plan_trimmed = _trim_stage_cands(
                    best_p, plan_raw, reserve_calls=min_recheck_reserve, n_iters=runoff_iters,
                )
                if len(plan_trimmed) > 1 and not _budget_expired(
                    need_calls=3 * _pair_cost(runoff_iters) + min_recheck_reserve,
                    reserve_s=3.0 * _pair_est_s(runoff_iters) + float(min_recheck_reserve) * est_call_s,
                ):
                    plan_sync = _broadcast_plan(plan_trimmed)
                    if len(plan_sync) > 1:
                        rok, rp, rloc, robj, _, _ = _run_bracketed_pair_stage(
                            plan_sync[0],
                            plan_sync,
                            n_iters=runoff_iters,
                            do_paired_runoff=False,
                            reserve_calls=min_recheck_reserve,
                        )
                        if rok:
                            best_p, best_loc, best_obj = rp, rloc, robj

            return True, best_p, best_loc, best_obj, anc_mid_loc, anc_mid_obj

        # Stage 1: Full-span 8 MiB Coarse WS sweep (2-iter min-filter rejects single-call 750W DVFS spikes!)
        stage1_iters = max(2, sweep_iters) if (hard_call_cap is None or hard_call_cap >= 180) else sweep_iters
        step_c = max(1, int(coarse_step_mib)) * MIB
        ws_coarse_offs = list(range(0, self.ws_span_bytes + 1, step_c))
        if 0 not in ws_coarse_offs:
            ws_coarse_offs.insert(0, 0)
        c1_raw: List[PairPlan] = [((wo, 0, 0, 0), (wo, 0, 0, 0)) for wo in ws_coarse_offs]
        c1 = _broadcast_plan(
            _trim_stage_cands(
                base_pair, c1_raw, reserve_calls=min_recheck_reserve, n_iters=stage1_iters, allow_anchor_only=True
            )
        )
        default_ms = default_obj = best_loc = best_obj = 0.0
        if c1:
            ok1, p1, loc1, obj1, def_m, def_o = _run_bracketed_pair_stage(
                base_pair,
                c1,
                n_iters=stage1_iters,
                record_dict=coarse_ms,
                key_fn=lambda p: p[0][0] // MIB,
                do_paired_runoff=(len(c1) > 1),
                reserve_calls=min_recheck_reserve,
                capture_top_ws=True,
                use_min_filter=(stage1_iters >= 2),
            )
            if ok1 or def_m > 0.0:
                baseline_measured = True
                default_ms, default_obj = def_m, def_o
                best_loc, best_obj = (loc1, obj1) if ok1 else (def_m, def_o)
                if ok1:
                    inc_pair = p1
                    _record_stage_winner(inc_pair)
        else:
            budget_stopped = True
            if stop_reason == "completed":
                stop_reason = "deadline" if (deadline is not None and time.perf_counter() >= deadline) else "call_cap"

        # Stage 2: Top-2 Valley Fine WS sweep
        if fine_step_mib > 0 and fine_radius_mib > 0 and self.ws_span_bytes > 0 and not budget_stopped:
            fstep = max(1, int(fine_step_mib)) * MIB
            frad = max(0, int(fine_radius_mib)) * MIB
            deltas = list(range(-frad, frad + 1, fstep))
            w0_centers = list(dict.fromkeys([inc_pair[0][0]] + r0_coarse_top_ws))[:max(1, int(fine_top_k_valleys))]
            w1_centers = list(dict.fromkeys([inc_pair[1][0]] + r1_coarse_top_ws))[:max(1, int(fine_top_k_valleys))]
            r0_fine = list(dict.fromkeys(_clamp_aligned(ctr + d, 0, self.ws_span_bytes) for ctr in w0_centers for d in deltas))
            r1_fine = list(dict.fromkeys(_clamp_aligned(ctr + d, 0, self.ws_span_bytes) for ctr in w1_centers for d in deltas))
            max_len = max(len(r0_fine), len(r1_fine))
            c2_raw = list(dict.fromkeys([
                (
                    (r0_fine[min(i, len(r0_fine) - 1)], inc_pair[0][1], inc_pair[0][2], inc_pair[0][3]),
                    (r1_fine[min(i, len(r1_fine) - 1)], inc_pair[1][1], inc_pair[1][2], inc_pair[1][3]),
                )
                for i in range(max_len)
            ]))
            c2 = _broadcast_plan(_trim_stage_cands(inc_pair, c2_raw, reserve_calls=min_recheck_reserve, n_iters=sweep_iters))
            if len(c2) > 1:
                ok2, p2, loc2, obj2, _, _ = _run_bracketed_pair_stage(
                    inc_pair, c2, n_iters=sweep_iters, record_dict=fine_ms, key_fn=lambda p: p[0][0] // MIB,
                    do_paired_runoff=True, reserve_calls=min_recheck_reserve,
                )
                if ok2:
                    inc_pair, best_loc, best_obj = p2, loc2, obj2
                    _record_stage_winner(inc_pair)
        else:
            fine_ms = dict(coarse_ms)

        # Stage 3: Full MiB-scale V sweep (2-iter min-filter rejects single-call DVFS spikes!)
        axis_iters = max(2, sweep_iters) if (hard_call_cap is None or hard_call_cap >= 200) else sweep_iters
        if self.v_pad_bytes > 0 and v_step_mib > 0 and not budget_stopped:
            v_offs = sorted(set(range(0, self.v_pad_bytes + 1, int(v_step_mib) * MIB)) | {0})
            c3_raw = list(dict.fromkeys([
                ((inc_pair[0][0], vo, inc_pair[0][2], inc_pair[0][3]), (inc_pair[1][0], vo, inc_pair[1][2], inc_pair[1][3]))
                for vo in v_offs
            ]))
            c3 = _broadcast_plan(_trim_stage_cands(inc_pair, c3_raw, reserve_calls=min_recheck_reserve, n_iters=axis_iters))
            if len(c3) > 1:
                ok3, p3, loc3, obj3, _, _ = _run_bracketed_pair_stage(
                    inc_pair, c3, n_iters=axis_iters, record_dict=v_sweep_ms, key_fn=lambda p: p[0][1] // MIB,
                    do_paired_runoff=True, reserve_calls=min_recheck_reserve, use_min_filter=(axis_iters >= 2),
                )
                if ok3:
                    inc_pair, best_loc, best_obj = p3, loc3, obj3
                    _record_stage_winner(inc_pair)

        # Stage 4: Full MiB-scale K sweep
        if self.k_pad_bytes >= MIB and k_step_mib > 0 and not budget_stopped:
            k_offs = sorted(set(range(0, self.k_pad_bytes + 1, int(k_step_mib) * MIB)) | {0})
            c4k_raw = list(dict.fromkeys([
                ((inc_pair[0][0], inc_pair[0][1], ko, inc_pair[0][3]), (inc_pair[1][0], inc_pair[1][1], ko, inc_pair[1][3]))
                for ko in k_offs
            ]))
            c4k = _broadcast_plan(_trim_stage_cands(inc_pair, c4k_raw, reserve_calls=min_recheck_reserve, n_iters=axis_iters))
            if len(c4k) > 1:
                ok4k, p4k, loc4k, obj4k, _, _ = _run_bracketed_pair_stage(
                    inc_pair, c4k, n_iters=axis_iters, record_dict=k_sweep_ms, key_fn=lambda p: p[0][2] // MIB,
                    do_paired_runoff=True, reserve_calls=min_recheck_reserve, use_min_filter=(axis_iters >= 2),
                )
                if ok4k:
                    inc_pair, best_loc, best_obj = p4k, loc4k, obj4k
                    _record_stage_winner(inc_pair)

        # Stage 5: Full MiB-scale Q sweep
        if self.q_pad_bytes >= MIB and q_step_mib > 0 and not budget_stopped:
            q_offs = sorted(set(range(0, self.q_pad_bytes + 1, int(q_step_mib) * MIB)) | {0})
            c5q_raw = list(dict.fromkeys([
                ((inc_pair[0][0], inc_pair[0][1], inc_pair[0][2], qo), (inc_pair[1][0], inc_pair[1][1], inc_pair[1][2], qo))
                for qo in q_offs
            ]))
            c5q = _broadcast_plan(_trim_stage_cands(inc_pair, c5q_raw, reserve_calls=min_recheck_reserve, n_iters=axis_iters))
            if len(c5q) > 1:
                ok5q, p5q, loc5q, obj5q, _, _ = _run_bracketed_pair_stage(
                    inc_pair, c5q, n_iters=axis_iters, record_dict=q_sweep_ms, key_fn=lambda p: p[0][3] // MIB,
                    do_paired_runoff=True, reserve_calls=min_recheck_reserve, use_min_filter=(axis_iters >= 2),
                )
                if ok5q:
                    inc_pair, best_loc, best_obj = p5q, loc5q, obj5q
                    _record_stage_winner(inc_pair)

        # Stage 6A/B/C: Sub-MiB V/WS/K polish
        for dims_cfg in (
            (self.v_pad_bytes > 0 and bool(fine_v_kib_deltas), fine_v_kib_deltas, 1, self.v_pad_bytes),
            (self.ws_span_bytes > 0 and bool(fine_ws_kib_deltas), fine_ws_kib_deltas, 0, self.ws_span_bytes),
            (self.k_pad_bytes > 0 and bool(fine_k_kib_cands), fine_k_kib_cands, 2, self.k_pad_bytes),
        ):
            enabled_s, deltas_kib, axis_idx, hi_b = dims_cfg
            if enabled_s and not budget_stopped:
                b0_a, b1_a = inc_pair[0][axis_idx], inc_pair[1][axis_idx]
                c6_raw: List[PairPlan] = []
                for dk in deltas_kib:
                    l0 = list(inc_pair[0])
                    l1 = list(inc_pair[1])
                    l0[axis_idx] = _clamp_aligned(b0_a + int(dk) * KIB, 0, hi_b)
                    l1[axis_idx] = _clamp_aligned(b1_a + int(dk) * KIB, 0, hi_b)
                    c6_raw.append((tuple(l0), tuple(l1)))  # type: ignore[arg-type]
                c6_raw = list(dict.fromkeys(c6_raw))
                c6 = _broadcast_plan(_trim_stage_cands(inc_pair, c6_raw, reserve_calls=min_recheck_reserve, n_iters=sweep_iters))
                if len(c6) > 1:
                    ok6, p6, loc6, obj6, _, _ = _run_bracketed_pair_stage(
                        inc_pair, c6, n_iters=sweep_iters, do_paired_runoff=True, reserve_calls=min_recheck_reserve,
                    )
                    if ok6:
                        inc_pair, best_loc, best_obj = p6, loc6, obj6
                        _record_stage_winner(inc_pair)

        # Stage 7 (`CAL_V8.1`): Symmetric Hot Multi-Finalist Interleaved ABBA Runoff!
        # Rank finalists by relative gain vs stage anchor (immune to cold->hot drift!), prioritizing:
        #   1) final multi-axis `inc_pair`,
        #   2) DISTINCT WS valleys ranked by relative gain,
        #   3) recent multi-axis stage incumbents (e.g., Stage 5/4/3 winners if Stage 6 noise regressed).
        ranked_runners = [p for p, _ in sorted(finalist_gains.items(), key=lambda kv: (-kv[1], kv[0]))]
        cand_finalists_raw: List[PairPlan] = []
        seen_ws_pairs: set[Tuple[int, int]] = set()
        if inc_pair != base_pair:
            cand_finalists_raw.append(inc_pair)
            seen_ws_pairs.add((inc_pair[0][0], inc_pair[1][0]))
        # Reserve 1 slot for the previous multi-axis stage incumbent (protects against noisy Stage-6 sub-MiB drift!)
        for sp in reversed(stage_incumbents):
            if sp != base_pair and sp not in cand_finalists_raw:
                cand_finalists_raw.append(sp)
                seen_ws_pairs.add((sp[0][0], sp[1][0]))
                break
        for rp in ranked_runners:
            if len(cand_finalists_raw) >= eff_max_finalists - 1:
                break
            if rp == base_pair or rp in cand_finalists_raw:
                continue
            ws_pair = (rp[0][0], rp[1][0])
            if ws_pair not in seen_ws_pairs:
                cand_finalists_raw.append(rp)
                seen_ws_pairs.add(ws_pair)
        if len(cand_finalists_raw) < eff_max_finalists - 1:
            for sp in reversed(stage_incumbents):
                if sp != base_pair and sp not in cand_finalists_raw:
                    cand_finalists_raw.append(sp)
                    if len(cand_finalists_raw) >= eff_max_finalists - 1:
                        break
        if len(cand_finalists_raw) < eff_max_finalists - 1:
            for rp in ranked_runners:
                if rp != base_pair and rp not in cand_finalists_raw:
                    cand_finalists_raw.append(rp)
                    if len(cand_finalists_raw) >= eff_max_finalists - 1:
                        break
        cand_finalists = _broadcast_plan(cand_finalists_raw)

        recheck_base_ms = default_ms
        recheck_best_ms = best_loc
        full_recheck_done = False
        hot_paired_gain = 0.0
        hot_pos_pairs = 0
        hot_total_pairs = 0
        hot_winner_rank = 0
        finalists_tested = 0
        best_seen_gain = 0.0
        best_seen_pos = 0
        seen_any_finalist = False
        force_hot_refill = (refill_mode in ("symmetric_always", "hot_producer"))

        needs_recheck = (len(cand_finalists) > 0) and (requested_pairs > 0)
        if needs_recheck:
            # Evaluate each finalist symmetrically against `base_pair` (base ALWAYS refilled identically to cand!)
            best_fin_pair: PairPlan = base_pair
            best_fin_gain: float = -1e9
            best_fin_loc: float = default_ms
            best_fin_obj: float = default_obj
            best_fin_base_loc: float = default_ms
            best_fin_pos: int = 0
            best_fin_idx: int = 0

            for f_idx, cand_pair in enumerate(cand_finalists, start=1):
                need_c = 2 * requested_pairs
                if hard_call_cap is not None and (hard_call_cap - total_fa_calls) < need_c:
                    break
                if _budget_expired(need_calls=need_c, reserve_s=float(need_c) * est_call_s):
                    break

                b_locs: List[float] = []
                c_locs: List[float] = []
                b_objs: List[float] = []
                c_objs: List[float] = []
                pair_diffs: List[float] = []
                aborted = False

                for p_idx in range(requested_pairs):
                    if _budget_expired(need_calls=2, reserve_s=2.0 * est_call_s):
                        aborted = True
                        break
                    order = (base_pair, cand_pair) if (p_idx % 2 == 0) else (cand_pair, base_pair)
                    res_pair: Dict[int, Tuple[float, float]] = {}
                    for slot_tag, pair_c in enumerate(order):
                        if _budget_expired(need_calls=1, reserve_s=est_call_s):
                            aborted = True
                            break
                        my_off = pair_c[my_rank] if use_dist else pair_c[0]
                        # BUG FIX #2: Symmetric refill on BOTH base and cand EVERY SINGLE CALL!
                        q, k, v, o, ws = _prep_views(my_off, force_refill=force_hot_refill)
                        t0_v, t1_v, mx_v, _sk_v = _timed_once(q, k, v, o, ws, cur_gap_ms=float(hot_gap_ms))
                        loc_v = t0_v if my_rank == 0 else t1_v
                        obj_v = (mx_v + 0.02 * min(t0_v, t1_v)) if use_dist else loc_v
                        is_base = 0 if pair_c == base_pair else 1
                        res_pair[is_base] = (loc_v, obj_v)
                    if aborted or 0 not in res_pair or 1 not in res_pair:
                        aborted = True
                        break
                    bl, bo = res_pair[0]
                    cl, co = res_pair[1]
                    b_locs.append(bl)
                    c_locs.append(cl)
                    b_objs.append(bo)
                    c_objs.append(co)
                    pair_diffs.append(bo - co)

                if not aborted and len(pair_diffs) == requested_pairs:
                    finalists_tested += 1
                    full_recheck_done = True
                    med_gain = float(statistics.median(pair_diffs))
                    mean_gain = float(sum(pair_diffs) / float(len(pair_diffs)))
                    pos_cnt = sum(1 for d in pair_diffs if d > 0.0)
                    b_med = float(statistics.median(b_locs))
                    c_med = float(statistics.median(c_locs))
                    c_obj = float(statistics.median(c_objs))
                    if (not seen_any_finalist) or (med_gain > best_seen_gain):
                        seen_any_finalist = True
                        best_seen_gain = med_gain
                        best_seen_pos = pos_cnt
                    if f_idx == 1:
                        recheck_base_ms = b_med
                    req_pos = min(int(min_positive_pairs), requested_pairs)
                    passes_std = (med_gain >= float(min_gain_ms) and pos_cnt >= req_pos and mean_gain > 0.0)
                    passes_strong_sawtooth = (
                        requested_pairs >= 6
                        and med_gain >= max(0.15, float(min_gain_ms) * 3.0)
                        and pos_cnt >= max(3, requested_pairs // 2)
                        and mean_gain >= float(min_gain_ms)
                    )
                    if (passes_std or passes_strong_sawtooth) and med_gain > best_fin_gain:
                        best_fin_gain = med_gain
                        best_fin_pair = cand_pair
                        best_fin_loc = c_med
                        best_fin_obj = c_obj
                        best_fin_base_loc = b_med
                        best_fin_pos = pos_cnt
                        best_fin_idx = f_idx

            if full_recheck_done:
                hot_total_pairs = requested_pairs
                if best_fin_pair != base_pair:
                    inc_pair = best_fin_pair
                    best_loc = best_fin_loc
                    best_obj = best_fin_obj
                    recheck_base_ms = best_fin_base_loc
                    recheck_best_ms = best_fin_loc
                    hot_paired_gain = best_fin_gain
                    hot_pos_pairs = best_fin_pos
                    hot_winner_rank = best_fin_idx
                else:
                    inc_pair = base_pair
                    best_loc = recheck_base_ms
                    best_obj = default_obj
                    recheck_best_ms = recheck_base_ms
                    hot_paired_gain = 0.0
                    hot_pos_pairs = 0
                    hot_winner_rank = 0

        if owns_stim and stim_q is not None:
            del stim_q, stim_k, stim_v

        cache_key = self._cache_key(s_val, config_key, eff_pad_class)
        prev_cached = self._s_calib_cache.get(cache_key)
        unrechecked_reject = needs_recheck and (not full_recheck_done)
        if unrechecked_reject and stop_reason == "completed":
            stop_reason = "recheck_skipped"

        completed = bool(baseline_measured and full_recheck_done) if needs_recheck else bool(baseline_measured and not budget_stopped)
        can_commit = completed

        if can_commit:
            my_best = inc_pair[my_rank] if use_dist else inc_pair[0]
            peer_best = inc_pair[1 - my_rank] if use_dist else inc_pair[0]
            self.best_ws_off, self.best_v_off, self.best_k_off, self.best_q_off = my_best
            self.ws_offset_bytes, self.v_offset_bytes, self.k_offset_bytes, self.q_offset_bytes = my_best
            self._s_calib_cache[cache_key] = my_best
            self.calibrated = True
            paired_indep = bool(use_dist and inc_pair[0] != inc_pair[1])
        else:
            fallback = prev_cached if prev_cached is not None else (0, 0, 0, 0)
            my_best = peer_best = fallback
            self.best_ws_off, self.best_v_off, self.best_k_off, self.best_q_off = my_best
            self.ws_offset_bytes, self.v_offset_bytes, self.k_offset_bytes, self.q_offset_bytes = my_best
            best_loc = default_ms
            best_obj = default_obj
            recheck_best_ms = default_ms
            paired_indep = False

        rep = L2CalibrationReport(
            rank=self.rank,
            ws_bytes=self.ws_bytes,
            arena_span_mib=self.ws_span_mib,
            v_pad_mib=self.v_pad_mib,
            best_ws_off_bytes=my_best[0],
            best_v_off_bytes=my_best[1],
            default_ms=default_ms,
            best_ms=best_loc,
            worst_ms=max(worst_ms, default_ms),
            gain_vs_default_ms=default_ms - best_loc,
            gain_vs_worst_ms=max(worst_ms, default_ms) - best_loc,
            coarse_ms=coarse_ms,
            fine_ms=fine_ms,
            v_sweep_ms=v_sweep_ms,
            s_cal=s_val,
            best_k_off_bytes=my_best[2],
            peer_ws_off_bytes=peer_best[0],
            peer_v_off_bytes=peer_best[1],
            peer_k_off_bytes=peer_best[2],
            joint_obj_ms=best_obj,
            recheck_baseline_ms=recheck_base_ms,
            recheck_best_ms=recheck_best_ms,
            total_fa_calls=total_fa_calls,
            elapsed_s=time.perf_counter() - t_start,
            budget_stopped=budget_stopped,
            paired_independent=paired_indep,
            completed=completed,
            recheck_completed=full_recheck_done,
            stop_reason=stop_reason,
            k_pad_mib=self.k_pad_mib,
            q_pad_mib=self.q_pad_mib,
            best_q_off_bytes=my_best[3],
            peer_q_off_bytes=peer_best[3],
            k_sweep_ms=k_sweep_ms,
            q_sweep_ms=q_sweep_ms,
            pad_class=eff_pad_class,
            hot_runoff_finalists=finalists_tested,
            hot_paired_gain_ms=hot_paired_gain,
            hot_positive_pairs=hot_pos_pairs,
            hot_total_pairs=hot_total_pairs,
            hot_winner_rank=hot_winner_rank,
            refill_mode=refill_mode,
            eff_gap_ms=eff_gap_ms,
            best_cand_gain_ms=(hot_paired_gain if hot_winner_rank > 0 else best_seen_gain),
            best_cand_pos_pairs=(hot_pos_pairs if hot_winner_rank > 0 else best_seen_pos),
        )
        self.report = rep
        self.last_report = rep
        return rep

    def ensure_calibrated(
        self,
        s_fa: int,
        fa_runner: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], None],
        *,
        config_key: Optional[str] = None,
        pad: Optional[int] = None,
        pad_class: Optional[int] = None,
        dist_backend: Any = None,
        **kwargs,
    ) -> Optional[L2CalibrationReport]:
        pc = pad_to_class(pad) if pad_class is None else int(pad_class)
        key = self._cache_key(s_fa, config_key, pc)
        hit = int(key in self._s_calib_cache)
        db = dist if dist_backend is None else dist_backend
        joint = (
            bool(kwargs.get("joint_dual_die", True))
            and db.is_available()
            and db.is_initialized()
            and db.get_world_size() == 2
        )
        if joint:
            hit_t = torch.tensor([hit], device=self.device, dtype=torch.int32)
            db.all_reduce(hit_t, op=db.ReduceOp.MIN)
            hit = int(hit_t.item())
        if hit:
            offs = self._s_calib_cache[key]
            self.best_ws_off, self.best_v_off, self.best_k_off, self.best_q_off = offs
            self.ws_offset_bytes, self.v_offset_bytes, self.k_offset_bytes, self.q_offset_bytes = offs
            return None
        return self.calibrate(
            s_fa, fa_runner, config_key=config_key, pad=pad, pad_class=pc, dist_backend=dist_backend, **kwargs
        )

    def calibrate_shapes(
        self,
        shapes: Iterable[int],
        fa_runner_factory: Callable[[int], Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], None]],
        *,
        total_budget_s: float = 120.0,
        max_total_fa_calls: int = 1200,
        coarse_step_mib: int = 8,
        fine_step_mib: int = 2,
        fine_radius_mib: int = 4,
        v_step_mib: int = 8,
        k_step_mib: int = 8,
        q_step_mib: int = 4,
        fine_v_kib_deltas: Tuple[int, ...] = (-64, 0, 64),
        fine_ws_kib_deltas: Tuple[int, ...] = (-256, -64, 0, 64, 256),
        fine_k_kib_cands: Tuple[int, ...] = (0, 64, 256),
        preheat_iters: int = 12,
        warmup_iters: int = 0,
        measure_iters: int = 2,
        coarse_measure_iters: int = 1,
        recheck_pairs: int = 6,
        gap_ms: float = 0.0,
        hot_gap_ms: float = 0.0,
        max_finalists: int = 4,
        refill_mode: str = "periodic_zero_copy",
        dist_backend: Any = None,
        **kwargs,
    ) -> Dict[int, L2CalibrationReport]:
        t0 = time.perf_counter()
        db = dist if dist_backend is None else dist_backend
        joint_dual_die = bool(kwargs.get("joint_dual_die", True))
        use_dist = (
            joint_dual_die
            and db.is_available()
            and db.is_initialized()
            and db.get_world_size() == 2
        )
        shape_list = [int(s) for s in shapes]
        self.precheck_for_calibration(shape_list, joint_dual_die=joint_dual_die, dist_backend=dist_backend)
        if refill_mode == "periodic_zero_copy":
            self._cal83_periodic_tile_bytes = self._prefill_periodic_arena()

        reports: Dict[int, L2CalibrationReport] = {}
        n_shapes = max(1, len(shape_list))
        calls_used = 0
        min_req_calls = max(0, int(warmup_iters)) + max(1, min(int(measure_iters), int(coarse_measure_iters)))
        soft_budget_s = (float(total_budget_s) - 0.50) if float(total_budget_s) > 1.5 else float(total_budget_s)

        for idx, s_fa in enumerate(shape_list):
            rem_s = (t0 + soft_budget_s) - time.perf_counter()
            if use_dist:
                rem_t = torch.tensor([rem_s], device=self.device, dtype=torch.float32)
                db.all_reduce(rem_t, op=db.ReduceOp.MIN)
                rem_s = float(rem_t.item())

            per_shape_calls: Optional[int] = None
            stop_now = False
            if rem_s <= 0.0 or (idx > 0 and rem_s <= 0.05):
                stop_now = True
            if max_total_fa_calls > 0:
                remaining_calls = int(max_total_fa_calls) - calls_used
                if remaining_calls < min_req_calls:
                    stop_now = True
                else:
                    per_shape_calls = remaining_calls // (n_shapes - idx)
                    if per_shape_calls < min_req_calls:
                        per_shape_calls = remaining_calls
            if use_dist:
                st_t = torch.tensor([0 if stop_now else 1], device=self.device, dtype=torch.int32)
                db.all_reduce(st_t, op=db.ReduceOp.MIN)
                stop_now = bool(int(st_t.item()) == 0)
            if stop_now:
                break

            per_shape_deadline = time.perf_counter() + max(0.0, rem_s) / float(n_shapes - idx)
            rep = self.calibrate(
                s_fa,
                fa_runner_factory(s_fa),
                coarse_step_mib=coarse_step_mib,
                fine_step_mib=fine_step_mib,
                fine_radius_mib=fine_radius_mib,
                v_step_mib=v_step_mib,
                k_step_mib=k_step_mib,
                q_step_mib=q_step_mib,
                fine_v_kib_deltas=fine_v_kib_deltas,
                fine_ws_kib_deltas=fine_ws_kib_deltas,
                fine_k_kib_cands=fine_k_kib_cands,
                preheat_iters=preheat_iters,
                warmup_iters=warmup_iters,
                measure_iters=measure_iters,
                coarse_measure_iters=coarse_measure_iters,
                recheck_pairs=recheck_pairs,
                gap_ms=gap_ms,
                hot_gap_ms=hot_gap_ms,
                max_finalists=max_finalists,
                refill_mode=refill_mode,
                max_fa_calls=per_shape_calls,
                dist_backend=dist_backend,
                _deadline_mono=per_shape_deadline,
                _is_followup_shape=(idx > 0),
                **kwargs,
            )
            calls_used += rep.total_fa_calls
            reports[s_fa] = rep
        return reports


def env_l2_coloring_enabled() -> bool:
    return os.environ.get("V16_L2_WS_COLORING", "0").strip() == "1"
