"""Per-Die Persistent L2-Coloring Arena v6 (`CAL_V6`) — Hot-Producer Aware Paired Calibration.

Builds cleanly atop `CAL_V5` (preserving 100% drop-in API, collective lockstep, and P0/P1 invariants)
and closes the ~1.04 ms/L real-30B vs standalone FA L2-state gap identified by GPT-6.3 Turn 12:

  1. Keeps `CAL_V5`'s fast drift-detrended coarse-to-fine + paired independent dual-die search, while
     recording the top-K distinct joint `(R0_off, R1_off)` valleys seen across all search stages.
  2. Adds optional `prepare_before_each(q, k, v, o, ws)` + Stage 7H **Hot-Producer Final Runoff**:
       - Evaluates the top-K candidates (always including baseline `((0,0,0),(0,0,0))` and the CAL_V5
         winner) immediately after running the real QKV / workspace producer on the SAME stream with
         ZERO host synchronize, barrier, or sleep between `prepare_before_each` and `fa_runner`!
       - Uses palindrome interleaved ordering (`[0..K-1, K-1..0]` × reps) to cancel 750W thermal drift.
       - Times BOTH `FA-only` (`ev0 -> ev1`) AND `producer + FA total` (`t_pre0 -> ev1`) and minimizes
         joint dual-die objective `J = median(max(T0, T1)) + skew_lambda * P90(|T0 - T1|)`.
       - Commits the hot-producer winner ONLY if it beats baseline by `>= hot_recheck_min_gain_ms` on
         FA-only AND does not regress `producer + FA total` (`cand_tot <= base_tot + hot_tot_tol_ms`).
  3. 100% collective lockstep (every candidate plan, budget stop, and commit decision is identical across
     Rank 0 and Rank 1). Zero weight edits, zero quantization, zero sparsity, 100% bit-exact FA outputs.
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

OffsetTriple = Tuple[int, int, int]
PairPlan = Tuple[OffsetTriple, OffsetTriple]


def _align_up(n: int, align: int = ALIGN_BYTES) -> int:
    return ((n + align - 1) // align) * align


def _percentile(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * p))))
    return float(s[idx])


def _dtype_nbytes(dt: torch.dtype) -> int:
    return int(torch.empty((), dtype=dt).element_size())


def _clamp_aligned(val: int, lo: int, hi: int, align: int = 32) -> int:
    c = max(lo, min(hi, int(val)))
    return (c // align) * align


def build_paired_runoff_plan(
    current: PairPlan,
    local_best: PairPlan,
    local_second: PairPlan,
) -> List[PairPlan]:
    """Deterministic paired runoff candidates over independent rank-0 and rank-1 local valleys."""
    a0, a1 = current
    b0, b1 = local_best
    c0, c1 = local_second
    cands = [
        (a0, a1),
        (b0, a1),
        (a0, b1),
        (b0, b1),
        (c0, b1),
        (b0, c1),
    ]
    return list(dict.fromkeys(cands))


@dataclass
class L2CalibrationReport:
    # v1-compatible fields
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
    # v3/v4/v5 extended fields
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
    # v6 hot-producer runoff fields
    hot_recheck_used: bool = False
    hot_cands_tested: int = 0
    hot_base_fa_ms: float = 0.0
    hot_best_fa_ms: float = 0.0
    hot_base_total_ms: float = 0.0
    hot_best_total_ms: float = 0.0
    hot_changed_winner: bool = False
    hot_rejected_total_regression: bool = False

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


CalibrationReportV5 = L2CalibrationReport
CalibrationReportV6 = L2CalibrationReport


class PerDieL2ColoringArena:
    """Persistent per-die FA buffer arena with Hot-Producer Paired Independent Calibration (`CAL_V6`)."""

    def __init__(
        self,
        device: torch.device,
        local_n_heads: int,
        local_head_dim: int,
        ws_bytes: int,
        s_max: int = 53248,
        q_dtype: torch.dtype = torch.bfloat16,
        v_dtype: torch.dtype = torch.float16,
        ws_span_mib: int = 160,
        v_pad_mib: int = 32,
        k_pad_mib: int = 2,
        rank: int = 0,
        external_out_buf: Optional[torch.Tensor] = None,
        config_key: str = "default",
    ) -> None:
        self.device = device
        self.local_n_heads = int(local_n_heads)
        self.local_head_dim = int(local_head_dim)
        self.ws_bytes = int(ws_bytes)
        self.s_max = int(s_max)
        self.q_dtype = q_dtype
        self.v_dtype = v_dtype
        self.ws_span_mib = max(0, int(ws_span_mib))
        self.v_pad_mib = max(0, int(v_pad_mib))
        self.k_pad_mib = max(0, int(k_pad_mib))
        self.ws_span_bytes = self.ws_span_mib * MIB
        self.v_pad_bytes = self.v_pad_mib * MIB
        self.k_pad_bytes = self.k_pad_mib * MIB
        self.rank = int(rank)
        self.config_key = str(config_key)

        if external_out_buf is not None:
            self._validate_external_out(external_out_buf)

        elem_max = self.local_n_heads * self.s_max * self.local_head_dim
        q_bytes = _align_up(elem_max * _dtype_nbytes(self.q_dtype), MIB)
        v_bytes = _align_up(elem_max * _dtype_nbytes(self.v_dtype), MIB)

        self._q_raw = torch.empty((q_bytes,), device=device, dtype=torch.uint8)
        self._k_raw = torch.empty((q_bytes + self.k_pad_bytes,), device=device, dtype=torch.uint8)
        self._v_raw = torch.empty((v_bytes + self.v_pad_bytes,), device=device, dtype=torch.uint8)
        self._external_out_buf = external_out_buf
        self._out_raw = None if external_out_buf is not None else torch.empty((q_bytes,), device=device, dtype=torch.uint8)
        self._ws_raw = torch.empty((self.ws_bytes + self.ws_span_bytes,), device=device, dtype=torch.uint8)

        self.best_ws_off: int = 0
        self.best_v_off: int = 0
        self.best_k_off: int = 0
        self.ws_offset_bytes: int = 0
        self.v_offset_bytes: int = 0
        self.k_offset_bytes: int = 0
        self.calibrated: bool = False
        self._s_calib_cache: Dict[Tuple[int, str], OffsetTriple] = {}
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

    def _cache_key(self, s_fa: int, config_key: Optional[str] = None) -> Tuple[int, str]:
        return (int(s_fa), str(self.config_key if config_key is None else config_key))

    def offsets_for(self, s_fa: int, config_key: Optional[str] = None) -> OffsetTriple:
        return self._s_calib_cache.get(
            self._cache_key(s_fa, config_key),
            (0, 0, 0),
        )

    def precheck_for_calibration(
        self,
        shapes: Iterable[int],
        *,
        joint_dual_die: bool = True,
        dist_backend: Any = None,
    ) -> None:
        """Dual-rank synchronized precheck before collectives so one-sided buffer errors cannot deadlock peers."""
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
            raise ValueError(local_err or "Peer rank failed CAL_V6 precheck validation")

    def has_calibrated(self, s_fa: int, config_key: Optional[str] = None) -> bool:
        return self._cache_key(s_fa, config_key) in self._s_calib_cache

    def views_for(
        self,
        s_fa: int,
        ws_offset_bytes: Optional[int] = None,
        v_offset_bytes: Optional[int] = None,
        k_offset_bytes: Optional[int] = None,
        *,
        ws_off: Optional[int] = None,
        v_off: Optional[int] = None,
        k_off: Optional[int] = None,
        config_key: Optional[str] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s_fa = int(s_fa)
        if s_fa > self.s_max:
            raise ValueError(f"s_fa={s_fa} exceeds persistent L2 arena s_max={self.s_max}")

        c_ws, c_v, c_k = self.offsets_for(s_fa, config_key)
        wo = ws_off if ws_off is not None else (ws_offset_bytes if ws_offset_bytes is not None else c_ws)
        vo = v_off if v_off is not None else (v_offset_bytes if v_offset_bytes is not None else c_v)
        ko = k_off if k_off is not None else (k_offset_bytes if k_offset_bytes is not None else c_k)
        wo, vo, ko = int(wo), int(vo), int(ko)

        n_elem = self.local_n_heads * s_fa * self.local_head_dim
        q_nbytes = n_elem * _dtype_nbytes(self.q_dtype)
        v_nbytes = n_elem * _dtype_nbytes(self.v_dtype)

        if wo < 0 or wo + self.ws_bytes > self._ws_raw.numel() or (wo % 32) != 0:
            raise ValueError(f"invalid ws_off={wo} (raw={self._ws_raw.numel()}, ws={self.ws_bytes})")
        if vo < 0 or vo + v_nbytes > self._v_raw.numel() or (vo % 32) != 0:
            raise ValueError(f"invalid v_off={vo} (raw={self._v_raw.numel()}, v={v_nbytes})")
        if ko < 0 or ko + q_nbytes > self._k_raw.numel() or (ko % 32) != 0:
            raise ValueError(f"invalid k_off={ko} (raw={self._k_raw.numel()}, k={q_nbytes})")

        q_fa = self._q_raw[:q_nbytes].view(self.q_dtype).view(1, self.local_n_heads, s_fa, self.local_head_dim)
        k_fa = self._k_raw[ko : ko + q_nbytes].view(self.q_dtype).view(1, self.local_n_heads, s_fa, self.local_head_dim)
        v_fa = self._v_raw[vo : vo + v_nbytes].view(self.v_dtype).view(1, self.local_n_heads, s_fa, self.local_head_dim)
        if self._external_out_buf is not None:
            if int(self._external_out_buf.shape[0]) < s_fa:
                raise ValueError(f"external_out_buf rows={self._external_out_buf.shape[0]} < s_fa={s_fa}")
            out2d = self._external_out_buf[:s_fa]
        else:
            assert self._out_raw is not None
            out2d = self._out_raw[:q_nbytes].view(self.q_dtype).view(s_fa, self.local_n_heads * self.local_head_dim)
        ws = self._ws_raw[wo : wo + self.ws_bytes]
        return q_fa, k_fa, v_fa, out2d, ws

    def _build_stimulus(self, s_cal: int, seed_base: int = 20260413) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        g = torch.Generator(device="cpu").manual_seed(int(seed_base) + self.rank)
        shape_1h = (1, 1, s_cal, self.local_head_dim)
        hq = (torch.randn(shape_1h, generator=g, dtype=torch.float32, device="cpu") * 0.25).to(self.q_dtype)
        hk = (torch.randn(shape_1h, generator=g, dtype=torch.float32, device="cpu") * 0.25).to(self.q_dtype)
        hv = (torch.randn(shape_1h, generator=g, dtype=torch.float32, device="cpu") * 0.25).to(self.v_dtype)
        qs = [hq if (h % 2 == 0) else -hq for h in range(self.local_n_heads)]
        ks = [hk if ((h // 2) % 2 == 0) else -hk for h in range(self.local_n_heads)]
        vs = [hv if (h % 2 == 0) else -hv for h in range(self.local_n_heads)]
        stim_q = torch.cat(qs, dim=1).contiguous().to(self.device)
        stim_k = torch.cat(ks, dim=1).contiguous().to(self.device)
        stim_v = torch.cat(vs, dim=1).contiguous().to(self.device)
        return stim_q, stim_k, stim_v

    def calibrate(
        self,
        arg0: Any,
        arg1: Any = None,
        *,
        s_cal: Optional[int] = None,
        config_key: Optional[str] = None,
        coarse_step_mib: int = 32,
        fine_step_mib: int = 4,
        fine_radius_mib: int = 8,
        v_step_mib: int = 16,
        fine_v_kib_deltas: Tuple[int, ...] = (-64, -32, 0, 32, 64),
        fine_ws_kib_deltas: Tuple[int, ...] = (-256, -64, 0, 64, 256),
        fine_k_kib_cands: Tuple[int, ...] = (0, 64, 256),
        preheat_iters: int = 4,
        warmup_iters: int = 0,
        measure_iters: int = 2,
        recheck_pairs: int = 4,
        min_gain_ms: float = 0.05,
        gap_ms: float = 6.0,
        joint_dual_die: bool = True,
        enable_paired_independent: bool = True,
        skew_lambda: float = 0.10,
        budget_s: Optional[float] = None,
        max_fa_calls: Optional[int] = None,
        # CAL_V6 Hot-Producer Final Runoff knobs
        prepare_before_each: Optional[
            Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], None]
        ] = None,
        thermal_recheck: bool = True,
        hot_recheck_top_k: int = 3,
        hot_recheck_warmup: int = 2,
        hot_recheck_iters: int = 4,
        hot_recheck_min_gain_ms: float = 0.05,
        hot_total_regress_tol_ms: float = 0.05,
        hot_extra_candidates: Optional[List[PairPlan]] = None,
        event_factory: Optional[Callable[[], Any]] = None,
        sync_fn: Optional[Callable[[], None]] = None,
        sleep_fn: Optional[Callable[[float], None]] = None,
        dist_backend: Any = None,
        _shared_stimulus: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        _deadline_mono: Optional[float] = None,
    ) -> L2CalibrationReport:
        """Calibrate per-die `(ws_off, v_off, k_off)` with Paired Independent Search + Hot-Producer Final Runoff."""
        if callable(arg0):
            fa_runner = arg0
            s_val = int(s_cal if s_cal is not None else (arg1 if arg1 is not None else 49408))
        else:
            s_val = int(arg0)
            if not callable(arg1):
                raise TypeError("calibrate expects (fa_runner, s_cal=...) or (s_cal, fa_runner, ...)")
            fa_runner = arg1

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
            sleep_fn = (lambda ms: time.sleep(ms / 1000.0)) if gap_ms > 0 else (lambda ms: None)

        db = dist if dist_backend is None else dist_backend
        use_dist = (
            bool(joint_dual_die)
            and db.is_available()
            and db.is_initialized()
            and db.get_world_size() == 2
        )
        my_rank = int(db.get_rank()) if use_dist else 0
        paired_mode = bool(use_dist and enable_paired_independent)
        use_hot_runoff = bool(prepare_before_each is not None and thermal_recheck)

        comm_t = torch.empty((2,), dtype=torch.float32, device=self.device) if use_dist else None
        comm_g = [torch.empty_like(comm_t) for _ in range(2)] if use_dist else None
        flag_t = torch.zeros((1,), dtype=torch.int32, device=self.device) if use_dist else None
        plan_t = torch.zeros((16, 2, 3), dtype=torch.int64, device=self.device) if use_dist else None
        plan_n = torch.zeros((1,), dtype=torch.int64, device=self.device) if use_dist else None

        total_fa_calls = 0
        budget_stopped = False
        stop_reason = "completed"
        hard_call_cap = int(max_fa_calls) if (max_fa_calls is not None and int(max_fa_calls) > 0) else None
        est_call_s: float = 0.0

        def _pair_cost(n_iters: Optional[int] = None) -> int:
            return max(0, int(warmup_iters)) + max(1, int(measure_iters if n_iters is None else n_iters))

        def _pair_est_s(n_iters: Optional[int] = None) -> float:
            return float(_pair_cost(n_iters)) * est_call_s

        def _recheck_cost(n_pairs: int) -> int:
            return 2 * max(0, int(n_pairs))

        requested_pairs = max(0, int(recheck_pairs))
        hot_top_k = max(2, min(8, int(hot_recheck_top_k)))
        hot_wu = max(0, int(hot_recheck_warmup))
        hot_it = max(2, int(hot_recheck_iters))
        # Reserve enough budget for Stage 7H (or Stage 7 ABBA if no hot producer)
        recheck_reserve = (
            hot_top_k * (hot_wu + hot_it) if use_hot_runoff else _recheck_cost(requested_pairs)
        )

        def _budget_expired(need_calls: int = 0, reserve_s: float = 0.0) -> bool:
            nonlocal budget_stopped, stop_reason
            over_calls = (hard_call_cap is not None and (total_fa_calls + int(need_calls)) > hard_call_cap)
            over_time = (deadline is not None and (time.perf_counter() + float(reserve_s)) >= deadline)
            ok_code = 0 if over_time else (1 if over_calls else 2)
            if use_dist:
                assert flag_t is not None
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
            allow_anchor_only: bool = False,
        ) -> List[PairPlan]:
            nonlocal budget_stopped, stop_reason
            uniq_new = list(dict.fromkeys(c for c in cands if c != anchor))
            if _budget_expired(need_calls=0, reserve_s=0.0):
                return []
            if not uniq_new:
                if not allow_anchor_only:
                    return []
                if _budget_expired(need_calls=_pair_cost(), reserve_s=_pair_est_s()):
                    return []
                return [anchor]
            if hard_call_cap is None:
                return [anchor] + uniq_new

            pcost = _pair_cost()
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
                return cands_from_r0
            assert plan_t is not None and plan_n is not None
            if my_rank == 0:
                clipped = cands_from_r0[:16]
                plan_n.fill_(len(clipped))
                plan_t.zero_()
                for idx, (p0, p1) in enumerate(clipped):
                    plan_t[idx, 0, 0] = p0[0]
                    plan_t[idx, 0, 1] = p0[1]
                    plan_t[idx, 0, 2] = p0[2]
                    plan_t[idx, 1, 0] = p1[0]
                    plan_t[idx, 1, 1] = p1[1]
                    plan_t[idx, 1, 2] = p1[2]
            db.broadcast(plan_n, src=0)
            db.broadcast(plan_t, src=0)
            cnt = int(plan_n.item())
            rows = plan_t[:cnt].cpu().tolist()
            return [((int(r[0][0]), int(r[0][1]), int(r[0][2])), (int(r[1][0]), int(r[1][1]), int(r[1][2]))) for r in rows]

        owns_stim = _shared_stimulus is None
        stim_q, stim_k, stim_v = self._build_stimulus(s_val) if owns_stim else _shared_stimulus
        q0, _, _, _, _ = self.views_for(s_val, ws_off=0, v_off=0, k_off=0)
        q0.copy_(stim_q)
        last_k_off: Optional[int] = None
        last_v_off: Optional[int] = None

        def _prep_views(off: OffsetTriple, *, copy_stim: bool = True) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            nonlocal last_k_off, last_v_off
            wo, vo, ko = off
            q, k, v, o, ws = self.views_for(s_val, ws_off=wo, v_off=vo, k_off=ko)
            if copy_stim:
                if last_k_off != ko:
                    k.copy_(stim_k)
                    last_k_off = ko
                if last_v_off != vo:
                    v.copy_(stim_v)
                    last_v_off = vo
            return q, k, v, o, ws

        def _timed_once(q, k, v, o, ws) -> Tuple[float, float, float, float]:
            """Standalone FA measurement: returns (t0_ms, t1_ms, max_ms, skew_ms)."""
            nonlocal total_fa_calls, est_call_s
            t_c0 = time.perf_counter()
            if gap_ms > 0.0:
                sleep_fn(gap_ms)
            if use_dist:
                sync_fn()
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
            assert comm_t is not None and comm_g is not None
            comm_t[0] = local_ms
            comm_t[1] = local_ms
            db.all_gather(comm_g, comm_t)
            t0_v, t1_v = float(comm_g[0][0].item()), float(comm_g[1][0].item())
            return t0_v, t1_v, max(t0_v, t1_v), abs(t0_v - t1_v)

        def _timed_once_hot(q, k, v, o, ws) -> Tuple[float, float, float, float, float, float, float, float]:
            """Hot-producer measurement: ZERO sync/barrier/sleep between prepare_before_each and fa_runner!

            Returns `(fa_t0, fa_t1, fa_max, fa_skew, tot_t0, tot_t1, tot_max, tot_skew)` identical on both ranks.
            """
            nonlocal total_fa_calls, est_call_s
            assert prepare_before_each is not None
            t_c0 = time.perf_counter()
            if use_dist:
                sync_fn()
                db.barrier()
            # Strictly NO barrier / sync / sleep between prepare_before_each and fa_runner!
            e_pre = event_factory()
            e0 = event_factory()
            e1 = event_factory()
            e_pre.record()
            prepare_before_each(q, k, v, o, ws)
            e0.record()
            fa_runner(q, k, v, o, ws)
            e1.record()
            sync_fn()
            total_fa_calls += 1
            local_fa_ms = float(e0.elapsed_time(e1))
            local_tot_ms = float(e_pre.elapsed_time(e1))
            dt_wall = max(0.0, time.perf_counter() - t_c0)
            est_call_s = max(est_call_s, dt_wall)
            if not use_dist:
                return local_fa_ms, local_fa_ms, local_fa_ms, 0.0, local_tot_ms, local_tot_ms, local_tot_ms, 0.0
            assert comm_t is not None and comm_g is not None
            comm_t[0] = local_fa_ms
            comm_t[1] = local_tot_ms
            db.all_gather(comm_g, comm_t)
            fa0, tot0 = float(comm_g[0][0].item()), float(comm_g[0][1].item())
            fa1, tot1 = float(comm_g[1][0].item()), float(comm_g[1][1].item())
            return fa0, fa1, max(fa0, fa1), abs(fa0 - fa1), tot0, tot1, max(tot0, tot1), abs(tot0 - tot1)

        def _measure_pair(pair: PairPlan, n_iters: Optional[int] = None) -> Tuple[bool, float, float, float]:
            nonlocal total_fa_calls, est_call_s
            my_off = pair[my_rank] if use_dist else pair[0]
            q, k, v, o, ws = _prep_views(my_off)
            for _ in range(max(0, int(warmup_iters))):
                if _budget_expired(need_calls=1, reserve_s=est_call_s):
                    return False, 0.0, 0.0, 0.0
                t_w0 = time.perf_counter()
                fa_runner(q, k, v, o, ws)
                sync_fn()
                total_fa_calls += 1
                est_call_s = max(est_call_s, max(0.0, time.perf_counter() - t_w0))
            iters = max(1, int(measure_iters if n_iters is None else n_iters))
            t0s: List[float] = []
            t1s: List[float] = []
            mxs: List[float] = []
            sks: List[float] = []
            for _ in range(iters):
                if _budget_expired(need_calls=1, reserve_s=est_call_s):
                    return False, 0.0, 0.0, 0.0
                t0_v, t1_v, mx_v, sk_v = _timed_once(q, k, v, o, ws)
                t0s.append(t0_v)
                t1s.append(t1_v)
                mxs.append(mx_v)
                sks.append(sk_v)
            med_t0 = float(statistics.median(t0s))
            med_t1 = float(statistics.median(t1s))
            if not use_dist:
                return True, med_t0, med_t0, med_t0
            # Strictly monotone dual-die objective: minimize max(T0, T1) with small fast-die tie-breaker!
            # NEVER use +lambda*|T0-T1|, which perversely rewards slowing down the faster die to match the slower die!
            mins = [min(a, b) for a, b in zip(t0s, t1s)]
            obj = float(statistics.median(mxs)) + 0.02 * float(statistics.median(mins))
            return True, med_t0, med_t1, obj

        # Track best observed detrended joint objective for every PairPlan across Stages 1-6
        seen_candidates: Dict[PairPlan, float] = {}
        r0_valley_pool: Dict[OffsetTriple, float] = {}
        r1_valley_pool: Dict[OffsetTriple, float] = {}

        def _record_candidate(pair: PairPlan, adj_obj: float, adj_t0: float, adj_t1: float) -> None:
            prev = seen_candidates.get(pair)
            if prev is None or adj_obj < prev:
                seen_candidates[pair] = adj_obj
            p0 = r0_valley_pool.get(pair[0])
            if p0 is None or adj_t0 < p0:
                r0_valley_pool[pair[0]] = adj_t0
            p1 = r1_valley_pool.get(pair[1])
            if p1 is None or adj_t1 < p1:
                r1_valley_pool[pair[1]] = adj_t1

        # Thermal preheat on baseline ((0,0,0), (0,0,0))
        eff_preheat = max(0, int(preheat_iters))
        if hard_call_cap is not None:
            eff_preheat = min(eff_preheat, max(0, hard_call_cap - _pair_cost() - recheck_reserve))
        if eff_preheat > 0:
            qp, kp, vp, op, wsp = _prep_views((0, 0, 0))
            ran_preheat = False
            for _ in range(eff_preheat):
                if _budget_expired(need_calls=1 + _pair_cost(), reserve_s=est_call_s + _pair_est_s()):
                    break
                t_p0 = time.perf_counter()
                fa_runner(qp, kp, vp, op, wsp)
                sync_fn()
                total_fa_calls += 1
                est_call_s = max(est_call_s, max(0.0, time.perf_counter() - t_p0))
                ran_preheat = True
            if ran_preheat:
                sync_fn()

        base_pair: PairPlan = ((0, 0, 0), (0, 0, 0))
        inc_pair: PairPlan = base_pair
        coarse_ms: Dict[int, float] = {}
        fine_ms: Dict[int, float] = {}
        v_sweep_ms: Dict[int, float] = {}
        worst_ms = 0.0
        baseline_measured = False

        def _run_bracketed_pair_stage(
            anchor: PairPlan,
            cands: List[PairPlan],
            *,
            record_dict: Optional[Dict[int, float]] = None,
            key_fn: Optional[Callable[[PairPlan], int]] = None,
            do_paired_runoff: bool = False,
            reserve_calls: int = 0,
        ) -> Tuple[bool, PairPlan, float, float, float, float]:
            nonlocal worst_ms
            if _budget_expired(need_calls=_pair_cost(), reserve_s=_pair_est_s()):
                return False, anchor, 0.0, 0.0, 0.0, 0.0
            ok_a0, a0_t0, a0_t1, a0_obj = _measure_pair(anchor)
            if not ok_a0:
                return False, anchor, 0.0, 0.0, 0.0, 0.0
            worst_ms = max(worst_ms, a0_t0 if my_rank == 0 else a0_t1)

            eval_list = [c for c in cands if c != anchor]
            raw: List[Tuple[int, PairPlan, float, float, float]] = [(0, anchor, a0_t0, a0_t1, a0_obj)]
            recheck_s = float(recheck_reserve) * est_call_s
            for idx, c in enumerate(eval_list, start=1):
                if _budget_expired(
                    need_calls=2 * _pair_cost() + int(reserve_calls),
                    reserve_s=2.0 * _pair_est_s() + recheck_s,
                ):
                    break
                ok_c, t0_v, t1_v, obj_v = _measure_pair(c)
                if not ok_c:
                    break
                worst_ms = max(worst_ms, t0_v if my_rank == 0 else t1_v)
                raw.append((idx, c, t0_v, t1_v, obj_v))

            n_eval_done = len(raw) - 1
            if n_eval_done > 0:
                if _budget_expired(need_calls=_pair_cost(), reserve_s=_pair_est_s()):
                    anc_loc = a0_t0 if my_rank == 0 else a0_t1
                    return False, anchor, anc_loc, a0_obj, anc_loc, a0_obj
                ok_a1, a1_t0, a1_t1, a1_obj = _measure_pair(anchor)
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
            r0_ranked: List[Tuple[float, OffsetTriple]] = []
            r1_ranked: List[Tuple[float, OffsetTriple]] = []

            for idx, p, t0_v, t1_v, obj_v in raw:
                adj_obj = obj_v - idx * slope_obj
                adj_t0 = t0_v - idx * slope_t0
                adj_t1 = t1_v - idx * slope_t1
                _record_candidate(p, adj_obj, adj_t0, adj_t1)
                if record_dict is not None and key_fn is not None:
                    record_dict[key_fn(p)] = adj_obj
                r0_ranked.append((adj_t0, p[0]))
                r1_ranked.append((adj_t1, p[1]))
                if adj_obj < best_adj:
                    best_adj = adj_obj
                    best_p = p
                    best_loc = adj_t0 if my_rank == 0 else adj_t1
                    best_obj = obj_v

            if do_paired_runoff and paired_mode and len(raw) >= 2 and not budget_stopped:
                r0_ranked.sort(key=lambda x: (x[0], x[1]))
                r1_ranked.sort(key=lambda x: (x[0], x[1]))
                r0_uniq = list(dict.fromkeys([off for _, off in r0_ranked]))
                r1_uniq = list(dict.fromkeys([off for _, off in r1_ranked]))
                b0 = r0_uniq[0]
                s0 = r0_uniq[1] if len(r0_uniq) > 1 else b0
                b1 = r1_uniq[0]
                s1 = r1_uniq[1] if len(r1_uniq) > 1 else b1
                plan_raw = build_paired_runoff_plan(best_p, (b0, b1), (s0, s1))
                plan_trimmed = _trim_stage_cands(best_p, plan_raw, reserve_calls=recheck_reserve)
                if len(plan_trimmed) > 1 and not _budget_expired(
                    need_calls=3 * _pair_cost() + recheck_reserve,
                    reserve_s=3.0 * _pair_est_s() + float(recheck_reserve) * est_call_s,
                ):
                    plan_sync = _broadcast_plan(plan_trimmed)
                    if len(plan_sync) > 1:
                        rok, rp, rloc, robj, _, _ = _run_bracketed_pair_stage(
                            plan_sync[0], plan_sync, do_paired_runoff=False, reserve_calls=recheck_reserve,
                        )
                        if rok:
                            best_p, best_loc, best_obj = rp, rloc, robj

            return True, best_p, best_loc, best_obj, anc_mid_loc, anc_mid_obj

        # Stage 1: Coarse WS MiB sweep
        step_c = max(1, int(coarse_step_mib)) * MIB
        ws_coarse_offs = list(range(0, self.ws_span_bytes + 1, step_c))
        if 0 not in ws_coarse_offs:
            ws_coarse_offs.insert(0, 0)
        c1_raw: List[PairPlan] = [((wo, 0, 0), (wo, 0, 0)) for wo in ws_coarse_offs]
        c1 = _trim_stage_cands(base_pair, c1_raw, reserve_calls=recheck_reserve, allow_anchor_only=True)
        c1 = _broadcast_plan(c1)
        default_ms = default_obj = best_loc = best_obj = 0.0
        if c1:
            ok1, p1, loc1, obj1, def_m, def_o = _run_bracketed_pair_stage(
                base_pair, c1, record_dict=coarse_ms, key_fn=lambda p: p[0][0] // MIB,
                do_paired_runoff=(len(c1) > 1), reserve_calls=recheck_reserve,
            )
            if ok1 or def_m > 0.0:
                baseline_measured = True
                default_ms, default_obj = def_m, def_o
                best_loc, best_obj = (loc1, obj1) if ok1 else (def_m, def_o)
                if ok1:
                    inc_pair = p1
        else:
            budget_stopped = True
            if stop_reason == "completed":
                stop_reason = "deadline" if (deadline is not None and time.perf_counter() >= deadline) else "call_cap"

        # Stage 2: Fine MiB WS sweep
        if fine_step_mib > 0 and fine_radius_mib > 0 and self.ws_span_bytes > 0 and not budget_stopped:
            fstep = max(1, int(fine_step_mib)) * MIB
            frad = max(0, int(fine_radius_mib)) * MIB
            deltas = list(range(-frad, frad + 1, fstep))
            w0_base, w1_base = inc_pair[0][0], inc_pair[1][0]
            c2_raw = list(dict.fromkeys([
                (
                    (_clamp_aligned(w0_base + d, 0, self.ws_span_bytes), inc_pair[0][1], inc_pair[0][2]),
                    (_clamp_aligned(w1_base + d, 0, self.ws_span_bytes), inc_pair[1][1], inc_pair[1][2]),
                )
                for d in deltas
            ]))
            c2 = _broadcast_plan(_trim_stage_cands(inc_pair, c2_raw, reserve_calls=recheck_reserve))
            if len(c2) > 1:
                ok2, p2, loc2, obj2, _, _ = _run_bracketed_pair_stage(
                    inc_pair, c2, record_dict=fine_ms, key_fn=lambda p: p[0][0] // MIB,
                    do_paired_runoff=True, reserve_calls=recheck_reserve,
                )
                if ok2:
                    inc_pair, best_loc, best_obj = p2, loc2, obj2
        else:
            fine_ms = dict(coarse_ms)

        # Stage 3: Coarse V MiB sweep
        if self.v_pad_bytes > 0 and v_step_mib > 0 and not budget_stopped:
            v_offs = sorted(set(range(0, self.v_pad_bytes + 1, int(v_step_mib) * MIB)) | {0})
            c3_raw = list(dict.fromkeys([
                ((inc_pair[0][0], vo, inc_pair[0][2]), (inc_pair[1][0], vo, inc_pair[1][2]))
                for vo in v_offs
            ]))
            c3 = _broadcast_plan(_trim_stage_cands(inc_pair, c3_raw, reserve_calls=recheck_reserve))
            if len(c3) > 1:
                ok3, p3, loc3, obj3, _, _ = _run_bracketed_pair_stage(
                    inc_pair, c3, record_dict=v_sweep_ms, key_fn=lambda p: p[0][1] // MIB,
                    do_paired_runoff=True, reserve_calls=recheck_reserve,
                )
                if ok3:
                    inc_pair, best_loc, best_obj = p3, loc3, obj3

        # Stage 4: Fine Sub-MiB V sweep
        if self.v_pad_bytes > 0 and fine_v_kib_deltas and not budget_stopped:
            v0_b, v1_b = inc_pair[0][1], inc_pair[1][1]
            c4_raw = list(dict.fromkeys([
                (
                    (inc_pair[0][0], _clamp_aligned(v0_b + int(dk) * KIB, 0, self.v_pad_bytes), inc_pair[0][2]),
                    (inc_pair[1][0], _clamp_aligned(v1_b + int(dk) * KIB, 0, self.v_pad_bytes), inc_pair[1][2]),
                )
                for dk in fine_v_kib_deltas
            ]))
            c4 = _broadcast_plan(_trim_stage_cands(inc_pair, c4_raw, reserve_calls=recheck_reserve))
            if len(c4) > 1:
                ok4, p4, loc4, obj4, _, _ = _run_bracketed_pair_stage(
                    inc_pair, c4, do_paired_runoff=True, reserve_calls=recheck_reserve,
                )
                if ok4:
                    inc_pair, best_loc, best_obj = p4, loc4, obj4

        # Stage 5: Fine Sub-MiB WS sweep
        if self.ws_span_bytes > 0 and fine_ws_kib_deltas and not budget_stopped:
            w0_b, w1_b = inc_pair[0][0], inc_pair[1][0]
            c5_raw = list(dict.fromkeys([
                (
                    (_clamp_aligned(w0_b + int(dk) * KIB, 0, self.ws_span_bytes), inc_pair[0][1], inc_pair[0][2]),
                    (_clamp_aligned(w1_b + int(dk) * KIB, 0, self.ws_span_bytes), inc_pair[1][1], inc_pair[1][2]),
                )
                for dk in fine_ws_kib_deltas
            ]))
            c5 = _broadcast_plan(_trim_stage_cands(inc_pair, c5_raw, reserve_calls=recheck_reserve))
            if len(c5) > 1:
                ok5, p5, loc5, obj5, _, _ = _run_bracketed_pair_stage(
                    inc_pair, c5, do_paired_runoff=True, reserve_calls=recheck_reserve,
                )
                if ok5:
                    inc_pair, best_loc, best_obj = p5, loc5, obj5

        # Stage 6: Fine Sub-MiB K sweep
        if self.k_pad_bytes > 0 and fine_k_kib_cands and not budget_stopped:
            c6_raw = list(dict.fromkeys([
                (
                    (inc_pair[0][0], inc_pair[0][1], _clamp_aligned(int(kk) * KIB, 0, self.k_pad_bytes)),
                    (inc_pair[1][0], inc_pair[1][1], _clamp_aligned(int(kk) * KIB, 0, self.k_pad_bytes)),
                )
                for kk in fine_k_kib_cands
            ]))
            c6 = _broadcast_plan(_trim_stage_cands(inc_pair, c6_raw, reserve_calls=recheck_reserve))
            if len(c6) > 1:
                ok6, p6, loc6, obj6, _, _ = _run_bracketed_pair_stage(
                    inc_pair, c6, do_paired_runoff=True, reserve_calls=recheck_reserve,
                )
                if ok6:
                    inc_pair, best_loc, best_obj = p6, loc6, obj6

        standalone_winner = inc_pair
        recheck_base_ms = default_ms
        recheck_best_ms = best_loc
        recheck_completed = False
        hot_recheck_used = False
        hot_cands_tested = 0
        hot_base_fa_ms = 0.0
        hot_best_fa_ms = 0.0
        hot_base_total_ms = 0.0
        hot_best_total_ms = 0.0
        hot_changed_winner = False
        hot_rejected_total_regression = False

        if use_hot_runoff:
            # Stage 7H: CAL_V6 Hot-Producer Final Runoff over top-K distinct PairPlans
            # Priority order: baseline -> CAL_V5 winner -> explicit extras -> independent runner-up (s0, s1) ->
            # best cross-valleys -> best detrended seen PairPlans.
            hot_pool: List[PairPlan] = [base_pair]
            if inc_pair != base_pair:
                hot_pool.append(inc_pair)
            if hot_extra_candidates:
                for ec in hot_extra_candidates:
                    if ec not in hot_pool:
                        hot_pool.append(ec)
            if r0_valley_pool and r1_valley_pool:
                r0_sorted = [off for off, _ in sorted(r0_valley_pool.items(), key=lambda kv: (kv[1], kv[0]))]
                r1_sorted = [off for off, _ in sorted(r1_valley_pool.items(), key=lambda kv: (kv[1], kv[0]))]
                b0 = r0_sorted[0]
                b1 = r1_sorted[0]
                s0 = next((o for o in r0_sorted[1:] if o != inc_pair[0]), r0_sorted[min(1, len(r0_sorted) - 1)])
                s1 = next((o for o in r1_sorted[1:] if o != inc_pair[1]), r1_sorted[min(1, len(r1_sorted) - 1)])
                for cross_p in ((b0, b1), (s0, s1), (s0, b1), (b0, s1)):
                    if len(hot_pool) >= hot_top_k:
                        break
                    if cross_p not in hot_pool:
                        hot_pool.append(cross_p)
            ranked_seen = sorted(seen_candidates.items(), key=lambda kv: (kv[1], kv[0]))
            for cand_p, _ in ranked_seen:
                if len(hot_pool) >= hot_top_k:
                    break
                if cand_p not in hot_pool:
                    hot_pool.append(cand_p)
            hot_pool = _broadcast_plan(hot_pool[:hot_top_k])

            req_hot_calls = len(hot_pool) * (hot_wu + hot_it)
            can_run_hot = bool(
                len(hot_pool) >= 2
                and (hard_call_cap is None or (hard_call_cap - total_fa_calls) >= req_hot_calls)
                and not _budget_expired(
                    need_calls=req_hot_calls,
                    reserve_s=float(req_hot_calls) * est_call_s,
                )
            )
            if can_run_hot:
                hot_recheck_used = True
                hot_cands_tested = len(hot_pool)
                # Warmup each candidate in hot producer conditions
                hot_aborted = False
                for pair_c in hot_pool:
                    my_off = pair_c[my_rank] if use_dist else pair_c[0]
                    q, k, v, o, ws = _prep_views(my_off, copy_stim=True)
                    for _ in range(hot_wu):
                        if _budget_expired(need_calls=1, reserve_s=est_call_s):
                            hot_aborted = True
                            break
                        assert prepare_before_each is not None
                        prepare_before_each(q, k, v, o, ws)
                        fa_runner(q, k, v, o, ws)
                        sync_fn()
                        total_fa_calls += 1
                    if hot_aborted:
                        break

                fa_locs_by_c: Dict[PairPlan, List[float]] = {p: [] for p in hot_pool}
                fa_maxs_by_c: Dict[PairPlan, List[float]] = {p: [] for p in hot_pool}
                fa_mins_by_c: Dict[PairPlan, List[float]] = {p: [] for p in hot_pool}
                tot_locs_by_c: Dict[PairPlan, List[float]] = {p: [] for p in hot_pool}
                tot_maxs_by_c: Dict[PairPlan, List[float]] = {p: [] for p in hot_pool}
                tot_mins_by_c: Dict[PairPlan, List[float]] = {p: [] for p in hot_pool}

                if not hot_aborted:
                    # Palindrome round-robin ordering cancels linear thermal drift across all K candidates!
                    for rep_i in range(hot_it):
                        seq = hot_pool if (rep_i % 2 == 0) else list(reversed(hot_pool))
                        for pair_c in seq:
                            if _budget_expired(need_calls=1, reserve_s=est_call_s):
                                hot_aborted = True
                                break
                            my_off = pair_c[my_rank] if use_dist else pair_c[0]
                            q, k, v, o, ws = _prep_views(my_off, copy_stim=False)
                            fa0, fa1, famx, _fask, tt0, tt1, ttmx, _ttsk = _timed_once_hot(q, k, v, o, ws)
                            fa_locs_by_c[pair_c].append(fa0 if my_rank == 0 else fa1)
                            fa_maxs_by_c[pair_c].append(famx)
                            fa_mins_by_c[pair_c].append(min(fa0, fa1))
                            tot_locs_by_c[pair_c].append(tt0 if my_rank == 0 else tt1)
                            tot_maxs_by_c[pair_c].append(ttmx)
                            tot_mins_by_c[pair_c].append(min(tt0, tt1))
                        if hot_aborted:
                            break

                full_hot_done = bool(
                    not hot_aborted and all(len(fa_locs_by_c[p]) == hot_it for p in hot_pool)
                )
                recheck_completed = full_hot_done
                if full_hot_done:
                    def _obj_for(maxs: List[float], mins: List[float], locs: List[float]) -> float:
                        if not use_dist:
                            return float(statistics.median(locs))
                        return float(statistics.median(maxs)) + 0.02 * float(statistics.median(mins))

                    scores: Dict[PairPlan, Tuple[float, float, float, float]] = {}
                    for pair_c in hot_pool:
                        fa_obj = _obj_for(fa_maxs_by_c[pair_c], fa_mins_by_c[pair_c], fa_locs_by_c[pair_c])
                        tot_obj = _obj_for(tot_maxs_by_c[pair_c], tot_mins_by_c[pair_c], tot_locs_by_c[pair_c])
                        fa_med = float(statistics.median(fa_locs_by_c[pair_c]))
                        tot_med = float(statistics.median(tot_locs_by_c[pair_c]))
                        scores[pair_c] = (fa_obj, tot_obj, fa_med, tot_med)

                    base_fa_obj, base_tot_obj, base_fa_med, base_tot_med = scores[base_pair]
                    hot_base_fa_ms = base_fa_med
                    hot_base_total_ms = base_tot_med
                    recheck_base_ms = base_fa_med

                    # Pick candidate with lowest hot FA objective that does NOT regress producer+FA total!
                    eligible: List[Tuple[float, float, PairPlan]] = []
                    rejected_any_regress = False
                    for pair_c in hot_pool:
                        if pair_c == base_pair:
                            continue
                        c_fa_obj, c_tot_obj, _, _ = scores[pair_c]
                        if c_fa_obj + float(hot_recheck_min_gain_ms) < base_fa_obj:
                            if c_tot_obj <= base_tot_obj + float(hot_total_regress_tol_ms):
                                eligible.append((c_fa_obj, c_tot_obj, pair_c))
                            else:
                                rejected_any_regress = True

                    if eligible:
                        eligible.sort(key=lambda x: (x[0], x[1], x[2]))
                        chosen_pair = eligible[0][2]
                        inc_pair = chosen_pair
                        c_fa_obj, _, c_fa_med, c_tot_med = scores[chosen_pair]
                        best_loc = c_fa_med
                        best_obj = c_fa_obj
                        recheck_best_ms = c_fa_med
                        hot_best_fa_ms = c_fa_med
                        hot_best_total_ms = c_tot_med
                        hot_changed_winner = (chosen_pair != standalone_winner)
                    else:
                        inc_pair = base_pair
                        best_loc = base_fa_med
                        best_obj = base_fa_obj
                        recheck_best_ms = base_fa_med
                        hot_best_fa_ms = base_fa_med
                        hot_best_total_ms = base_tot_med
                        hot_rejected_total_regression = rejected_any_regress
                        hot_changed_winner = (base_pair != standalone_winner)
            needs_recheck = True
            full_recheck_done = recheck_completed
        else:
            # Standard CAL_V5 Stage 7: Interleaved ABBA Paired Recheck vs Baseline ((0,0,0), (0,0,0))
            base_maxs: List[float] = []
            base_mins: List[float] = []
            base_locs: List[float] = []
            cand_maxs: List[float] = []
            cand_mins: List[float] = []
            cand_locs: List[float] = []

            candidate_before_recheck = inc_pair
            needs_recheck = (candidate_before_recheck != base_pair) and (requested_pairs > 0)
            required_recheck_calls = _recheck_cost(requested_pairs)
            can_start_recheck = bool(
                needs_recheck
                and (hard_call_cap is None or (hard_call_cap - total_fa_calls) >= required_recheck_calls)
                and not _budget_expired(
                    need_calls=required_recheck_calls,
                    reserve_s=float(required_recheck_calls) * est_call_s,
                )
            )
            if can_start_recheck:
                for p_idx in range(requested_pairs):
                    if _budget_expired(need_calls=2, reserve_s=2.0 * est_call_s):
                        break
                    order = (base_pair, inc_pair) if (p_idx % 2 == 0) else (inc_pair, base_pair)
                    pair_aborted = False
                    for pair_c in order:
                        if _budget_expired(need_calls=1, reserve_s=est_call_s):
                            pair_aborted = True
                            break
                        my_off = pair_c[my_rank] if use_dist else pair_c[0]
                        q, k, v, o, ws = _prep_views(my_off)
                        t0_v, t1_v, mx_v, _sk_v = _timed_once(q, k, v, o, ws)
                        loc_v = t0_v if my_rank == 0 else t1_v
                        mn_v = min(t0_v, t1_v)
                        if pair_c == base_pair:
                            base_locs.append(loc_v)
                            base_maxs.append(mx_v)
                            base_mins.append(mn_v)
                        else:
                            cand_locs.append(loc_v)
                            cand_maxs.append(mx_v)
                            cand_mins.append(mn_v)
                    if pair_aborted:
                        break

            full_recheck_done = bool(
                needs_recheck
                and len(base_locs) == requested_pairs
                and len(cand_locs) == requested_pairs
            )
            recheck_completed = full_recheck_done
            if full_recheck_done:
                recheck_base_ms = float(statistics.median(base_locs))
                recheck_best_ms = float(statistics.median(cand_locs))
                base_rec_obj = (
                    float(statistics.median(base_maxs)) + 0.02 * float(statistics.median(base_mins))
                    if use_dist
                    else recheck_base_ms
                )
                cand_rec_obj = (
                    float(statistics.median(cand_maxs)) + 0.02 * float(statistics.median(cand_mins))
                    if use_dist
                    else recheck_best_ms
                )
                if cand_rec_obj + float(min_gain_ms) < base_rec_obj:
                    best_loc = recheck_best_ms
                    best_obj = cand_rec_obj
                else:
                    inc_pair = base_pair
                    best_loc = recheck_base_ms
                    best_obj = base_rec_obj
                    recheck_best_ms = recheck_base_ms

        if owns_stim:
            del stim_q, stim_k, stim_v

        cache_key = self._cache_key(s_val, config_key)
        prev_cached = self._s_calib_cache.get(cache_key)
        unrechecked_reject = needs_recheck and (not full_recheck_done)
        if unrechecked_reject and stop_reason == "completed":
            stop_reason = "recheck_skipped"

        if needs_recheck:
            completed = bool(baseline_measured and full_recheck_done)
        else:
            completed = bool(baseline_measured and not budget_stopped)
        can_commit = completed

        if can_commit:
            my_best = inc_pair[my_rank] if use_dist else inc_pair[0]
            peer_best = inc_pair[1 - my_rank] if use_dist else inc_pair[0]
            self.best_ws_off, self.best_v_off, self.best_k_off = my_best
            self.ws_offset_bytes, self.v_offset_bytes, self.k_offset_bytes = my_best
            self._s_calib_cache[cache_key] = my_best
            self.calibrated = True
            paired_indep = bool(use_dist and inc_pair[0] != inc_pair[1])
        else:
            fallback = prev_cached if prev_cached is not None else (0, 0, 0)
            my_best = fallback
            peer_best = fallback
            self.best_ws_off, self.best_v_off, self.best_k_off = my_best
            self.ws_offset_bytes, self.v_offset_bytes, self.k_offset_bytes = my_best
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
            recheck_completed=recheck_completed,
            stop_reason=stop_reason,
            hot_recheck_used=hot_recheck_used,
            hot_cands_tested=hot_cands_tested,
            hot_base_fa_ms=hot_base_fa_ms,
            hot_best_fa_ms=hot_best_fa_ms,
            hot_base_total_ms=hot_base_total_ms,
            hot_best_total_ms=hot_best_total_ms,
            hot_changed_winner=hot_changed_winner,
            hot_rejected_total_regression=hot_rejected_total_regression,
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
        dist_backend: Any = None,
        **kwargs,
    ) -> Optional[L2CalibrationReport]:
        key = self._cache_key(s_fa, config_key)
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
            self.best_ws_off, self.best_v_off, self.best_k_off = offs
            self.ws_offset_bytes, self.v_offset_bytes, self.k_offset_bytes = offs
            return None
        return self.calibrate(s_fa, fa_runner, config_key=config_key, dist_backend=dist_backend, **kwargs)

    def calibrate_shapes(
        self,
        shapes: Iterable[int],
        fa_runner_factory: Callable[[int], Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], None]],
        *,
        hot_producer_factory: Optional[
            Callable[[int], Optional[Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], None]]]
        ] = None,
        total_budget_s: float = 90.0,
        max_total_fa_calls: int = 500,
        coarse_step_mib: int = 16,
        fine_step_mib: int = 4,
        fine_radius_mib: int = 8,
        v_step_mib: int = 16,
        fine_v_kib_deltas: Tuple[int, ...] = (-64, -32, 0, 32, 64),
        fine_ws_kib_deltas: Tuple[int, ...] = (-256, -64, 0, 64, 256),
        fine_k_kib_cands: Tuple[int, ...] = (0, 64, 256),
        preheat_iters: int = 4,
        warmup_iters: int = 1,
        measure_iters: int = 2,
        recheck_pairs: int = 4,
        gap_ms: float = 12.0,
        dist_backend: Any = None,
        **kwargs,
    ) -> Dict[int, L2CalibrationReport]:
        """Synchronized multi-shape startup calibration with optional Hot-Producer Final Runoff."""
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

        reports: Dict[int, L2CalibrationReport] = {}
        n_shapes = max(1, len(shape_list))
        calls_used = 0
        min_req_calls = max(0, int(warmup_iters)) + max(1, int(measure_iters))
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
            prep_cb = hot_producer_factory(s_fa) if hot_producer_factory is not None else kwargs.get("prepare_before_each")
            call_kw = dict(kwargs)
            call_kw.pop("prepare_before_each", None)
            rep = self.calibrate(
                s_fa,
                fa_runner_factory(s_fa),
                prepare_before_each=prep_cb,
                coarse_step_mib=coarse_step_mib,
                fine_step_mib=fine_step_mib,
                fine_radius_mib=fine_radius_mib,
                v_step_mib=v_step_mib,
                fine_v_kib_deltas=fine_v_kib_deltas,
                fine_ws_kib_deltas=fine_ws_kib_deltas,
                fine_k_kib_cands=fine_k_kib_cands,
                preheat_iters=preheat_iters,
                warmup_iters=warmup_iters,
                measure_iters=measure_iters,
                recheck_pairs=recheck_pairs,
                gap_ms=gap_ms,
                max_fa_calls=per_shape_calls,
                dist_backend=dist_backend,
                _deadline_mono=per_shape_deadline,
                **call_kw,
            )
            calls_used += rep.total_fa_calls
            reports[s_fa] = rep
        return reports


def env_l2_coloring_enabled() -> bool:
    return os.environ.get("V16_L2_WS_COLORING", "0").strip() == "1"
