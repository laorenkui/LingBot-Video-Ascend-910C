"""Weapon #115B (`v115_gmm2_30b_loader`): Drop-in Dual-Source Merged-M Wave-Aligned Palindrome GMM2 Executor.

Upgrades over Weapon #115 (100% drop-in compatible with `distributed_tp2_engine.py` & `v25_moe_super_w19_bridge.py` —
ZERO engine/bridge patch required!):
  1. `V115B_WAVE_ALIGN=1|0` (default `1` when `.so` supports `wave_align`):
     Cross-source wave alignment via `PART_SUFFIX_META=4` (Launch 3) / `PART_FULL_META=5` (`2launch_fullb`),
     aligning `(sum_b_tiles + target_pref_t_a) % aic_cores == 0` on Launch 2 to eliminate trailing partial Cube
     waves across BOTH 20-AIC (CANNLab) and 24-AIC (Official Judge) at 0.000000 RAW-INT16 bit diff!
  2. `V115B_UC_DN_A=-1|0|1` (default `-1` inherit `uc_dn`):
     When `0`, accesses `dn_a` uniformly through L2 cache across `Launch 2 (A0) + Launch 3 (A1) + G8(A0) + G8(A1)`
     while keeping `dn_b` 100% UC (`Launch 1 B0 + Launch 2 B1 + G8(B0) + G8(B1)`), guaranteeing strict hardware L2
     coherence across all 48 layers with ZERO mixed UC/cached aliasing.
  3. `V115B_READY_PREFIX_POST2=1|0` (default `0`, opt-in ABBA arm):
     Launches `G8(A1)` asynchronously on dedicated 3rd stream `G` (`moe._s_g8a`) right after `ev_g2a` and returns
     wave-aligned 2-chunk `work_outs = [(0, cut, w0), (cut, n_tok, [*w1, _StreamEventWaiter(M, ev_g8a1)])]`
     (`cut = floor(min(split_tok_a, split_tok_b) / (128 * aic)) * (128 * aic)` — `15,360` rows = 62.4% on 20c & 24c!),
     plugging directly into `distributed_tp2_engine.py`'s existing `run_pipelined_shdn_post2` so `#86 ShDn+Post2(0..cut)`
     on `M` runs IN PARALLEL with `G: G8(A1)` + `U: work_out_1`!

Env toggles:
  - `ENABLE_V115_GMM2_MERGED=1|0`      (default `0`)
  - `V115_SO=/path/to/v115_gmm2_merged_prefix.so`
  - `V115_SCHEDULE=3launch|2launch_b0|2launch_fullb` (default `3launch`)
  - `V115_SPLIT_RATIO_B=0.65`          (default inherits `v82.cfg.split_ratio` or `0.65`)
  - `V115_SPLIT_RATIO_A=0.625`         (default `0.625` -> exact `25/40` on 20c & `30/48` on 24c, `cut=15360`!)
  - `V115_PALINDROME=1|0`              (default `1`)
  - `V115B_WAVE_ALIGN=1|0`             (default `1` if `.so` supports it)
  - `V115B_UC_DN_A=-1|0|1`             (default `-1`)
  - `V115B_READY_PREFIX_POST2=1|0`     (default `0`)
  - `V115B_RPP_MODE=a1_only|stream2|stream3` (default `a1_only`; `a1_only` keeps `G8(A0)` on `U`, only `G8(A1)` on dedicated stream!)
  - `V115B_AUTO_G8_STREAM3=1|0`        (legacy alias: if `0` and `V115B_RPP_MODE` unset -> selects `stream2`)
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import logging
import os
from pathlib import Path
from typing import Any, Callable, Optional

import torch

try:
    import torch_npu
except ImportError:  # pragma: no cover - offline CPU tests
    torch_npu = None

logger = logging.getLogger("lingbot.v115_gmm2")

PART_PREFIX = 0
PART_SUFFIX = 1
PART_FULL = 2
PART_NONE = 3
PART_SUFFIX_META = 4
PART_FULL_META = 5

VALID_V115_SCHEDULES = ("3launch", "2launch_b0", "2launch_fullb")
VALID_V115B_RPP_MODES = ("a1_only", "stream2", "stream3")


def _strict_env01(name: str, default: str = "0") -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        raw = default
    if raw not in ("0", "1"):
        raise ValueError(f"Invalid {name}={raw!r}: expected strictly '0' or '1'")
    return raw == "1"


def _strict_env_tri(name: str, default: str = "-1") -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        raw = default
    if raw not in ("-1", "0", "1"):
        raise ValueError(f"Invalid {name}={raw!r}: expected strictly '-1', '0', or '1'")
    return int(raw)


def _as_wait_list(works: Any) -> list[Any]:
    if works is None:
        return []
    if isinstance(works, (list, tuple)):
        return list(works)
    return [works]


class _StreamEventWaiter:
    """Work-compatible stream-event waiter for `run_pipelined_shdn_post2` & `_wait_works`."""

    __slots__ = ("_stream", "_event")

    def __init__(self, stream: Any, event: Any) -> None:
        self._stream = stream
        self._event = event

    def wait(self) -> None:
        self._stream.wait_event(self._event)


def compute_split_core_j(vec_cores: int, split_ratio: float = 0.65) -> int:
    if vec_cores <= 1:
        return 0
    j = int(round(float(vec_cores) * float(split_ratio)))
    return max(1, min(int(vec_cores) - 1, j))


def compute_split_tok(rows: int, split_core_j: int, route_cores: int) -> int:
    if route_cores <= 0 or split_core_j <= 0:
        return 0
    if split_core_j >= route_cores:
        return int(rows)
    pairs = (int(rows) + 1) // 2
    start = 2 * ((pairs * int(split_core_j)) // int(route_cores))
    return min(int(rows), start)


def compute_ready_prefix_cut(split_tok_a: int, split_tok_b: int, aic_cores: int, n_tok: int) -> int:
    """Compute wave-aligned ready-prefix cut `<= min(split_tok_a, split_tok_b)` (`0` if invalid)."""
    wave_rows = max(1, int(aic_cores)) * 128
    ready_lim = min(int(split_tok_a), int(split_tok_b))
    cut = (ready_lim // wave_rows) * wave_rows
    if 0 < cut < int(n_tok) and (cut % 128 == 0):
        return cut
    return 0


def _op_supports_v115b(op_fn: Any) -> bool:
    try:
        schema = getattr(op_fn, "_schema", None)
        if schema is None:
            default_ov = getattr(op_fn, "default", None)
            schema = getattr(default_ov, "_schema", None) if default_ov is not None else None
        if schema is not None:
            names = [a.name for a in schema.arguments]
            return ("wave_align" in names) or (len(names) >= 22)
    except Exception:
        pass
    return False


def find_v115_so(engine_file: Optional[Path] = None) -> Optional[Path]:
    env_p = os.environ.get("V115_SO", "").strip()
    if env_p:
        p = Path(env_p).expanduser()
        if p.is_file():
            return p.resolve()
    bases = []
    if engine_file is not None:
        bases.append(Path(engine_file).resolve().parent)
    bases.append(Path(__file__).resolve().parent)
    for b in bases:
        for cand in (
            b / "native" / "v115_gmm2_merged_prefix.so",
            b / "build" / "v115_gmm2_merged_prefix.so",
            b / "v115_gmm2_merged_prefix" / "build" / "v115_gmm2_merged_prefix.so",
            b / "v115b_moe_apex" / "build" / "v115_gmm2_merged_prefix.so",
        ):
            if cand.is_file():
                return cand.resolve()
    return None


def _ensure_loaded(so_path: Path) -> None:
    if hasattr(torch.ops, "v115_gmm2_merged_prefix") and hasattr(
        torch.ops.v115_gmm2_merged_prefix, "gmm2_merged_fullA"
    ):
        return
    if torch_npu is not None:
        npu_lib = Path(torch_npu.__file__).resolve().parent / "lib" / "libtorch_npu.so"
        if npu_lib.is_file():
            ctypes.CDLL(str(npu_lib), mode=ctypes.RTLD_GLOBAL)
    torch.ops.load_library(str(so_path))


@dataclass(frozen=True)
class V115MergedConfig:
    arm: str = "ab"                    # "ab" (3launch), "b0" (2launch_b0), "a0" (2launch_fullb)
    schedule: str = "3launch"          # "3launch" | "2launch_b0" | "2launch_fullb"
    split_ratio_b: float = 0.65
    split_ratio_a: float = 0.625
    palindrome: bool = True
    use_offset_diff: bool = True
    wave_align: bool = True
    uc_dn_a_mode: int = -1             # -1: inherit uc_dn; 0: coherent cached dn_a; 1: UC dn_a
    ready_prefix_post2: bool = False
    rpp_mode: str = "a1_only"          # "a1_only" (G8(A0) stays on U, G8(A1) on dedicated stream) | "stream2" | "stream3"


class V115Gmm2MergedExecutor:
    """Drop-in replacement for `V82Gmm2PrefixExecutor` on `moe._v82_prefix` (Weapon #115B Apex)."""

    def __init__(
        self,
        op_fn: Any,
        *,
        cfg: V115MergedConfig,
        aic_cores: int,
        vec_cores: int,
        is_route_v33: bool = True,
        supports_v115b: Optional[bool] = None,
        g8_a_override_fn: Optional[Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int], None]] = None,
        post2_pipe_check: Optional[Callable[[], bool]] = None,
        rpp_a1_stream: Any = None,
    ) -> None:
        self._op_fn = op_fn
        self.cfg = cfg
        self.aic_cores = int(aic_cores)
        self.vec_cores = int(vec_cores)
        self.is_route_v33 = bool(is_route_v33)
        self.supports_v115b = _op_supports_v115b(op_fn) if supports_v115b is None else bool(supports_v115b)
        self._g8_a_override_fn = g8_a_override_fn
        self._post2_pipe_check = post2_pipe_check
        self._rpp_a1_stream = rpp_a1_stream
        self.counts_elem_off = int(vec_cores * 64) if self.is_route_v33 else 0
        self.use_offset_diff = bool(self.is_route_v33 and cfg.use_offset_diff)
        self.split_core_j_b = compute_split_core_j(self.vec_cores, cfg.split_ratio_b)
        self.split_core_j_a = compute_split_core_j(self.vec_cores, cfg.split_ratio_a)
        self.split_core_j = self.split_core_j_b
        self.calls: int = 0
        self.launches: int = 0
        self.ready_prefix_hits: int = 0

    def _effective_schedule(self) -> str:
        arm = str(getattr(self.cfg, "arm", "ab")).strip().lower()
        if arm == "b0":
            return "2launch_b0"
        if arm == "a0":
            return "2launch_fullb"
        return self.cfg.schedule

    def _wave_align_active(self) -> bool:
        return bool(self.cfg.wave_align and self.supports_v115b)

    def _resolve_rpp_stream(self, M: Any, U: Any, G: Any) -> Any:
        if not self.cfg.ready_prefix_post2:
            return None
        if self._post2_pipe_check is None or not bool(self._post2_pipe_check()):
            return None
        mode = str(getattr(self.cfg, "rpp_mode", "a1_only")).strip().lower()
        if mode == "a1_only":
            target = self._rpp_a1_stream
        elif mode == "stream2":
            target = U
        else:
            target = G
        if target is None or target is M:
            return None
        return target

    def will_split_b(self, n_tok: int) -> bool:
        sched = self._effective_schedule()
        if sched == "2launch_fullb":
            return False
        split_tok_b = compute_split_tok(int(n_tok), self.split_core_j_b, self.vec_cores)
        return bool((0 < split_tok_b < int(n_tok)) and ((split_tok_b & 1) == 0))

    def _launch(
        self,
        *,
        act_b: Optional[torch.Tensor],
        gl_b: Optional[torch.Tensor],
        scr_b: Optional[torch.Tensor],
        dn_b: Optional[torch.Tensor],
        part_b: int,
        act_a: Optional[torch.Tensor],
        gl_a: Optional[torch.Tensor],
        scr_a: Optional[torch.Tensor],
        dn_a: Optional[torch.Tensor],
        part_a: int,
        w2_nz: torch.Tensor,
        rev_experts: bool,
        uc_act: bool,
        uc_dn: bool,
        wave_align: bool = False,
        uc_dn_a_mode: int = -1,
    ) -> None:
        b_meta = part_b in (PART_SUFFIX_META, PART_FULL_META)
        need_b_scr = part_b in (PART_PREFIX, PART_SUFFIX, PART_SUFFIX_META)
        need_a_scr = part_a in (PART_PREFIX, PART_SUFFIX)
        eff_wa = bool(wave_align and self.supports_v115b)
        if b_meta and not eff_wa:
            raise RuntimeError("PART_SUFFIX_META/PART_FULL_META requires v115b .so with wave_align=True")

        base_args = (
            act_b if (part_b != PART_NONE and not b_meta) else None,
            gl_b if part_b != PART_NONE else None,
            scr_b if need_b_scr else None,
            dn_b if part_b != PART_NONE else None,  # Read-only shape hint when b_meta (pdn_b=nullptr on device!)
            act_a if part_a != PART_NONE else None,
            gl_a if part_a != PART_NONE else None,
            scr_a if need_a_scr else None,
            dn_a if part_a != PART_NONE else None,
            w2_nz,
            int(part_b),
            int(self.split_core_j_b if need_b_scr else 0),
            int(part_a),
            int(self.split_core_j_a if need_a_scr else 0),
            self.aic_cores,
            self.vec_cores if (need_b_scr or need_a_scr) else 0,
            self.counts_elem_off if (need_b_scr or need_a_scr) else 0,
            bool(self.use_offset_diff and (need_b_scr or need_a_scr)),
            bool(rev_experts),
            bool(uc_act),
            bool(uc_dn),
        )
        if self.supports_v115b:
            self._op_fn(*base_args, bool(eff_wa), int(uc_dn_a_mode))
        else:
            if uc_dn_a_mode != -1:
                raise RuntimeError("V115B_UC_DN_A != -1 requires v115b .so")
            self._op_fn(*base_args)
        self.launches += 1

    def execute_g2_and_gather(
        self,
        *,
        rt: Any,
        M: Any,
        U: Any,
        G: Any,
        act_b: torch.Tensor,
        act_a: torch.Tensor,
        w2_nz: torch.Tensor,
        gl_b: torch.Tensor,
        gl_a: torch.Tensor,
        scr_b: torch.Tensor,
        scr_a: torch.Tensor,
        dn_b: torch.Tensor,
        dn_a: torch.Tensor,
        rev_b: torch.Tensor,
        rev_a: torch.Tensor,
        sc_b: torch.Tensor,
        sc_a: torch.Tensor,
        out_b: torch.Tensor,
        out_a: torch.Tensor,
        rs_buf: torch.Tensor,
        work_sc: Any,
        r_id: int,
        tp_group: Any,
        splits_m: list[int],
        use_p2p: bool,
        run_g8: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int], None],
        sort_lpt: bool = False,
        uc_act: bool = True,
        uc_dn: bool = True,
    ) -> tuple[list[tuple[int, int, Any]], Any, Optional[Any]]:
        """Execute Steps 8-10 + Gather8(A) with Wave-Aligned Dual-Source Merged-M Palindrome GMM2."""
        del sort_lpt
        self.calls += 1
        n_tok = int(out_a.shape[0])
        sched = self._effective_schedule()
        split_tok_b = compute_split_tok(n_tok, self.split_core_j_b, self.vec_cores)
        split_tok_a = compute_split_tok(n_tok, self.split_core_j_a, self.vec_cores)
        can_split_b = (0 < split_tok_b < n_tok) and ((split_tok_b & 1) == 0)
        can_split_a = (0 < split_tok_a < n_tok) and ((split_tok_a & 1) == 0)
        pal = bool(self.cfg.palindrome)
        wa = self._wave_align_active()
        uc_a_mode = int(self.cfg.uc_dn_a_mode)
        run_g8_a = self._g8_a_override_fn if (uc_a_mode == 0 and self._g8_a_override_fn is not None) else run_g8

        work_outs: list[tuple[int, int, Any]] = []
        ev_g2a = rt.create_event("ev_v115_g2a")
        ev_g8a_pref = None

        if sched == "3launch" and can_split_b and can_split_a:
            # --- Launch 1: B0 (fwd) -> fires U: G8(B0) + work_out_0 ---
            self._launch(
                act_b=act_b, gl_b=gl_b, scr_b=scr_b, dn_b=dn_b, part_b=PART_PREFIX,
                act_a=None, gl_a=None, scr_a=None, dn_a=None, part_a=PART_NONE,
                w2_nz=w2_nz, rev_experts=False, uc_act=uc_act, uc_dn=uc_dn,
                wave_align=False, uc_dn_a_mode=uc_a_mode,
            )
            ev_b0 = rt.create_event("ev_v115_b0")
            ev_b0.record(M)

            with rt.stream_ctx(U):
                rt.wait_works(work_sc, stream=U, tag="work_sc")
                U.wait_event(ev_b0)
                run_g8(dn_b, rev_b[:split_tok_b], sc_b[:split_tok_b], out_b[:split_tok_b], 0, 2048)
                sp0 = [0, split_tok_b] if r_id == 0 else [split_tok_b, 0]
                w0 = rt.exchange(
                    out_b[:split_tok_b], rs_buf[:split_tok_b],
                    rank=r_id, tp_group=tp_group, splits=sp0, use_p2p=use_p2p, tag="work_out_0",
                )
                work_outs.append((0, split_tok_b, w0))

            # --- Launch 2: MERGED(B1 + A0) (rev=pal, wave_align=wa) on ONE hot L2 W2 pass! ---
            self._launch(
                act_b=act_b, gl_b=gl_b, scr_b=scr_b, dn_b=dn_b, part_b=PART_SUFFIX,
                act_a=act_a, gl_a=gl_a, scr_a=scr_a, dn_a=dn_a, part_a=PART_PREFIX,
                w2_nz=w2_nz, rev_experts=pal, uc_act=uc_act, uc_dn=uc_dn,
                wave_align=wa, uc_dn_a_mode=uc_a_mode,
            )
            ev_b1a0 = rt.create_event("ev_v115_b1a0")
            ev_b1a0.record(M)

            with rt.stream_ctx(U):
                U.wait_event(ev_b1a0)
                run_g8(dn_b, rev_b[split_tok_b:], sc_b[split_tok_b:], out_b[split_tok_b:], 0, 2048)
                rem = n_tok - split_tok_b
                sp1 = [0, rem] if r_id == 0 else [rem, 0]
                w1 = rt.exchange(
                    out_b[split_tok_b:], rs_buf[split_tok_b:],
                    rank=r_id, tp_group=tp_group, splits=sp1, use_p2p=use_p2p, tag="work_out_1",
                )
                work_outs.append((split_tok_b, n_tok, w1))

            ev_g8a_pref = rt.create_event("ev_v115_g8a0")
            with rt.stream_ctx(G):
                G.wait_event(ev_b1a0)
                run_g8_a(dn_a, rev_a[:split_tok_a], sc_a[:split_tok_a], out_a[:split_tok_a], 0, 2048)
                ev_g8a_pref.record(G)

            # --- Launch 3: A1 (fwd, PART_SUFFIX_META when wave_align=True) -> hides G8(B1)+work_out_1 & G8(A0)! ---
            self._launch(
                act_b=None,
                gl_b=gl_b if wa else None,
                scr_b=scr_b if wa else None,
                dn_b=dn_b if wa else None,
                part_b=PART_SUFFIX_META if wa else PART_NONE,
                act_a=act_a, gl_a=gl_a, scr_a=scr_a, dn_a=dn_a, part_a=PART_SUFFIX,
                w2_nz=w2_nz, rev_experts=False, uc_act=uc_act, uc_dn=uc_dn,
                wave_align=wa, uc_dn_a_mode=uc_a_mode,
            )
            ev_g2a.record(M)

            # Weapon #115B R3 Ready-Prefix Post2 Overlap:
            #   - `a1_only`: G8(A0) stays on caller U (zero W107C 3-stream overhead!), ONLY G8(A1) runs async on dedicated stream!
            #   - `stream2`: pure 2-stream RPP (G8(A1) queued on U after ev_g2a while M runs #86 Post2(0..cut)!).
            #   - `stream3`: both G8(A0) and G8(A1) run on 3rd stream G.
            rpp_s = self._resolve_rpp_stream(M, U, G)
            if rpp_s is not None:
                cut = compute_ready_prefix_cut(split_tok_a, split_tok_b, self.aic_cores, n_tok)
                if cut > 0:
                    ev_g8a1 = rt.create_event("ev_v115b_g8a1")
                    with rt.stream_ctx(rpp_s):
                        rpp_s.wait_event(ev_g2a)
                        run_g8_a(dn_a, rev_a[split_tok_a:], sc_a[split_tok_a:], out_a[split_tok_a:], 0, 2048)
                        ev_g8a1.record(rpp_s)
                    if hasattr(rt, "record_stream"):
                        rt.record_stream(dn_a, rpp_s)
                        rt.record_stream(rev_a, rpp_s)
                        rt.record_stream(sc_a, rpp_s)
                        rt.record_stream(out_a, rpp_s)
                    # Chunk 0: [0, cut) needs ONLY w0 (rs_buf[:cut]) + ev_g8a_pref (already waited on M).
                    # Chunk 1: [cut, n_tok) waits w1 (rs_buf[split_tok_b:]) + ev_g8a1 (out_a[split_tok_a:]).
                    w0_list = _as_wait_list(w0)
                    w1_list = [*_as_wait_list(w1), _StreamEventWaiter(M, ev_g8a1)]
                    self.ready_prefix_hits += 1
                    return [(0, cut, w0_list), (cut, n_tok, w1_list)], ev_g2a, ev_g8a_pref

            run_g8_a(dn_a, rev_a[split_tok_a:], sc_a[split_tok_a:], out_a[split_tok_a:], 0, 2048)
            return work_outs, ev_g2a, ev_g8a_pref

        if sched == "2launch_b0" and can_split_b:
            self._launch(
                act_b=act_b, gl_b=gl_b, scr_b=scr_b, dn_b=dn_b, part_b=PART_PREFIX,
                act_a=None, gl_a=None, scr_a=None, dn_a=None, part_a=PART_NONE,
                w2_nz=w2_nz, rev_experts=False, uc_act=uc_act, uc_dn=uc_dn,
                wave_align=False, uc_dn_a_mode=uc_a_mode,
            )
            ev_b0 = rt.create_event("ev_v115_b0")
            ev_b0.record(M)
            with rt.stream_ctx(U):
                rt.wait_works(work_sc, stream=U, tag="work_sc")
                U.wait_event(ev_b0)
                run_g8(dn_b, rev_b[:split_tok_b], sc_b[:split_tok_b], out_b[:split_tok_b], 0, 2048)
                sp0 = [0, split_tok_b] if r_id == 0 else [split_tok_b, 0]
                w0 = rt.exchange(
                    out_b[:split_tok_b], rs_buf[:split_tok_b],
                    rank=r_id, tp_group=tp_group, splits=sp0, use_p2p=use_p2p, tag="work_out_0",
                )
                work_outs.append((0, split_tok_b, w0))

            self._launch(
                act_b=act_b, gl_b=gl_b, scr_b=scr_b, dn_b=dn_b, part_b=PART_SUFFIX,
                act_a=act_a, gl_a=gl_a, scr_a=None, dn_a=dn_a, part_a=PART_FULL,
                w2_nz=w2_nz, rev_experts=pal, uc_act=uc_act, uc_dn=uc_dn,
                wave_align=False, uc_dn_a_mode=uc_a_mode,
            )
            ev_g2a.record(M)
            with rt.stream_ctx(U):
                U.wait_event(ev_g2a)
                run_g8(dn_b, rev_b[split_tok_b:], sc_b[split_tok_b:], out_b[split_tok_b:], 0, 2048)
                rem = n_tok - split_tok_b
                sp1 = [0, rem] if r_id == 0 else [rem, 0]
                w1 = rt.exchange(
                    out_b[split_tok_b:], rs_buf[split_tok_b:],
                    rank=r_id, tp_group=tp_group, splits=sp1, use_p2p=use_p2p, tag="work_out_1",
                )
                work_outs.append((split_tok_b, n_tok, w1))

            run_g8_a(dn_a, rev_a, sc_a, out_a, 0, 2048)
            return work_outs, ev_g2a, None

        if sched == "2launch_fullb" and can_split_a:
            self._launch(
                act_b=act_b, gl_b=gl_b, scr_b=None, dn_b=dn_b, part_b=PART_FULL,
                act_a=act_a, gl_a=gl_a, scr_a=scr_a, dn_a=dn_a, part_a=PART_PREFIX,
                w2_nz=w2_nz, rev_experts=False, uc_act=uc_act, uc_dn=uc_dn,
                wave_align=wa, uc_dn_a_mode=uc_a_mode,
            )
            ev_ba0 = rt.create_event("ev_v115_ba0")
            ev_ba0.record(M)
            with rt.stream_ctx(U):
                rt.wait_works(work_sc, stream=U, tag="work_sc")
                U.wait_event(ev_ba0)
                run_g8(dn_b, rev_b, sc_b, out_b, 0, 2048)
                w0 = rt.exchange(
                    out_b, rs_buf, rank=r_id, tp_group=tp_group, splits=splits_m, use_p2p=use_p2p, tag="work_out",
                )
                work_outs.append((0, n_tok, w0))

            ev_g8a_pref = rt.create_event("ev_v115_g8a0")
            with rt.stream_ctx(G):
                G.wait_event(ev_ba0)
                run_g8_a(dn_a, rev_a[:split_tok_a], sc_a[:split_tok_a], out_a[:split_tok_a], 0, 2048)
                ev_g8a_pref.record(G)

            self._launch(
                act_b=None,
                gl_b=gl_b if wa else None,
                scr_b=None,
                dn_b=dn_b if wa else None,
                part_b=PART_FULL_META if wa else PART_NONE,
                act_a=act_a, gl_a=gl_a, scr_a=scr_a, dn_a=dn_a, part_a=PART_SUFFIX,
                w2_nz=w2_nz, rev_experts=pal, uc_act=uc_act, uc_dn=uc_dn,
                wave_align=wa, uc_dn_a_mode=uc_a_mode,
            )
            ev_g2a.record(M)
            run_g8_a(dn_a, rev_a[split_tok_a:], sc_a[split_tok_a:], out_a[split_tok_a:], 0, 2048)
            return work_outs, ev_g2a, ev_g8a_pref

        # Fallback: single merged full pass for tiny n_tok where split_tok is degenerate
        self._launch(
            act_b=act_b, gl_b=gl_b, scr_b=None, dn_b=dn_b, part_b=PART_FULL,
            act_a=act_a, gl_a=gl_a, scr_a=None, dn_a=dn_a, part_a=PART_FULL,
            w2_nz=w2_nz, rev_experts=False, uc_act=uc_act, uc_dn=uc_dn,
            wave_align=False, uc_dn_a_mode=uc_a_mode,
        )
        ev_g2a.record(M)
        with rt.stream_ctx(U):
            rt.wait_works(work_sc, stream=U, tag="work_sc")
            U.wait_event(ev_g2a)
            run_g8(dn_b, rev_b, sc_b, out_b, 0, 2048)
            w0 = rt.exchange(
                out_b, rs_buf, rank=r_id, tp_group=tp_group, splits=splits_m, use_p2p=use_p2p, tag="work_out",
            )
            work_outs.append((0, n_tok, w0))
        run_g8_a(dn_a, rev_a, sc_a, out_a, 0, 2048)
        return work_outs, ev_g2a, None


def _build_cached_g8_a_fn(moe: Any) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int], None]:
    """Build a Gather8(A) callable with `uc_dn=False` (strictly L2-coherent with `uc_dn_a_mode=0`)."""
    g8_op = getattr(moe, "_g8_op", None)
    if g8_op is None:
        raise RuntimeError("V115B_UC_DN_A=0 requires moe._g8_op with uc_dn parameter")
    is_cols = bool(getattr(moe, "_g8_is_cols", False))
    backend = str(getattr(moe, "_g8_backend", ""))
    if not is_cols and backend != "v20_ep_gather8_post2.gather8_only":
        raise RuntimeError(f"V115B_UC_DN_A=0 unsupported on Gather8 backend {backend!r} (no uc_dn arg)")

    def _run_g8_a_cached(
        dn: torch.Tensor, rev: torch.Tensor, sc: torch.Tensor, out: torch.Tensor, col_begin: int = 0, col_end: int = 2048
    ) -> None:
        if is_cols:
            g8_op(dn, rev, sc, out, moe.vec_cores, False, int(col_begin), int(col_end))
            moe.stats["g8_cols"] = moe.stats.get("g8_cols", 0) + 1
        else:
            g8_op(dn, rev, sc, out, moe.vec_cores, False)
            moe.stats["g8_full"] = moe.stats.get("g8_full", 0) + 1

    return _run_g8_a_cached


def _resolve_w2_nz_tensor(blk: Any) -> Optional[torch.Tensor]:
    """Resolve FRACTAL_NZ W2 weight tensor across frozen 30B engine (`_ascend_w2_t`) and legacy (`_v18_w2_nz`)."""
    ffn = getattr(blk, "ffn", None)
    if ffn is None:
        return None
    for obj in (ffn, getattr(ffn, "experts", None)):
        if obj is None:
            continue
        for attr in ("_ascend_w2_t", "_v18_w2_nz"):
            t = getattr(obj, attr, None)
            if isinstance(t, torch.Tensor) and t.dim() == 3:
                return t
    return None


def maybe_activate_v115_gmm2(
    engine: Any,
    *,
    schedule: Optional[str] = None,
    split_ratio_b: Optional[float] = None,
    split_ratio_a: Optional[float] = None,
    wave_align: Optional[bool] = None,
    uc_dn_a_mode: Optional[int] = None,
    ready_prefix_post2: Optional[bool] = None,
    rpp_mode: Optional[str] = None,
    engine_file: Optional[Path] = None,
    ops_override: Any = None,
    require_parity: Optional[bool] = None,
) -> bool:
    """Opt-in dual-rank zero-HCCL activation of Weapon #115B R3 Dual-Source Wave-Aligned Merged-M GMM2."""
    local_ok = False
    cand: Optional[V115Gmm2MergedExecutor] = None
    msg = "disabled"
    want_rpp = False
    eff_rpp_mode = "a1_only"
    pre_stream_g8a: Any = None
    pre_stream_a1: Any = None

    try:
        enabled = (
            True
            if (
                schedule is not None
                or split_ratio_b is not None
                or split_ratio_a is not None
                or wave_align is not None
                or uc_dn_a_mode is not None
                or ready_prefix_post2 is not None
                or rpp_mode is not None
            )
            else _strict_env01("ENABLE_V115_GMM2_MERGED", "0")
        )
        if not enabled:
            sync_and = getattr(engine, "_sync_bool_and", None)
            if callable(sync_and):
                sync_and(False)
            return False

        moe = getattr(engine, "_v18_moe", None)
        if moe is None:
            raise RuntimeError("ENABLE_V115_GMM2_MERGED=1 but engine._v18_moe is None")

        eff_sched = (schedule if schedule is not None else os.environ.get("V115_SCHEDULE", "3launch")).strip().lower()
        if eff_sched not in VALID_V115_SCHEDULES:
            raise ValueError(f"Invalid V115_SCHEDULE={eff_sched!r}; expected {VALID_V115_SCHEDULES}")

        prior_v82 = getattr(moe, "_v82_prefix", None)
        default_rb = float(getattr(getattr(prior_v82, "cfg", None), "split_ratio", 0.65))
        rb = float(split_ratio_b) if split_ratio_b is not None else float(os.environ.get("V115_SPLIT_RATIO_B", str(default_rb)))
        raw_ra = os.environ.get("V115_SPLIT_RATIO_A", "").strip()
        ra = float(split_ratio_a) if split_ratio_a is not None else (float(raw_ra) if raw_ra else 0.625)
        if not (0.10 <= rb <= 0.90) or not (0.10 <= ra <= 0.90):
            raise ValueError(f"Invalid split ratios rb={rb}, ra={ra}; expected [0.10, 0.90]")
        pal = _strict_env01("V115_PALINDROME", "1")

        if ops_override is None:
            so_path = find_v115_so(engine_file)
            if so_path is None:
                raise FileNotFoundError("v115_gmm2_merged_prefix.so not found (set V115_SO)")
            _ensure_loaded(so_path)
            ops_ns = torch.ops.v115_gmm2_merged_prefix
        else:
            ops_ns = ops_override

        has_115b = _op_supports_v115b(ops_ns.gmm2_merged_fullA)
        if ops_override is not None and not has_115b:
            import inspect
            try:
                sig = inspect.signature(ops_ns.gmm2_merged_fullA)
                has_115b = ("wave_align" in sig.parameters) or (len(sig.parameters) >= 22)
            except Exception:
                has_115b = False

        eff_wa = bool(wave_align) if wave_align is not None else _strict_env01("V115B_WAVE_ALIGN", "1" if has_115b else "0")
        if eff_wa and not has_115b:
            raise RuntimeError("V115B_WAVE_ALIGN=1 requested but loaded .so lacks v115b wave_align arg")

        eff_uc_a = int(uc_dn_a_mode) if uc_dn_a_mode is not None else _strict_env_tri("V115B_UC_DN_A", "-1")
        if eff_uc_a != -1 and not has_115b:
            raise RuntimeError("V115B_UC_DN_A != -1 requested but loaded .so lacks v115b uc_dn_a_mode arg")
        g8_a_override = _build_cached_g8_a_fn(moe) if eff_uc_a == 0 else None

        want_rpp = bool(ready_prefix_post2) if ready_prefix_post2 is not None else _strict_env01("V115B_READY_PREFIX_POST2", "0")
        # Parse RPP mode & pre-create streams STRICTLY BEFORE dual-rank consensus!
        raw_rpp_mode = rpp_mode if rpp_mode is not None else os.environ.get("V115B_RPP_MODE", "").strip()
        if raw_rpp_mode:
            eff_rpp_mode = str(raw_rpp_mode).strip().lower()
        else:
            auto_s3 = _strict_env01("V115B_AUTO_G8_STREAM3", "1")
            eff_rpp_mode = "a1_only" if auto_s3 else "stream2"
        if eff_rpp_mode not in VALID_V115B_RPP_MODES:
            raise ValueError(f"Invalid V115B_RPP_MODE={eff_rpp_mode!r}; expected {VALID_V115B_RPP_MODES}")

        if want_rpp:
            if getattr(engine, "_v20_shdn_post2", None) is None and ops_override is None:
                raise RuntimeError("V115B_READY_PREFIX_POST2=1 requires engine._v20_shdn_post2 (#86/#45/#20 ShDn+Post2)")
            if eff_rpp_mode == "a1_only":
                pre_stream_a1 = getattr(moe, "_s_v115b_g8a1", None)
                if pre_stream_a1 is None and torch_npu is not None and hasattr(torch, "npu") and ops_override is None:
                    pre_stream_a1 = torch.npu.Stream(device=getattr(moe, "device", torch.npu.current_device()))
            elif eff_rpp_mode == "stream3":
                pre_stream_g8a = getattr(moe, "_s_g8a", None)
                if pre_stream_g8a is None and torch_npu is not None and hasattr(torch, "npu") and ops_override is None:
                    pre_stream_g8a = torch.npu.Stream(device=getattr(moe, "device", torch.npu.current_device()))

        aic_cores = int(getattr(moe, "aic_cores", getattr(prior_v82, "aic_cores", 20)))
        vec_cores = int(getattr(moe, "vec_cores", getattr(prior_v82, "vec_cores", 2 * aic_cores)))
        is_route_v33 = bool(getattr(prior_v82, "is_route_v33", True))
        eff_arm = "ab" if eff_sched == "3launch" else ("b0" if eff_sched == "2launch_b0" else "a0")
        cfg = V115MergedConfig(
            arm=eff_arm,
            schedule=eff_sched,
            split_ratio_b=rb,
            split_ratio_a=ra,
            palindrome=pal,
            use_offset_diff=is_route_v33,
            wave_align=eff_wa,
            uc_dn_a_mode=eff_uc_a,
            ready_prefix_post2=want_rpp,
            rpp_mode=eff_rpp_mode,
        )

        def _post2_pipe_enabled() -> bool:
            return bool(getattr(moe, "moe_post2_pipe", False) and getattr(engine, "_v30_moe_post2_pipe", False))

        exec_cand = V115Gmm2MergedExecutor(
            ops_ns.gmm2_merged_fullA,
            cfg=cfg,
            aic_cores=aic_cores,
            vec_cores=vec_cores,
            is_route_v33=is_route_v33,
            supports_v115b=has_115b,
            g8_a_override_fn=g8_a_override,
            post2_pipe_check=_post2_pipe_enabled,
            rpp_a1_stream=pre_stream_a1,
        )

        # P0-1 Strict Zero-HCCL startup RAW-INT16 parity gate (resolves `_ascend_w2_t` first, NEVER silently skips!)
        must_parity = (ops_override is None) if require_parity is None else bool(require_parity)
        parity_executed = False
        if must_parity:
            if prior_v82 is None or not hasattr(prior_v82, "run_g2_part"):
                raise RuntimeError("V115B parity gate requires prior_v82.run_g2_part (refusing silent skip)")
            blocks = list(getattr(getattr(engine, "transformer", None), "blocks", ()))
            if not blocks:
                raise RuntimeError("V115B parity gate: engine.transformer.blocks is empty")
            w2_nz = _resolve_w2_nz_tensor(blocks[0])
            if w2_nz is None:
                raise RuntimeError("V115B parity gate: missing W2 tensor (_ascend_w2_t / _v18_w2_nz) on blk0.ffn")
            dev = w2_nz.device
            num_e = int(w2_nz.shape[0])
            g = torch.Generator(device="cpu").manual_seed(115007)
            c_b_cpu = torch.randint(0, 14, (vec_cores, 64), generator=g, dtype=torch.int32)
            c_a_cpu = torch.randint(0, 14, (vec_cores, 64), generator=g, dtype=torch.int32)
            c_b_cpu[:, num_e:] = 0
            c_a_cpu[:, num_e:] = 0

            def _make_scr(c_cpu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
                gl_cpu = c_cpu[:, :num_e].sum(dim=0, dtype=torch.int64)
                off_cpu = torch.zeros_like(c_cpu)
                base = 0
                for e in range(num_e):
                    run = base
                    for c in range(vec_cores):
                        off_cpu[c, e] = run
                        run += int(c_cpu[c, e].item())
                    base = run
                scr = torch.cat([off_cpu.reshape(-1), c_cpu.reshape(-1)], dim=0).to(dev).contiguous()
                return gl_cpu.to(dev).contiguous(), scr, int(gl_cpu.sum().item())

            gl_b, scr_b, mb = _make_scr(c_b_cpu)
            gl_a, scr_a, ma = _make_scr(c_a_cpu)
            act_b = (torch.randn((mb, 768), generator=g) * 0.25).to(torch.bfloat16).to(dev).contiguous()
            act_a = (torch.randn((ma, 768), generator=g) * 0.25).to(torch.bfloat16).to(dev).contiguous()

            dn_b_ref = torch.zeros((mb, 2048), dtype=torch.bfloat16, device=dev)
            dn_a_ref = torch.zeros((ma, 2048), dtype=torch.bfloat16, device=dev)
            prior_v82.run_g2_part(act_b, w2_nz, gl_b, None, dn_b_ref, part=PART_FULL, rev_experts=False)
            prior_v82.run_g2_part(act_a, w2_nz, gl_a, None, dn_a_ref, part=PART_FULL, rev_experts=False)

            dn_b_new = torch.zeros_like(dn_b_ref)
            dn_a_new = torch.zeros_like(dn_a_ref)
            exec_cand._launch(
                act_b=act_b, gl_b=gl_b, scr_b=scr_b, dn_b=dn_b_new, part_b=PART_PREFIX,
                act_a=None, gl_a=None, scr_a=None, dn_a=None, part_a=PART_NONE,
                w2_nz=w2_nz, rev_experts=False, uc_act=True, uc_dn=True,
                wave_align=False, uc_dn_a_mode=eff_uc_a,
            )
            exec_cand._launch(
                act_b=act_b, gl_b=gl_b, scr_b=scr_b, dn_b=dn_b_new, part_b=PART_SUFFIX,
                act_a=act_a, gl_a=gl_a, scr_a=scr_a, dn_a=dn_a_new, part_a=PART_PREFIX,
                w2_nz=w2_nz, rev_experts=pal, uc_act=True, uc_dn=True,
                wave_align=eff_wa, uc_dn_a_mode=eff_uc_a,
            )
            exec_cand._launch(
                act_b=None,
                gl_b=gl_b if eff_wa else None,
                scr_b=scr_b if eff_wa else None,
                dn_b=dn_b_new if eff_wa else None,
                part_b=PART_SUFFIX_META if eff_wa else PART_NONE,
                act_a=act_a, gl_a=gl_a, scr_a=scr_a, dn_a=dn_a_new, part_a=PART_SUFFIX,
                w2_nz=w2_nz, rev_experts=False, uc_act=True, uc_dn=True,
                wave_align=eff_wa, uc_dn_a_mode=eff_uc_a,
            )
            sf = getattr(engine, "_sync", None)
            if callable(sf):
                sf()
            elif dev.type == "npu" and hasattr(torch, "npu"):
                torch.npu.synchronize(dev)

            ok_b = bool(torch.equal(dn_b_ref.view(torch.int16), dn_b_new.view(torch.int16)))
            ok_a = bool(torch.equal(dn_a_ref.view(torch.int16), dn_a_new.view(torch.int16)))
            if not (ok_b and ok_a):
                raise RuntimeError(f"V115B startup RAW-INT16 parity mismatch (ok_b={ok_b}, ok_a={ok_a})")
            exec_cand.launches = 0
            parity_executed = True

        if must_parity and not parity_executed:
            raise RuntimeError("V115B parity_executed invariant failed")

        cand = exec_cand
        local_ok = True
        msg = (
            f"sched={eff_sched} rb={rb:.3f}(j={exec_cand.split_core_j_b}) ra={ra:.3f}(j={exec_cand.split_core_j_a}) "
            f"pal={int(pal)} wa={int(eff_wa)} uc_dn_a={eff_uc_a} rpp={int(want_rpp)}({eff_rpp_mode}) "
            f"parity={int(parity_executed)} aic={aic_cores}"
        )
    except Exception as exc:
        logger.warning("[Rank %s] V115B startup failed (%s); keeping prior GMM2 executor", getattr(engine, "rank", 0), exc)
        local_ok = False
        msg = f"err:{type(exc).__name__}:{exc}"

    sync_and = getattr(engine, "_sync_bool_and", None)
    consensus_ok = bool(sync_and(bool(local_ok))) if callable(sync_and) else bool(local_ok)
    if consensus_ok and cand is not None:
        moe = getattr(engine, "_v18_moe", None)
        if moe is not None:
            moe._v115_prior_v82 = getattr(moe, "_v82_prefix", None)
            moe._v82_prefix = cand
            if want_rpp:
                engine._v30_moe_post2_pipe = True
                moe.moe_post2_pipe = True
                if eff_rpp_mode == "a1_only" and pre_stream_a1 is not None:
                    moe._s_v115b_g8a1 = pre_stream_a1
                elif eff_rpp_mode == "stream3" and pre_stream_g8a is not None:
                    moe._s_g8a = pre_stream_g8a
                    moe.g8_streams = 3
        logger.info("[Rank %s] V115B R3 Wave-Aligned Dual-Source Merged-M GMM2 ACTIVE (%s)", getattr(engine, "rank", 0), msg)
        return True

    logger.warning("[Rank %s] V115B R3 rejected by dual-rank gate (%s)", getattr(engine, "rank", 0), msg)
    return False
