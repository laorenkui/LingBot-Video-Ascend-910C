"""Weapon #86 (`v86_dense_30b_loader`): Zero-Patch Drop-in 30B Production Loader & Zero-HCCL Parity Gate.

Hot-swaps `engine._v24_outproj_local`, `engine._v18_outp`, and `engine._v20_shdn_post2` with
Weapon #86 (`BlockMmadFullResidentAPreload<R=4/3>` + Early AIV Ring Release + Overlapped MTE3
+ optional `OutProj_local` `L1B_STAGES=3`), strictly preserving:
  - `aic_cores` (20/24-AIC), UC settings, `rev_m`, `tail_quantum`, and `_v36_ws_isolated`.
  - Zero-HCCL local RAW-INT16 startup parity gate on `m = 128 * aic + 31` vs prior contexts
    (verifies full-wave + ragged M-tail + Dual-AIV split + Layer-47 `has_next=False` + `with_rtr=True/False`).
  - Dual-rank `engine._sync_bool_and(local_ok)` atomic consensus before binding; ZERO bare `assert`.

Env toggles:
  - `ENABLE_V86_DENSE=1|0`          (default `0`)
  - `V86_DENSE_SO=/path/to/v86_dense_full_res_a.so`
  - `V86_DENSE_USE_RESA=1|0`        (default `1`; `0` runs same-.so ctrl arm for clean ABBA)
  - `V86_DENSE_OL_B3=0|1`           (default `0`; `1` enables `outproj_local_fla_b3`)
  - `V86_DENSE_QUANTUM=16|32|64|0`  (default inherits `V45_MTAIL_QUANTUM` or `16`)
  - `V86_DENSE_ENABLE_OL=1|0`       (default `1`)
  - `V86_DENSE_ENABLE_OUTP=1|0`     (default `1`)
  - `V86_DENSE_ENABLE_SHDN=1|0`     (default `1`)
"""
from __future__ import annotations

import ctypes
import logging
import os
from pathlib import Path
from typing import Any, Optional

import torch

try:
    import torch_npu
except ImportError:  # pragma: no cover - offline CPU tests
    torch_npu = None

logger = logging.getLogger("lingbot.v86_dense")


def _strict_env01(name: str, default: str = "0") -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        raw = default
    if raw not in ("0", "1"):
        raise ValueError(f"Invalid {name}={raw!r}: expected strictly '0' or '1'")
    return raw == "1"


def _as_f32_2048(t: torch.Tensor) -> torch.Tensor:
    if t.dtype == torch.float32 and t.is_contiguous() and t.dim() == 1 and t.numel() == 2048:
        return t
    return t.float().reshape(-1).contiguous()


def find_v86_dense_so(engine_file: Optional[Path] = None) -> Optional[Path]:
    env_p = os.environ.get("V86_DENSE_SO", "").strip()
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
            b / "native" / "v86_dense_full_res_a.so",
            b / "build" / "v86_dense_full_res_a.so",
            b / "v86_dense_full_res_a" / "build" / "v86_dense_full_res_a.so",
        ):
            if cand.is_file():
                return cand.resolve()
    return None


def _ensure_loaded(so_path: Path) -> None:
    if hasattr(torch.ops, "v86_dense_full_res_a") and hasattr(torch.ops.v86_dense_full_res_a, "outp_nz_resa"):
        return
    if torch_npu is not None:
        npu_lib = Path(torch_npu.__file__).resolve().parent / "lib" / "libtorch_npu.so"
        if npu_lib.is_file():
            ctypes.CDLL(str(npu_lib), mode=ctypes.RTLD_GLOBAL)
    torch.ops.load_library(str(so_path))


class V86OutProjLocalContext:
    """Drop-in replacement for `V45OutProjLocalContext` supporting `b2` and `b3`."""

    def __init__(self, prior: Any, *, tail_quantum: int, use_b3: bool = False, use_noaddr: bool = False, ops_ns: Any = None) -> None:
        self.device = prior.device
        self.aic_cores = int(prior.aic_cores)
        self.use_b3 = bool(use_b3)
        self.use_noaddr = bool(use_noaddr)
        self.variant = ("fla_b3_noaddr" if use_noaddr else "fla_b3") if use_b3 else "fla_b2"
        self.tail_quantum = int(tail_quantum)
        self.rev_m = bool(getattr(prior, "rev_m", False))
        self.uc_a = bool(getattr(prior, "uc_a", True))
        self.uc_w = bool(getattr(prior, "uc_w", False))
        self.uc_c = bool(getattr(prior, "uc_c", False))
        self._out_buf = getattr(prior, "_out_buf", None)
        self._ops = ops_ns if ops_ns is not None else torch.ops.v86_dense_full_res_a
        self.calls: int = 0

    def _get_out_buf(self, m_rows: int, n_cols: int) -> torch.Tensor:
        if self._out_buf is None or self._out_buf.shape[0] < m_rows or self._out_buf.shape[1] != n_cols:
            self._out_buf = torch.empty((m_rows, n_cols), device=self.device, dtype=torch.bfloat16)
        return self._out_buf[:m_rows]

    def run(
        self,
        a_bf16: torch.Tensor,
        w_t_nz: torch.Tensor,
        bias_f32: Optional[torch.Tensor] = None,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        a_in = a_bf16 if a_bf16.is_contiguous() else a_bf16.contiguous()
        m_rows = int(a_in.shape[0])
        n_cols = int(w_t_nz.shape[1])
        c_out = out if out is not None else self._get_out_buf(m_rows, n_cols)
        fn = (self._ops.outproj_local_fla_b3_noaddr if (self.use_b3 and self.use_noaddr and hasattr(self._ops, "outproj_local_fla_b3_noaddr")) else (self._ops.outproj_local_fla_b3 if self.use_b3 else self._ops.outproj_local_fla_b2))
        fn(
            a_in, w_t_nz, bias_f32, c_out, self.aic_cores, self.tail_quantum,
            self.rev_m, self.uc_a, self.uc_w, self.uc_c,
        )
        self.calls += 1
        return c_out


VALID_DENSE_ARMS = ("ctrl", "cube", "aiv", "resa", "bs", "bs_noaddr", "resa_noaddr")


class V86OutProjPost1Context:
    """Drop-in replacement for `V45OutProjPost1Context` supporting 4-arm ablation (`ctrl`/`cube`/`aiv`/`resa`)."""

    def __init__(
        self,
        prior: Any,
        *,
        tail_quantum: int,
        use_resa: bool = True,
        arm: Optional[str] = None,
        ops_ns: Any = None,
    ) -> None:
        self.device = prior.device
        self.aic_cores = int(prior.aic_cores)
        self.mode = "nz"
        eff_arm = (arm.strip().lower() if arm is not None else ("resa" if use_resa else "ctrl"))
        if eff_arm not in VALID_DENSE_ARMS:
            raise ValueError(f"Unsupported V86 dense arm={eff_arm!r}; expected {VALID_DENSE_ARMS}")
        self.arm = eff_arm
        self.use_resa = eff_arm in ("cube", "resa", "bs", "bs_noaddr", "resa_noaddr")
        self.variant = f"nz_{eff_arm}"
        self.tail_quantum = int(tail_quantum)
        self.uc_peer = bool(getattr(prior, "uc_peer", False))
        self.uc_sub1 = bool(getattr(prior, "uc_sub1", False))
        self.uc_x_local = bool(getattr(prior, "uc_x_local", True))
        self.uc_x_dst = bool(getattr(prior, "uc_x_dst", True))
        self.uc_in_buf = bool(getattr(prior, "uc_in_buf", False))
        self.uc_rtr_f32 = bool(getattr(prior, "uc_rtr_f32", True))
        self._ops = ops_ns if ops_ns is not None else torch.ops.v86_dense_full_res_a
        self.ws_bytes = int(self._ops.workspace_bytes(self.aic_cores))
        prior_ws = getattr(prior, "ws", None)
        if prior_ws is not None and prior_ws.device == self.device and prior_ws.dtype == torch.uint8 and prior_ws.numel() >= self.ws_bytes:
            self.ws = prior_ws
        else:
            self.ws = torch.empty((self.ws_bytes,), device=self.device, dtype=torch.uint8)
        self.calls: int = 0

    def run(
        self,
        *,
        peer_recv: torch.Tensor,
        w_out_peer_t_nz: Optional[torch.Tensor],
        attn_sub1: torch.Tensor,
        x_local: torch.Tensor,
        norm_post_attn_w: torch.Tensor,
        gt_a: torch.Tensor,
        norm2_w: torch.Tensor,
        sc_m: torch.Tensor,
        sh_m: torch.Tensor,
        eps: float,
        x_dst: torch.Tensor,
        in_buf: torch.Tensor,
        router_f32_buf: Optional[torch.Tensor] = None,
        w_out_peer_cm: Optional[torch.Tensor] = None,
        ws: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _ = w_out_peer_cm
        if w_out_peer_t_nz is None:
            raise ValueError("V86OutProjPost1Context requires non-None FRACTAL_NZ w_out_peer_t_nz")
        work = (
            ws
            if (ws is not None and ws.device == self.device and ws.dtype == torch.uint8 and ws.numel() >= self.ws_bytes)
            else self.ws
        )
        fn = getattr(self._ops, f"outp_nz_{self.arm}")
        fn(
            peer_recv, w_out_peer_t_nz, attn_sub1, x_local,
            _as_f32_2048(norm_post_attn_w), _as_f32_2048(gt_a),
            _as_f32_2048(norm2_w), _as_f32_2048(sc_m), _as_f32_2048(sh_m),
            work, x_dst, in_buf, router_f32_buf, float(eps),
            self.aic_cores, self.tail_quantum,
            self.uc_peer, self.uc_sub1, self.uc_x_local, self.uc_x_dst, self.uc_in_buf, self.uc_rtr_f32,
        )
        self.calls += 1
        return x_dst, in_buf


class V86ShDnPost2Context:
    """Drop-in replacement for `V45ShDnPost2Context` supporting 4-arm ablation (`ctrl`/`cube`/`aiv`/`resa`)."""

    def __init__(
        self,
        prior: Any,
        *,
        tail_quantum: int,
        use_resa: bool = True,
        arm: Optional[str] = None,
        ops_ns: Any = None,
    ) -> None:
        self.device = prior.device
        self.aic_cores = int(prior.aic_cores)
        self.mode = "nz"
        eff_arm = (arm.strip().lower() if arm is not None else ("resa" if use_resa else "ctrl"))
        if eff_arm not in VALID_DENSE_ARMS:
            raise ValueError(f"Unsupported V86 dense arm={eff_arm!r}; expected {VALID_DENSE_ARMS}")
        self.arm = eff_arm
        self.use_resa = eff_arm in ("cube", "resa", "bs", "bs_noaddr", "resa_noaddr")
        self.variant = f"nz_{eff_arm}"
        self.tail_quantum = int(tail_quantum)
        self.uc_inputs = bool(getattr(prior, "uc_inputs", True))
        self.uc_x_dst2 = bool(getattr(prior, "uc_x_dst2", True))
        self.uc_in_buf = bool(getattr(prior, "uc_in_buf", False))
        self._v36_ws_isolated = bool(getattr(prior, "_v36_ws_isolated", False))
        self._ops = ops_ns if ops_ns is not None else torch.ops.v86_dense_full_res_a
        self.ws_bytes = int(self._ops.workspace_bytes(self.aic_cores))
        prior_ws = getattr(prior, "ws", None)
        if prior_ws is not None and prior_ws.device == self.device and prior_ws.dtype == torch.uint8 and prior_ws.numel() >= self.ws_bytes:
            self.ws = prior_ws
        else:
            self.ws = torch.empty((self.ws_bytes,), device=self.device, dtype=torch.uint8)
        self.calls: int = 0

    def run(
        self,
        *,
        sh_act: torch.Tensor,
        w_dn_t_nz: Optional[torch.Tensor],
        sub1: torch.Tensor,
        sub2: torch.Tensor,
        x_local: torch.Tensor,
        norm_post_ffn_w: torch.Tensor,
        gt_m: torch.Tensor,
        eps: float,
        x_dst2: torch.Tensor,
        next_norm1_w: Optional[torch.Tensor] = None,
        n_sc_a: Optional[torch.Tensor] = None,
        n_sh_a: Optional[torch.Tensor] = None,
        in_buf: Optional[torch.Tensor] = None,
        w_dn_cm: Optional[torch.Tensor] = None,
        ws: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        _ = w_dn_cm
        if w_dn_t_nz is None:
            raise ValueError("V86ShDnPost2Context requires non-None FRACTAL_NZ w_dn_t_nz")
        if self._v36_ws_isolated:
            work = self.ws
        elif ws is not None and ws.device == self.device and ws.dtype == torch.uint8 and ws.numel() >= self.ws_bytes:
            work = ws
        else:
            work = self.ws
        n_next = (
            int(next_norm1_w is not None)
            + int(n_sc_a is not None)
            + int(n_sh_a is not None)
            + int(in_buf is not None)
        )
        if n_next not in (0, 4):
            raise ValueError(
                f"V86ShDnPost2Context (P0-86-01): next AdaLN args (next_norm1_w, n_sc_a, n_sh_a, in_buf) "
                f"must be all-present or all-None, got {n_next}/4!"
            )
        has_next = (n_next == 4)
        fn = getattr(self._ops, f"shdn_nz_{self.arm}")
        fn(
            sh_act, w_dn_t_nz, sub1, sub2, x_local,
            _as_f32_2048(norm_post_ffn_w), _as_f32_2048(gt_m),
            _as_f32_2048(next_norm1_w) if has_next else None,
            _as_f32_2048(n_sc_a) if has_next else None,
            _as_f32_2048(n_sh_a) if has_next else None,
            work, x_dst2, in_buf if has_next else None, float(eps),
            self.aic_cores, self.tail_quantum,
            self.uc_inputs, self.uc_x_dst2, self.uc_in_buf,
        )
        self.calls += 1
        return x_dst2, (in_buf if has_next else None)


def maybe_activate_v86_dense(
    engine: Any,
    *,
    quantum: Optional[int] = None,
    engine_file: Optional[Path] = None,
    ops_override: Any = None,
) -> bool:
    """Opt-in dual-rank zero-HCCL activation of Weapon #86 Full-Resident-A Dense MIX fleet."""
    local_ok = False
    cand_ol = cand_outp = cand_shdn = None
    msg = "disabled"
    try:
        enabled = True if quantum is not None else _strict_env01("ENABLE_V86_DENSE", "0")
        if not enabled:
            sync_and = getattr(engine, "_sync_bool_and", None)
            if callable(sync_and):
                sync_and(False)
            return False

        default_q = os.environ.get("V45_MTAIL_QUANTUM", "16")
        raw_q = str(quantum) if quantum is not None else os.environ.get("V86_DENSE_QUANTUM", default_q)
        if raw_q not in ("0", "16", "32", "64"):
            raise ValueError(f"Invalid V86_DENSE_QUANTUM={raw_q!r} (expected 0/16/32/64)")
        q = int(raw_q)
        raw_arm = os.environ.get("V86_DENSE_ARM", "").strip().lower()
        if raw_arm:
            if raw_arm not in VALID_DENSE_ARMS:
                raise ValueError(f"Invalid V86_DENSE_ARM={raw_arm!r} (expected {VALID_DENSE_ARMS})")
            dense_arm = raw_arm
        else:
            dense_arm = "resa" if _strict_env01("V86_DENSE_USE_RESA", "1") else "ctrl"
        use_resa = dense_arm in ("cube", "resa", "bs", "bs_noaddr", "resa_noaddr")
        use_b3 = _strict_env01("V86_DENSE_OL_B3", "0")
        use_ol_noaddr = _strict_env01("V86_DENSE_OL_NOADDR", "0")
        en_ol = _strict_env01("V86_DENSE_ENABLE_OL", "1")
        en_outp = _strict_env01("V86_DENSE_ENABLE_OUTP", "1")
        en_shdn = _strict_env01("V86_DENSE_ENABLE_SHDN", "1")
        if not (en_ol or en_outp or en_shdn):
            raise ValueError("ENABLE_V86_DENSE=1 but all component toggles (OL/OUTP/SHDN) are 0")

        if ops_override is None:
            so_path = find_v86_dense_so(engine_file)
            if so_path is None:
                raise FileNotFoundError("v86_dense_full_res_a.so not found (set V86_DENSE_SO)")
            _ensure_loaded(so_path)
            ops_ns = torch.ops.v86_dense_full_res_a
        else:
            ops_ns = ops_override

        prior_ol = getattr(engine, "_v24_outproj_local", None)
        prior_outp = getattr(engine, "_v18_outp", None)
        prior_shdn = getattr(engine, "_v20_shdn_post2", None)
        blocks = list(engine.transformer.blocks)
        if not blocks:
            raise RuntimeError("engine.transformer.blocks is empty")
        blk0 = blocks[0]
        dev = engine.device
        aic = int(getattr(prior_outp or prior_shdn or prior_ol, "aic_cores", 20))
        m_probe = 128 * aic + 31

        def _check_w_nz(t: Any, exp_shape: tuple[int, int], label: str) -> torch.Tensor:
            if not isinstance(t, torch.Tensor) or tuple(t.shape) != exp_shape or t.dtype != torch.bfloat16:
                raise RuntimeError(f"{label} invalid tensor (got {None if t is None else (tuple(t.shape), t.dtype)})")
            if dev.type == "npu" and torch_npu is not None:
                fmt = int(torch_npu.get_npu_format(t))
                if fmt != 29:
                    raise RuntimeError(f"{label} must be FRACTAL_NZ (29), got format={fmt}")
            return t

        g = torch.Generator(device="cpu").manual_seed(86086)
        a1024 = (torch.randn((m_probe, 1024), generator=g, device="cpu") * 0.25).to(torch.bfloat16).to(dev).contiguous()
        a768 = (torch.randn((m_probe, 768), generator=g, device="cpu") * 0.25).to(torch.bfloat16).to(dev).contiguous()
        s1 = (torch.randn((m_probe, 2048), generator=g, device="cpu") * 0.25).to(torch.bfloat16).to(dev).contiguous()
        s2 = (torch.randn((m_probe, 2048), generator=g, device="cpu") * 0.25).to(torch.bfloat16).to(dev).contiguous()
        xl = (torch.randn((m_probe, 2048), generator=g, device="cpu") * 0.25).to(torch.bfloat16).to(dev).contiguous()
        v1 = torch.ones((2048,), dtype=torch.float32, device=dev)

        def _sync() -> None:
            sf = getattr(engine, "_sync", None)
            if callable(sf):
                sf()
            elif dev.type == "npu" and hasattr(torch, "npu"):
                torch.npu.synchronize(dev)

        req_count = 0
        ok_count = 0

        if en_ol:
            if prior_ol is None:
                raise RuntimeError("V86_DENSE_ENABLE_OL=1 but engine._v24_outproj_local is None")
            req_count += 1
            for bi, blk in enumerate(blocks):
                _check_w_nz(getattr(blk.attn, "_ascend_w_out_my_t_nz", None), (1024, 2048), f"blk[{bi}].attn._ascend_w_out_my_t_nz")
            w_ol = getattr(blk0.attn, "_ascend_w_out_my_t_nz")
            b_ol = getattr(blk0.attn, "_ascend_b_out_f32", None)
            c_ref = V86OutProjLocalContext(prior_ol, tail_quantum=q, use_b3=False, ops_ns=ops_ns)
            c_tst = V86OutProjLocalContext(prior_ol, tail_quantum=q, use_b3=use_b3, use_noaddr=use_ol_noaddr, ops_ns=ops_ns)
            o_ref = torch.empty((m_probe, 2048), dtype=torch.bfloat16, device=dev)
            o_tst = torch.zeros_like(o_ref)
            ref_ctx = prior_ol if callable(getattr(prior_ol, "run", None)) else c_ref
            ref_ctx.run(a1024, w_ol, b_ol, out=o_ref)
            c_tst.run(a1024, w_ol, b_ol, out=o_tst)
            _sync()
            if not (torch.isfinite(o_tst).all() and torch.equal(o_ref.view(torch.int16), o_tst.view(torch.int16))):
                raise RuntimeError(f"V86 OutProj_local RAW-INT16 parity mismatch (use_b3={use_b3})")
            cand_ol = c_tst
            ok_count += 1

        if en_outp:
            if prior_outp is None:
                raise RuntimeError("V86_DENSE_ENABLE_OUTP=1 but engine._v18_outp is None")
            if getattr(prior_outp, "mode", "nz") != "nz":
                raise RuntimeError(f"V86 OutP supports mode='nz' only (got {getattr(prior_outp, 'mode', None)!r})")
            req_count += 1
            for bi, blk in enumerate(blocks):
                _check_w_nz(getattr(blk.attn, "_ascend_w_out_peer_t_nz", None), (1024, 2048), f"blk[{bi}].attn._ascend_w_out_peer_t_nz")
            w_op = getattr(blk0.attn, "_ascend_w_out_peer_t_nz")
            c_ctrl = V86OutProjPost1Context(prior_outp, tail_quantum=q, arm="ctrl", ops_ns=ops_ns)
            c_tst = V86OutProjPost1Context(prior_outp, tail_quantum=q, arm=dense_arm, ops_ns=ops_ns)
            ref_ctx = prior_outp if callable(getattr(prior_outp, "run", None)) else c_ctrl
            for with_rtr in (False, True):
                xd0 = torch.empty((m_probe, 2048), dtype=torch.bfloat16, device=dev)
                ib0 = torch.empty((m_probe, 2048), dtype=torch.bfloat16, device=dev)
                rtr0 = torch.empty((m_probe, 2048), dtype=torch.float32, device=dev) if with_rtr else None
                xd1, ib1 = torch.zeros_like(xd0), torch.zeros_like(ib0)
                rtr1 = torch.zeros_like(rtr0) if with_rtr else None
                ref_ctx.run(peer_recv=a1024, w_out_peer_t_nz=w_op, attn_sub1=s1, x_local=xl, norm_post_attn_w=v1, gt_a=v1, norm2_w=v1, sc_m=v1, sh_m=v1, eps=1e-6, x_dst=xd0, in_buf=ib0, router_f32_buf=rtr0)
                c_tst.run(peer_recv=a1024, w_out_peer_t_nz=w_op, attn_sub1=s1, x_local=xl, norm_post_attn_w=v1, gt_a=v1, norm2_w=v1, sc_m=v1, sh_m=v1, eps=1e-6, x_dst=xd1, in_buf=ib1, router_f32_buf=rtr1)
                _sync()
                ok_rtr = True if not with_rtr else bool(torch.isfinite(rtr1).all() and torch.equal(rtr0.view(torch.int32), rtr1.view(torch.int32)))
                if not (
                    torch.isfinite(xd1).all()
                    and torch.isfinite(ib1).all()
                    and torch.equal(xd0.view(torch.int16), xd1.view(torch.int16))
                    and torch.equal(ib0.view(torch.int16), ib1.view(torch.int16))
                    and ok_rtr
                ):
                    raise RuntimeError(f"V86 OutP RAW-INT16 parity mismatch (use_resa={use_resa}, with_rtr={with_rtr})")
            cand_outp = c_tst
            ok_count += 1

        if en_shdn:
            if prior_shdn is None:
                raise RuntimeError("V86_DENSE_ENABLE_SHDN=1 but engine._v20_shdn_post2 is None")
            if getattr(prior_shdn, "mode", "nz") != "nz":
                raise RuntimeError(f"V86 ShDn supports mode='nz' only (got {getattr(prior_shdn, 'mode', None)!r})")
            req_count += 1
            for bi, blk in enumerate(blocks):
                sh_mod = getattr(blk.ffn, "shared_experts", None)
                _check_w_nz(getattr(sh_mod, "_v20_w_dn_t_nz", None), (768, 2048), f"blk[{bi}].ffn.shared_experts._v20_w_dn_t_nz")
            w_sd = getattr(blk0.ffn.shared_experts, "_v20_w_dn_t_nz")
            c_ctrl = V86ShDnPost2Context(prior_shdn, tail_quantum=q, arm="ctrl", ops_ns=ops_ns)
            c_tst = V86ShDnPost2Context(prior_shdn, tail_quantum=q, arm=dense_arm, ops_ns=ops_ns)
            ref_ctx = prior_shdn if callable(getattr(prior_shdn, "run", None)) else c_ctrl
            for hn in (True, False):
                xd0 = torch.empty((m_probe, 2048), dtype=torch.bfloat16, device=dev)
                ib0 = torch.empty_like(xd0) if hn else None
                xd1 = torch.zeros_like(xd0)
                ib1 = torch.zeros_like(xd0) if hn else None
                ref_ctx.run(sh_act=a768, w_dn_t_nz=w_sd, sub1=s1, sub2=s2, x_local=xl, norm_post_ffn_w=v1, gt_m=v1, eps=1e-6, x_dst2=xd0, next_norm1_w=v1 if hn else None, n_sc_a=v1 if hn else None, n_sh_a=v1 if hn else None, in_buf=ib0)
                c_tst.run(sh_act=a768, w_dn_t_nz=w_sd, sub1=s1, sub2=s2, x_local=xl, norm_post_ffn_w=v1, gt_m=v1, eps=1e-6, x_dst2=xd1, next_norm1_w=v1 if hn else None, n_sc_a=v1 if hn else None, n_sh_a=v1 if hn else None, in_buf=ib1)
                _sync()
                ok_ib = True if not hn else bool(torch.isfinite(ib1).all() and torch.equal(ib0.view(torch.int16), ib1.view(torch.int16)))
                if not (torch.isfinite(xd1).all() and torch.equal(xd0.view(torch.int16), xd1.view(torch.int16)) and ok_ib):
                    raise RuntimeError(f"V86 ShDn RAW-INT16 parity mismatch (use_resa={use_resa}, has_next={hn})")
            cand_shdn = c_tst
            ok_count += 1

        local_ok = (req_count > 0) and (ok_count == req_count)
        msg = (
            f"Q={q} aic={aic} arm={dense_arm} ol_b3={int(use_b3)} "
            f"ol={cand_ol is not None} outp={cand_outp is not None} shdn={cand_shdn is not None} "
            f"shdn_iso={getattr(cand_shdn, '_v36_ws_isolated', None)}"
        )
    except Exception as exc:
        logger.warning("[Rank %s] V86 Dense startup failed (%s); keeping prior contexts", getattr(engine, "rank", 0), exc)
        local_ok = False
        msg = f"err:{type(exc).__name__}:{exc}"

    sync_and = getattr(engine, "_sync_bool_and", None)
    consensus_ok = bool(sync_and(bool(local_ok))) if callable(sync_and) else bool(local_ok)
    if consensus_ok:
        if cand_ol is not None:
            engine._v24_outproj_local = cand_ol
        if cand_outp is not None:
            engine._v18_outp = cand_outp
        if cand_shdn is not None:
            engine._v20_shdn_post2 = cand_shdn
        logger.info("[Rank %s] V86 Dense Full-Resident-A ACTIVE (%s)", getattr(engine, "rank", 0), msg)
        return True
    logger.warning("[Rank %s] V86 Dense rejected by dual-rank gate (%s)", getattr(engine, "rank", 0), msg)
    return False
