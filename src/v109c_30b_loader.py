"""Weapon #109C (`v109c_30b_loader`): Zero-Patch Drop-in 30B Production Loader & Zero-HCCL Parity Gate.

Fuses Shared-Expert DownProj (`[M, 768] @ [768, 2048]`) + `Gather8(A)` (`dn_a, rev_a, sc_a`) + IEEE FP32 Post2
into ONE `MIX_AIC_1_2` Ascend C kernel, eliminating standalone `Gather8(A)` AND the `100 MB` `out_a` HBM round-trip!

Key Integration Properties:
  - Wraps `engine._v20_shdn_post2` (`V86ShDnPost2Context`) with `V109cShDnGather8Post2Context`, exposing
    `.stage_g8a(dn, rev, probs, expected_sub1)` and seamless fallback to `prior_shdn` when unstaged.
  - Attaches a zero-patch wrapper on `engine._v18_moe` (`V25MoeSuperW19Context`):
    * Automatically sets `v82_prefix.cfg` to `arm="b0"` (when `V109C_AUTO_V82_B0=1`, default `1`) so `G2(B)`
      remains split (hiding `moe_rs`) while `G2(A)` executes a single full-wave launch (`PART_FULL`)!
    * Skips standalone `Gather8(A)` when `want_defer` is active and stages `(dn_a, rev_a, sc_a)` directly
      into `V109cShDnGather8Post2Context` for consumption on the exact same Main stream `M`!
  - IMPORTANT SCHEDULE TIP FOR FULL +180..240 ms/vid GAIN:
    Set `V25_MOE_SH_GU_SLOT=after_router V30_SH_DECOUPLE=1` (or `V109C_AUTO_AFTER_ROUTER=1`) so `sh_gu + swiglu`
    runs in the dead Cube hole during `Route(A) + Route(B) + work_in` instead of stalling Main after `G2(A)`!
  - Zero-HCCL startup parity gate on `m = 128 * aic + 31` (full waves + ragged M-tail + odd `local_rows`
    `DataCopyPad` + 0-hit & 8-hit rows + `has_next in (True, False)`).
  - Dual-rank `engine._sync_bool_and(local_ok)` atomic consensus; ZERO bare `assert`.

Env toggles:
  - `ENABLE_V109C_SHDN_G8_POST2=1|0`   (default `0`)
  - `V109C_SO=/path/to/v109c_fused_shdn_gather8_post2.so`
  - `V109C_ARM=exact_pipe|exact_lvl|fp32_pipe|fp32_lvl` (default `exact_pipe`)
  - `V109C_QUANTUM=16|32|64|0`         (default inherits `V86_DENSE_QUANTUM` / `V45_MTAIL_QUANTUM` / `16`)
  - `V109C_UC_DN=1|0`                  (default inherits `moe.uc_g8` or `1`)
  - `V109C_AUTO_V82_B0=1|0`            (default `1`)
  - `V109C_AUTO_AFTER_ROUTER=0|1`      (default `0`; set `1` to auto-switch `sh_gu_slot='after_router'` + `sh_decouple=True`)
"""
from __future__ import annotations

import ctypes
import dataclasses
import logging
import os
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn.functional as F

try:
    import torch_npu
except ImportError:  # pragma: no cover - offline CPU tests
    torch_npu = None

logger = logging.getLogger("lingbot.v109c_p2")

VALID_V109C_ARMS = ("exact_pipe", "exact_lvl", "fp32_pipe", "fp32_lvl")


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


def find_v109c_so(engine_file: Optional[Path] = None) -> Optional[Path]:
    env_p = os.environ.get("V109C_SO", "").strip()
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
            b / "native" / "v109c_fused_shdn_gather8_post2.so",
            b / "build" / "v109c_fused_shdn_gather8_post2.so",
            b / "v109c_fused_shdn_gather8_post2" / "build" / "v109c_fused_shdn_gather8_post2.so",
        ):
            if cand.is_file():
                return cand.resolve()
    return None


def _ensure_loaded(so_path: Path) -> None:
    if hasattr(torch.ops, "v109c_fused_shdn_gather8_post2") and hasattr(
        torch.ops.v109c_fused_shdn_gather8_post2, "run_exact_pipe"
    ):
        return
    if torch_npu is not None:
        npu_lib = Path(torch_npu.__file__).resolve().parent / "lib" / "libtorch_npu.so"
        if npu_lib.is_file():
            ctypes.CDLL(str(npu_lib), mode=ctypes.RTLD_GLOBAL)
    torch.ops.load_library(str(so_path))


class V109cShDnGather8Post2Context:
    """Drop-in replacement for `engine._v20_shdn_post2` fusing `Gather8(A)` when staged."""

    def __init__(
        self,
        prior: Any,
        *,
        tail_quantum: int,
        arm: str = "exact_pipe",
        uc_dn: bool = True,
        ops_ns: Any = None,
    ) -> None:
        eff_arm = arm.strip().lower()
        if eff_arm not in VALID_V109C_ARMS:
            raise ValueError(f"Unsupported V109C arm={eff_arm!r}; expected {VALID_V109C_ARMS}")
        self._fallback = prior
        self.device = prior.device
        self.aic_cores = int(prior.aic_cores)
        self.mode = "nz"
        self.arm = eff_arm
        self.variant = f"v109c_{eff_arm}"
        self.tail_quantum = int(tail_quantum)
        self.uc_dn = bool(uc_dn)
        self.uc_inputs = bool(getattr(prior, "uc_inputs", True))
        self.uc_x_dst2 = bool(getattr(prior, "uc_x_dst2", True))
        self.uc_in_buf = bool(getattr(prior, "uc_in_buf", False))
        self._v36_ws_isolated = bool(getattr(prior, "_v36_ws_isolated", False))
        self._ops = ops_ns if ops_ns is not None else torch.ops.v109c_fused_shdn_gather8_post2
        self.ws_bytes = int(self._ops.workspace_bytes(self.aic_cores))
        prior_ws = getattr(prior, "ws", None)
        if (
            prior_ws is not None
            and prior_ws.device == self.device
            and prior_ws.dtype == torch.uint8
            and prior_ws.numel() >= self.ws_bytes
        ):
            self.ws = prior_ws
        else:
            self.ws = torch.empty((self.ws_bytes,), device=self.device, dtype=torch.uint8)

        self._staged_g8a: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None
        self.calls: int = 0
        self.fused_calls: int = 0
        self.fallback_calls: int = 0
        self.staged_skips: int = 0

    def stage_g8a(
        self,
        dn: torch.Tensor,
        rev: torch.Tensor,
        probs: torch.Tensor,
        expected_sub1: torch.Tensor,
    ) -> None:
        self._staged_g8a = (dn, rev, probs, expected_sub1)

    def clear_staged(self) -> None:
        self._staged_g8a = None

    def run_fused(
        self,
        *,
        sh_act: torch.Tensor,
        w_dn_t_nz: Optional[torch.Tensor],
        dn_a: torch.Tensor,
        rev_a: torch.Tensor,
        probs_a: torch.Tensor,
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
        ws: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if w_dn_t_nz is None:
            raise ValueError("V109cShDnGather8Post2Context requires non-None FRACTAL_NZ w_dn_t_nz")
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
                f"V109cShDnGather8Post2Context: next AdaLN args must be all-present or all-None, got {n_next}/4"
            )
        has_next = n_next == 4
        fn = getattr(self._ops, f"run_{self.arm}")
        fn(
            sh_act,
            w_dn_t_nz,
            dn_a,
            rev_a,
            probs_a,
            sub2,
            x_local,
            _as_f32_2048(norm_post_ffn_w),
            _as_f32_2048(gt_m),
            _as_f32_2048(next_norm1_w) if has_next else None,
            _as_f32_2048(n_sc_a) if has_next else None,
            _as_f32_2048(n_sh_a) if has_next else None,
            work,
            x_dst2,
            in_buf if has_next else None,
            float(eps),
            self.aic_cores,
            self.tail_quantum,
            self.uc_dn,
            self.uc_inputs,
            self.uc_x_dst2,
            self.uc_in_buf,
        )
        self.calls += 1
        self.fused_calls += 1
        return x_dst2, (in_buf if has_next else None)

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
        staged = self._staged_g8a
        self._staged_g8a = None
        if staged is not None:
            dn_a, rev_a, probs_a, exp_sub1 = staged
            if exp_sub1.data_ptr() == sub1.data_ptr() and int(rev_a.shape[0]) == int(sh_act.shape[0]):
                return self.run_fused(
                    sh_act=sh_act,
                    w_dn_t_nz=w_dn_t_nz,
                    dn_a=dn_a,
                    rev_a=rev_a,
                    probs_a=probs_a,
                    sub2=sub2,
                    x_local=x_local,
                    norm_post_ffn_w=norm_post_ffn_w,
                    gt_m=gt_m,
                    eps=eps,
                    x_dst2=x_dst2,
                    next_norm1_w=next_norm1_w,
                    n_sc_a=n_sc_a,
                    n_sh_a=n_sh_a,
                    in_buf=in_buf,
                    ws=ws,
                )
        self.calls += 1
        self.fallback_calls += 1
        return self._fallback.run(
            sh_act=sh_act,
            w_dn_t_nz=w_dn_t_nz,
            sub1=sub1,
            sub2=sub2,
            x_local=x_local,
            norm_post_ffn_w=norm_post_ffn_w,
            gt_m=gt_m,
            eps=eps,
            x_dst2=x_dst2,
            next_norm1_w=next_norm1_w,
            n_sc_a=n_sc_a,
            n_sh_a=n_sh_a,
            in_buf=in_buf,
            w_dn_cm=w_dn_cm,
            ws=ws,
        )


def _attach_moe_g8a_defer_hook(
    moe: Any,
    v109c_ctx: V109cShDnGather8Post2Context,
    *,
    auto_v82_b0: bool,
    auto_after_router: bool,
) -> dict[str, Any]:
    """Attach zero-patch staging wrapper onto `V25MoeSuperW19Context`."""
    info: dict[str, Any] = {"v82_arm": "none", "sh_gu_slot": getattr(moe, "sh_gu_slot", "?"), "sh_decouple": False}

    v82 = getattr(moe, "_v82_prefix", None)
    if v82 is not None and hasattr(v82, "cfg"):
        orig_arm = str(getattr(v82.cfg, "arm", "off"))
        if auto_v82_b0 and orig_arm in ("ab", "a0"):
            new_arm = "b0" if orig_arm == "ab" else "off"
            if dataclasses.is_dataclass(v82.cfg):
                v82.cfg = dataclasses.replace(v82.cfg, arm=new_arm)
            else:
                v82.cfg.arm = new_arm
            info["v82_arm"] = f"{orig_arm}->{new_arm}"
        else:
            info["v82_arm"] = orig_arm

    if auto_after_router and hasattr(moe, "sh_gu_slot"):
        moe.sh_gu_slot = "after_router"
        moe.sh_decouple = True
        if getattr(moe, "_s_sh", None) is None and hasattr(moe, "_rt") and hasattr(moe, "device"):
            moe._s_sh = moe._rt.create_stream(moe.device)
    info["sh_gu_slot"] = str(getattr(moe, "sh_gu_slot", "?"))
    info["sh_decouple"] = bool(getattr(moe, "sh_decouple", False))

    if getattr(moe, "_v109c_hook_installed", False):
        moe._v109c_shdn_ctx = v109c_ctx
        return info

    orig_run_w19 = moe.run_w19_layer
    orig_run_g8 = moe._run_g8
    moe._v109c_shdn_ctx = v109c_ctx
    moe._v109c_arm_defer_g8a = False

    def _wrapped_run_g8(
        dn: torch.Tensor,
        rev: torch.Tensor,
        sc: torch.Tensor,
        out: torch.Tensor,
        col_begin: int = 0,
        col_end: int = 2048,
    ) -> None:
        ctx = getattr(moe, "_v109c_shdn_ctx", None)
        dn_a_pool = getattr(moe, "_dn_a", None)
        out_a_pool = getattr(moe, "_out_a", None)
        if (
            ctx is not None
            and bool(getattr(moe, "_v109c_arm_defer_g8a", False))
            and int(col_begin) == 0
            and int(col_end) == 2048
            and dn_a_pool is not None
            and out_a_pool is not None
            and dn.data_ptr() == dn_a_pool.data_ptr()
            and out.data_ptr() == out_a_pool.data_ptr()
        ):
            ctx.stage_g8a(dn=dn, rev=rev, probs=sc, expected_sub1=out)
            ctx.staged_skips += 1
            return
        orig_run_g8(dn, rev, sc, out, col_begin, col_end)

    def _wrapped_run_w19(*args, **kwargs):
        sp_ctx = kwargs.get("sp_ctx")
        v82_cur = getattr(moe, "_v82_prefix", None)
        v82_ok = (v82_cur is None) or (str(getattr(v82_cur.cfg, "arm", "off")) in ("off", "b0"))
        can_fuse = bool(
            sp_ctx is not None
            and getattr(moe, "sh_dn_mode", "") == "defer_post2"
            and bool(sp_ctx.get("_v20_defer_sh_dn", False))
            and not bool(getattr(moe, "moe_post2_pipe", False))
            and getattr(moe, "g2_mode", "") == "serial"
            and v82_ok
        )
        ctx = getattr(moe, "_v109c_shdn_ctx", None)
        if ctx is not None:
            ctx.clear_staged()
        moe._v109c_arm_defer_g8a = can_fuse
        try:
            return orig_run_w19(*args, **kwargs)
        finally:
            moe._v109c_arm_defer_g8a = False

    moe._run_g8 = _wrapped_run_g8
    moe.run_w19_layer = _wrapped_run_w19
    moe._v109c_hook_installed = True
    return info


def _ref_gather8_bf16(dn: torch.Tensor, rev: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
    rows = int(rev.shape[0])
    cap = int(dn.shape[0])
    acc = torch.zeros((rows, 2048), dtype=torch.float32, device=dn.device)
    rev_l = rev.to(torch.long)
    p_f = probs.float()
    for j in range(8):
        idx = rev_l[:, j]
        mask = (idx >= 0) & (idx < cap)
        if bool(mask.any().item()):
            acc[mask] += dn[idx[mask]].float() * p_f[mask, j].unsqueeze(-1)
    return acc.to(torch.bfloat16)


def maybe_activate_v109c_shdn_g8_post2(
    engine: Any,
    *,
    arm: Optional[str] = None,
    quantum: Optional[int] = None,
    engine_file: Optional[Path] = None,
    ops_override: Any = None,
) -> bool:
    """Opt-in dual-rank zero-HCCL activation of Weapon #109C Fused ShDn+Gather8(A)+Post2."""
    local_ok = False
    cand_v109c: Optional[V109cShDnGather8Post2Context] = None
    auto_v82_b0 = True
    auto_after_router = False
    msg = "disabled"

    try:
        enabled = True if (arm is not None or quantum is not None) else _strict_env01("ENABLE_V109C_SHDN_G8_POST2", "0")
        if not enabled:
            sync_and = getattr(engine, "_sync_bool_and", None)
            if callable(sync_and):
                sync_and(False)
            return False

        eff_arm = (arm if arm is not None else os.environ.get("V109C_ARM", "exact_pipe")).strip().lower()
        if eff_arm not in VALID_V109C_ARMS:
            raise ValueError(f"Invalid V109C_ARM={eff_arm!r}; expected {VALID_V109C_ARMS}")

        default_q = os.environ.get("V86_DENSE_QUANTUM", os.environ.get("V45_MTAIL_QUANTUM", "16"))
        raw_q = str(quantum) if quantum is not None else os.environ.get("V109C_QUANTUM", default_q)
        if raw_q not in ("0", "16", "32", "64"):
            raise ValueError(f"Invalid V109C_QUANTUM={raw_q!r} (expected 0/16/32/64)")
        q = int(raw_q)

        prior_shdn = getattr(engine, "_v20_shdn_post2", None)
        if prior_shdn is None:
            raise RuntimeError("ENABLE_V109C_SHDN_G8_POST2=1 but engine._v20_shdn_post2 is None")
        if getattr(prior_shdn, "mode", "nz") != "nz":
            raise RuntimeError(f"V109C requires mode='nz' prior shdn context, got {getattr(prior_shdn, 'mode', None)!r}")

        moe = getattr(engine, "_v18_moe", None)
        default_uc_dn = "1" if bool(getattr(moe, "uc_g8", True)) else "0"
        uc_dn = _strict_env01("V109C_UC_DN", default_uc_dn)
        auto_v82_b0 = _strict_env01("V109C_AUTO_V82_B0", "1")
        auto_after_router = _strict_env01("V109C_AUTO_AFTER_ROUTER", "0")

        if ops_override is None:
            so_path = find_v109c_so(engine_file)
            if so_path is None:
                raise FileNotFoundError("v109c_fused_shdn_gather8_post2.so not found (set V109C_SO)")
            _ensure_loaded(so_path)
            ops_ns = torch.ops.v109c_fused_shdn_gather8_post2
        else:
            ops_ns = ops_override

        blocks = list(engine.transformer.blocks)
        if not blocks:
            raise RuntimeError("engine.transformer.blocks is empty")
        dev = engine.device
        for bi, blk in enumerate(blocks):
            sh_mod = getattr(blk.ffn, "shared_experts", None)
            w_dn = getattr(sh_mod, "_v20_w_dn_t_nz", None)
            if not isinstance(w_dn, torch.Tensor) or tuple(w_dn.shape) != (768, 2048) or w_dn.dtype != torch.bfloat16:
                raise RuntimeError(f"blk[{bi}].ffn.shared_experts._v20_w_dn_t_nz invalid")
            if dev.type == "npu" and torch_npu is not None:
                fmt = int(torch_npu.get_npu_format(w_dn))
                if fmt != 29:
                    raise RuntimeError(f"blk[{bi}] _v20_w_dn_t_nz must be FRACTAL_NZ (29), got {fmt}")

        w_sd = getattr(blocks[0].ffn.shared_experts, "_v20_w_dn_t_nz")
        aic = int(getattr(prior_shdn, "aic_cores", 20))
        m_probe = 128 * aic + 31
        cap_probe = 4 * m_probe

        g = torch.Generator(device="cpu").manual_seed(109109)
        a768 = (torch.randn((m_probe, 768), generator=g, device="cpu") * 0.25).to(torch.bfloat16).to(dev).contiguous()
        dn_a = (torch.randn((cap_probe, 2048), generator=g, device="cpu") * 0.25).to(torch.bfloat16).to(dev).contiguous()
        rev_cpu = torch.randint(-4, cap_probe, (m_probe, 8), generator=g, dtype=torch.int32, device="cpu")
        # Force deterministic 0-hit rows, 8-hit rows, and odd tail row!
        rev_cpu[0, :] = -1
        rev_cpu[1, :] = torch.arange(8, dtype=torch.int32)
        rev_cpu[m_probe - 1, :5] = torch.arange(5, dtype=torch.int32)
        rev_cpu[m_probe - 1, 5:] = -1
        rev_a = rev_cpu.to(dev).contiguous()
        probs_a = (torch.rand((m_probe, 8), generator=g, device="cpu") * 0.25 + 0.05).to(torch.bfloat16).to(dev).contiguous()
        s2 = (torch.randn((m_probe, 2048), generator=g, device="cpu") * 0.25).to(torch.bfloat16).to(dev).contiguous()
        xl = (torch.randn((m_probe, 2048), generator=g, device="cpu") * 0.25).to(torch.bfloat16).to(dev).contiguous()
        v1 = torch.ones((2048,), dtype=torch.float32, device=dev)

        # Reference sub1: use live v47/moe Gather8 if available for exact hardware parity, else FP32 ref
        s1_ref = torch.empty((m_probe, 2048), dtype=torch.bfloat16, device=dev)
        if moe is not None and callable(getattr(moe, "_run_g8", None)) and ops_override is None:
            moe._run_g8(dn_a, rev_a, probs_a, s1_ref, 0, 2048)
        else:
            s1_ref.copy_(_ref_gather8_bf16(dn_a, rev_a, probs_a))

        cand = V109cShDnGather8Post2Context(prior_shdn, tail_quantum=q, arm=eff_arm, uc_dn=uc_dn, ops_ns=ops_ns)

        def _sync() -> None:
            sf = getattr(engine, "_sync", None)
            if callable(sf):
                sf()
            elif dev.type == "npu" and hasattr(torch, "npu"):
                torch.npu.synchronize(dev)

        is_exact_arm = eff_arm.startswith("exact_")
        for hn in (True, False):
            xd0 = torch.empty((m_probe, 2048), dtype=torch.bfloat16, device=dev)
            ib0 = torch.empty_like(xd0) if hn else None
            xd1 = torch.zeros_like(xd0)
            ib1 = torch.zeros_like(xd0) if hn else None

            prior_shdn.run(
                sh_act=a768, w_dn_t_nz=w_sd, sub1=s1_ref, sub2=s2, x_local=xl,
                norm_post_ffn_w=v1, gt_m=v1, eps=1e-6, x_dst2=xd0,
                next_norm1_w=v1 if hn else None, n_sc_a=v1 if hn else None,
                n_sh_a=v1 if hn else None, in_buf=ib0,
            )
            cand.run_fused(
                sh_act=a768, w_dn_t_nz=w_sd, dn_a=dn_a, rev_a=rev_a, probs_a=probs_a,
                sub2=s2, x_local=xl, norm_post_ffn_w=v1, gt_m=v1, eps=1e-6, x_dst2=xd1,
                next_norm1_w=v1 if hn else None, n_sc_a=v1 if hn else None,
                n_sh_a=v1 if hn else None, in_buf=ib1,
            )
            _sync()

            if not torch.isfinite(xd1).all():
                raise RuntimeError(f"V109C non-finite x_dst2 (arm={eff_arm}, has_next={hn})")
            if hn and (ib1 is None or not torch.isfinite(ib1).all()):
                raise RuntimeError(f"V109C non-finite in_buf (arm={eff_arm}, has_next={hn})")

            if is_exact_arm:
                ok_xd = bool(torch.equal(xd0.view(torch.int16), xd1.view(torch.int16)))
                ok_ib = True if not hn else bool(torch.equal(ib0.view(torch.int16), ib1.view(torch.int16)))
                if not (ok_xd and ok_ib):
                    raise RuntimeError(
                        f"V109C RAW-INT16 parity mismatch (arm={eff_arm}, has_next={hn}, ok_xd={ok_xd}, ok_ib={ok_ib})"
                    )
            else:
                cos_xd = float(F.cosine_similarity(xd0.float().flatten(), xd1.float().flatten(), dim=0).item())
                cos_ib = (
                    1.0
                    if not hn
                    else float(F.cosine_similarity(ib0.float().flatten(), ib1.float().flatten(), dim=0).item())
                )
                if min(cos_xd, cos_ib) < 0.99999:
                    raise RuntimeError(
                        f"V109C FP32-arm cosine mismatch (arm={eff_arm}, has_next={hn}, cos_xd={cos_xd:.6f}, cos_ib={cos_ib:.6f})"
                    )

        # Reset probe counters cleanly before production bind
        cand.calls = 0
        cand.fused_calls = 0
        cand.fallback_calls = 0
        cand_v109c = cand
        local_ok = True
        msg = f"arm={eff_arm} Q={q} aic={aic} uc_dn={int(uc_dn)} iso={int(cand._v36_ws_isolated)}"
    except Exception as exc:
        logger.warning("[Rank %s] V109C startup failed (%s); keeping prior ShDn+Post2", getattr(engine, "rank", 0), exc)
        local_ok = False
        msg = f"err:{type(exc).__name__}:{exc}"

    sync_and = getattr(engine, "_sync_bool_and", None)
    consensus_ok = bool(sync_and(bool(local_ok))) if callable(sync_and) else bool(local_ok)
    if consensus_ok and cand_v109c is not None:
        engine._v20_shdn_post2 = cand_v109c
        moe = getattr(engine, "_v18_moe", None)
        hook_info = {}
        if moe is not None:
            hook_info = _attach_moe_g8a_defer_hook(
                moe, cand_v109c, auto_v82_b0=auto_v82_b0, auto_after_router=auto_after_router
            )
            if hook_info.get("sh_gu_slot") != "after_router" or not hook_info.get("sh_decouple"):
                logger.warning(
                    "[Rank %s] V109C ACTIVE but sh_gu_slot=%s sh_decouple=%s; set V25_MOE_SH_GU_SLOT=after_router "
                    "V30_SH_DECOUPLE=1 (or V109C_AUTO_AFTER_ROUTER=1) to hide sh_gu in the Route(A/B) Cube hole!",
                    getattr(engine, "rank", 0),
                    hook_info.get("sh_gu_slot"),
                    hook_info.get("sh_decouple"),
                )
        logger.info("[Rank %s] V109C Fused ShDn+Gather8(A)+Post2 ACTIVE (%s, hook=%s)", getattr(engine, "rank", 0), msg, hook_info)
        return True

    logger.warning("[Rank %s] V109C rejected by dual-rank gate (%s)", getattr(engine, "rank", 0), msg)
    return False
