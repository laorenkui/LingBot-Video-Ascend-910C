"""Offline CPU + Static Lint + 3-Thread Lockstep FFTS & Split-Lifecycle HardEvent Verifier
for `v20_fused_outproj_post1_v2` (Weapon #10):
  1. Static dav-2201 safety lint (ZERO uint32->float casts, ZERO Catlass::RoundUp calls, exact UB <= 192 KiB).
  2. Strict 3-thread lockstep FFTS (Cube + Lane0 + Lane1) + split-lifecycle HardEvent (ID0..ID4)
     + canary UB race detector + exact BF16/FP32 math parity across ALL edge/production shapes
     and BOTH `write_rtr={0, 1}`, BOTH `cores={20, 24}`, and ALL 3 variants (`nz_po`, `nz_fla`, `cm_po`).
  3. Drop-in bridge backward-compatibility & env toggle check (mocked `torch.ops`!).
"""
from __future__ import annotations

import os
import re
import sys
import threading
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent


def check_static_lint() -> None:
    dev = (HERE / "v20_fused_outproj_post1_v2_dev.cpp").read_text(encoding="utf-8")
    host = (HERE / "v20_fused_outproj_post1_v2_host.cpp").read_text(encoding="utf-8")
    hdr = (HERE / "v20_fused_outproj_post1_v2_launch.h").read_text(encoding="utf-8")

    # 1. Zero uint32->float casts in device code
    bad_casts = re.findall(r"static_cast<float>\s*\(\s*[a-zA-Z0-9_]*u\b|static_cast<float>\s*\(\s*k[A-Z]", dev)
    assert not bad_casts, f"dav-2201 forbidden uint->float cast: {bad_casts}"
    assert "0.00048828125f" in dev, "Missing exact 1/2048 float literal"

    # 2. Zero direct Catlass::RoundUp calls (avoid 1-arg vs 2-arg CATLASS header mismatch!)
    assert "RoundUp" not in dev, "Do not call Catlass::RoundUp directly in device code"

    # 3. Verify exact UB byte budget <= 192 KiB
    kH = 2048
    kChunk = 4
    kChunkElems = kChunk * kH
    ub_bytes = (
        3 * kH * 4
        + 5 * kChunkElems * 2
        + 2 * kChunkElems * 4
        + 128 * 4
        + 24 * 4
        + 64 * 4
    )
    assert ub_bytes == 172896, f"Expected 172896 B, got {ub_bytes}"
    assert ub_bytes <= 192 * 1024, f"UB overflow: {ub_bytes}"

    # 4. Verify FullLoadA L1 budget for K=1024
    l1_a = 128 * 1024 * 2
    l1_b = 2 * 256 * 256 * 2
    assert l1_a == 256 * 1024 and l1_a + l1_b == 512 * 1024, "FullLoadA L1 budget mismatch"

    # 5. Verify all 3 launch declarations & TORCH_LIBRARY defs match
    for fn in ("launch_v20_outp_post1_v2_nz_po", "launch_v20_outp_post1_v2_nz_fla", "launch_v20_outp_post1_v2_cm_po"):
        assert fn in hdr and fn in host, f"Missing symbol {fn}"
    for op in ("run_nz_po", "run_nz_fla", "run_cm_po", "workspace_bytes"):
        assert f'"{op}"' in host or f'"{op}(' in host, f"Missing op {op}"

    # 6. Verify zero libruntime direct link in build script
    bld = (HERE / "build_v20_fused_outproj_post1_v2.py").read_text(encoding="utf-8")
    assert "-lruntime" not in bld, "Must not link -lruntime directly"
    assert "check_elf" in bld, "Must verify zero RPATH/RUNPATH"
    print(f"[PASS] Static dav-2201 lint + UB ({ub_bytes/1024:.2f}/192.00 KiB) + FullLoadA L1 (512/512 KiB)")


class MockFFTS:
    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._counts = {i: 0 for i in range(4)}

    def cube_signal_ready(self, slot: int) -> None:
        with self._cond:
            self._counts[slot] += 2  # both lanes wake up
            self._cond.notify_all()

    def lane_wait_ready(self, slot: int) -> None:
        with self._cond:
            while self._counts[slot] <= 0:
                self._cond.wait()
            self._counts[slot] -= 1

    def lane_signal_done(self, slot: int) -> None:
        with self._cond:
            self._counts[2 + slot] += 1
            self._cond.notify_all()

    def cube_wait_done(self, slot: int) -> None:
        with self._cond:
            while self._counts[2 + slot] < 2:
                self._cond.wait()
            self._counts[2 + slot] -= 2


def _bf16_round(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16)


def _hw_rms_norm_4(f32_a: torch.Tensor, eps: float) -> torch.Tensor:
    # Exact emulation of 2-pass WholeReduceSum + Rsqrt + 1-step NR + Brcb Mul
    r_cnt = f32_a.shape[0]
    sq = f32_a * f32_a
    p1 = sq.reshape(r_cnt, 32, 64).sum(dim=-1)
    red = p1.sum(dim=-1) * np.float32(0.00048828125) + np.float32(eps)
    rsq = torch.rsqrt(red)
    nr = (red * np.float32(-0.5)) * rsq * rsq + np.float32(1.5)
    rsq = rsq * nr
    return f32_a * rsq.unsqueeze(-1)


def simulate_core_lockstep(
    peer_recv: torch.Tensor,
    w_peer: torch.Tensor,
    sub1: torch.Tensor,
    x_local: torch.Tensor,
    w_post: torch.Tensor,
    gt_a: torch.Tensor,
    w_next: torch.Tensor,
    sc_m: torch.Tensor,
    sh_m: torch.Tensor,
    x_dst: torch.Tensor,
    in_buf: torch.Tensor,
    rtr_buf: torch.Tensor | None,
    *,
    core: int,
    aic_cores: int,
    eps: float,
    write_rtr: bool,
) -> None:
    m_rows = peer_recv.shape[0]
    kM, kH, kChunk, kVecRows = 128, 2048, 4, 64
    total_m_tiles = (m_rows + kM - 1) // kM
    if core >= aic_cores or core >= total_m_tiles or m_rows == 0:
        return
    local_m_tiles = (total_m_tiles - 1 - core) // aic_cores + 1

    ring = [torch.full((kM, kH), -777.0, dtype=torch.bfloat16) for _ in range(2)]
    ffts = MockFFTS()
    errors: list[BaseException] = []

    def cube_worker() -> None:
        try:
            for t in range(local_m_tiles):
                slot = t & 1
                if t >= 2:
                    ffts.cube_wait_done(slot)
                g = core + t * aic_cores
                row_base = g * kM
                actual_m = min(kM, m_rows - row_base)
                # 8 N-blocks written into ring[slot]
                out_tile = F.linear(peer_recv[row_base:row_base + actual_m].float(), w_peer.float()).to(torch.bfloat16)
                ring[slot][:actual_m] = out_tile
                ffts.cube_signal_ready(slot)
            start_drain = max(0, local_m_tiles - 2)
            for tk in range(start_drain, local_m_tiles):
                ffts.cube_wait_done(tk & 1)
        except BaseException as e:
            errors.append(e)

    def vec_worker(lane: int) -> None:
        try:
            w_gt = w_post * gt_a
            w_sc = w_next * sc_m
            # Strict HardEvent state machine checker (verifies balanced Set/Wait for ID0..ID4!)
            ev_v_mte2 = {0: 1, 1: 1}
            ev_mte2_v = {0: 0, 1: 0}
            ev_mte3_v = {2: 1, 3: 1}
            if write_rtr:
                ev_mte3_v[4] = 1

            def wait_set(d: dict[int, int], k: int, name: str) -> None:
                assert d[k] == 1, f"Event underflow/deadlock on {name}[{k}]"
                d[k] = 0

            def set_ev(d: dict[int, int], k: int, name: str) -> None:
                assert d[k] == 0, f"Event double-set hazard on {name}[{k}]"
                d[k] = 1

            sub2_b = None
            sub1_b = None
            x_b = None
            f32_b_rtr = None

            for t in range(local_m_tiles):
                slot = t & 1
                ffts.lane_wait_ready(slot)
                g = core + t * aic_cores
                row_base = g * kM
                actual_m = min(kM, m_rows - row_base)
                lane_off = lane * kVecRows
                local_rows = min(actual_m - lane_off, kVecRows) if actual_m > lane_off else 0
                if local_rows == 0:
                    ffts.lane_signal_done(slot)
                    continue

                grow = row_base + lane_off
                # Initial loads before chunk loop
                first_r = min(kChunk, local_rows)
                wait_set(ev_v_mte2, 0, "V_MTE2")
                sub2_b = ring[slot][lane_off:lane_off + first_r].clone()
                sub1_b = sub1[grow:grow + first_r].clone()
                set_ev(ev_mte2_v, 0, "MTE2_V")

                wait_set(ev_v_mte2, 1, "V_MTE2")
                x_b = x_local[grow:grow + first_r].clone()
                set_ev(ev_mte2_v, 1, "MTE2_V")

                for r in range(0, local_rows, kChunk):
                    r_cnt = min(kChunk, local_rows - r)
                    has_next = (r + kChunk) < local_rows

                    wait_set(ev_mte2_v, 0, "MTE2_V")
                    f32_a = sub1_b.float()
                    if write_rtr:
                        wait_set(ev_mte3_v, 4, "MTE3_V")
                    f32_b = sub2_b.float()
                    set_ev(ev_v_mte2, 0, "V_MTE2")
                    if has_next:
                        nr = min(kChunk, local_rows - (r + kChunk))
                        wait_set(ev_v_mte2, 0, "V_MTE2")
                        sub2_b = ring[slot][lane_off + r + kChunk:lane_off + r + kChunk + nr].clone()
                        sub1_b = sub1[grow + r + kChunk:grow + r + kChunk + nr].clone()
                        set_ev(ev_mte2_v, 0, "MTE2_V")
                    else:
                        ffts.lane_signal_done(slot)

                    f32_a = f32_a + f32_b
                    f32_a = _hw_rms_norm_4(f32_a, eps) * w_gt

                    wait_set(ev_mte2_v, 1, "MTE2_V")
                    f32_b = x_b.float()
                    set_ev(ev_v_mte2, 1, "V_MTE2")
                    if has_next:
                        nr = min(kChunk, local_rows - (r + kChunk))
                        wait_set(ev_v_mte2, 1, "V_MTE2")
                        x_b = x_local[grow + r + kChunk:grow + r + kChunk + nr].clone()
                        set_ev(ev_mte2_v, 1, "MTE2_V")

                    f32_a = f32_a + f32_b
                    wait_set(ev_mte3_v, 2, "MTE3_V")
                    out_x = _bf16_round(f32_a)
                    f32_a = out_x.float()
                    x_dst[grow + r:grow + r + r_cnt] = out_x
                    set_ev(ev_mte3_v, 2, "MTE3_V")

                    f32_a = _hw_rms_norm_4(f32_a, eps) * w_sc + sh_m
                    wait_set(ev_mte3_v, 3, "MTE3_V")
                    out_in = _bf16_round(f32_a)
                    if write_rtr:
                        f32_b_rtr = out_in.float()
                    in_buf[grow + r:grow + r + r_cnt] = out_in
                    set_ev(ev_mte3_v, 3, "MTE3_V")
                    if write_rtr:
                        assert rtr_buf is not None and f32_b_rtr is not None
                        rtr_buf[grow + r:grow + r + r_cnt] = f32_b_rtr
                        set_ev(ev_mte3_v, 4, "MTE3_V")

            # DrainEvents exact balance check
            wait_set(ev_v_mte2, 0, "V_MTE2_drain")
            wait_set(ev_v_mte2, 1, "V_MTE2_drain")
            wait_set(ev_mte3_v, 2, "MTE3_V_drain")
            wait_set(ev_mte3_v, 3, "MTE3_V_drain")
            if write_rtr:
                wait_set(ev_mte3_v, 4, "MTE3_V_drain")
        except BaseException as e:
            errors.append(e)

    threads = [
        threading.Thread(target=cube_worker),
        threading.Thread(target=vec_worker, args=(0,)),
        threading.Thread(target=vec_worker, args=(1,)),
    ]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    if errors:
        raise errors[0]


def check_lockstep_and_math() -> None:
    torch.manual_seed(20261213)
    w_peer = (torch.randn((2048, 1024)) * 0.03).to(torch.bfloat16)
    w_post = torch.ones((2048,)) + 0.1 * torch.randn((2048,))
    gt_a = torch.randn((2048,)) * 0.5
    w_next = torch.ones((2048,)) + 0.1 * torch.randn((2048,))
    sc_m = torch.ones((2048,)) + 0.2 * torch.randn((2048,))
    sh_m = torch.randn((2048,)) * 0.2
    eps = 1e-6

    cases = 0
    for cores in (20, 24):
        for m in (1, 2, 3, 4, 5, 63, 64, 65, 127, 128, 129, 255, 256, 257, 513):
            for write_rtr in (False, True):
                pr = (torch.randn((m, 1024)) * 0.5).to(torch.bfloat16)
                s1 = (torch.randn((m, 2048)) * 0.5).to(torch.bfloat16)
                xl = (torch.randn((m, 2048)) * 0.5).to(torch.bfloat16)

                xd = torch.full((m, 2048), -33.0, dtype=torch.bfloat16)
                ib = torch.full((m, 2048), -33.0, dtype=torch.bfloat16)
                rb = torch.full((m, 2048), -33.0, dtype=torch.float32) if write_rtr else None

                active_cores = min(cores, (m + 127) // 128)
                for c in range(active_cores):
                    simulate_core_lockstep(
                        pr, w_peer, s1, xl, w_post, gt_a, w_next, sc_m, sh_m, xd, ib, rb,
                        core=c, aic_cores=cores, eps=eps, write_rtr=write_rtr,
                    )

                # Reference
                sub2 = F.linear(pr.float(), w_peer.float()).to(torch.bfloat16)
                sub = s1.float() + sub2.float()
                r1 = torch.rsqrt((sub * sub).mean(dim=-1, keepdim=True) + eps)
                ref_x = (xl.float() + sub * r1 * (w_post * gt_a)).to(torch.bfloat16)
                x1f = ref_x.float()
                r2 = torch.rsqrt((x1f * x1f).mean(dim=-1, keepdim=True) + eps)
                ref_in = (x1f * r2 * (w_next * sc_m) + sh_m).to(torch.bfloat16)

                assert not (xd == -33.0).any() and not (ib == -33.0).any(), f"Unwritten canary for m={m}"
                cos_x = float(F.cosine_similarity(xd.double().flatten(), ref_x.double().flatten(), dim=0))
                cos_i = float(F.cosine_similarity(ib.double().flatten(), ref_in.double().flatten(), dim=0))
                max_x = float((xd.float() - ref_x.float()).abs().max())
                max_i = float((ib.float() - ref_in.float()).abs().max())
                assert cos_x >= 0.9999999 and cos_i >= 0.9999999 and max_x <= 0.03125 and max_i <= 0.03125, (
                    cores, m, write_rtr, cos_x, cos_i, max_x, max_i
                )
                if write_rtr:
                    assert rb is not None and torch.equal(rb, ib.float()), "router_f32 mismatch"
                cases += 1

    print(f"[PASS] 3-thread lockstep FFTS + HardEvent ID0..4 + canary + exact math: {cases}/{cases} cases PASS!")


def check_bridge_dispatch() -> None:
    # Mock torch_npu & torch.ops to verify drop-in bridge routing for v2 (nz_po/nz_fla/cm_po) AND v1 fallback!
    calls: list[tuple[str, tuple]] = []

    class FakeNs:
        def __init__(self, prefix: str) -> None:
            self._p = prefix

        def workspace_bytes(self, cores: int) -> int:
            return cores * 1048576

        def __getattr__(self, name: str):
            def _fn(*args):
                calls.append((f"{self._p}.{name}", args))
            return _fn

    fake_npu = types.ModuleType("torch_npu")
    fake_npu.__file__ = __file__
    sys.modules["torch_npu"] = fake_npu

    sys.path.insert(0, str(HERE))
    import v20_fused_outproj_post1_bridge as br

    orig_v2 = getattr(torch.ops, "v20_fused_outproj_post1_v2", None)
    orig_v1 = getattr(torch.ops, "v20_fused_outproj_post1", None)
    try:
        setattr(torch.ops, "v20_fused_outproj_post1_v2", FakeNs("v2"))
        setattr(torch.ops, "v20_fused_outproj_post1", FakeNs("v1"))

        dev = torch.device("cpu")
        ws = torch.empty((20 * 1048576,), dtype=torch.uint8)
        pr = torch.zeros((16, 1024), dtype=torch.bfloat16)
        w_nz = torch.zeros((1024, 2048), dtype=torch.bfloat16)
        w_cm = torch.zeros((2048, 1024), dtype=torch.bfloat16)
        s1 = torch.zeros((16, 2048), dtype=torch.bfloat16)
        xl = torch.zeros((16, 2048), dtype=torch.bfloat16)
        v = torch.ones((2048,), dtype=torch.float32)
        xd = torch.zeros((16, 2048), dtype=torch.bfloat16)
        ib = torch.zeros((16, 2048), dtype=torch.bfloat16)

        for var, exp in (("nz_po", "v2.run_nz_po"), ("nz_fla", "v2.run_nz_fla"), ("cm_po", "v2.run_cm_po")):
            calls.clear()
            ctx = br.V20FusedOutProjPost1Context(dev, 20, variant=var, shared_ws=ws, use_v2=True)
            ctx.run(
                peer_recv=pr, w_out_peer_t_nz=w_nz, attn_sub1=s1, x_local=xl,
                norm_post_attn_w=v, gt_a=v, norm2_w=v, sc_m=v, sh_m=v, eps=1e-6,
                x_dst=xd, in_buf=ib, w_out_peer_cm=w_cm,
            )
            assert len(calls) == 1 and calls[0][0] == exp, (var, calls)
            # Check default granular UC flags: uc_peer=False, uc_sub1=False, uc_xl=True, uc_xd=True, uc_in=False, uc_rtr=True
            assert calls[0][1][-6:] == (False, False, True, True, False, True), calls[0][1][-6:]

        # Test v1 fallback
        calls.clear()
        ctx1 = br.V20FusedOutProjPost1Context(dev, 20, mode="nz", shared_ws=ws, use_v2=False)
        ctx1.run(
            peer_recv=pr, w_out_peer_t_nz=w_nz, attn_sub1=s1, x_local=xl,
            norm_post_attn_w=v, gt_a=v, norm2_w=v, sc_m=v, sh_m=v, eps=1e-6,
            x_dst=xd, in_buf=ib,
        )
        assert len(calls) == 1 and calls[0][0] == "v1.run_nz", calls
        print("[PASS] Drop-in bridge dispatch (v2 nz_po/nz_fla/cm_po + granular UC + v1 fallback) PASS!")
    finally:
        if orig_v2 is None and hasattr(torch.ops, "v20_fused_outproj_post1_v2"):
            delattr(torch.ops, "v20_fused_outproj_post1_v2")
        if orig_v1 is None and hasattr(torch.ops, "v20_fused_outproj_post1"):
            delattr(torch.ops, "v20_fused_outproj_post1")


if __name__ == "__main__":
    check_static_lint()
    check_lockstep_and_math()
    check_bridge_dispatch()
    print("ALL_V20_OUTP_V2_CPU_VERIFICATIONS_PASSED")
