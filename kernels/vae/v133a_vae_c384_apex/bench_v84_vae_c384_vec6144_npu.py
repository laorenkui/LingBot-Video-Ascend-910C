"""Standalone 910C A3 Parity Gate (0.0 RAW-INT16 vs #51D-C384 + Fused `cache_out` Parity) & ABBA Shootout for `#84-C384`!"""
from __future__ import annotations

import argparse
import statistics
from pathlib import Path

import torch
import torch_npu

from build_v84_vae_c384_vec6144 import DEFAULT_OUT, build_extension, load_library

ACL_FORMAT_NDC1HWC0 = 32
ACL_FORMAT_FRACTAL_Z_3D = 33


def _detect_aic() -> int:
    props = torch.npu.get_device_properties(torch.npu.current_device())
    for attr, fac in (("cube_core_num", 1), ("ai_core_num", 1), ("vector_core_num", 2)):
        v = getattr(props, attr, 0)
        if isinstance(v, int) and v in (20 * fac, 24 * fac):
            return v // fac
    return 20


def _empty_ndc(shape, dev):
    return torch_npu.empty_with_format(shape, dtype=torch.bfloat16, device=dev, acl_format=ACL_FORMAT_NDC1HWC0)


def _time_op(fn, warmup: int = 4, iters: int = 12) -> float:
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    ts = []
    for _ in range(iters):
        e0 = torch.npu.Event(enable_timing=True)
        e1 = torch.npu.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        e1.synchronize()
        ts.append(float(e0.elapsed_time(e1)))
    return float(statistics.median(ts))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--ref-so", type=Path, default=None, help="Optional v51d_vae_conv3d_c384_mix.so for direct ABBA & RAW-INT16 parity")
    ap.add_argument("--build", action="store_true")
    args = ap.parse_args()

    torch.npu.config.allow_internal_format = True
    if args.build or not args.so.is_file():
        build_extension(out_path=args.so)
    load_library(args.so)
    ops84 = torch.ops.v84_vae_c384_vec6144

    ops51 = None
    if args.ref_so is not None and args.ref_so.is_file():
        torch.ops.load_library(str(args.ref_so))
        ops51 = torch.ops.v51d_vae_conv3d_c384_mix

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    aic = _detect_aic()
    ws = torch.empty((int(ops84.workspace_bytes(aic)),), dtype=torch.uint8, device=dev)
    g = torch.Generator(device="cpu").manual_seed(84384)

    w_nd = (torch.randn((384, 384, 3, 3, 3), generator=g) * 0.02).to(torch.bfloat16).to(dev).contiguous()
    w_fz = torch_npu.npu_format_cast(w_nd, ACL_FORMAT_FRACTAL_Z_3D)
    bias = (torch.randn((384,), generator=g) * 0.05).to(torch.float32).to(dev).contiguous()
    gamma = (torch.randn((384,), generator=g) * 0.1 + 1.0).to(torch.float32).to(dev).contiguous()
    scale = 384.0 ** 0.5

    # Production shapes: up1 (1, 384, 22, 120, 106), up0 (1, 384, 12, 60, 56)
    for label, d_in, H, W in (("up1_20f_120x106", 22, 120, 106), ("up0_10f_60x56", 12, 60, 56)):
        d_out = d_in - 2
        x_nd = (torch.randn((1, 384, d_in, H, W), generator=g) * 0.25).to(torch.bfloat16).to(dev).contiguous()
        x_ndc = torch_npu.npu_format_cast(x_nd, ACL_FORMAT_NDC1HWC0)
        res_nd = (torch.randn((1, 384, d_out, H, W), generator=g) * 0.25).to(torch.bfloat16).to(dev).contiguous()
        res_ndc = torch_npu.npu_format_cast(res_nd, ACL_FORMAT_NDC1HWC0)

        out84 = _empty_ndc((1, 384, d_out + 2, H, W), dev)
        out84_cmp = _empty_ndc((1, 384, d_out + 2, H, W), dev)
        sum84 = _empty_ndc((1, 384, d_out, H, W), dev)
        sum84_cmp = _empty_ndc((1, 384, d_out, H, W), dev)
        co84 = _empty_ndc((1, 384, 2, H, W), dev)

        # Apples-to-apples parity across std, ctrl51, dma24, dma24_ctrl51 + fused cache_out!
        ops84.conv3d_c384_add_rmsnorm_silu(x_ndc, w_fz, bias, res_ndc, gamma, ws, out84, sum84, 2, scale, aic, False, co84, 2)
        torch.npu.synchronize()
        out84_nc = torch_npu.npu_format_cast(out84, 30)[:, :, 2:, :, :]
        sum84_nc = torch_npu.npu_format_cast(sum84, 30)
        co84_nc = torch_npu.npu_format_cast(co84, 30)
        if not torch.equal(out84_nc[:, :, -2:, :, :].view(torch.int16), co84_nc.view(torch.int16)):
            raise RuntimeError(f"Fused cache_out parity fail on {label}")

        for op_nm in (
            "conv3d_c384_add_rmsnorm_silu_ctrl51",
            "conv3d_c384_add_rmsnorm_silu_dma24",
            "conv3d_c384_add_rmsnorm_silu_dma24_ctrl51",
        ):
            co_cmp = _empty_ndc((1, 384, 2, H, W), dev)
            getattr(ops84, op_nm)(x_ndc, w_fz, bias, res_ndc, gamma, ws, out84_cmp, sum84_cmp, 2, scale, aic, False, co_cmp, 2)
            torch.npu.synchronize()
            o_nc = torch_npu.npu_format_cast(out84_cmp, 30)[:, :, 2:, :, :]
            s_nc = torch_npu.npu_format_cast(sum84_cmp, 30)
            c_nc = torch_npu.npu_format_cast(co_cmp, 30)
            if not (
                torch.equal(out84_nc.view(torch.int16), o_nc.view(torch.int16))
                and torch.equal(sum84_nc.view(torch.int16), s_nc.view(torch.int16))
                and torch.equal(co84_nc.view(torch.int16), c_nc.view(torch.int16))
            ):
                raise RuntimeError(f"{op_nm} parity fail on {label}")

        # Apples-to-apples timing matrix (Turn 25 Sec 5.4: fixed uc_out=False first, then separate UC=True test!)
        t51 = None
        if ops51 is not None:
            out51 = _empty_ndc((1, 384, d_out + 2, H, W), dev)
            sum51 = _empty_ndc((1, 384, d_out, H, W), dev)
            ops51.conv3d_c384_add_rmsnorm_silu(x_ndc, w_fz, bias, res_ndc, gamma, ws, out51, sum51, 2, scale, aic, False)
            torch.npu.synchronize()
            out51_nc = torch_npu.npu_format_cast(out51, 30)[:, :, 2:, :, :]
            sum51_nc = torch_npu.npu_format_cast(sum51, 30)
            if not (torch.equal(out51_nc.view(torch.int16), out84_nc.view(torch.int16)) and
                    torch.equal(sum51_nc.view(torch.int16), sum84_nc.view(torch.int16))):
                raise RuntimeError(f"RAW-INT16 parity fail vs #51D-C384 on {label}")
            t51 = _time_op(lambda: ops51.conv3d_c384_add_rmsnorm_silu(x_ndc, w_fz, bias, res_ndc, gamma, ws, out51, sum51, 2, scale, aic, False))

        t_std0 = _time_op(lambda: ops84.conv3d_c384_add_rmsnorm_silu(x_ndc, w_fz, bias, res_ndc, gamma, ws, out84, sum84, 2, scale, aic, False, None, 0))
        t_std2 = _time_op(lambda: ops84.conv3d_c384_add_rmsnorm_silu(x_ndc, w_fz, bias, res_ndc, gamma, ws, out84, sum84, 2, scale, aic, False, co84, 2))
        t_d24_0 = _time_op(lambda: ops84.conv3d_c384_add_rmsnorm_silu_dma24(x_ndc, w_fz, bias, res_ndc, gamma, ws, out84, sum84, 2, scale, aic, False, None, 0))
        t_d24_2 = _time_op(lambda: ops84.conv3d_c384_add_rmsnorm_silu_dma24(x_ndc, w_fz, bias, res_ndc, gamma, ws, out84, sum84, 2, scale, aic, False, co84, 2))
        t_d24_c51 = _time_op(lambda: ops84.conv3d_c384_add_rmsnorm_silu_dma24_ctrl51(x_ndc, w_fz, bias, res_ndc, gamma, ws, out84, sum84, 2, scale, aic, False, co84, 2))
        t_d24_uc = _time_op(lambda: ops84.conv3d_c384_add_rmsnorm_silu_dma24_ctrl51(x_ndc, w_fz, bias, res_ndc, gamma, ws, out84, sum84, 2, scale, aic, True, co84, 2))
        ref_str = f"#51D={t51:.3f}ms | " if t51 is not None else ""
        print(
            f"  [PASS {label}] {ref_str}std(t0)={t_std0:.3f}ms std(t2)={t_std2:.3f}ms "
            f"dma24(t0)={t_d24_0:.3f}ms dma24(t2)={t_d24_2:.3f}ms d24_c51(t2)={t_d24_c51:.3f}ms d24_c51_uc={t_d24_uc:.3f}ms | 0.0 RAW-INT16 EXACT",
            flush=True,
        )


if __name__ == "__main__":
    main()
