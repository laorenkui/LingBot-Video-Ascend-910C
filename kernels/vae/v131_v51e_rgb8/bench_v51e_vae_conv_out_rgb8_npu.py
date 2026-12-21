"""910C A3 Live Silicon Parity Gate + Real 121-Frame Shootout for Weapon #51E (`v51e_vae_conv_out_rgb8`):
  - Parity Gate: compares `v51e_vae_conv_out_rgb8.conv_out_rgb8` directly against CANN `F.conv3d(fmt=32/33)` +
    `npu_format_cast(30)` + PyTorch exact BF16 `.clamp(-1,1).add_(1).mul_(127.5).round_().to(uint8).permute(1,2,3,0)`
    across Chunk 0 (`d_in=3`), Rank 0 crop (`w_start=0, W_out=416`), and Rank 1 crop (`w_start=8, W_out=416`).
  - Shootout: Real 121-frame chunk (`1x96x42x480x424 -> [40, 480, 416, 3] uint8`, 3 calls/vid).
"""
from __future__ import annotations

import argparse
import statistics

import torch
import torch.nn.functional as F
import torch_npu

from build_v51e_vae_conv_out_rgb8 import DEFAULT_OUT, build_extension, load_library


def _time_ms(fn, *, warmup: int = 8, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    evs = [torch.npu.Event(enable_timing=True) for _ in range(iters + 1)]
    evs[0].record()
    for i in range(iters):
        fn()
        evs[i + 1].record()
    torch.npu.synchronize()
    return statistics.median(evs[i].elapsed_time(evs[i + 1]) for i in range(iters))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--aic", type=int, default=0)
    args = ap.parse_args()

    torch.npu.set_device(0)
    torch_npu.npu.config.allow_internal_format = True
    dev = torch.device("npu:0")

    if args.rebuild or not DEFAULT_OUT.is_file():
        build_extension(out_path=DEFAULT_OUT)
    load_library(DEFAULT_OUT)

    op = torch.ops.v51e_vae_conv_out_rgb8
    ws_bytes = int(op.workspace_bytes(args.aic))
    zero_n = int(op.zero_elems())
    ring_ws = torch.empty((ws_bytes,), dtype=torch.uint8, device=dev)
    zero_bf = torch.zeros((zero_n,), dtype=torch.bfloat16, device=dev)
    print(f"[INFO] Device=npu:0 aic_req={args.aic} ring_ws={ws_bytes/1024:.1f} KiB zero_elems={zero_n}", flush=True)

    torch.manual_seed(5150)
    w_nd = (torch.randn((3, 96, 3, 3, 3), dtype=torch.float32) * 0.05).to(torch.bfloat16).to(dev).contiguous()
    w_33 = torch_npu.npu_format_cast(w_nd, 33)
    b_bf = (torch.randn((3,), dtype=torch.float32) * 0.1).to(torch.bfloat16).to(dev).contiguous()
    b_f32_16 = torch.zeros((16,), dtype=torch.float32, device=dev)
    b_f32_16[:3].copy_(b_bf.float())

    for d_in, H, W_in, w_start, W_out in (
        (3, 32, 40, 0, 32),
        (5, 32, 40, 8, 32),
        (4, 19, 25, 4, 19),
        (5, 480, 424, 0, 416),
        (5, 480, 424, 8, 416),
    ):
        d_out = d_in - 2
        x_nd = (torch.randn((1, 96, d_in, H, W_in), dtype=torch.float32) * 0.25).to(torch.bfloat16).to(dev).contiguous()
        x_32 = torch_npu.npu_format_cast(x_nd, 32)
        out_u8 = torch.empty((d_out, H, W_out, 3), dtype=torch.uint8, device=dev)

        y_ref = F.conv3d(x_32, w_33, b_bf, stride=(1, 1, 1), padding=(0, 1, 1))
        y_nc = torch_npu.npu_format_cast(y_ref, 30)[0, :, :, :, w_start:w_start + W_out]
        ref_u8 = y_nc.clamp(-1.0, 1.0).add_(1.0).mul_(127.5).round_().to(torch.uint8).permute(1, 2, 3, 0).contiguous()

        op.conv_out_rgb8(x_32, w_33, b_f32_16, zero_bf, ring_ws, out_u8, d_in, H, W_in, w_start, W_out, True, args.aic)
        torch.npu.synchronize()

        diff = (ref_u8.to(torch.int16) - out_u8.to(torch.int16)).abs()
        max_d = int(diff.max().item())
        exact_pct = float((diff == 0).float().mean().item()) * 100.0
        print(f"  [PARITY] ({d_in}x{H}x{W_in} crop=[{w_start}:+{W_out}]): max_u8_diff={max_d} exact={exact_pct:.4f}%", flush=True)
        assert max_d <= 1, f"Parity diff too large: {max_d}"

    # Real 121-frame chunk shootout: 1x96x42x480x424 -> [40, 480, 416, 3] uint8 (3 calls/vid)
    d_in, H, W_in, w_start, W_out = 42, 480, 424, 0, 416
    x_nd = (torch.randn((1, 96, d_in, H, W_in), dtype=torch.float32) * 0.25).to(torch.bfloat16).to(dev).contiguous()
    x_32 = torch_npu.npu_format_cast(x_nd, 32)
    out_u8 = torch.empty((d_in - 2, H, W_out, 3), dtype=torch.uint8, device=dev)

    def run_ref():
        y = F.conv3d(x_32, w_33, b_bf, stride=(1, 1, 1), padding=(0, 1, 1))
        yc = torch_npu.npu_format_cast(y, 30)[0, :, :, :, w_start:w_start + W_out]
        return yc.clamp(-1.0, 1.0).add_(1.0).mul_(127.5).round_().to(torch.uint8).permute(1, 2, 3, 0).contiguous()

    def run_ref_conv_only():
        return F.conv3d(x_32, w_33, b_bf, stride=(1, 1, 1), padding=(0, 1, 1))

    def run_v51e():
        op.conv_out_rgb8(x_32, w_33, b_f32_16, zero_bf, ring_ws, out_u8, d_in, H, W_in, w_start, W_out, True, args.aic)

    t_conv = _time_ms(run_ref_conv_only)
    t_full = _time_ms(run_ref)
    t_51e = _time_ms(run_v51e)
    print(f"\n=== Real 121-Frame conv_out + Crop + RGB8 Shootout (1x96x42x480x424 -> [40,480,416,3] u8, 3 calls/vid) ===", flush=True)
    print(f"  REF CANN Conv3DV2 ONLY          : {t_conv:6.3f} ms ({t_conv*3:5.1f} ms/vid)", flush=True)
    print(f"  REF CANN Conv3DV2 + Cast + RGB8 : {t_full:6.3f} ms ({t_full*3:5.1f} ms/vid)", flush=True)
    print(f"  #51E Fused ConvOut+Crop+RGB8    : {t_51e:6.3f} ms ({t_51e*3:5.1f} ms/vid) | gain: {(t_full-t_51e)*3:+.1f} ms/vid (vs conv-only: {(t_conv-t_51e)*3:+.1f} ms/vid)", flush=True)
    print("V51E_VAE_CONV_OUT_RGB8_BENCH_DONE", flush=True)


if __name__ == "__main__":
    main()
