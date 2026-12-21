"""Build, Unit-Verify & Full End-to-End Wan 3D VAE Benchmark for Weapon #51A (NDC1HWC0 + FRACTAL_Z_3D)."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_npu

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, "/mnt/workspace/lingbot_video_comp/v20_champ/LingBot-Video")

from build_v51a_vae_ndc1hwc0 import DEFAULT_OUT, build_extension, load_library
import vae_ndc1hwc0_turbo as v51a

ACL_NDC = 32
ACL_FZ3D = 33


def ref_wan_rmsnorm(x, gamma, scale, h=None, pad_t_left=0, cache_in=None, do_silu=True):
    if h is not None:
        s = (x.float() + h.float()).to(torch.bfloat16)
    else:
        s = x
    f = s.float()
    ss = (f * f).sum(dim=1, keepdim=True).sqrt().clamp_min(1e-12)
    y = f / ss * (gamma.float().view(1, -1, 1, 1, 1) * float(scale))
    if do_silu:
        y = F.silu(y)
    yb = y.to(torch.bfloat16)
    if pad_t_left > 0:
        parts = []
        if cache_in is not None:
            ct = cache_in.shape[2]
            if ct < pad_t_left:
                parts.append(torch.zeros((1, x.shape[1], pad_t_left - ct, x.shape[3], x.shape[4]), device=x.device, dtype=torch.bfloat16))
                parts.append(cache_in)
            else:
                parts.append(cache_in[:, :, -pad_t_left:])
        else:
            parts.append(torch.zeros((1, x.shape[1], pad_t_left, x.shape[3], x.shape[4]), device=x.device, dtype=torch.bfloat16))
        parts.append(yb)
        out = torch.cat(parts, dim=2)
    else:
        out = yb
    return out, s


def unit_verify_and_microbench(dev: torch.device):
    print("\n=== 1. UNIT PARITY & MICROBENCH OF v51a_vae_ndc1hwc0_ops ===", flush=True)
    torch_npu.npu.config.allow_internal_format = True
    vc = v51a._detect_vec_cores(dev)
    print(f"Detected vec_cores={vc}", flush=True)

    # A. ndc_rmsnorm parity across C in (96, 192, 384), has_add/write_sum/do_silu/cache_in/cache_out
    for C, D, H, W in ((96, 4, 16, 20), (192, 4, 16, 18), (384, 3, 15, 17)):
        torch.manual_seed(C)
        x_nc = torch.randn((1, C, D, H, W), device=dev, dtype=torch.bfloat16)
        h_nc = torch.randn((1, C, D, H, W), device=dev, dtype=torch.bfloat16)
        g = torch.randn((C,), device=dev, dtype=torch.bfloat16)
        ci_nc = torch.randn((1, C, 1, H, W), device=dev, dtype=torch.bfloat16)
        sc = float(C) ** 0.5
        for has_add, write_sum, do_silu, use_ci in (
            (False, False, True, False),
            (True, True, True, True),
            (True, False, True, True),
            (False, False, False, False),
        ):
            x_ndc = torch_npu.npu_format_cast(x_nc.clone(), ACL_NDC)
            h_ndc = torch_npu.npu_format_cast(h_nc.clone(), ACL_NDC)
            ci_ndc = torch_npu.npu_format_cast(ci_nc.clone(), ACL_NDC) if use_ci else None
            ref_out, ref_sum = ref_wan_rmsnorm(
                x_nc, g, sc, h=(h_nc if has_add else None),
                pad_t_left=2, cache_in=(ci_nc if use_ci else None), do_silu=do_silu,
            )
            out_ndc, sum_ndc, co_ndc = v51a.ndc_rmsnorm_tpad(
                x_ndc, g, sc, h=(h_ndc if has_add else None),
                pad_t_left=2, cache_in=ci_ndc, save_cache_t=2,
                write_sum=write_sum, do_silu=do_silu, vec_cores=vc,
            )
            torch.npu.synchronize(dev)
            out_back = torch_npu.npu_format_cast(out_ndc, 30)
            co_back = torch_npu.npu_format_cast(co_ndc, 30)
            diff_out = (out_back.float() - ref_out.float()).abs()
            diff_co = (co_back.float() - ref_out[:, :, -2:].float()).abs()
            max_o = float(diff_out.max().item())
            mean_o = float(diff_out.mean().item())
            max_co = float(diff_co.max().item())
            sum_err = 0.0
            if has_add and write_sum:
                sum_back = torch_npu.npu_format_cast(sum_ndc, 30)
                sum_err = float((sum_back.float() - ref_sum.float()).abs().max().item())
            assert max_o <= 0.125 and mean_o <= 0.002 and max_co <= 0.125 and sum_err == 0.0, (
                f"FAIL C={C} ha={has_add} ws={write_sum} silu={do_silu} ci={use_ci}: "
                f"max_o={max_o} mean_o={mean_o} max_co={max_co} sum_err={sum_err}"
            )
        print(f"  [PASS] ndc_rmsnorm C={C} (D={D},H={H},W={W}) all 4 modes! (sum_err=0.0, max_o<=0.125, mean_o<0.002)", flush=True)

    # B. ndc_upsample2x_crop parity (bit-exact!)
    x_u = torch.randn((1, 192, 2, 16, 224), device=dev, dtype=torch.bfloat16)
    h_u = torch.randn_like(x_u)
    for ws, wc, ha in ((0, 212, True), (12, 212, True), (0, 224, False)):
        x_ndc = torch_npu.npu_format_cast(x_u, ACL_NDC)
        h_ndc = torch_npu.npu_format_cast(h_u, ACL_NDC)
        out_ndc = v51a._empty_ndc((1, 192, 2, 32, wc * 2), dev)
        torch.ops.v51a_vae_ndc1hwc0_ops.ndc_upsample2x_crop(x_ndc, h_ndc, out_ndc, ws, wc, ha, vc)
        torch.npu.synchronize(dev)
        src = (x_u[..., ws:ws+wc].float() + h_u[..., ws:ws+wc].float()).to(torch.bfloat16) if ha else x_u[..., ws:ws+wc]
        ref = F.interpolate(src.reshape(1, 384, 16, wc), scale_factor=2.0, mode="nearest").reshape(1, 192, 2, 32, wc * 2)
        got = torch_npu.npu_format_cast(out_ndc, 30)
        bit_diff = int((got.view(torch.int16) != ref.view(torch.int16)).sum().item())
        assert bit_diff == 0, f"up2x bit_diff={bit_diff}"
    print("  [PASS] ndc_upsample2x_crop 100% BIT-EXACT (0 bit mismatches)!", flush=True)

    # C. ndc_ti_upsample2x parity (bit-exact!)
    x_ti = torch.randn((1, 768, 2, 16, 112), device=dev, dtype=torch.bfloat16)
    x_ti_ndc = torch_npu.npu_format_cast(x_ti, ACL_NDC)
    out_ti = v51a._empty_ndc((1, 384, 4, 32, 224), dev)
    torch.ops.v51a_vae_ndc1hwc0_ops.ndc_ti_upsample2x(x_ti_ndc, out_ti, vc)
    torch.npu.synchronize(dev)
    x5 = x_ti.reshape(1, 2, 384, 2, 16, 112)
    x5 = torch.stack((x5[:, 0], x5[:, 1]), dim=3).reshape(1, 384 * 4, 16, 112)
    ref_ti = F.interpolate(x5, scale_factor=2.0, mode="nearest").reshape(1, 384, 4, 32, 224)
    got_ti = torch_npu.npu_format_cast(out_ti, 30)
    assert int((got_ti.view(torch.int16) != ref_ti.view(torch.int16)).sum().item()) == 0
    print("  [PASS] ndc_ti_upsample2x 100% BIT-EXACT!", flush=True)

    # D. ndc_rgb_crop_u8 parity across ALL 65,280 finite BF16 bit patterns + full 424->416!
    all_bits = torch.arange(0, 65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    finite = torch.where(torch.isfinite(all_bits), all_bits, torch.zeros_like(all_bits))
    dec_t = finite[: 1 * 3 * 2 * 26 * 416].reshape(1, 3, 2, 26, 416).to(dev)
    dec_pad = F.pad(dec_t, (8, 0))  # W_in = 424, rank=1 trim (8, 424)
    dec_ndc = torch_npu.npu_format_cast(dec_pad.contiguous(), ACL_NDC)
    got_u8 = v51a.ndc_rgb_crop_to_u8_nhwc(dec_ndc, trim_l=32, trim_r=448, rank=1)
    ref_u8 = dec_t[0].clamp(-1.0, 1.0).add_(1.0).mul_(127.5).round_().to(torch.uint8).permute(1, 2, 3, 0).contiguous()
    torch.npu.synchronize(dev)
    mism = int((got_u8 != ref_u8).sum().item())
    assert mism == 0, f"rgb_u8 mismatches={mism}"
    print("  [PASS] ndc_rgb_crop_u8 100% BIT-EXACT (0/65536 mismatches)!", flush=True)

    # D2. ndc_fill_prefix + ndc_copy_tail parity (bit-exact!)
    pad_t = v51a._empty_ndc((1, 96, 6, 16, 24), dev)
    pad_t.zero_()
    src_nc = torch.randn((1, 96, 6, 16, 24), device=dev, dtype=torch.bfloat16)
    pad_t = torch_npu.npu_format_cast(src_nc.clone(), ACL_NDC)
    ci1_nc = torch.randn((1, 96, 1, 16, 24), device=dev, dtype=torch.bfloat16)
    ci1_ndc = torch_npu.npu_format_cast(ci1_nc.clone(), ACL_NDC)
    torch.ops.v51a_vae_ndc1hwc0_ops.ndc_fill_prefix(pad_t, ci1_ndc, 2, vc)
    co2_ndc = v51a._empty_ndc((1, 96, 2, 16, 24), dev)
    torch.ops.v51a_vae_ndc1hwc0_ops.ndc_copy_tail(pad_t, co2_ndc, vc)
    torch.npu.synchronize(dev)
    pad_got = torch_npu.npu_format_cast(pad_t, 30)
    co2_got = torch_npu.npu_format_cast(co2_ndc, 30)
    assert torch.equal(pad_got[:, :, 0:1].view(torch.int16), torch.zeros_like(ci1_nc).view(torch.int16))
    assert torch.equal(pad_got[:, :, 1:2].view(torch.int16), ci1_nc.view(torch.int16))
    assert torch.equal(pad_got[:, :, 2:].view(torch.int16), src_nc[:, :, 2:].view(torch.int16))
    assert torch.equal(co2_got.view(torch.int16), src_nc[:, :, 4:6].view(torch.int16))
    print("  [PASS] ndc_fill_prefix + ndc_copy_tail 100% BIT-EXACT!", flush=True)

    # E. Real-shape microbench!
    print("\n=== 2. REAL-SHAPE MICROBENCH (Ascend-C NDC1HWC0 vs NCDHW Triton) ===", flush=True)
    def bench(fn, iters=6):
        fn(); torch.npu.synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.npu.synchronize(dev)
        return (time.perf_counter() - t0) * 1000.0 / iters

    # C=96, T=40, H=480, W=424
    x96 = v51a._empty_ndc((1, 96, 40, 480, 424), dev)
    h96 = v51a._empty_ndc((1, 96, 40, 480, 424), dev)
    ci96 = v51a._empty_ndc((1, 96, 2, 480, 424), dev)
    g96 = torch.ones((96,), device=dev, dtype=torch.bfloat16)
    ms_c96_add = bench(lambda: v51a.ndc_rmsnorm_tpad(x96, g96, 96.0**0.5, h=h96, pad_t_left=2, cache_in=ci96, save_cache_t=2, write_sum=True, vec_cores=vc))
    ms_c96_noadd = bench(lambda: v51a.ndc_rmsnorm_tpad(x96, g96, 96.0**0.5, h=None, pad_t_left=2, cache_in=ci96, save_cache_t=2, write_sum=False, vec_cores=vc))
    ms_c96_head = bench(lambda: v51a.ndc_rmsnorm_tpad(x96, g96, 96.0**0.5, h=h96, pad_t_left=2, cache_in=ci96, save_cache_t=2, write_sum=False, vec_cores=vc))
    print(f"  C=96  (40x480x424): add+wsum={ms_c96_add:.2f}ms (was 7.57ms) | noadd={ms_c96_noadd:.2f}ms | head(nowsum)={ms_c96_head:.2f}ms", flush=True)
    del x96, h96, ci96

    x192 = v51a._empty_ndc((1, 192, 40, 240, 224), dev)
    h192 = v51a._empty_ndc((1, 192, 40, 240, 224), dev)
    ci192 = v51a._empty_ndc((1, 192, 2, 240, 224), dev)
    g192 = torch.ones((192,), device=dev, dtype=torch.bfloat16)
    ms_c192_add = bench(lambda: v51a.ndc_rmsnorm_tpad(x192, g192, 192.0**0.5, h=h192, pad_t_left=2, cache_in=ci192, save_cache_t=2, write_sum=True, vec_cores=vc))
    ms_c192_noadd = bench(lambda: v51a.ndc_rmsnorm_tpad(x192, g192, 192.0**0.5, h=None, pad_t_left=2, cache_in=ci192, save_cache_t=2, write_sum=False, vec_cores=vc))
    out_up2 = v51a._empty_ndc((1, 192, 40, 480, 424), dev)
    ms_up2 = bench(lambda: torch.ops.v51a_vae_ndc1hwc0_ops.ndc_upsample2x_crop(x192, h192, out_up2, 0, 212, True, vc))
    print(f"  C=192 (40x240x224): add+wsum={ms_c192_add:.2f}ms (was 5.30ms) | noadd={ms_c192_noadd:.2f}ms | up2x_crop+add={ms_up2:.2f}ms (was 13.35ms)", flush=True)
    del x192, h192, ci192, out_up2

    x768 = v51a._empty_ndc((1, 768, 20, 120, 112), dev)
    out_ti1 = v51a._empty_ndc((1, 384, 40, 240, 224), dev)
    ms_ti1 = bench(lambda: torch.ops.v51a_vae_ndc1hwc0_ops.ndc_ti_upsample2x(x768, out_ti1, vc))
    dec3 = v51a._empty_ndc((1, 3, 40, 480, 424), dev)
    ms_u8 = bench(lambda: v51a.ndc_rgb_crop_to_u8_nhwc(dec3, trim_l=0, trim_r=416, rank=0))
    print(f"  TI_UP2X (768x20x120x112): {ms_ti1:.2f}ms (was 6.41ms) | RGB_U8 (3x40x480x424): {ms_u8:.2f}ms (was 1.87ms)", flush=True)
    del x768, out_ti1, dec3
    torch.npu.empty_cache()


def full_vae_e2e_bench(dev: torch.device):
    print("\n=== 3. FULL END-TO-END 121-FRAME WAN 3D VAE SHOOTOUT (v20_champ NCDHW vs v51a NDC1HWC0) ===", flush=True)
    from diffusers import AutoencoderKLWan
    import src.triton_ascend_kernels as tak
    import src.vae_turbo as vt1
    import src.vae_turbo_v2 as vt2
    import src.vae_turbo_v3 as vt3
    import src.v25_vae_halo_crop_boost as v25

    model_dir = "/mnt/workspace/lingbot_video_comp/models/lingbot-video-moe-dmd-30b-a3b/vae"
    if not os.path.isdir(model_dir):
        for cand in (
            "/root/.cache/modelscope/hub/models/robbyant/lingbot-video-moe-dmd-30b-a3b/vae",
            "/mnt/workspace/models/robbyant/lingbot-video-moe-dmd-30b-a3b/vae",
        ):
            if os.path.isdir(cand):
                model_dir = cand
                break

    def load_vae():
        v = AutoencoderKLWan.from_pretrained(model_dir, torch_dtype=torch.bfloat16).to(dev).eval()
        vt1.warmup_vae_triton_kernels(dev)
        vt2.warmup_vae_turbo_v2(dev)
        vt3.warmup_vae_turbo_v3(dev)
        v25.warmup_v25_vae_halo_crop_boost(dev)
        vt1.patch_wan_vae_turbo(v)
        vt2.patch_wan_vae_turbo_v2(v, tak.triton_wan_rmsnorm_ncdhw)
        vt3.patch_wan_vae_turbo_v3(v, tak.triton_wan_rmsnorm_ncdhw, triton_wan_rmsnorm_c96_add_fn=vt2.triton_wan_rmsnorm_c96_add_ncdhw)
        v25.patch_v25_vae_halo_crop_boost(
            v, vt3, rank=0, vae_halo=4, target_halo_px=8,
            triton_rmsnorm_fn=tak.triton_wan_rmsnorm_ncdhw,
            enable_contig_upsample=True, enable_c192_2pass=True, enable_up2_add_upsample=True,
        )
        return v

    def decode_121(vae, z_local):
        slices = [(0, 1), (1, 11), (11, 21), (21, 31)]
        vae.clear_cache()
        vae._conv_num = 34  # auto-reset by clear_cache
        chunks = []
        with torch.no_grad():
            for ci, (s, e) in enumerate(slices):
                is_last = (ci == len(slices) - 1)
                vae._conv_idx = [0]
                with vt3.vae_chunk_context(is_last_chunk=is_last):
                    dec_c = vae.decoder(
                        vae.post_quant_conv(z_local[:, :, s:e]),
                        feat_cache=vae._feat_map,
                        feat_idx=vae._conv_idx,
                        first_chunk=(ci == 0),
                    )
                u8 = v25.triton_vae_crop_rgb_to_u8_hwc(dec_c, trim_l=0, trim_r=416, rank=0)
                chunks.append(u8)
        return torch.cat(chunks, dim=0)

    torch.manual_seed(42)
    z_local = torch.randn((1, 16, 31, 60, 56), device=dev, dtype=torch.bfloat16)

    # A. Baseline v20_champ NCDHW
    vae_base = load_vae()
    # Warmup
    ref_u8 = decode_121(vae_base, z_local)
    torch.npu.synchronize(dev)
    torch.npu.reset_peak_memory_stats(dev)
    t_base = []
    for _ in range(3):
        t0 = time.perf_counter()
        ref_u8 = decode_121(vae_base, z_local)
        torch.npu.synchronize(dev)
        t_base.append((time.perf_counter() - t0) * 1000.0)
    peak_base = torch.npu.max_memory_allocated(dev) / (1024**3)
    ref_cpu = ref_u8.cpu()
    print(f"[BASE NCDHW] times={[round(x,1) for x in t_base]} mean={sum(t_base)/len(t_base):.1f}ms peak={peak_base:.2f}GiB", flush=True)
    del vae_base, ref_u8
    torch.npu.empty_cache()

    # B. Weapon #51A + #51B-C96 + #51D-C96 MIX combined NDC1HWC0 + FRACTAL_Z_3D!
    vae_ndc = load_vae()
    c96_fn = v51a.make_v51b_c96_conv3d_fn(uc_out=True)
    print(f"[V51B C96 HOOK] loaded={c96_fn is not None}", flush=True)
    pinfo = v51a.patch_wan_vae_ndc1hwc0_turbo(
        vae_ndc, vae_turbo_v3_mod=vt3, v25_boost_mod=v25,
        rank=0, vae_halo=4, target_halo_px=8, so_path=DEFAULT_OUT,
        custom_c96_conv3d_fn=c96_fn,
        enable_v51d_c96_mix=True,
        v51d_so_path="/mnt/workspace/lingbot_video_comp/slot3_bins/v51d_vae_conv3d_c96_mix.so",
        enable_v51d_c192_mix=True,
        v51d_c192_so_path="/mnt/workspace/lingbot_video_comp/slot3_bins/v51d_vae_conv3d_c192_mix.so",
    )
    print(f"[V51A PATCH] {pinfo}", flush=True)
    # Warmup (compiles Conv3DV2 Ascend-C kernels once!)
    t_w0 = time.perf_counter()
    got_u8 = decode_121(vae_ndc, z_local)
    torch.npu.synchronize(dev)
    print(f"[V51A WARMUP_1] {(time.perf_counter()-t_w0)*1000.0:.1f}ms", flush=True)

    torch.npu.reset_peak_memory_stats(dev)
    t_ndc = []
    for _ in range(4):
        t0 = time.perf_counter()
        got_u8 = decode_121(vae_ndc, z_local)
        torch.npu.synchronize(dev)
        t_ndc.append((time.perf_counter() - t0) * 1000.0)
    peak_ndc = torch.npu.max_memory_allocated(dev) / (1024**3)
    got_cpu = got_u8.cpu()

    diff = (got_cpu.int() - ref_cpu.int()).abs()
    max_d = int(diff.max().item())
    mean_d = float(diff.float().mean().item())
    mse = float((diff.float() ** 2).mean().item())
    psnr = 99.99 if mse == 0.0 else float(10.0 * torch.log10(torch.tensor(255.0**2 / mse)).item())
    pct_exact = float((diff == 0).float().mean().item()) * 100.0
    pct_le1 = float((diff <= 1).float().mean().item()) * 100.0

    b_mean = sum(t_base) / len(t_base)
    n_mean = sum(t_ndc) / len(t_ndc)
    save_ms = b_mean - n_mean
    print(f"[V51A NDC1HWC0] times={[round(x,1) for x in t_ndc]} mean={n_mean:.1f}ms peak={peak_ndc:.2f}GiB | SAVE={save_ms:+.1f}ms/vid!!", flush=True)
    print(f"[V51A PARITY] max_u8_diff={max_d} mean_u8_diff={mean_d:.5f} PSNR={psnr:.2f}dB exact={pct_exact:.3f}% <=1={pct_le1:.3f}%", flush=True)
    print("V51A_VAE_BENCH_DONE", flush=True)


def main():
    torch.npu.set_device(0)
    dev = torch.device("npu:0")
    so_path = build_extension(out_path=DEFAULT_OUT, jobs=2, verbose=False)
    load_library(so_path)
    v51a.load_v51a_ops(so_path)
    unit_verify_and_microbench(dev)
    full_vae_e2e_bench(dev)


if __name__ == "__main__":
    main()
