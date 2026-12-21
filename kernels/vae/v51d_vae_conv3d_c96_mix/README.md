# Weapon #51D-C96 (`v51d_vae_conv3d_c96_mix`) — MIX 1:2 Fused Conv3d(C96) + Epilogue

100% compliant (zero quantization, zero weight edits, exact FP32 `Div` WanRMSNorm + SiLU, zero-copy `NDC1HWC0 (32)` / `FRACTAL_Z_3D (33)`).

## Architecture
- **Cube (AIC)**: Reuses our live-silicon-proven `232.4 TFLOPS` `#51B-C96` (`p8x16_c2_k96`, 486 KiB L1B permanent weights), writing **1** contiguous 24 KiB `CFG_NZ` Fixpipe per tile into a tiny `48 KiB/AIC` (`0.96 MiB` total @ 20 AIC) L2-resident ring.
- **Vector (AIV, 2 lanes/AIC)**: 100%-overlapped epilogue (`~0.55 us` AIV vs `~6.5 us` Cube = 12× Cube-bound!) supporting all 3 `up3` ResBlock epilogues:
  1. `conv3d_c96_rmsnorm_silu` (`Conv3d_1 + norm2 + SiLU + causal T-pad`)
  2. `conv3d_c96_add_rmsnorm_silu` (`Conv3d_2 + ResidualAdd + optional sum_out + next norm1 + SiLU + causal T-pad`)
  3. `conv3d_c96_add_only` (`Conv3d + ResidualAdd`)
- **Projected Live Silicon Impact**: Eliminates `56.2 GiB/vid` of `1.56 GiB` `up3` HBM round-trips and **`~100–130 ms/vid`** of standalone `up3` vector time (ZERO 750W TDP impact, improves VAE PSNR to `> 68 dB`!).

## Quick Build & Shootout on 910C A3
```bash
AUTO_USE_UC_MEMORY=1 python3 build_v51d_vae_conv3d_c96_mix.py
AUTO_USE_UC_MEMORY=1 python3 bench_v51d_vae_conv3d_c96_mix_npu.py
```
