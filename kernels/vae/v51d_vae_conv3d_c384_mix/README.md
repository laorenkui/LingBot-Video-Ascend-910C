# Weapon #51D-C384 (`v51d_vae_conv3d_c384_mix`) — MIX 1:2 Fused Conv3d(C384) + Epilogue

100% compliant (zero quantization, zero weight edits, exact IEEE FP32 `Div` WanRMSNorm + SiLU, zero-copy `NDC1HWC0 (32)` / `FRACTAL_Z_3D (33)`).
Zero `at::Tensor` capture in Host `SetCustomHandler` lambda (prevents `torch_npu` `TaskQueue` ring-buffer OOM).

## Architecture (All 48 calls/vid of `384->384` across `up_blocks[1]`, `up_blocks[0]`, `mid_block`)
- **Cube (AIC)**:
  - `M=128 (8×16)`, `N_tile=192 × 2 halves (N=384)`, `K_L1=576 (C1_SUB=4 × 3×3 × 16)`, `K_L0=64`.
  - `482 KiB <= 512 KiB` L1: `2 × 216 KiB` double-buffered L1B streaming zero-copy `FRACTAL_Z_3D [648, 24, 16, 16]` (`7.59 MiB` L2-hot) via `DataCopyParams(36, 192, 192, 0)` + `2 × 24 KiB` L1A + `2 KiB` L1 FP32 bias table (`384 × FP32` loaded once in prologue -> reloads `768 B <= 1,024 B` hardware `BT` per `n_half` with `0` GM traffic via `EVENT_ID2`).
  - `d_o`-outer, `sp_id`-inner scheduling keeps all AICs lockstepped on the same 3 input frames (`29 MiB` L2-hot) with exact 20-AIC divisibility (`2,100 = 20×105` on `up1`, `320 = 20×16` on `up0`, `560 = 20×28` on `mid_block`).
- **Vector (AIV, 2 lanes/AIC, 4 sub-chunks × 16 pixels/lane, `101.19 KiB <= 192 KiB` UB)**:
  - `~2.2 us` AIV vs `~86.7 us` Cube (`39×` Cube-bound) -> swallows 100% of `up1 + up0 + mid` Vector epilogues (`~30–50 ms/vid`) for FREE!

## Quick Build & Shootout on 910C A3
```bash
AUTO_USE_UC_MEMORY=1 python3 build_v51d_vae_conv3d_c384_mix.py
AUTO_USE_UC_MEMORY=1 python3 bench_v51d_vae_conv3d_c384_mix_npu.py
```
