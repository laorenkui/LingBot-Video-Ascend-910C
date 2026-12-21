# Weapon #51D-C192 (`v51d_vae_conv3d_c192_mix`) — MIX 1:2 Fused Conv3d(C192) + Epilogue

100% compliant (zero quantization, zero weight edits, exact FP32 `Div` WanRMSNorm + SiLU, zero-copy `NDC1HWC0 (32)` / `FRACTAL_Z_3D (33)`).

## Architecture (`up_blocks[2]`, 18 calls on `(1, 192, 42, 240, 212)`)
- **Cube (AIC)**:
  - `480 KiB` L1 (`2 × 216 KiB` double-buffered L1B streaming 1.90 MiB L2-resident `FRACTAL_Z_3D` + `2 × 24 KiB` L1A, `C1_SUB=4`).
  - `K_L0 = 64` -> ONE `LoadData2D(48)` + ONE `Mmad(128, 192, 64)` into `96 KiB` L0C + hardware `BT (768 B)` FP32 bias + ONE contiguous `48 KiB CFG_NZ Fixpipe` into a `96 KiB/AIC` L2 ring (`1.92 MiB` @ 20 AIC!).
  - Exact `total_work = 1,680` divisible by BOTH 20 & 24 AIC!
- **Vector (AIV, 2 lanes/AIC, 2 sub-chunks × 32 pixels/lane, `104.25 KiB <= 192 KiB` UB)**:
  - `~1.1 us` AIV vs `~17.3 us` Cube (`15.7×` Cube-bound) -> swallows `~60–85 ms/vid` of `up2` Vector epilogue for **FREE**, plus eliminates `up2` `Conv3DV2` JIT warmup!

## Quick Build & Shootout on 910C A3
```bash
AUTO_USE_UC_MEMORY=1 python3 build_v51d_vae_conv3d_c192_mix.py
AUTO_USE_UC_MEMORY=1 python3 bench_v51d_vae_conv3d_c192_mix_npu.py
```
