# Weapon `#124-QKV-ZeroBetaCopy` (`v124_qkv_bt_apex`)

Directly attacks the `attn_pre = 3.01–3.07 ms/L (1,156–1,179 ms/vid)` gap AND Rank-1-vs-Rank-0 `attn_post` launch skew!

## 1. Root Cause Diagnosed on Live `ex1/ex2/ex3` (`S_local = 24607 / 24735 / 24998`, ALL `% 16 != 0`!)
- Legacy `v118` forced `beta_s_offset % 16 == 0` and `ceil16(s_part)` overrun, triggering:
  - **Rank 0**: 1× `beta_fa.copy_()` + 1× `beta_fa[:, :, S_real:S_fa].zero_()` = **2 extra strided 3D kernels/layer** (`768/vid`)
  - **Rank 1**: **2× `beta_fa.copy_()`** + 1× `beta_fa[:, :, S_real:S_fa].zero_()` = **3 extra strided 3D kernels/layer** (`1,152/vid`), ALSO skewing Rank 1's FA entry behind Rank 0!
- **Fix (`0.000000` RAW-BIT DIFF!)**:
  1. Exact `DataCopyPad(beta_gm_[b_idx], src, {1, r_cnt * 4, 0, 0, 0})` (fast `DataCopy` when `(beta_s_offset & 7) == 0 && r_cnt == 16`), allowing arbitrary `beta_s_offset >= 0` with ZERO `S_local` seam overrun!
  2. Fuses `beta_fa[:, :, S_real:S_fa]` zeroing right into `ZeroTailRows()` using existing `zero_u16` UB buffer!

## 2. `V124_QKV_BARRIER_SLASH=1` (`-19M PipeBarrier<PIPE_V>()`s/vid, `0.000000` RAW-BIT DIFF!)
- Merges `Rsqrt(rsq, red)` + `Muls(nr, red, -0.5f)` into 1 `PIPE_V` stage (`-1 barrier/chunk`).
- Interleaves all 4 slices of `Mul(t0/t1, in_b, w)` behind the 4 tiny 1-repeat RMSNorm Newton-Raphson stages (`-2 barriers/chunk`, hiding all 64 repeats of `in_b * w` completely!).

## 3. 3 Arms in ONE `.so` (Lock-Free Atomic Host + `NO_OVF=1` + `DCCI=1` + Full `#121` ABI)
- `run_ctrl_k256_c1_bs`: `CTRL51=1 + DCCI=1 + NO_OVF=1 + ADDR=0 + V124_BARRIER_SLASH=1`
- `run_ctrl_k256_c1_bs_addr`: Same with `ADDR=1`
- `run_ctrl_k256_c1_ref`: Exact W114 `v118` code + `DataCopyPad` beta + fused `ZeroTailRows` control
