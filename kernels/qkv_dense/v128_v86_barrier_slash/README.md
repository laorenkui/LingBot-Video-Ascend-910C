# Weapon #128-V86-BarrierSlash (`v86_dense_full_res_a.so`)

Drop-in 100% ABI-compatible upgrade of `v86_dense_full_res_a.so`:
1. **`V86_AIV_BS=1`** (`outp_nz_bs` / `shdn_nz_bs`): Interleaves all 4 rows of `Cast(f32_b, x_b)` directly into the 4 1-repeat NR `PipeBarrier` gaps of the 1st `ApplyRowRmsNorm4InPlace` and launches `IssueLoadX(next_chunk)` 7 barriers + 256 vector repeats earlier (0 extra UB, 0.000000 RAW-INT16/INT32 bit-exact!).
2. **Host `-O3` + Lock-Free `std::atomic` cache** (`v86_dense_host.cpp`).
3. **Same-`.so` `ADDR=0` ablation arms** (`outp_nz_bs_noaddr`, `outp_nz_resa_noaddr`, `shdn_nz_bs_noaddr`, `shdn_nz_resa_noaddr`, `outproj_local_fla_b3_noaddr`).

## Build & 3-Shape ABBA
```bash
python3 build_v86_dense_full_res_a.py --out build/v86_dense_full_res_a.so --jobs 8
python3 bench_v128_v86_bs_npu.py --so build/v86_dense_full_res_a.so
```
