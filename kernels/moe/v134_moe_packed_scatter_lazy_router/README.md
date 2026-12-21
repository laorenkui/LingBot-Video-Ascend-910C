# Weapon `#134-MoE` (`v134_moe_packed_scatter_lazy_router_pkg.zip`)

Two strictly 0-diff Non-FA MoE breakthroughs from GPT-6.3 Turn 33 Section 4.1–4.2:
1. **`#134-MoE-A` (`v114_ultra_index_route.so`)**: Adds `route_3k_packed` & `route_1k_ffts_packed` (Packed Stable UB Scatter + Paired Commit ABI + `v114_route_30b_loader.py` support). Eliminates ALL per-token boundary/interior/flush branches in `prefix_scatter` (`<=129.75 KiB @ 48 AIV`).
2. **`#134-MoE-B` (`v88_fp32_router_v3.so`)**: Adds strict-FP32 Lazy Merge `SelectRow` (`run_k128_resb4_lazy`, `run_k128_resb4_c51_lazy`, `run_k64_resb12_lazy`, `run_k64_resb12_c51_lazy` + opt-in `V88_LAZY_MERGE=1` zero-Python-patch hook on existing arms!). Cuts 64-bit pair UB reads per row from `20 -> <=14` (`13` typical).

## Build (`ZERO_RPATH_OK`)
```bash
python3 v134_moe_packed_scatter_lazy_router/build_all_v134_moe.py --native-dir $V27/src/native
cp v134_moe_packed_scatter_lazy_router/v114_ultra_index_route/v114_route_30b_loader.py $V27/src/v114_route_30b_loader.py
```
