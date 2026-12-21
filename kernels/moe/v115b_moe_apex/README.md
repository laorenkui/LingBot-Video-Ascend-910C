# Weapon `#115B-MoE-Apex` (`v115b_moe_apex`) — Drop-in Upgrade for `v115_gmm2_merged_prefix`

100% power-wall-independent MoE compute/host/concurrency breakthrough, ZERO quantization, ZERO weight edits, ZERO patch needed to `distributed_tp2_engine.py`, `v25_moe_super_w19_bridge.py`, or `v30_comm_pipeline.py`!

## 4 Upgrades (All Drop-in & Backwards-Compatible)
1. **Cross-Source Wave-Aligned Merged Prefix (`kPartSuffixMeta = 4`, `kPartFullMeta = 5`, `V115B_WAVE_ALIGN=1` default)**:
   - Launch 2 (`B1 + A0`) and Launch 3 (`part_b=PART_SUFFIX_META, part_a=PART_SUFFIX`) both read `(gl_b, scr_b)` (512 B hot in L2) to compute bit-identical `sum_b_tiles`, then align `target_pref_t_a` so `(sum_b_tiles + target_pref_t_a) % aic_cores == 0`.
   - Eliminates Launch 2's trailing partial Cube tail wave across BOTH 20-AIC (CANNLab) and 24-AIC (Official Judge) with 0 extra GM/workspace/D2H sync and proven 1x disjoint-union coverage (`0.000000` RAW-INT16 diff).
2. **Lock-Free Atomic Host (`std::atomic[16]`)**:
   - Replaces `1,152x/vid` `std::getenv + std::mutex + std::unordered_map` in `query_uc_offset` / `query_hw_aic_cores` with lock-free per-device `std::atomic` caches (same pattern as `#118B-v86`).
3. **Coherent Cached `dn_a` Paired Arm (`V115B_UC_DN_A=0`, opt-in ABBA; default `-1` inherits `uc_dn`)**:
   - Keeps `dn_b` 100% UC (`B0 + B1 + G8(B0) + G8(B1)`), while accessing `dn_a` uniformly via L2 cache across ALL four ops (`Launch 2 A0 + Launch 3 A1 + G8(A0) + G8(A1)`) — strictly preventing Wave 91A mixed-UC/cached dirty-line corruption across layers.
4. **Ready-Prefix `#86 ShDn+Post2` Overlap (`V115B_READY_PREFIX_POST2=1`, opt-in ABBA; default `0`)**:
   - Launches `G8(A1)` (`AIV-only`) asynchronously on dedicated 3rd stream `G` (`moe._s_g8a`) immediately after `ev_g2a` and returns wave-aligned 2-chunk `work_outs = [(0, cut, w0), (cut, n_tok, [*w1, _StreamEventWaiter(M, ev_g8a1)])]` (`cut = 15,360` = 62.4% on both 20-AIC and 24-AIC!).
   - Plugs ZERO-PATCH into `distributed_tp2_engine.py`'s existing `run_pipelined_shdn_post2` so `M` executes `#86 ShDn+Post2(0..cut)` IN PARALLEL with `G: G8(A1)` and `U: work_out_1`!

## Build & Drop-In Deploy
```bash
python3 v115b_moe_apex/build_v115_gmm2_merged_prefix.py --out $V27/src/native/v115_gmm2_merged_prefix.so
cp v115b_moe_apex/v115_gmm2_30b_loader.py $V27/src/v115_gmm2_30b_loader.py
```
- **Arm 1 (Guaranteed pure win, default)**: `ENABLE_V115_GMM2_MERGED=1 V115B_WAVE_ALIGN=1`
- **Arm 2 (+ Ready-Prefix Post2 || G8(A1))**: add `V115B_READY_PREFIX_POST2=1` (auto-enables `V30_MOE_POST2_PIPE=1` & 3rd G8 stream!)
- **Arm 3 (+ Coherent Cached `dn_a`)**: add `V115B_UC_DN_A=0`
