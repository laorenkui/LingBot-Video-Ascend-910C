# Weapon `#132B-MoE-IdxPrefetch-FullRing-Apex`

100% pure-BF16 / strictly `0.000000` RAW-INT16 BIT-EXACT MoE upgrade (GPT-6.3 Turn 32 `#131-MoE-A` + `#131-MoE-B`):
1. **`v109a_gmm1_bf16ring.so`** adds `gmm1_bf16ring_g4_idxp` & `gmm1_bf16ring_g8_idxp`: overlaps `src_tok_a/b` index GM->UB DMA behind all 3 `ProcessPair` SwiGLU stages and decodes `tok_ids[]` before `CrossCoreWaitFlag(kInDone)`!
2. **`v47_ep_gather8_ultra_pipe.so`** adds `gather8_w4_b3_full_pipe` & `gather8_w4_b4_full_pipe`: unlocks ALL `K_BANKS` (`kLookahead = K_BANKS` vs `K_BANKS - 1`) in-flight gather waves (`48 KiB` on `w4_b3` with ZERO UB increase and ZERO `OUT_CHUNK=4` shrinkage)!

## Build (`ZERO_RPATH_OK`)
```bash
python3 v132b_moe_idxpref_fullring_apex/build_all_v132b.py --out-dir $V27/src/native --jobs 6
```
