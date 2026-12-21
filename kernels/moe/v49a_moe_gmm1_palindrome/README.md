# Weapon #49A: Bidirectional (Palindrome) Index-GMM1 + Fused FP32 SwiGLU (`v49a_moe_gmm1_palindrome`)

## Physics
- `W13` across 64 experts = `384 MiB` (`6 MiB/expert`), exactly `2x` Ascend 910C A3 per-Die L2 (`192 MiB` = 32 experts).
- In `sep_v16`: `G1(A)` runs `0 -> 63` (preserving full HCCL AllToAll(B) overlap), leaving `W13[32..63]` (`192 MiB`) hot in L2.
- Running `G1(B)` in reverse order (`63 -> 0`, `rev_experts=True`) hits `W13[32..63]` straight from L2 (`+25~50 ms/vid`, especially with `UC_ACT=1` so `act_a`/`act_b` bypass L2 and keep 100% of `W13[32..63]` unevicted!).
- Stacks cleanly with `#48 R2` (`G2(B) 0->63 -> G2(A) 63->0`) for **Double-Palindrome MoE L2 residency across all `576 MiB` of `W13 + W2`**.

## Verification
- Offline 3-thread MIX lockstep `g++ -O2 -Wall -Wextra -Werror -pthread`: `python verify_v49a_moe_gmm1_palindrome_cpu.py`
- NPU Shootout: `AUTO_USE_UC_MEMORY=1 torchrun --nproc_per_node=2 bench_v49a_moe_gmm1_palindrome_npu.py --rebuild`
