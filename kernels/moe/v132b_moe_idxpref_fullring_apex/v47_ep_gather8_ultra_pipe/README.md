# Weapon #47 R2: Ultra-Wide Pipelined EP=2 Gather8 (`v47_ep_gather8_ultra_pipe`)

Built on live 910C A3 silicon discovery: R1 `w4_b3_pipe` (`182 KiB` UB) shattered **`1,018.6 GB/s`** (`+25–26 ms/vid` @ `uc_dn=1`, `+34–36 ms/vid` @ `uc_dn=0`), while all `W=2` arms regressed under `uc_dn=1`.

## R2 Upgrades
- **5 `W>=4` Ultra-Wide Arms (`<= 182 KiB` UB)**:
  - `gather8_w4_b3_pipe`: `RB=8, W=4, K=3, OUT=4` (`182 KiB`, `32 KiB` lookahead, live `1,018.6 GB/s` champion control)
  - `gather8_w4_b4_pipe`: `RB=8, W=4, K=4, OUT=2` (`182 KiB`, **`48 KiB` lookahead = 3 full 4-row waves**)
  - `gather8_w4_b5_rb6_pipe`: `RB=6, W=4, K=5, OUT=2` (`181.6 KiB`, **`64 KiB` lookahead = 4 full 4-row waves**)
  - `gather8_w6_b2_pipe`: `RB=8, W=6, K=2, OUT=2` (`182 KiB`, **`W=6` up to `24 KiB` coalesced bursts, -33% `PIPE_V`**)
  - `gather8_w4_b3_lvl`: `RB=8, W=4, K=3, OUT=4` (`182 KiB`, level-by-level ablation on `W=4`)
- **Closes ALL GPT Turn 15 P1s (`P1-47-01`, `P1-47-02`, `P1-47-03`) + Build Fixes**:
  - Exact 16B `DataCopyPad` for odd final chunk rows (eliminates scalar GM `probs` read & D-cache staleness risk).
  - Startup gate exercises `128*vec_cores+1` & `192*vec_cores+1` (`chunk_idx+2` wrap) + same-address odd-tail `sc` reuse + finiteness/signed-zero + `v24` production gold ref.
  - `check_elf()` checks ONLY `RPATH`/`RUNPATH`; `bench` uses `build_ok` all-reduce, real `rtGetL2CacheOffset` print, and `--rounds 4`.
  - Atomic `prepare_v47_gather8()` -> `commit_v47_gather8()` with frozen arm closure + optional 9-arg `*_ucout` ablation ops.
