# Weapon `#134-FA` (`v134_fa_apex8.so`) — Wave 126 8-Arm Single-Factor + Dual-Kernel Phase20On24

Built directly on LIVE-PROVEN `#132C-R2` zero-overhead Host Multi-Kernel Dispatch (`20c pure native 0.000ms | 24c static-p20 | 16c static-p20`) + STRICT `BT_MODE=3`:

## Default 8 Single-Factor Ablation Arms (GPT Turn 33 Section 2.4–2.5)
1. `d134_ctrl_d8_el1_bt3` : W125 champion control (`PAD=16896, STEP=4096, ODD=0, BT3`)
2. `d134_d8_el1_bt1`      : `BT_MODE=1` on `d8+el1` (completes `STEP=3072/4096 x BT1/BT3` 2x2)
3. `d134_p54_d12_o1`      : `PAD=27648, STEP=6144, ODD=512` (FULL `40/32/32/32` 20c & `48/32/32/32` 24c buckets, `8,704 B` margin)
4. `d134_p58_d8_o1`       : `PAD=29696, STEP=4096, ODD=512` (FULL `40/32/32/32` 20c & `48/32/32/32` 24c buckets, `16,896 B` margin)
5. `d134_d8_v16`          : `F1_V_MULTI_ND=1` (`8 -> 1` contiguous 64-fractal `load_cbuf_to_cb`, `-4.16M..-4.29M` MTE1 ops/die/L)
6. `d134_d8_sum0ahead`    : `V79_SUM0_AHEAD=1` (overlaps `P(g-1)` sum read ahead of `Score(g)` DMA)
7. `d134_d8_ones_once`    : `V127_ONES_ONCE=1` (hoists `outputScale` constant init out of Vector epilogue)
8. `d134_d8_merge_flow`   : `V127_MERGE_FLOW=1` (elides redundant `PIPE_V` barrier between independent carries)

Optional Stage 2B stacking arms (via `--arms`): `d134_p54_v16`, `d134_p54_sum0`, `d134_p54_v16_sum0`.

## Build Commands (`dav-2201 -x asc`, STRICT `BT3`, `ZERO_RPATH_OK`)
```bash
# Fast 8-arm native 20c screening (~15s):
python3 v134_fa_apex8/build_v134_fa_apex8.py --out $V27/src/native/v134_fa_apex8_screen.so --dual-mode native --jobs 8

# Full production dual-kernel (20c native + 24c static-p20 + 16c static-p20) on Stage 2 winners:
python3 v134_fa_apex8/build_v134_fa_apex8.py --out $V27/src/native/v134_fa_apex8.so --dual-mode dual --arms d134_ctrl_d8_el1_bt3,<winner1>,<winner2> --jobs 8
```
