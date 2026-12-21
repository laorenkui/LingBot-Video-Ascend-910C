# Ascend C & CATLASS Kernel Source Index (29/29 Production `.so`)

Every single one of the **29 prebuilt `aarch64` `GLIBC<=2.34` zero-RPATH `.so` libraries** shipped in [`../src/native/`](../src/native/) is backed by its exact canonical Ascend C / CATLASS C++ source directory below (**0 missing sources**).

## Unified Rebuild Command (GLIBC <= 2.34 Compatible)

On an Ascend 910C environment with CANN toolkit (`bisheng`) and upstream [Huawei CATLASS](https://gitcode.com/cann/catlass) headers:

```bash
source /usr/local/Ascend/cann/set_env.sh
python3 kernels/build_all_kernels.py \
  --catlass-include /path/to/catlass/include \
  --out-dir src/native \
  --jobs 4 \
  --verify-elf
```

You can also rebuild a subset by passing `--only v134_fa,v146_qkv,v115b`.

---

## Complete 29-Kernel Provenance Table

| # | Production Binary (`src/native/`) | Subsystem | Canonical Source Directory (`kernels/`) | Build Script | Frozen SHA-256 (Prefix) |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | `v134_fa_release.so` | FlashAttention | `flash_attention/v134_fa_apex8` | `build_v134_fa_apex8.py` (`--release --dual-mode dual`) | `4889e3664909a650` |
| 2 | `v124_qkv_bt_apex.so` | QKV / Dense | `qkv_dense/v146_qkv_sshift_apex` | `build_v124_qkv_bt_apex.py` | `4b00f5762a2177b8` |
| 3 | `v86_dense_full_res_a.so` | QKV / Dense | `qkv_dense/v128_v86_barrier_slash` | `build_v86_dense_full_res_a.py` | `bb1e762e597390ff` |
| 4 | `v45_dense_mix_balanced_mtail.so` | QKV / Dense | `qkv_dense/v77_ctrl51_o3_fleet` | `build_v77_ctrl51_o3_fleet.py` (`--engines dense45`) | `dd9871826584291d` |
| 5 | `v20_fused_outproj_post1_v2.so` | QKV / Dense | `qkv_dense/v20_fused_outproj_post1_v2` | `build_v20_fused_outproj_post1_v2.py` | `c44d33379f5a838b` |
| 6 | `v20_fused_sh_dn_post2_v2.so` | QKV / Dense | `qkv_dense/v20_fused_sh_dn_post2_v2` | `build_v20_fused_sh_dn_post2_v2.py` | `9a1975d109e3b490` |
| 7 | `v20_qkv_qknorm_halfrope_v2.so` | QKV / Dense | `qkv_dense/v20_qkv_qknorm_halfrope_v2` | `build_v20_qkv_qknorm_halfrope_v2.py` | `7a4392465265c100` |
| 8 | `v24_outproj_local_fla.so` | QKV / Dense | `qkv_dense/v24_outproj_local_fla` | `build_v24_outproj_local_fla.py` | `55de01e116c58884` |
| 9 | `v88_fp32_router_v3.so` | MoE | `moe/v134_moe_packed_scatter_lazy_router/v88_fp32_router_v3` | `build_v88_router.py` | `8ce149a8f2dde695` |
| 10 | `v114_ultra_index_route.so` | MoE | `moe/v134_moe_packed_scatter_lazy_router/v114_ultra_index_route` | `build_v114_ultra_index_route.py` | `4a4cdc3ae4b73a84` |
| 11 | `v109a_gmm1_bf16ring.so` | MoE | `moe/v132b_moe_idxpref_fullring_apex/v109a_gmm1_bf16ring` | `build_v109a_gmm1_bf16ring.py` | `483668f0a03a1066` |
| 12 | `v47_ep_gather8_ultra_pipe.so` | MoE | `moe/v132b_moe_idxpref_fullring_apex/v47_ep_gather8_ultra_pipe` | `build_v47_ep_gather8_ultra_pipe.py` | `f13762d82872a544` |
| 13 | `v115_gmm2_merged_prefix.so` | MoE | `moe/v115b_moe_apex` | `build_v115_gmm2_merged_prefix.py` | `ba04113a25095457` |
| 14 | `v60_gmm1_dualsrc_merged_m.so` | MoE | `qkv_dense/v77_ctrl51_o3_fleet` | `build_v77_ctrl51_o3_fleet.py` (`--engines gmm1`) | `b3c7cae59e995ab9` |
| 15 | `v48_moe_gmm2_fullA_palindrome.so` | MoE | `qkv_dense/v77_ctrl51_o3_fleet` | `build_v77_ctrl51_o3_fleet.py` (`--engines gmm2`) | `68af11519146e6b3` |
| 16 | `v82_moe_gmm2_token_prefix.so` | MoE | `moe/v82_moe_gmm2_token_prefix` | `build_v82_moe_gmm2_prefix.py` | `25f488fca1ef4517` |
| 17 | `v49a_moe_gmm1_palindrome.so` | MoE | `moe/v49a_moe_gmm1_palindrome` | `build_v49a_moe_gmm1_palindrome.py` | `8ac0dde17996563b` |
| 18 | `v24_gmm1_partial_a_l1.so` | MoE | `moe/v24_gmm1_partial_a_l1` | `build_v24_gmm1_partial_a.py` | `6a42dce0573544b8` |
| 19 | `v24_gmm2_colsplit_gather8.so` | MoE | `moe/v24_gmm2_colsplit_gather8` | `build_v24_gmm2_colsplit_gather8.py` | `96058c66923b05eb` |
| 20 | `v51a_vae_ndc1hwc0_ops.so` | Wan 3D VAE | `vae/v51a_vae_ndc1hwc0` | `build_v51a_vae_ndc1hwc0.py` | `fdc1c757df8e22f6` |
| 21 | `v51d_vae_conv3d_c96_mix.so` | Wan 3D VAE | `vae/v51d_vae_conv3d_c96_mix` | `build_v51d_vae_conv3d_c96_mix.py` | `7b065ad68c0bbea0` |
| 22 | `v51d_vae_conv3d_c192_mix.so` | Wan 3D VAE | `vae/v51d_vae_conv3d_c192_mix` | `build_v51d_vae_conv3d_c192_mix.py` | `314da5568e0317c2` |
| 23 | `v51d_vae_conv3d_c384_mix.so` | Wan 3D VAE | `vae/v51d_vae_conv3d_c384_mix` | `build_v51d_vae_conv3d_c384_mix.py` | `7da3b65bf71f445e` |
| 24 | `v84_vae_conv3d_c96_mix.so` | Wan 3D VAE | `vae/v131_v84_c96_c192` | `build_v84_vae_vec6144.py` | `532d66e6abcf8dfc` |
| 25 | `v84_vae_conv3d_c192_mix.so` | Wan 3D VAE | `vae/v131_v84_c96_c192` | `build_v84_vae_vec6144.py` | `be5c445fd2f92ad4` |
| 26 | `v84_vae_c384_vec6144.so` | Wan 3D VAE | `vae/v133a_vae_c384_apex` | `build_v84_vae_c384_vec6144.py` | `db8ad39220d04dc6` |
| 27 | `v87_vae_up1_2x_mix.so` | Wan 3D VAE | `vae/v129_v87_up1` | `build_v87_up1.py` | `9925751236143c6d` |
| 28 | `v75_r5_vae_up2_2x_mix.so` | Wan 3D VAE | `vae/v119_v75_r5_mllvm` | `build_v75_r5.py` | `4a93fe1a534cd60d` |
| 29 | `v51e_vae_conv_out_rgb8.so` | Wan 3D VAE | `vae/v131_v51e_rgb8` | `build_v51e_vae_conv_out_rgb8.py` | `3216ddffae640e00` |

## Licensing Note
Six header files inside `flash_attention/v134_fa_apex8/fa_src/` retain their original Huawei MindIE **Mulan PSL v2** copyright headers (see [`../NOTICE`](../NOTICE)). All other kernel sources in this directory are licensed under Apache License 2.0.
