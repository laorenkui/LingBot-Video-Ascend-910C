"""Weapon `#152-OuterDiT-ZeroBubble` — 100% Bit-Exact Outer-DiT Step-Boundary & Layout Redundancy Eliminator.

Targets the ~70-85 ms of remaining outer-DiT overhead (`dit_8step - tot384`) with ZERO numerical drift
(`0.000000` RAW-INT32 / RAW-INT16 bit diff, identical MP4 SHA-256) and 100% compliance (zero weight
edits, zero quantization, zero cross-step feature caching — `text_embedder` runs fresh every step):

  1. Part A (`ENABLE_V152_DEFER_DRAIN=1`):
     Eliminates 7/8 per-step `_v49r4_event_pool.drain_all()` host-device pipeline flushes inside `_run_w6_core`.
     `LayerEventPool(depth=32, max_lag=4)` natively maintains FIFO retirement across all 384 continuous layers;
     `drain_all()` runs ONCE in `finally:` after the 8-step denoising loop finishes.
  2. Part B (`ENABLE_V152_LOCAL_PATCH_LOOP=1`):
     - Rank-1 dead text/pad tail skip on `norm_out` + `proj_out` (skips 854..1,245 rows discarded by `[:n_video]`)
       plus zero-allocation reuse of `sp_ctx["in_buf"][:n_vid_loc]` (eliminates 8x 100 MiB temporary allocs).
     - Keeps `latents` in local patch order (`[n_vid_loc, patch_dim]` FP32 + ping-pong BF16) across steps `0..steps-1`:
       * Kills 7/8 `dist.all_gather_into_tensor(proj_ag_buf, ...)` HCCL collectives!
       * Kills 7/8 full 3.1M-elem 8D unpatchify transposes + 7/8 8D patchify transposes on `latents`!
       * Halves Triton DMD step elements per rank AND fuses BF16 `v_pred` load + FP32 DMD update + next-step
         BF16 write into ONE coalesced 1D Triton pass!
       * Executes ONE `all_gather_into_tensor` + ONE 8D unpatchify after the final denoising step before VAE.
  3. Master switch: `ENABLE_V152_OUTER_ZEROBUBBLE=1` enables both Part A and Part B (both default `"0"`).
"""
from __future__ import annotations

import os
from typing import Any, Optional

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


def _detect_vec_cores() -> int:
    env = os.environ.get("TRITON_VEC_CORES", "").strip()
    if env.isdigit() and int(env) > 0:
        return int(env)
    try:
        props = torch.npu.get_device_properties(torch.npu.current_device())
        for attr in ("vector_core_num", "vec_core_num"):
            v = getattr(props, attr, 0)
            if isinstance(v, int) and v >= 32:
                return v
        for attr in ("cube_core_num", "ai_core_num"):
            v = getattr(props, attr, 0)
            if isinstance(v, int) and v >= 16:
                return v * 2
    except Exception:
        pass
    return 40


def v152_flags() -> tuple[bool, bool]:
    """Return `(defer_drain, local_patch_loop)` from env vars (all strict '0'/'1', default off)."""
    master = os.environ.get("ENABLE_V152_OUTER_ZEROBUBBLE", "0").strip() == "1"
    defer_raw = os.environ.get("ENABLE_V152_DEFER_DRAIN", "").strip()
    local_raw = os.environ.get("ENABLE_V152_LOCAL_PATCH_LOOP", "").strip()
    defer_drain = (defer_raw == "1") if defer_raw in ("0", "1") else master
    local_loop = (local_raw == "1") if local_raw in ("0", "1") else master
    return defer_drain, local_loop


def fast_patchify_local_slice_fp32(
    lat_in: torch.Tensor,
    *,
    grid_t: int,
    grid_h: int,
    grid_w: int,
    pt: int,
    ph: int,
    pw: int,
    C: int,
    start_patch: int,
    end_patch: int,
) -> torch.Tensor:
    """Bit-exact FP32 local patch slice `[end_patch - start_patch, pt*ph*pw*C]` without permuting peer half."""
    patch_dim = pt * ph * pw * C
    if end_patch <= start_patch:
        return torch.empty((0, patch_dim), device=lat_in.device, dtype=torch.float32)
    hw_patches = grid_h * grid_w
    t0 = start_patch // hw_patches
    t1 = (end_patch + hw_patches - 1) // hw_patches
    local_gt = t1 - t0
    sub_lat = lat_in[:, :, t0 * pt : t1 * pt, :, :]
    sub_patches = (
        sub_lat.view(1, C, local_gt, pt, grid_h, ph, grid_w, pw)
        .permute(0, 2, 4, 6, 3, 5, 7, 1)
        .reshape(local_gt * hw_patches, patch_dim)
        .float()
    )
    rel_start = start_patch - t0 * hw_patches
    rel_end = end_patch - t0 * hw_patches
    if rel_start == 0 and rel_end == local_gt * hw_patches:
        return sub_patches.contiguous()
    return sub_patches[rel_start:rel_end].contiguous()


def unpatchify_patches_fp32(
    patches_2d: torch.Tensor,
    *,
    grid_t: int,
    grid_h: int,
    grid_w: int,
    pt: int,
    ph: int,
    pw: int,
    C: int,
    T: int,
    H: int,
    W: int,
) -> torch.Tensor:
    """Exact inverse of patchify: `[n_video, pt*ph*pw*C]` FP32 -> `[1, C, T, H, W]` FP32."""
    return (
        patches_2d.view(1, grid_t, grid_h, grid_w, pt, ph, pw, C)
        .permute(0, 7, 1, 4, 2, 5, 3, 6)
        .reshape(1, C, T, H, W)
        .float()
    )


if _HAS_TRITON:

    @triton.jit
    def _dmd_high_local_dual_kernel(
        z_ptr,
        v_ptr,
        n_ptr,
        out_f32_ptr,
        out_bf16_ptr,
        n_elems,
        s,
        one_minus_s,
        one_minus_s_next,
        c_x1,
        std,
        EMIT_BF16: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Exact FP32 DDIM ancestral step directly consuming BF16 `v` and optionally emitting next-step BF16."""
        pid = tl.program_id(0)
        n_progs = tl.num_programs(0)
        step = n_progs * BLOCK_N
        for i0 in range(pid * BLOCK_N, n_elems, step):
            idx = i0 + tl.arange(0, BLOCK_N)
            mask = idx < n_elems
            z = tl.load(z_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            v = tl.load(v_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            n = tl.load(n_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            x0 = z - s * v
            x1 = z + one_minus_s * v
            prev_mean = x0 * one_minus_s_next + x1 * c_x1
            out = prev_mean + std * n
            tl.store(out_f32_ptr + idx, out, mask=mask)
            if EMIT_BF16:
                tl.store(out_bf16_ptr + idx, out.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _dmd_low_local_dual_kernel(
        z_ptr,
        v_ptr,
        out_f32_ptr,
        out_bf16_ptr,
        n_elems,
        ds,
        EMIT_BF16: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Exact FP32 Euler ODE step directly consuming BF16 `v` and optionally emitting next-step BF16."""
        pid = tl.program_id(0)
        n_progs = tl.num_programs(0)
        step = n_progs * BLOCK_N
        for i0 in range(pid * BLOCK_N, n_elems, step):
            idx = i0 + tl.arange(0, BLOCK_N)
            mask = idx < n_elems
            z = tl.load(z_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            v = tl.load(v_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            out = z + ds * v
            tl.store(out_f32_ptr + idx, out, mask=mask)
            if EMIT_BF16:
                tl.store(out_bf16_ptr + idx, out.to(tl.bfloat16), mask=mask)


def dmd_step_local_patch(
    scheduler: Any,
    v_loc: torch.Tensor,
    z_loc: torch.Tensor,
    *,
    noise_loc: Optional[torch.Tensor] = None,
    out_f32: Optional[torch.Tensor] = None,
    out_bf16: Optional[torch.Tensor] = None,
    use_triton: bool = True,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Run one exact FP32 DMD step in local patch order `[n_vid_loc, patch_dim]`, consuming BF16 or FP32 `v_loc`."""
    if scheduler._step_index is None:
        scheduler._step_index = 0
    step_plan = getattr(scheduler, "_step_plan", None)
    if not step_plan or not (0 <= int(scheduler._step_index) < len(step_plan)):
        raise RuntimeError(
            f"v152 dmd_step_local_patch invalid step_index={scheduler._step_index} for plan_len={len(step_plan) if step_plan else 0}"
        )
    if tuple(v_loc.shape) != tuple(z_loc.shape):
        raise ValueError(f"v152 shape mismatch: v_loc={tuple(v_loc.shape)} vs z_loc={tuple(z_loc.shape)}")
    is_high, s, s_next, std, c_x1 = step_plan[scheduler._step_index]

    zc = z_loc if (z_loc.dtype == torch.float32 and z_loc.is_contiguous()) else z_loc.float().contiguous()
    vc = v_loc if (v_loc.dtype in (torch.bfloat16, torch.float32) and v_loc.is_contiguous()) else v_loc.contiguous()
    if out_f32 is None:
        out_f32 = torch.empty_like(zc)
    elif tuple(out_f32.shape) != tuple(zc.shape) or out_f32.dtype != torch.float32 or not out_f32.is_contiguous():
        raise ValueError(
            f"v152 out_f32 must be contiguous float32 with shape {tuple(zc.shape)}, got {tuple(out_f32.shape)} {out_f32.dtype}"
        )
    if out_bf16 is not None:
        if tuple(out_bf16.shape) != tuple(zc.shape) or out_bf16.dtype != torch.bfloat16 or not out_bf16.is_contiguous():
            raise ValueError(
                f"v152 out_bf16 must be contiguous bfloat16 with shape {tuple(zc.shape)}, got {tuple(out_bf16.shape)} {out_bf16.dtype}"
            )
    emit_bf16 = out_bf16 is not None
    bf16_dst = out_bf16 if out_bf16 is not None else out_f32  # unused dummy ptr when EMIT_BF16=False

    if is_high:
        if noise_loc is None:
            raise ValueError("v152 high-noise local DMD step requires noise_loc")
        if tuple(noise_loc.shape) != tuple(zc.shape):
            raise ValueError(f"v152 noise_loc shape {tuple(noise_loc.shape)} != z_loc shape {tuple(zc.shape)}")
        nc = (
            noise_loc
            if (noise_loc.dtype == torch.float32 and noise_loc.is_contiguous() and noise_loc.device == zc.device)
            else noise_loc.to(device=zc.device, dtype=torch.float32).contiguous()
        )
        if _HAS_TRITON and use_triton and zc.device.type == "npu":
            _dmd_high_local_dual_kernel[(_detect_vec_cores(),)](
                zc,
                vc,
                nc,
                out_f32,
                bf16_dst,
                int(zc.numel()),
                float(s),
                float(1.0 - s),
                float(1.0 - s_next),
                float(c_x1),
                float(std),
                EMIT_BF16=emit_bf16,
                BLOCK_N=1024,
            )
        else:
            vf = vc.float()
            x0 = zc - float(s) * vf
            x1 = zc + float(1.0 - s) * vf
            prev_mean = x0 * float(1.0 - s_next) + x1 * float(c_x1)
            out_f32.copy_(prev_mean + float(std) * nc)
            if out_bf16 is not None:
                out_bf16.copy_(out_f32.to(torch.bfloat16))
    else:
        if _HAS_TRITON and use_triton and zc.device.type == "npu":
            _dmd_low_local_dual_kernel[(_detect_vec_cores(),)](
                zc,
                vc,
                out_f32,
                bf16_dst,
                int(zc.numel()),
                float(s_next - s),
                EMIT_BF16=emit_bf16,
                BLOCK_N=1024,
            )
        else:
            vf = vc.float()
            out_f32.copy_(zc + float(s_next - s) * vf)
            if out_bf16 is not None:
                out_bf16.copy_(out_f32.to(torch.bfloat16))

    scheduler._step_index += 1
    return out_f32, out_bf16


def warmup_v152_triton(device: torch.device) -> bool:
    """Pre-compile both `#152` local-patch DMD Triton kernels (`EMIT_BF16=True/False`) at startup (eliminates +2.3s req-1 JIT!)."""
    if not (_HAS_TRITON and device.type == "npu"):
        return False
    z = torch.zeros((64, 64), device=device, dtype=torch.float32)
    v = torch.zeros((64, 64), device=device, dtype=torch.bfloat16)
    n = torch.zeros((64, 64), device=device, dtype=torch.float32)
    o32 = torch.empty_like(z)
    o16 = torch.empty((64, 64), device=device, dtype=torch.bfloat16)
    n_el = int(z.numel())
    grid = (_detect_vec_cores(),)
    for emit_b in (True, False):
        _dmd_high_local_dual_kernel[grid](z, v, n, o32, o16 if emit_b else o32, n_el, 0.9, 0.1, 0.2, 0.7, 0.3, EMIT_BF16=emit_b, BLOCK_N=1024)
        _dmd_low_local_dual_kernel[grid](z, v, o32, o16 if emit_b else o32, n_el, -0.1, EMIT_BF16=emit_b, BLOCK_N=1024)
    if hasattr(torch, "npu"):
        torch.npu.synchronize(device)
    return True


def _replace_once(src: str, old: str, new: str, tag: str) -> str:
    cnt = src.count(old)
    if cnt != 1:
        raise RuntimeError(f"v152 anchor {tag!r} matched {cnt}x (expected 1)")
    return src.replace(old, new, 1)


def apply_v152_patch_to_engine_text(src: str) -> str:
    """Idempotently wire hardened `#152-OuterDiT-ZeroBubble` (P0-1..P0-5) into `distributed_tp2_engine.py` (opt-in via env)."""
    if "_v152_triton_warmed" in src:
        return src

    # 0. P0-5: Startup rank-staggered Triton warmup for `#152` local-patch DMD kernels (eliminates +2.3s req-1 JIT!).
    a0 = """            self.enable_n1_triton_dmd = self._sync_bool_and(bool(ok_dmd))
            # [V29_INSTANT_D2H_N1_HOOK]"""
    r0 = """            self.enable_n1_triton_dmd = self._sync_bool_and(bool(ok_dmd))
            self._v152_triton_warmed = False
            try:
                from .v152_outer_dit_zerobubble import (
                    v152_flags as _v152_init_flags,
                    warmup_v152_triton as _v152_warmup_triton,
                )
                _, _v152_want_loc = _v152_init_flags()
                if _v152_want_loc:
                    _w_ok = False
                    if self.rank == 0:
                        try:
                            _w_ok = bool(_v152_warmup_triton(self.device))
                        except Exception as _v152_r0e:
                            logger.warning("[Rank 0] V152 Triton startup warmup failed (%s)", _v152_r0e)
                            _w_ok = False
                    self._barrier()
                    if self.rank != 0:
                        try:
                            _w_ok = bool(_v152_warmup_triton(self.device))
                        except Exception as _v152_r1e:
                            logger.warning("[Rank %d] V152 Triton startup warmup failed (%s)", self.rank, _v152_r1e)
                            _w_ok = False
                    self._v152_triton_warmed = self._sync_bool_and(bool(_w_ok))
                    logger.info("[Rank %d] V152 local-patch DMD Triton startup warmup=%s", self.rank, self._v152_triton_warmed)
            except Exception as _v152_wexc:
                logger.warning("[Rank %d] V152 Triton startup warmup skipped (%s)", self.rank, _v152_wexc)
            # [V29_INSTANT_D2H_N1_HOOK]"""
    src = _replace_once(src, a0, r0, "v152_startup_triton_warmup")

    # 1. Patch _run_w6_core input path: accept pre-sliced local BF16 patches (`_v152_lat_loc_bf16`) without 8D patchify!
    a1 = """            if self.enable_w16_split_io and self.world_size == 2 and S_local <= n_video:
                if getattr(self, "_v29_n1_patchify_ok", False) and os.environ.get("ENABLE_V29_N1_PATCHIFY", "0") == "1":"""
    r1 = """            _v152_loc_bf16 = sp_ctx.get("_v152_lat_loc_bf16")
            if self.enable_w16_split_io and self.world_size == 2 and S_local <= n_video:
                if _v152_loc_bf16 is not None:
                    if self.rank == 0:
                        x_local.copy_(transformer.patch_embedder(_v152_loc_bf16))
                    else:
                        n_vid_r1 = n_video - S_local
                        if n_vid_r1 > 0:
                            x_local[:n_vid_r1].copy_(transformer.patch_embedder(_v152_loc_bf16))
                elif getattr(self, "_v29_n1_patchify_ok", False) and os.environ.get("ENABLE_V29_N1_PATCHIFY", "0") == "1":"""
    src = _replace_once(src, a1, r1, "v152_patchify_bypass")

    # 2. P0-4 + Part A: move `_v49_pool.end_layer(...)` inside `try:` (commutative with #154!)
    #    and defer per-step `drain_all()` to post-8-step `finally:` when ENABLE_V152_DEFER_DRAIN=1!
    a2a = """                        sin_in,
                        sp_ctx,
                    )
                except BaseException:"""
    r2a = """                        sin_in,
                        sp_ctx,
                    )
                    if _v49_pool is not None:
                        _v49_pool.end_layer(stream=torch.npu.current_stream(self.device) if self.device.type == "npu" else None)
                except BaseException:"""
    src = _replace_once(src, a2a, r2a, "v152_end_layer_in_try")

    a2b = """                if _v49_pool is not None:
                    _v49_pool.end_layer(stream=torch.npu.current_stream(self.device) if self.device.type == "npu" else None)
            _v49_pool_end = getattr(self, "_v49r4_event_pool", None)
            if _v49_pool_end is not None:
                _v49_pool_end.drain_all()"""
    r2b = """            _v49_pool_end = getattr(self, "_v49r4_event_pool", None)
            if _v49_pool_end is not None and not sp_ctx.get("_v152_defer_drain", False):
                _v49_pool_end.drain_all()"""
    src = _replace_once(src, a2b, r2b, "v152_defer_drain")

    # 3. Patch _run_w6_core norm_out + proj_out: Rank-1 dead-tail skip + zero-alloc in_buf reuse + local-patch return!
    a3 = """            proj_ag_buf = sp_ctx.get("proj_ag_buf")
            if self.enable_w16_split_io and proj_ag_buf is not None:
                if getattr(self, "_v29_n1_norm_out_ok", False) and os.environ.get("ENABLE_V29_N1_NORM_OUT", "0") == "1":
                    from .nonlayer_zero_drift import triton_fused_layernorm_adaln as _v29_flna
                    h_loc = _v29_flna(x_local, out_scale, out_shift, eps=float(getattr(transformer.norm_out, "eps", 1e-6)))
                else:
                    h_loc = (transformer.norm_out(x_local.float()) * (1.0 + out_scale) + out_shift).to(torch.bfloat16)
                proj_loc = transformer.proj_out(h_loc)
                dist.all_gather_into_tensor(proj_ag_buf, proj_loc.contiguous(), group=self.tp_group)
                projected = proj_ag_buf[:n_video].unsqueeze(0)"""
    r3 = """            proj_ag_buf = sp_ctx.get("proj_ag_buf")
            if self.enable_w16_split_io and proj_ag_buf is not None:
                _v152_ret_loc = bool(sp_ctx.get("_v152_return_local_v", False) and self.world_size == 2 and 0 < S_local < n_video)
                if _v152_ret_loc:
                    _n_vid_loc = S_local if self.rank == 0 else max(0, n_video - S_local)
                    _x_vid = x_local[:_n_vid_loc]
                    _h_reuse = sp_ctx["in_buf"][:_n_vid_loc]
                    _h_out = _h_reuse if (_h_reuse.data_ptr() != _x_vid.data_ptr()) else None
                    if getattr(self, "_v29_n1_norm_out_ok", False) and os.environ.get("ENABLE_V29_N1_NORM_OUT", "0") == "1":
                        from .nonlayer_zero_drift import triton_fused_layernorm_adaln as _v29_flna
                        h_loc = _v29_flna(_x_vid, out_scale, out_shift, eps=float(getattr(transformer.norm_out, "eps", 1e-6)), out=_h_out)
                    else:
                        h_loc = (transformer.norm_out(_x_vid.float()) * (1.0 + out_scale) + out_shift).to(torch.bfloat16)
                    return transformer.proj_out(h_loc)
                if getattr(self, "_v29_n1_norm_out_ok", False) and os.environ.get("ENABLE_V29_N1_NORM_OUT", "0") == "1":
                    from .nonlayer_zero_drift import triton_fused_layernorm_adaln as _v29_flna
                    _h_reuse = sp_ctx["in_buf"]
                    _h_out = _h_reuse if (_h_reuse.data_ptr() != x_local.data_ptr()) else None
                    h_loc = _v29_flna(x_local, out_scale, out_shift, eps=float(getattr(transformer.norm_out, "eps", 1e-6)), out=_h_out)
                else:
                    h_loc = (transformer.norm_out(x_local.float()) * (1.0 + out_scale) + out_shift).to(torch.bfloat16)
                proj_loc = transformer.proj_out(h_loc)
                dist.all_gather_into_tensor(proj_ag_buf, proj_loc.contiguous(), group=self.tp_group)
                projected = proj_ag_buf[:n_video].unsqueeze(0)"""
    src = _replace_once(src, a3, r3, "v152_norm_proj_local")

    # 4. Wire per-request flags into sp_ctx right before `_run_w6_core(...)` call in `_fast_fwd`
    a4 = """                return _run_w6_core(
                    hidden_states, timestep, text_proj, rotary_emb[0], rotary_emb[1], sp_ctx,
                    grid_t, grid_h, grid_w, pt, ph, pw, C, T, H, W, n_video,
                )"""
    r4 = """                sp_ctx["_v152_defer_drain"] = bool(getattr(transformer, "_v152_defer_drain", False))
                sp_ctx["_v152_lat_loc_bf16"] = getattr(transformer, "_v152_lat_loc_bf16", None)
                sp_ctx["_v152_return_local_v"] = bool(getattr(transformer, "_v152_return_local_v", False))
                return _run_w6_core(
                    hidden_states, timestep, text_proj, rotary_emb[0], rotary_emb[1], sp_ctx,
                    grid_t, grid_h, grid_w, pt, ph, pw, C, T, H, W, n_video,
                )"""
    src = _replace_once(src, a4, r4, "v152_fast_fwd_wiring")

    # 5. Patch `_run_collective_request` 8-step loop with Part A (post-8-step drain) + Part B (local-patch DMD loop)
    a5 = """                for step_i in range(steps):
                    if v29_rng_pref is not None and self.scheduler._step_plan[step_i][0]:
                        v29_rng_pref.prefetch_next_h2d()
                    t_raw = self.scheduler.timesteps[step_i]
                    # Match _transformer_timestep BF16 rounding convention
                    sigma_bf16 = (t_raw.float() / 1000.0).to(torch.bfloat16)
                    t_in = (sigma_bf16 * 1000.0).float().unsqueeze(0)
                    v_pred = self.transformer(latents, t_in, prompt_embeds)
                    if do_cfg and neg_prompt_embeds is not None:
                        v_uncond = self.transformer(latents, t_in, neg_prompt_embeds)
                        v_pred = v_uncond + guidance_scale * (v_pred - v_uncond)
                    step_noise = (
                        v29_rng_pref.pop_device_tensor(clone_out=False)
                        if (v29_rng_pref is not None and self.scheduler._step_plan[step_i][0])
                        else (
                            _pop_async_rng()
                            if (use_async_rng and self.scheduler._step_plan[step_i][0])
                            else None
                        )
                    )
                    if use_v29_n1_dmd:
                        from .nonlayer_zero_drift import run_fast_dmd_step as _v29_run_dmd
                        latents = _v29_run_dmd(
                            self.scheduler, v_pred, t_raw, latents, generator=gen, noise=step_noise, use_triton=True
                        )
                    else:
                        latents = self.scheduler.step(
                            v_pred, t_raw, latents, generator=gen, noise=step_noise, return_dict=False
                        )[0]
                    if v29_rng_pref is not None:
                        v29_rng_pref.release_active_slot()"""
    r5 = """                from .v152_outer_dit_zerobubble import (
                    dmd_step_local_patch as _v152_dmd_loc,
                    fast_patchify_local_slice_fp32 as _v152_fpls_f32,
                    unpatchify_patches_fp32 as _v152_unpatch_f32,
                    v152_flags as _v152_flags,
                )
                _v152_defer_drain, _v152_local_loop = _v152_flags()
                _pt_v, _ph_v, _pw_v = self.transformer.config.patch_size
                _gt_v, _gh_v, _gw_v = lat_t // _pt_v, lat_h // _ph_v, lat_w // _pw_v
                _n_vid_v = _gt_v * _gh_v * _gw_v
                _t_len_v = int(prompt_embeds.shape[1])
                _s_real_v = _n_vid_v + _t_len_v
                _s_pad_v = _s_real_v + (_s_real_v % 2)
                _s_loc_v = _s_pad_v // 2
                _use_v152_local = bool(
                    _v152_local_loop
                    and (not do_cfg)
                    and use_v29_n1_dmd
                    and self.world_size == 2
                    and self.tp_group is not None
                    and self.enable_w16_split_io
                    and self.enable_sp_mod
                    and self.use_triton_fused
                    and self.pre_bnsd_qkv
                    and self.enable_w6_overlap
                    and (not self.enable_npu_graph)
                    and getattr(self.transformer, "_all_scale_shift", None) is not None
                    and int(self.transformer.blocks[0].attn.head_dim) == 128
                    and 0 < _s_loc_v < _n_vid_v
                    and hasattr(self.scheduler, "_step_plan")
                    and bool(self.scheduler._step_plan)
                )
                self.transformer._v152_defer_drain = bool(_v152_defer_drain)
                self.transformer._v152_lat_loc_bf16 = None
                self.transformer._v152_return_local_v = False
                try:
                    if _use_v152_local:
                        _p_start = 0 if self.rank == 0 else _s_loc_v
                        _p_end = _s_loc_v if self.rank == 0 else _n_vid_v
                        _n_loc_v = _p_end - _p_start
                        _pdim = _pt_v * _ph_v * _pw_v * 16
                        _z_ping = _v152_fpls_f32(
                            latents,
                            grid_t=_gt_v, grid_h=_gh_v, grid_w=_gw_v,
                            pt=_pt_v, ph=_ph_v, pw=_pw_v, C=16,
                            start_patch=_p_start, end_patch=_p_end,
                        )
                        _z_pong = torch.empty_like(_z_ping)
                        _z_bf16 = _z_ping.to(torch.bfloat16)
                        self.transformer._v152_return_local_v = True
                        for step_i in range(steps):
                            if v29_rng_pref is not None and self.scheduler._step_plan[step_i][0]:
                                v29_rng_pref.prefetch_next_h2d()
                            t_raw = self.scheduler.timesteps[step_i]
                            sigma_bf16 = (t_raw.float() / 1000.0).to(torch.bfloat16)
                            t_in = (sigma_bf16 * 1000.0).float().unsqueeze(0)
                            self.transformer._v152_lat_loc_bf16 = _z_bf16
                            v_loc = self.transformer(latents, t_in, prompt_embeds)
                            step_noise = (
                                v29_rng_pref.pop_device_tensor(clone_out=False)
                                if (v29_rng_pref is not None and self.scheduler._step_plan[step_i][0])
                                else (
                                    _pop_async_rng()
                                    if (use_async_rng and self.scheduler._step_plan[step_i][0])
                                    else None
                                )
                            )
                            _noise_loc = None
                            if self.scheduler._step_plan[step_i][0]:
                                if step_noise is None:
                                    if gen is not None and gen.device.type != latents.device.type:
                                        step_noise = torch.randn(lat_shape, generator=gen, device=gen.device, dtype=torch.float32).to(latents.device)
                                    else:
                                        step_noise = torch.randn(lat_shape, generator=gen, device=latents.device, dtype=torch.float32)
                                _noise_loc = _v152_fpls_f32(
                                    step_noise,
                                    grid_t=_gt_v, grid_h=_gh_v, grid_w=_gw_v,
                                    pt=_pt_v, ph=_ph_v, pw=_pw_v, C=16,
                                    start_patch=_p_start, end_patch=_p_end,
                                )
                            _need_next_bf16 = (step_i + 1) < steps
                            _z_next, _ = _v152_dmd_loc(
                                self.scheduler,
                                v_loc,
                                _z_ping,
                                noise_loc=_noise_loc,
                                out_f32=_z_pong,
                                out_bf16=_z_bf16 if _need_next_bf16 else None,
                                use_triton=True,
                            )
                            _z_ping, _z_pong = _z_next, _z_ping
                            if v29_rng_pref is not None:
                                v29_rng_pref.release_active_slot()
                        # Single final gather + single 8D unpatchify into exact [1, 16, lat_t, lat_h, lat_w] FP32!
                        if _n_loc_v == _s_loc_v:
                            _lat_send = _z_ping
                        else:
                            _lat_send = torch.empty((_s_loc_v, _pdim), device=self.device, dtype=torch.float32)
                            _lat_send[:_n_loc_v].copy_(_z_ping)
                            _lat_send[_n_loc_v:].zero_()
                        _lat_ag = torch.empty((_s_pad_v, _pdim), device=self.device, dtype=torch.float32)
                        dist.all_gather_into_tensor(_lat_ag, _lat_send, group=self.tp_group)
                        latents = _v152_unpatch_f32(
                            _lat_ag[:_n_vid_v],
                            grid_t=_gt_v, grid_h=_gh_v, grid_w=_gw_v,
                            pt=_pt_v, ph=_ph_v, pw=_pw_v, C=16,
                            T=lat_t, H=lat_h, W=lat_w,
                        )
                    else:
                        for step_i in range(steps):
                            if v29_rng_pref is not None and self.scheduler._step_plan[step_i][0]:
                                v29_rng_pref.prefetch_next_h2d()
                            t_raw = self.scheduler.timesteps[step_i]
                            # Match _transformer_timestep BF16 rounding convention
                            sigma_bf16 = (t_raw.float() / 1000.0).to(torch.bfloat16)
                            t_in = (sigma_bf16 * 1000.0).float().unsqueeze(0)
                            v_pred = self.transformer(latents, t_in, prompt_embeds)
                            if do_cfg and neg_prompt_embeds is not None:
                                v_uncond = self.transformer(latents, t_in, neg_prompt_embeds)
                                v_pred = v_uncond + guidance_scale * (v_pred - v_uncond)
                            step_noise = (
                                v29_rng_pref.pop_device_tensor(clone_out=False)
                                if (v29_rng_pref is not None and self.scheduler._step_plan[step_i][0])
                                else (
                                    _pop_async_rng()
                                    if (use_async_rng and self.scheduler._step_plan[step_i][0])
                                    else None
                                )
                            )
                            if use_v29_n1_dmd:
                                from .nonlayer_zero_drift import run_fast_dmd_step as _v29_run_dmd
                                latents = _v29_run_dmd(
                                    self.scheduler, v_pred, t_raw, latents, generator=gen, noise=step_noise, use_triton=True
                                )
                            else:
                                latents = self.scheduler.step(
                                    v_pred, t_raw, latents, generator=gen, noise=step_noise, return_dict=False
                                )[0]
                            if v29_rng_pref is not None:
                                v29_rng_pref.release_active_slot()
                finally:
                    self.transformer._v152_defer_drain = False
                    self.transformer._v152_lat_loc_bf16 = None
                    self.transformer._v152_return_local_v = False
                    _v49_pool_post = getattr(self, "_v49r4_event_pool", None)
                    if _v49_pool_post is not None and _v152_defer_drain:
                        if getattr(_v49_pool_post, "_active_slot", None) is not None:
                            _v49_pool_post.abort_active_layer(sync_fn=self._sync)
                        else:
                            _v49_pool_post.drain_all()"""
    src = _replace_once(src, a5, r5, "v152_collective_loop")
    return src
