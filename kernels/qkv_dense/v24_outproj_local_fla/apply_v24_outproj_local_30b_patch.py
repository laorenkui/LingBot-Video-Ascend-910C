"""Surgical, Idempotent 30B Engine Patcher for Weapon #20 (`v24_outproj_local_fla.so`):
  1. Installs `src/v24_outproj_local_fla_bridge.py` (and optional `.so` into `src/native/`).
  2. Hooks `_patch_block_a3` BEFORE `_maybe_cast_nz(w_my, ...)` to capture pure-ND `w_my` ([2048, 1024]),
     transpose `.t().contiguous()` -> `[1024, 2048]` FRACTAL_NZ (`attn._ascend_w_out_my_t_nz`),
     and pre-cache `attn._ascend_b_out_f32` ([2048] FP32, 0.0 lossless from BF16 bias, 8 KiB/layer!).
     Keeps `torch_npu.npu.config.allow_internal_format = True` in `try...finally` (required by DiT `_patch_block_a3`
     so the immediately following `_maybe_cast_nz(w_my, ...)` / `_maybe_cast_nz(w_peer, ...)` and blocks 1..47 do not crash!).
  3. Initializes `self._v24_outproj_local` right after `self._v18_outp = None`.
  4. Replaces `attn_sub1 = F.linear(out2d_pad[my_s], attn.to_out.weight, attn._ascend_b_out_full)`
     with a clean fast-path check calling `self._v24_outproj_local.run(...)` when enabled!
"""
from __future__ import annotations

import argparse
import py_compile
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
MARKER_W = "# [V24_OUTPROJ_LOCAL_WEIGHTS]"
MARKER_INIT = "# [V24_OUTPROJ_LOCAL_INIT]"
MARKER_CALL = "# [V24_OUTPROJ_LOCAL_CALL]"


def apply_patch(repo_root: Path, *, so_path: Path | None = None) -> None:
    repo_root = Path(repo_root)
    src_dir = repo_root / "src"
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Expected src/ under {repo_root}")

    shutil.copyfile(HERE / "v24_outproj_local_fla_bridge.py", src_dir / "v24_outproj_local_fla_bridge.py")
    if so_path is not None and Path(so_path).is_file():
        native_dir = src_dir / "native"
        native_dir.mkdir(parents=True, exist_ok=True)
        dst_so = native_dir / "v24_outproj_local_fla.so"
        if Path(so_path).resolve() != dst_so.resolve():
            shutil.copy2(so_path, dst_so)

    eng_p = src_dir / "distributed_tp2_engine.py"
    eng = eng_p.read_text(encoding="utf-8")

    if MARKER_W not in eng:
        anchor_w = "                attn.to_out.weight = nn.Parameter(_maybe_cast_nz(w_my, cfg.patch_weight_nz), requires_grad=False)\n"
        patch_w = (
            f"                {MARKER_W}\n"
            "                attn._ascend_w_out_my_t_nz = None\n"
            "                attn._ascend_b_out_f32 = None\n"
            "                if os.environ.get('ENABLE_V24_OUTPROJ_LOCAL', '0') == '1':\n"
            "                    _w_my_t_nd = w_my.t().contiguous()\n"
            "                    torch_npu.npu.config.allow_internal_format = True\n"
            "                    try:\n"
            "                        attn._ascend_w_out_my_t_nz = torch_npu.npu_format_cast(_w_my_t_nd, 29)\n"
            "                    finally:\n"
            "                        torch_npu.npu.config.allow_internal_format = True\n"
            "                    del _w_my_t_nd\n"
            "                    if attn.to_out.bias is not None:\n"
            "                        attn._ascend_b_out_f32 = attn.to_out.bias.data.float().contiguous()\n"
            "                attn.to_out.weight = nn.Parameter(_maybe_cast_nz(w_my, cfg.patch_weight_nz), requires_grad=False)\n"
        )
        assert anchor_w in eng, "attn.to_out.weight anchor missing in _patch_block_a3"
        eng = eng.replace(anchor_w, patch_w, 1)

    if MARKER_INIT not in eng:
        anchor_init = "        self._v18_outp = None\n"
        patch_init = (
            "        self._v18_outp = None\n"
            f"        {MARKER_INIT}\n"
            "        self._v24_outproj_local = None\n"
            "        if self.device.type == 'npu' and os.environ.get('ENABLE_V24_OUTPROJ_LOCAL', '0') == '1':\n"
            "            _ol_ok = False\n"
            "            _ol_ctx = None\n"
            "            try:\n"
            "                _ol_so_cands = [\n"
            "                    os.environ.get('V24_OUTPROJ_LOCAL_SO', '').strip(),\n"
            "                    str(pathlib.Path(__file__).resolve().parent / 'native' / 'v24_outproj_local_fla.so'),\n"
            "                    '/tmp/v24_outproj_local_fla/build/v24_outproj_local_fla.so',\n"
            "                ]\n"
            "                _ol_so_p = next((p for p in _ol_so_cands if p and pathlib.Path(p).is_file()), None)\n"
            "                if _ol_so_p is not None:\n"
            "                    from .v24_outproj_local_fla_bridge import V24OutProjLocalContext\n"
            "                    _ol_ctx = V24OutProjLocalContext.create(self.device, so_path=_ol_so_p)\n"
            "                    _ol_ok = True\n"
            "                else:\n"
            "                    logger.warning('[Rank %d] ENABLE_V24_OUTPROJ_LOCAL=1 but .so not found in %s', self.rank, _ol_so_cands)\n"
            "            except Exception as _ol_exc:\n"
            "                logger.warning('[Rank %d] v24_outproj_local_fla load failed (%s); falling back.', self.rank, _ol_exc)\n"
            "                _ol_ok = False\n"
            "            if self._sync_bool_and(_ol_ok) and _ol_ctx is not None:\n"
            "                self._v24_outproj_local = _ol_ctx\n"
        )
        assert anchor_init in eng, "self._v18_outp = None anchor missing"
        eng = eng.replace(anchor_init, patch_init, 1)

    if MARKER_CALL not in eng:
        target_call = "attn_sub1 = F.linear(out2d_pad[my_s], attn.to_out.weight, attn._ascend_b_out_full)"
        assert target_call in eng, "OutProj_local F.linear call missing"
        repl_call = (
            f"attn_sub1 = (self._v24_outproj_local.run(out2d_pad[my_s], attn._ascend_w_out_my_t_nz, attn._ascend_b_out_f32) "
            f"if (self._v24_outproj_local is not None and getattr(attn, '_ascend_w_out_my_t_nz', None) is not None) "
            f"else F.linear(out2d_pad[my_s], attn.to_out.weight, attn._ascend_b_out_full))  {MARKER_CALL}"
        )
        eng = eng.replace(target_call, repl_call)

    eng_p.write_text(eng, encoding="utf-8")
    py_compile.compile(str(src_dir / "v24_outproj_local_fla_bridge.py"), doraise=True)
    py_compile.compile(str(eng_p), doraise=True)
    print(f"WEAPON #20 OUTPROJ_LOCAL PATCHED & COMPILED OK: {repo_root}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=Path, required=True)
    ap.add_argument("--so", type=Path, default=None)
    args = ap.parse_args()
    apply_patch(args.repo_root, so_path=args.so)
