"""Surgical, Idempotent, Safe 30B Engine Patcher for `v20_qkv_qknorm_halfrope_v2.so`:
  1. Installs `src/v20_qkv_qknorm_halfrope_bridge.py` (v2 with 2-chunk a2a2, BF16 out_ring, uc_q/uc_kv).
  2. Hooks `_patch_block_a3` BEFORE `_maybe_cast_nz` to build pure-ND `attn._v20_w_qkv_cm` ([3072, 2048])
     and `attn._v20_w_qkv_nz` ([2048, 3072] FRACTAL_NZ via pure-ND `.t().contiguous()` -> `npu_format_cast(..., 29)`
     with explicit `allow_internal_format=True`!).
  3. Initializes `self._v18_qkv = V20QkvHalfRopeMixContext.create(...)` when `ENABLE_V20_QKV_MIX=1`
     (plugging directly into `# === V18_CATLASS_QKV_HOOK ===` in `distributed_tp2_engine.py`, replacing v1 cleanly if present!).

Live toggles inside loaded 30B process:
  - `ENABLE_V20_QKV_MIX=1`
  - `V20_QKV_MIX_SO=/path/to/v20_qkv_qknorm_halfrope_v2.so`
  - `V20_QKV_COMM_MODE=a2a2|a2a1|p2p2|ag` (default `a2a2`)
  - `V20_QKV_RING_DTYPE=bf16|fp32`        (default `bf16`)
  - `V20_QKV_MIX_MODE=nz|cm`              (default `nz`)
  - `V20_QKV_UC_Q=1|0`                    (default `1`)
  - `V20_QKV_UC_KV=0|1`                   (default `0`)
"""
from __future__ import annotations

import argparse
import py_compile
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
MARKER_W = "# [V20_QKV_MIX_WEIGHTS]"
MARKER_INIT = "# [V20_QKV_MIX_INIT]"


def apply_patch(repo_root: Path, *, qkv_so: Path | None = None) -> None:
    repo_root = Path(repo_root)
    src_dir = repo_root / "src"
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Expected src/ under {repo_root}")

    shutil.copyfile(HERE / "v20_qkv_qknorm_halfrope_bridge.py", src_dir / "v20_qkv_qknorm_halfrope_bridge.py")
    if qkv_so is not None and Path(qkv_so).is_file():
        native_dir = src_dir / "native"
        native_dir.mkdir(parents=True, exist_ok=True)
        dst_so = native_dir / "v20_qkv_qknorm_halfrope_v2.so"
        if Path(qkv_so).resolve() != dst_so.resolve():
            shutil.copy2(qkv_so, dst_so)

    eng_p = src_dir / "distributed_tp2_engine.py"
    eng = eng_p.read_text(encoding="utf-8")

    if MARKER_W not in eng:
        anchor_w = "            attn._ascend_w_qkv = _maybe_cast_nz(torch.cat([wq, wk, wv], dim=0).contiguous(), cfg.patch_weight_nz)\n"
        patch_w = (
            f"            {MARKER_W}\n"
            "            _v20_qkv_nd = torch.cat([wq, wk, wv], dim=0).contiguous()\n"
            "            if os.environ.get('ENABLE_V20_QKV_MIX', '0') == '1' or os.environ.get('V20_QKV_MIX_SO', '').strip():\n"
            "                _v20_qkv_mode = os.environ.get('V20_QKV_MIX_MODE', 'nz').strip().lower()\n"
            "                if _v20_qkv_mode in ('nz', 'both'):\n"
            "                    _v20_qkv_t_nd = _v20_qkv_nd.t().contiguous()\n"
            "                    torch_npu.npu.config.allow_internal_format = True\n"
            "                    attn._v20_w_qkv_nz = torch_npu.npu_format_cast(_v20_qkv_t_nd, 29)\n"
            "                    del _v20_qkv_t_nd\n"
            "                if _v20_qkv_mode in ('cm', 'both'):\n"
            "                    attn._v20_w_qkv_cm = _v20_qkv_nd.clone().contiguous()\n"
            "            attn._ascend_w_qkv = _maybe_cast_nz(_v20_qkv_nd, cfg.patch_weight_nz)\n"
            "            del _v20_qkv_nd\n"
        )
        assert anchor_w in eng, "QKV _maybe_cast_nz anchor missing in _patch_block_a3"
        eng = eng.replace(anchor_w, patch_w, 1)

    if MARKER_INIT not in eng:
        anchor_init = "        self._v18_qkv = None\n"
        patch_init = (
            "        self._v18_qkv = None\n"
            f"        {MARKER_INIT}\n"
            "        self._v20_qkv_ctx = None\n"
            "        if self.device.type == 'npu' and (os.environ.get('ENABLE_V20_QKV_MIX', '0') == '1' or os.environ.get('V20_QKV_MIX_SO', '').strip()):\n"
            "            _qkv_so_cands = [\n"
            "                os.environ.get('V20_QKV_MIX_SO', '').strip(),\n"
            "                str(pathlib.Path(__file__).resolve().parent / 'native' / 'v20_qkv_qknorm_halfrope_v2.so'),\n"
            "                '/tmp/v20_qkv_qknorm_halfrope_v2/build/v20_qkv_qknorm_halfrope_v2.so',\n"
            "                str(pathlib.Path(__file__).resolve().parent / 'native' / 'v20_qkv_qknorm_halfrope.so'),\n"
            "            ]\n"
            "            _qkv_so_p = next((p for p in _qkv_so_cands if p and pathlib.Path(p).is_file()), None)\n"
            "            if _qkv_so_p is not None:\n"
            "                from .v20_qkv_qknorm_halfrope_bridge import V20QkvHalfRopeMixContext\n"
            "                self._v20_qkv_ctx = V20QkvHalfRopeMixContext.create(self.device, so_path=_qkv_so_p)\n"
            "                if os.environ.get('ENABLE_V20_QKV_MIX', '0') == '1':\n"
            "                    self._v18_qkv = self._v20_qkv_ctx\n"
        )
        assert anchor_init in eng, "self._v18_qkv = None anchor missing"
        eng = eng.replace(anchor_init, patch_init, 1)

    eng_p.write_text(eng, encoding="utf-8")
    py_compile.compile(str(src_dir / "v20_qkv_qknorm_halfrope_bridge.py"), doraise=True)
    py_compile.compile(str(eng_p), doraise=True)
    print(f"WAVE23 QKV MIX V2 PATCHED & COMPILED OK: {repo_root}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=Path, required=True)
    ap.add_argument("--qkv-so", type=Path, default=None)
    args = ap.parse_args()
    apply_patch(args.repo_root, qkv_so=args.qkv_so)
