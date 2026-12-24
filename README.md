# LingBot-Video-Ascend-910C

**Full-Stack Pure-BF16 Ascend C / CATLASS & vLLM-Omni Inference Optimization for `LingBot-Video-MoE-DMD-30B-A3B` on Huawei Ascend 910C (Atlas 800T A3)**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Third-Party](https://img.shields.io/badge/MindIE_FA_Headers-Mulan_PSL_v2-informational.svg)](NOTICE)
[![Hardware](https://img.shields.io/badge/NPU-Huawei_Ascend_910C_(A3_Dual--Die)-red.svg)](#)
[![Framework](https://img.shields.io/badge/Serving-vLLM--Omni_v0.34.0--a3-green.svg)](#)
[![Award](https://img.shields.io/badge/Award-2nd_Prize_(Rank_%235_%2F_332_Teams)-gold.svg)](#2-end-to-end-benchmarks--quality-verification)
[![Speedup](https://img.shields.io/badge/E2E_Speedup-5.89x_(135.74s_→_23.035s)-orange.svg)](#2-end-to-end-benchmarks--quality-verification)

> **159 iterations of on-silicon Ascend 910C (A3) optimization** for the **Ascend Video Generation Model Optimization Challenge** (*昇腾视频生成大模型调优与 AI 创意应用大赛*).
>
> Under strict competition rules — **100% original BF16 weights, zero quantization (no INT8/FP8/INT4), 13 sensitive modules locked to IEEE FP32 (`allow_hf32=False`), zero sparse/approximate attention, zero cross-step or cross-request feature caching, zero token drop / frame interpolation / resolution downgrade** — we compressed end-to-end `832×480 × 121-frame @ 24fps` (`8-step DMD`) video generation latency from **`135.74 s`** baseline down to **`23.035 s` (`5.89×` speedup, official online score `86.424117`)**, and shipped our final frozen release **`v30_champ`** with **zero-seam exact full-width `mid_block` 2-Die 3D VAE**, **`29/29` Ubuntu 22.04 `GLIBC<=2.34` zero-RPATH native `.so` kernels**, **full Ascend C / CATLASS C++ source code for all 29/29 kernels**, and **live concurrent 55-video 5-seed `VBench-1.0-mini 0.01 = 0.814357` PASS**.

---

## 1. System Architecture

```mermaid
flowchart LR
    REQ["HTTP POST /v1/videos/sync"] --> API["vLLM-Omni v0.34.0-a3 APIServer\nPure ASGI /health + O(1) ISO-BMFF stsz"]
    API --> IPC["Asymmetric SHM MessageQueue\n64 MiB safe (2x2 + 2x16 + 2x2 MiB)"]
    IPC --> W["Dual-Die TP=2 / EP=2 Workers\nAuto 20/24-AIC + Main-Thread IDLE_S=5.0"]
    W --> Q["Qwen3-VL-4B + #148 DirectHalfRoPE\nSingle Async H2D (0-bit drift)"]
    Q --> DIT["8-Step x 48-Layer DiT (#152 ZeroBubble)"]
    subgraph DIT_INNER["DiT Layer Pipeline (29/29 GLIBC<=2.34 Native .so)"]
        direction LR
        QKV["#124/#146 QKV Apex\nFP32 QK-Norm + HalfRoPE + BT3"] --> FA["v134_fa_release.so\n2Q L0Q + SafeSlot v8 L2 + 20/24c"]
        FA --> MOE["#134-MoE Super-Bridge\nv88 + v114 + v109a L2-Ring + v115b RPP + v47"]
        MOE --> DEN["#86 Dense Full-Res-A\nPost1/Post2 Overlap"]
    end
    DIT --> DIT_INNER
    DIT_INNER --> VAE["Exact Full-Width mid_block 2-Die Wan 3D VAE\n104->68->120->224->212->424->416\nNDC1HWC0/FZ3D (#51A/#84/#87/#75-R5/#51E)"]
    VAE --> ENC["#29 R4 Async Instant-D2H\nSlotEventPool + MT-SWS + libx264 -> MP4 bytes"]
    ENC --> API
```

---

## 2. End-to-End Benchmarks & Quality Verification

Fixed official specification: `robbyant/lingbot-video-moe-dmd-30b-a3b`, `832×480`, `121 frames`, `24 fps`, `8-step DMD`, `guidance_scale=1.0`, `flow_shift=3.0`, single physical Ascend 910C A3 card (2 Dies), `quay.io/ascend/vllm-omni:v0.34.0-a3`. Official timing metric: average of last 3 runs out of 5 consecutive requests per prompt across 3 prompts (`example_1/2/3`).

| Release | Key Engineering Milestones | Local 20-AIC Gate (Last-3 Mean) | Online Official Judge (`Score / T_Judge`) | VBench-1.0-mini (`0.01`, threshold `0.789723`) |
| :--- | :--- | :---: | :---: | :--- |
| **Baseline** | Unoptimized official `vLLM-Omni` | `~135.74 s` | `20.00` (ref) | `0.7977` (ref) |
| `v18_champ` | First custom `t14_ref_uc` FA + L2 Arena + CATLASS MoE + VAE Turbo | `27.4615 s` | `84.442296` (`26.39 s`) | `0.815154` PASS |
| `v25_champ_r2` | `#102/#105` FA + `#88/#82/#86` + `#84/#87/#75-R5` *(hit `GLIBC_2.38` silent fallback on Ubuntu 22.04)* | `23.6401 s` | `84.356031` (`26.54 s`) | `0.817530` PASS |
| `v27_champ` | `v134_fa_release` + `#124` + `#134-MoE` + `1,10,10,10` VAE + 64 MiB SHM + ZERO-SIO | `23.2417 s` | *(superseded by `v28`)* | `0.815079` (55-vid) PASS |
| **`v28_champ`** | **Rebuilt 29/29 `GLIBC<=2.34` zero-RPATH `.so`** + SafeSlot v7c + `#146/#148/#152` + `RPP stream2` + `IDLE_S=5.0` | `23.0943 s` | **`86.424117` (`23.035 s`, `5.89×`, Live `#10`/332)** | `0.814197` (55-vid 5-seed) PASS |
| `v29_champ` | Hard-exported `TASK_QUEUE_ENABLE=2` + Pow2 `4.0/5.25` + SafeSlot v8 (`arena_beta`) + stripped dead SIO wrappers | **`23.0699 s`** | **`86.402596` (`23.071 s`, `5.88×`)** | `0.822563` (11-vid `seed=2`) PASS |
| **`v30_champ` (Final Frozen)** | **`ENABLE_VAE_FULL_MIDBLOCK=1` zero-seam exact full-width `mid_block` 2-Die VAE** (seam PSNR `45.11 -> 56.07 dB`, `-1.32 GiB` peak HBM) + full `v29` stack | **`23.1515 s`** (`All-5: 23.1345 s`, **`5.86×`**) | **`86.38262` (`23.105 s`, `5.87×`, Final Review Release)** | **`0.814357`** (full 55-vid 5-seed live concurrent `EVAL_CARD=1` 16/16 dims, **`+0.024634`** above threshold) **PASS** |

> **Transparency Note**: Local benchmarks were measured under `taskset -c 0-7` (8-core quota) with container-preset `TASK_QUEUE_ENABLE=1` on a 20-AICore `Ascend910_9362` card running bare `bash start.sh` (zero extra env vars), followed by 73 continuous videos (`17` perf/repeat + `55` VBench + `1` post-VBench survival check, peak RSS `12.78 GiB << 32 GiB`, idle HBM release `20.24 / 28.33 GiB`). **Official Post-Review Result (Announced `2026-12-24`)**: **🥈 Second Prize — Rank `#5` / 332 Teams** (Submission ID `17876`, final frozen zero-seam `v30_champ`; prize: HUAWEI Mate 90 Pro 12GB+512GB). All three final-day submissions (`v28` `86.424117`, `v29` `86.402596`, `v30` `86.38262`) passed automated online judging, and our strict pure-BF16 compliance passed full manual review (rising from live `#10` to post-review `#5`).

### Visual Evidence (`v30_champ` Frozen Release)

| Local 1:1 Gate (`ABC×5` + 55-vid VBench + ELF/Maps Gates) | Dual-Die Ascend 910C `npu-smi` Peak & Main-Thread Idle Release |
| :---: | :---: |
| ![v30_champ Benchmark & Gate Summary](docs/assets/result.png) | ![v30_champ NPU Telemetry](docs/assets/npu_device_call.png) |

---

## 3. Core Technical Highlights

1. **First-Principles 750 W Dual-Die Package TDP Modeling** ([docs/750W_POWER_WALL_ANALYSIS.md](docs/750W_POWER_WALL_ANALYSIS.md)):
   - On Atlas 800T A3 (2 Dies sharing a 750 W TDP cap, `P_idle ≈ 193–207 W`, dynamic budget `C ≈ 543–557 W`), dense FlashAttention saturates the package power wall. Reducing dynamic energy per layer directly raises DVFS frequency (`saving watts = buying MHz`), while non-TDP regions (CPU RoPE, outer-DiT layout, `av.open`, IPC, `TASK_QUEUE_ENABLE`) deliver 100% free wall-time savings.
2. **Dense Exact FlashAttention (`kernels/flash_attention/v134_fa_apex8` → `v134_fa_release.so`)**:
   - `2Q` shared `K/V` (`Br=256`, `T12_HEIGHT=2`) + `L0A`-resident `Q` (`V15_KEEP_Q=1, V15_L0Q=1`), saturating the `512 KiB L1` and `192 KiB UB` budgets;
   - Hardware `FFTS+ mode 2` lock-free AIC↔AIV pipeline (`V49_P_QUARTERS=4`, `V49_SAFE_PROB_LOCKSTEP=1`, `V131_EARLY_L1_REL=1`, `F1_SKIP_PV_EVENT7=1`), dual-tree vector reduction (`V73_DUAL_TREE=2`), zero-overhead `T9_SKIPO=1` and `V50_SKIP_DEAD_K=2`;
   - Mathematically equivalent Pow2 reparameterization + hardware `BT3` bias compensation (`input_scale=4.0, q_shift=3.0, k_shift=3.0, v_shift=5.25, beta_const=48.0, V121_V_POW2=1.0`, verified 0-error on all 36,864 finite FP16 BF16 bit-patterns + protects 256 extreme values from FP16 overflow);
   - Dual-SKU runtime dispatch (`20-AIC native` + `24-AIC static-p20`) inside a single binary.
3. **L2 Cache Physical Address Coloring (`src/v142_l2_safeslot.py` — SafeSlot v8)**:
   - Resolves up to `+39%` (`43.98 -> 61.19 ms`) L2 set-associativity latency jitter on 910C via thermal pre-burn, prompt-agnostic 5-shape calibration grid (`49152..50176` step `256`), joint slowest-rank objective `median(max(t0, t1))`, UC bypass for low-reuse `Q/O`, and persistent `arena_beta`.
4. **Super-Bridge CATLASS MoE (`kernels/moe/` — `#134-MoE`)**:
   - Strict FP32 Router (`v88`, `allow_hf32=False`) + 3-kernel packed routing (`v114`) + L2-Ring fused `GMM1+SwiGLU` (`v109a`, eliminating **`466 GB`** of `gate_up` HBM traffic per video!) + wave-aligned Palindrome `GMM2` with `RPP stream2` prefix-overlap (`v115b`) + ultra-pipelined Gather8 (`v47`).
5. **Exact Full-Width `mid_block` 2-Die Wan 3D VAE (`src/vae_ndc1hwc0_turbo.py` + `kernels/vae/`)**:
   - Native `NDC1HWC0 / FRACTAL_Z_3D` kernel family (`#51A/#84/#87/#75-R5/#51E`), `1,10,10,10` temporal chunking, and `ENABLE_VAE_FULL_MIDBLOCK=1`: executes 100% exact full-width `W=104` global 2D self-attention in `mid_block` on both dies, then applies exact receptive-field cone cropping (`104 -> 68 -> 120 -> 224 -> 212 -> 424 -> 416`), lifting center-seam PSNR by **`+10.96 dB` (`45.11 -> 56.07 dB`)** while reducing peak HBM by **`-1.32 GiB`**.
6. **Production-Grade Zero-Invasive `vLLM-Omni` Patching (`omni_patch/sitecustomize.py`) & Binary ABI Governance (`tools/audit_elf_glibc_gate.py`)**:
   - Pure ASGI `/health` JSON middleware, 64 MiB `/dev/shm` asymmetric role-budgeted `MessageQueue` (`SIGBUS`-free), `O(1)` ISO-BMFF `stsz` frame counter (`280 ms -> 0.05 ms`), main-thread `dequeue(timeout=5.0)` HBM cache release (zero background-thread CANN crash, zero OOM under concurrent `EVAL_CARD=1` VBench), persistent `V29SlotEventPool` (zero Event ID leak across 73+ videos), and strict `GLIBC<=2.34` / `ZERO_RPATH` / `LD_BIND_NOW=1` / `/proc/<pid>/maps` verification.

---

## 4. Repository Structure

```text
LingBot-Video-Ascend-910C/
├── README.md                            # Project overview, benchmarks, quickstart & architecture
├── LICENSE                              # Apache License 2.0
├── NOTICE                               # Third-party attributions (Huawei MindIE Mulan PSL v2, CANN/CATLASS)
├── start.sh                             # Unified production launcher (frozen v30_champ env locked)
├── inference.py                         # Standalone / --mock-mode HTTP contract fallback
├── results.csv / metrics.csv            # Frozen v30_champ E2E latency & 55-video VBench reports
├── optimization.md                      # Competition technical optimization report
├── omni_patch/
│   └── sitecustomize.py                 # Zero-invasive vLLM-Omni v0.34.0-a3 runtime patch
├── src/                                 # All 71 Python engine, kernel loader, SafeSlot, ZeroBubble & VAE modules
│   └── native/                          # All 29/29 prebuilt aarch64 GLIBC<=2.34 zero-RPATH .so + FA manifest
├── kernels/                             # Complete Ascend C / CATLASS C++ sources for ALL 29/29 .so (0 missing)
│   ├── README.md                        # Full 29 .so -> source dir & SHA-256 table
│   ├── build_all_kernels.py             # Unified parallel GLIBC<=2.34 rebuild + ELF gate runner
│   ├── flash_attention/                 # v134_fa_apex8 (v134_fa_release.so)
│   ├── qkv_dense/                       # #146/#124 QKV, #128/#86 Dense, #77 fleet, #20/#24 kernels
│   ├── moe/                             # #134 Router/Route, #132b GMM1/Gather8, #115b GMM2, #82/#49a/#24
│   └── vae/                             # #51A/#51D/#84/#87/#75-R5/#51E NDC1HWC0/FZ3D 3D VAE kernels
├── tools/
│   ├── audit_elf_glibc_gate.py          # Pure-Python ELF64 ABI / GLIBC<=2.34 / zero-RPATH / zero-SIO gate
│   ├── bench_sync_api.py                # Official 5-run last-3-mean benchmark client
│   ├── aggregate_vbench_16.py           # 16-dimension VBench-1.0-mini aggregator
│   ├── probe_env.sh                     # Ascend A3 hardware & CANN environment probe
│   └── verify_dit_step0_parity.py       # DiT step-0 numerical parity verifier
├── tests/
│   └── test_local_suite.py              # Local contract & unit test suite
├── docs/
│   ├── ENGINEERING_RETROSPECTIVE.md     # Complete 159-iteration Ascend 910C engineering retrospective (40 KB)
│   ├── 750W_POWER_WALL_ANALYSIS.md      # 910C A3 dual-die 750 W TDP power-wall deep dive
│   ├── COMPETITION_SUBMISSION_README.md # Frozen v30_champ competition submission README
│   └── assets/                          # Verified benchmark & npu-smi screenshots
└── logs/                                # Frozen v30_champ gate logs, ELF/LD_BIND_NOW/maps proofs & SHA-256
```

---

## 5. Quickstart (Run Out-of-the-Box with Prebuilt `GLIBC<=2.34` Kernels)

### Environment
- **Hardware**: Huawei Ascend 910C (Atlas 800T A3, 1 physical card / 2 Dies, 2 × 64 GiB HBM)
- **Container Image**: `quay.io/ascend/vllm-omni:v0.34.0-a3` (Ubuntu 22.04 `GLIBC 2.35`, CANN 9.3.0, Python 3.12, `torch 2.10.0`, `torch_npu 2.10.0.post7`, `vllm-omni 0.34.0`, `mindiesd 3.3.0`)
- **Weights**: Official unmodified [`robbyant/lingbot-video-moe-dmd-30b-a3b`](https://huggingface.co/robbyant/lingbot-video-moe-dmd-30b-a3b)

### Launch Service (`v30_champ`, Zero Extra Env Vars Required)
```bash
bash start.sh \
  --model-dir /models/lingbot-video-moe-dmd-30b-a3b \
  --output-dir /tmp/lingbot_run \
  --host 127.0.0.1 \
  --port 8099
```

### Health Check & Inference Request
```bash
curl -s http://127.0.0.1:8099/health

curl -sS -X POST http://127.0.0.1:8099/v1/videos/sync \
  -F 'prompt={"caption":{"comprehensive_description":{"scene_content_description":"A cinematic aerial shot of sunrise over misty mountains","camera_movement_description":"Slow forward drone push"}},"duration":5.0416666667}' \
  -F "width=832" -F "height=480" -F "num_frames=121" -F "fps=24" \
  -F "num_inference_steps=8" -F "guidance_scale=1.0" -F "flow_shift=3.0" -F "seed=42" \
  -o /tmp/lingbot_demo.mp4
```

### Verify Native Binary ABI Locally (CPU-Only, No NPU Needed)
```bash
python3 tools/audit_elf_glibc_gate.py src/native \
  --max-glibc 2.34 --max-glibcxx 3.4.29 --max-cxxabi 1.3.13
```

---

## 6. Building All 29 Native Kernels From Source

All 29/29 Ascend C / CATLASS C++ kernel sources live under [`kernels/`](kernels/README.md). On an Ascend 910C environment with CANN toolkit (`bisheng`) and upstream [Huawei CATLASS](https://gitcode.com/cann/catlass) headers available:

```bash
source /usr/local/Ascend/cann/set_env.sh
python3 kernels/build_all_kernels.py \
  --catlass-include /path/to/catlass/include \
  --out-dir src/native \
  --jobs 4 \
  --verify-elf
```

The unified build script automatically wraps `g++/gcc` with a `__GLIBC_USE_C2X_STRTOL=0` compatibility header so libraries compiled on Ubuntu 24.04 (GCC 13 / GLIBC 2.39) remain 100% ABI-compatible with Ubuntu 22.04 (`GLIBC 2.35`) and openEuler (`GLIBC 2.34`) containers, then validates every `.so` with `tools/audit_elf_glibc_gate.py`.

---

## 7. Deep-Dive Engineering Docs

- **[159-Iteration Engineering Retrospective (CN)](docs/ENGINEERING_RETROSPECTIVE.md)**: Roofline breakdown, 750 W TDP laws, FlashAttention / SafeSlot v8 / CATLASS MoE / Zero-Seam 3D VAE deep dives, 6 zero-invasive `vLLM-Omni` patterns, **14 on-silicon falsified hypotheses** (negative results that save hundreds of hours), and the 12-Gate release governance system.
- **[910C A3 Dual-Die 750 W Power-Wall Analysis (CN)](docs/750W_POWER_WALL_ANALYSIS.md)**: Detailed power/frequency measurements, thermal drift analysis, and energy-budget modeling.
- **[Kernel Source & SHA-256 Index](kernels/README.md)**: Exact 1-to-1 provenance mapping of all 29 production `.so` binaries to their C++ sources.

---

## 8. License & Third-Party Notices

- This repository is released under the **[Apache License 2.0](LICENSE)**, except for specific upstream-derived headers noted in **[NOTICE](NOTICE)**.
- Six header files under `kernels/flash_attention/v134_fa_apex8/fa_src/` retain their original **Huawei MindIE (Mulan PSL v2)** copyright and license headers.
- Kernel compilation depends on upstream Huawei CANN / Ascend C and CATLASS headers (not vendored here). Runtime deployment targets official `vLLM-Omni` and unmodified `robbyant/lingbot-video-moe-dmd-30b-a3b` weights.
