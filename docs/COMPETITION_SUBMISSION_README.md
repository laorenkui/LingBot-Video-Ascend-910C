---
license: apache-2.0
tags:
  - torch_npu
  - vLLM-Ascend
hardware: NPU
---

# LingBot-Video Ascend 910C (A3) 高性能推理优化方案（v30_champ）

本目录为「昇腾视频生成大模型调优与 AI 创意应用大赛」线上模型调优赛提交交付件，面向 **`robbyant/lingbot-video-moe-dmd-30b-a3b`**（`832×480`、`121 帧`、`24 fps`、`8 步 DMD`、`guidance_scale=1.0`、`flow_shift=3.0`）在单物理卡 **昇腾 910C（A3，双 Die）** 上完成原生 `vLLM-Omni` 端到端部署与全栈合规 Ascend C / CATLASS 算子调优（当前冻结版本 **`v30_champ`**）。

---

## 1. 核心实测结果概览（冻结 `v30_champ` 与官方后 3 次均值口径一致的本地端到端门禁实测）

- **精度与合规透明声明**：
  > 全部模型权重严格保持官方 BF16（**零量化：无 INT8/FP8/INT4，零权重数值修改**，仅使用 `FRACTAL_NZ` / `FRACTAL_Z_3D` 硬件无损布局转换及专家与头维正交无损置换），全部 13 个敏感模块严格执行 IEEE FP32 计算（`router` 显式校验 `allow_hf32=False`、`time_embedder`、`time_modulation`、`scale_shift_table`、`norm/norm1/norm2/norm_post_attn/norm_post_ffn/norm_q/norm_k/norm_out/norm_out_modulation`）。稠密融合核（`#86`）、QKV 融合核（`#124/#146`）、Super-Bridge CATLASS MoE 专家算子（`#134-MoE` + `#115B RPP stream2`）及原生 `NDC1HWC0/FRACTAL_Z_3D` Wan 3D VAE 算子（`#131/#133A/#84/#87/#75-R5/#51E/#51A`）全部采用 BF16 输入、FP32 累加。自研稠密精确全注意力发布库 `v134_fa_release.so`（`d134_ctrl_d8_el1_bt3`，内置 `20-AIC native` 与 `24-AIC static-p20` 双核分发，无任何测试钩子）在全部 48 层 DiT 中 100% 执行稠密精确全注意力（**DiT 零稀疏/零近似注意力**）；Q、K 与输出保持 BF16，仅按 910C 硬件 `Mmad`/接口数据通路将激活 V 无量化转为同位宽 16-bit FP16，并采用数学等价的精确二次幂重参数化与硬件 BT3 偏置补偿（`input_scale=4.0`, `q_shift=3.0`, `k_shift=3.0`, `v_shift=5.25`, `beta_const=48.0`, `V121_V_POW2=1.0`；在两种仿射变换均生成有限 FP16 中间值的全部 36,864 个 BF16 位型上 0 误差，另有 256 个极端大值位型避免 FP16 溢出；S=49408 长序列启动探针实测 `cos_fp32=0.999380`、`max_fp32=0.025618`、`cos_unsh=0.999385`、`v0_max=0.007568`、`poison_diff=0.0`）。**精确全宽 `mid_block` 2-Die Wan 3D VAE（`ENABLE_VAE_FULL_MIDBLOCK=1`，在默认 `832×480` 与启用原生 FZ3D 路径下彻底消除早期 `VAE_HALO=4` 宽向截断近似；非标极小宽或非 FZ3D 回退路径保持安全自退）**：双 Die 在 `post_quant_conv -> conv_in -> mid_block` 阶段完整执行**全宽 100% 全局 2D 自注意力**（`W=104`），随后按精确 3×3 空间感受野锥逐级无损裁剪（`104 -> 68 -> 120 -> 224 -> 212 -> 424 -> 416`）；真实权重下与官方未改 1-Die BF16 `AutoencoderKLWan` 对拍实测：全局 `PSNR=55.60 dB`（`99.22%` 像素误差 `<=1/255`），中心接缝带（`x=400..432`）`PSNR=56.07 dB`（较旧版 `halo=4` `45.11 dB` 跃升 `+10.96 dB`，最大像素差 `28 -> 4`，零接缝伪影）。完整执行全部 48 层、8 步 DMD 采样与原始 Top-8 专家路由；**零跳层/跳步/跳头/丢 token、零跨步/跨请求特征缓存、零评测用例特判；已删除全部 3 个历史 SIO 包装模块及引擎 SIO 初始化/自检代码，默认路径仅走标准 HCCL，29/29 原生库零 `aclrtIpcMem` 符号，仅保留受 `None` 门控的历史兼容占位属性与 vLLM 原生 `/dev/shm` 消息队列**。
- **Ubuntu 22.04 官方评测容器 ABI 兼容核验**：
  - 全部 **`29/29`** 个精简生产 `.so`（零冗余库）均严格满足 **`EM_AARCH64` / `ET_DYN`、`GLIBC <= 2.34`（兼容官方容器 `GLIBC 2.35`）、`GLIBCXX <= 3.4.29`、`CXXABI <= 1.3.13`、`GCC <= 12.0.0`、`ZERO_RPATH`、`ZERO_IOS_BASE_RELOC`**；
  - 已通过 `env -u LD_PRELOAD LD_BIND_NOW=1` 离线逐库加载门禁与活体 `/proc/<pid>/maps` `29/29` 全加载验证（详见 `logs/elf_gate_29so.txt`、`logs/ld_bind_now_29so.txt`、`logs/loaded_29so_maps.txt`）；
  - 全部交付产物（`results.csv`、`metrics.csv`、`result.png`、`npu_device_call.png`、`logs/*`）均采自同一冻结未改动 `v30_champ` 代码包（SHA256 前缀 `e0521e07189a0885`），在与官方后 3 次均值口径一致的本地端到端门禁（`ABC×5` + 全量 55 视频并发 VBench；CANNLab 宿主机 CANN 9.1.0 OPP 环境，**20-AICore/Die 版 Ascend 910C A3 `Ascend910_9362`**，对齐官方镜像 userland `torch 2.10.0`、`torch_npu 2.10.0.post7`、`vllm 0.34.0`、`vllm-omni 0.34.0`、`triton-ascend 3.6.0.post2`、`mindiesd 3.3.0`，且容器预设 `TASK_QUEUE_ENABLE=1`）下，以 **`taskset -c 0-7` 模拟官方 8 核配额、零额外环境变量** 直接运行 `bash start.sh` 一次连续完成（注：`v30_server.log` 中的 `MsprofUnRegisterCallback` 提示来自本地 CANN 9.1.0 宿主环境下 `vllm_ascend` 扩展 `libvllm_ascend_kernels.so` 的注册告警，本项目提交的 `29/29` 自研原生库均零告警通过，官方容器为 `CANN 9.3.0`）。
- **端到端性能（真实 `vllm serve --omni` HTTP `/v1/videos/sync`，裸 `bash start.sh` 本地 `ABC×5`，`results.csv` 按 5.2 规范写入后 3 次均值）**：
  - 官方未优化基线约 **135.74 s**；
  - `example_1`：**后 3 轮均值 `22.9417 s`**（全部 5 轮 `22.9174 s`，明细分轮 `[22.861, 22.9011, 22.917, 22.9448, 22.9632]`，`sha=8d4824e6be891fc8`；注：`results.csv` 由 4 位小数分轮求均值四舍五入得 `22.9417 s`，与原始浮点 JSON 差 `0.0001 s`，三用例总均值 `23.1515 s` 完全一致）；
  - `example_2`：**后 3 轮均值 `23.0375 s`**（全部 5 轮 `23.0253 s`，明细分轮 `[22.9818, 23.032, 23.0301, 23.0401, 23.0424]`，`sha=c3a94a5f929ad202`）；
  - `example_3`：**后 3 轮均值 `23.4753 s`**（全部 5 轮 `23.4608 s`，明细分轮 `[23.4302, 23.4479, 23.4765, 23.4546, 23.4949]`，`sha=61dcc8042a02b25f`）；
  - **三用例后 3 轮均值：`23.1515 s`**（全部 5 轮 15 视频总均值 `23.1345 s`；同口径后 3 轮较 135.74 s 官方基线提速 **`5.86×`**，较开启 `halo=4` 近似的 `v29_champ` `23.0699 s` 仅变动 **`+0.0816 s`**，较线上已出分 `v18_champ` `27.4615 s (84.442296 分)` 再降 **`-4.3100 s`**；17/17 含 warmup 与 `A->B->C->A` 复验保持完全确定性一致）；
  - 注：本地门禁顺序为 `ABC×5` 后接 55 视频并发 VBench（官方 `run_perf.py` 为 VBench 后 `AAAAA -> BBBBB -> CCCCC`），且本地为 20-AICore 硬件与共享 cgroup，24-AICore 官方 Judge 的真实加速比与线上最终得分以官方实跑为准；`npu_device_call.png` 上半截为 `3×5` 刚结束瞬间的峰值显存采样快照（`AICore 0%`），下半截为主线程释放后的空闲显存快照。
- **端到端全量 55 视频（5 seed × 11 prompt）并发 VBench 质量准入与存活实测（写入 `metrics.csv`）**：
  - 在同一存活 `vLLM-OmniDiff` 服务上连续完成 17 条测速视频（1 warmup + 15 测速 + 1 repeat）+ **全部 55 条官方 `VBench-1.0-mini 0.01` 视频（`seeds 0..4 × 11 prompts`，共 72 条，零缺失视频；均速 `22.3035 s`，最大 MP4 `6.31 MiB`，采样进程 RSS 峰值 `12.78 GiB`，官方 32 GiB 独占 cgroup 峰值以线上为准）**，随后在服务端全程存活状态下于 **`EVAL_CARD=1` (`npu:1`)** 完成**全部 16/16 维 55 视频并发 VBench 评测**，评测完毕后再加跑第 73 条 `example_1` 存活复验：
  - **`vbench_total = 0.814357`**（7 维画质 `vbench_quality = 0.874088`，9 维语义 `vbench_semantic = 0.575429`，高于官方准入门槛 `0.789723` 共 **`+0.024634`**，**PASS**）；
  - **主线程安全显存释放（`LINGBOT_IDLE_EMPTY_CACHE_S=5.0`，且全宽 `mid_block` 下 `3×5` 结束后显存采样值低于 `v29`）**：`3×5` 连发期间 **0 次误触发**；请求结束后双 Rank 主线程自动释放完毕（`Die 0: 55364/65536 -> 44807/65536 MB` 释放至 **`20.24 GiB` 空闲**，`Die 1: 47623/65536 -> 36527/65536 MB` 释放至 **`28.33 GiB` 空闲**）；并发 VBench 期间 `Die 1` 占用 `37091/65536 MB`（余 **`27.78 GiB`**）零 OOM；VBench 结束后 `/health` 仍返回 `{"status":"healthy","model":"lingbot-video-moe-dmd-30b-a3b"}` 且第 73 条实跑 `example_1` 保持 SHA 一致（`8d4824e6be891fc8`）。

---

## 2. 核心技术栈与目录结构

```text
LingBot-Video/
├── README.md                                  # 环境准备、合规透明声明、实测结果与复现步骤
├── start.sh                                   # 统一前景启动入口（显式 TASK_QUEUE_ENABLE=2、V121_V_POW2=1.0、ENABLE_VAE_FULL_MIDBLOCK=1）
├── omni_patch/
│   └── sitecustomize.py                       # 纯 ASGI /health JSON、64 MiB 非对称 SHM、主线程超时释显存、stsz 零拷贝帧计数
├── inference.py                               # 无 vllm_omni 环境兜底服务与 --mock-mode 契约入口
├── src/
│   ├── vllm_omni_lingbot_plugin.py            # 原生 vLLM-Omni LingBotVideoPipeline 原地插件（MP4 bytes 直返）
│   ├── distributed_tp2_engine.py              # v30_champ 全栈双 Die TP=2/EP=2 引擎（全宽精确 mid_block VAE、持久 arena_beta、已删 SIO 初始化死代码）
│   ├── v142_l2_safeslot.py                    # SafeSlot v8（通用 5-shape 49152..50176、joint-max 目标、持久 arena_beta、~16.68s 标定）
│   ├── vae_ndc1hwc0_turbo.py                  # 原生 NDC1HWC0/FZ3D VAE + 全宽 mid_block 逐级感受野无损裁剪（104->68->120->224->212->424->416）
│   ├── v142_ep2_intrinsic_plan.py / v148_direct_half_rope.py / v152_outer_dit_zerobubble.py
│   ├── v124_qkv_bt_apex_bridge.py / v30_comm_pipeline.py / v86_dense_30b_loader.py
│   ├── v109a_30b_loader.py / v114_route_30b_loader.py / v115_gmm2_30b_loader.py / v47_gather8_30b_loader.py
│   ├── v75_up2_turbo_patch.py / v87_vae_triad_up1_loader.py / v29_vae_instant_d2h.py
│   └── native/                                # 精简全部 29/29 个 Ubuntu 22.04 GLIBC<=2.34 零 RPATH 零 aclrtIpcMem 自研算子库
├── results.csv                                # 本次本地门禁 ABC×5 后 3 次均值延迟报告（均值 23.1515 s；All-5=23.1345 s）
├── metrics.csv                                # 本次全量 55 视频 5-seed 活体并发 16/16 维 VBench 0.01 实测报告（0.814357）
├── optimization.md                            # v30_champ 架构演进、全宽精确 VAE 实证、ABI 排雷与工程硬化报告
├── result.png                                 # v30_champ 本地端到端门禁 ABC×5、全量 55 视频 VBench 与双二进制门禁汇总图
├── npu_device_call.png                        # v30_champ 真实双 Die Ascend 910C 测速结束后显存采样值（AICore 0%）与主线程空闲释放 npu-smi 截图
└── logs/                                      # 本次冻结 v30_champ 原始门禁日志、ELF/LD_BIND_NOW/maps 证明与 29 .so SHA256
```

---

## 3. 环境准备、启动与推理复现命令

- **官方评测镜像**：`quay.io/ascend/vllm-omni:v0.34.0-a3`（Ubuntu 22.04 `GLIBC 2.35`、`CANN 9.3.0`、`torch 2.10.0`、`torch_npu 2.10.0.post7`、`vllm-omni 0.34.0`、`mindiesd 3.3.0`）。
- **模型权重**：官方 `robbyant/lingbot-video-moe-dmd-30b-a3b`（未经任何修改）。
- **标准启动（全部参数已固化于 `start.sh`，零额外环境变量）**：
```bash
bash start.sh \
  --model-dir /models/lingbot-video-moe-dmd-30b-a3b \
  --output-dir /tmp/lingbot_run \
  --host 127.0.0.1 \
  --port 8099
```
- **就绪探测与单条推理复现示例（`/health` 与 `/v1/videos/sync`）**：
```bash
curl -s http://127.0.0.1:8099/health
curl -sS -X POST http://127.0.0.1:8099/v1/videos/sync \
  -F "prompt=A cinematic aerial shot of sunrise over misty mountains" \
  -F "width=832" -F "height=480" -F "num_frames=121" -F "fps=24" \
  -F "num_inference_steps=8" -F "guidance_scale=1.0" -F "flow_shift=3.0" -F "seed=42" \
  -o /tmp/lingbot_demo.mp4
```
