# 昇腾 910C (A3) 视频生成大模型全栈工程经验总复盘

> **项目背景**：昇腾视频生成大模型调优与 AI 创意应用大赛（线上模型调优赛）  
> **目标模型**：`robbyant/lingbot-video-moe-dmd-30b-a3b`（`832×480`、`121 帧`、`24 fps`、`8 步 DMD`、`guidance_scale=1.0`、`flow_shift=3.0`；48 层 DiT + Top-8/64 MoE + Wan 3D VAE + Qwen3-VL-4B）  
> **目标硬件与生态**：单物理卡昇腾 910C A3（双 Die，`Ascend910_9362` 20-AIC / `9382/9391` 24-AIC，**整卡 750 W TDP 功耗墙**），官方镜像 `quay.io/ascend/vllm-omni:v0.34.0-a3`（Ubuntu 22.04 `GLIBC 2.35`、`CANN 9.3.0`、`Python 3.12`、`torch 2.10.0`、`torch_npu 2.10.0.post7`、`vllm-omni 0.34.0`）  
> **端到端战果**：历经 **159 轮实硅迭代**，在**严守纯 BF16 权重、13 个敏感模块严格 IEEE FP32、零量化、零稀疏/近似注意力、零跨步/跨请求缓存**红线下，将单条视频端到端延迟从官方未优化基线 **`135.74 s`** 压降至 **`23.035 s`（`5.89×` 加速，线上实测 `86.424117 分`）**，并在最终 `v29_champ` / `v30_champ` 达成零灰区全宽精确 `mid_block` VAE + 完整 55 视频 5-seed 活体并发 VBench `0.814357` PASS；**官方人工复审公示斩获 🥈 二等奖（全场第 5 名 / 332 支队伍，获奖作品 ID `17876`）**。

---

## 目录

1. [全景架构与 159 轮演进复盘](#1-全景架构与-159-轮演进复盘)
2. [算子优化篇：昇腾 DaVinci v2 硬件规律与全栈微架构实践](#2-算子优化篇昇腾-davinci-v2-硬件规律与全栈微架构实践)
3. [生态适配篇：CANN、vLLM-Omni 与跨环境 ABI 血泪避雷](#3-生态适配篇cannvllm-omni-与跨环境-abi-血泪避雷)
4. [实硅证伪库：14 项反直觉负向结论（省下数百小时）](#4-实硅证伪库14-项反直觉负向结论省下数百小时)
5. [工程治理篇：零分根治、合规红线与 12-Gate 交付体系](#5-工程治理篇零分根治合规红线与-12-gate-交付体系)
6. [可复用速查清单：下一代昇腾大模型项目开工即用](#6-可复用速查清单下一代昇腾大模型项目开工即用)

---

## 1. 全景架构与 159 轮演进复盘

### 1.1 算力 Roofline 与全栈瓶颈拆解

官方三用例均值序列长度 $S_{\text{real}} = 49{,}576$（padding 后 $S_{\text{fa}} = 49{,}749$），双 Die TP=2/SP=2/EP=2 切分后，**单 Die 纯 BF16 总 Cube FLOPs 为 `5,225.0 TFLOPs`**，算力分布极度集中：

| 子模块 | 单 Die BF16 FLOPs | 算力占比 | 实测时间占比 (`v28/v30`) | 核心瓶颈性质 |
| :--- | ---: | ---: | ---: | :--- |
| **DiT 稠密自注意力（384 层）** | `3,866.0 T` | **74.0%** | **~70% (`~16.05 s`)** | **750 W 整卡功耗墙 + AIV 向量/L2 带宽** |
| **DiT MoE 专家路由与 GMM（384 层）** | `718.6 T` | **13.8%** | **~14%** | 专家小 M 尾波 + `gate_up` `466 GB` HBM 往返 + EP2 P2P 通信 |
| **DiT Dense QKV / OutProj / Shared** | `409.2 T` | **7.8%** | **~11%** | 碎片化小算子启动开销 + L2 污染 + 步间张量重排 |
| **2-Die Wan 3D VAE（121 帧）** | `216.7–221.2 T` | **4.2%** | **~4.3% (`~1.0–1.1 s`)** | 5D `NCDHW` 布局拷贝 + `feat_cache` 克隆 + 宽向接缝精度 |
| **Qwen3-VL-4B + 3D RoPE + D2H/MP4 + HTTP** | `10.4 T` | **0.2%** | **~0.7%（纯非功耗墙！）** | Kunpeng CPU 串行瓶颈（`av.open`、RoPE 索引、SHM/IPC） |

```mermaid
flowchart LR
    REQ["HTTP /v1/videos/sync"] --> API["vLLM-Omni APIServer\nPure ASGI /health + O(1) stsz"]
    API --> IPC["Asymmetric SHM MessageQueue\n64 MiB safe (2x2 + 2x16 + 2x2 MiB)"]
    IPC --> W["Dual-Die TP2/EP2 Workers\nAuto 20/24-AIC + Main-Thread IDLE_S=5.0"]
    W --> Q["Qwen3-VL-4B + #148 DirectHalfRoPE\nSingle Async H2D"]
    Q --> DIT["8-Step x 48-Layer DiT (#152 ZeroBubble)"]
    subgraph DIT_INNER["DiT Layer Pipeline (29/29 GLIBC<=2.34 .so)"]
        direction LR
        QKV["#124 QKV Apex\nFP32 QK-Norm + HalfRoPE + BT3"] --> FA["v134_fa_release.so\n2Q L0Q + SafeSlot v8 L2 + 20/24c"]
        FA --> MOE["#134-MoE Super-Bridge\nv88 + v114 + v109a + v115b RPP + v47"]
        MOE --> DEN["#86 Dense Full-Res-A\nPost1/Post2 Overlap"]
    end
    DIT --> DIT_INNER
    DIT_INNER --> VAE["Exact Full-Width mid_block 2-Die VAE\n104->68->120->224->212->424->416\nNDC1HWC0/FZ3D (#51A/#84/#87/#75-R5/#51E)"]
    VAE --> ENC["#29 R4 Async Instant-D2H\nSlotEventPool + MT-SWS + libx264 -> MP4 bytes"]
    ENC --> API
```

### 1.2 里程碑演进表（如实记录成功与事故）

| 阶段 / 版本 | 本地 20-AIC 门禁（后 3 轮均值） | 线上官方成绩 (`Score / T_Judge`) | 质量门禁 (`VBench 0.01`) | 核心工程突破与真实教训 |
| :--- | :---: | :---: | :---: | :--- |
| **官方基线** | `~135.74 s` | `20.00` (理论基线) | `0.7977` (参考) | 单卡未优化原生 `vLLM-Omni`，大量 Python/Eager 碎片算子与同步拷贝 |
| **`v18_champ`** | `27.4615 s` | `84.442296` (`26.39 s`) | `0.815154` PASS | 首代自研 `t14_ref_uc` FA + L2 Arena + CATLASS MoE + VAE Turbo；线上吃 CANN 9.3 红利降 `-1.06 s` |
| **`v21_champ`** | `25.2557 s` | **`0 分`（评测失败）** | `0.804243` PASS | **惨痛教训**：多次推送触发队列异常 + 容器契约/环境差异，倒逼建立“一发一独立私有仓”铁律 |
| **`v25_champ_r2`** | `23.6401 s` | `84.356031` (`26.54 s`) | `0.817530` PASS | **重大 ABI 事故**：Ubuntu 24.04 (GCC 13) 编出 `GLIBC_2.38` 符号，官方 22.04 容器静默回退 `25/39` `.so`！ |
| **`v27_champ`** | `23.2417 s` | *(未单独出分，被 `v28` 替代)* | `0.815079` (55-vid) | 引入 `v134_fa_release` + `#124` + `#134-MoE` + `1,10,10,10` VAE + `64 MiB` 非对称 SHM + 删 SIO |
| **`v28_champ`** | `23.0943 s` | **`86.424117` (`23.035 s`)** | `0.814197` (55-vid) | 彻底重编 **29/29 `GLIBC<=2.34`** + SafeSlot v7c + `#148/#152` + `RPP stream2` + 主线程 `IDLE_S=5.0`，较 `v25` 暴涨 `+2.068 分`！ |
| **`v29_champ`** | **`23.0699 s`** | **`86.402596` (`23.071 s`)** | `0.822563` (11-vid) | 修复 `v28` 的 `TASK_QUEUE_ENABLE=1` 静默覆盖（`-38~63 ms`）+ Pow2 `4.0/5.25` + SafeSlot v8（5 形 + 持久 `arena_beta`）+ 清死代码 |
| **`v30_champ`** | `23.1515 s` | **`86.38262` (`23.105 s`)**（终审版） | **`0.814357` (55-vid 5-seed)** | **零灰区封顶**：`ENABLE_VAE_FULL_MIDBLOCK=1` 消灭 `VAE_HALO=4` 接缝失真（`45.11 -> 56.07 dB`）、显存反降 `-1.32 GiB` |

---

## 2. 算子优化篇：昇腾 DaVinci v2 硬件规律与全栈微架构实践

### 2.1 第一性原理：双 Die 750 W 整卡功耗墙（最核心的认知颠覆）

在 NVIDIA GPU 上，算子优化通常以“填满 TensorCore / 隐藏访存延迟”为单一目标；但在**昇腾 910C A3 双 Die 共享 750 W 整卡包级 TDP** 下，这一直觉会频繁翻车。我们在 Wave 87–105 通过实测建立了功耗一阶模型：

$$
C = P_{\text{cap}} - P_{\text{idle}}, \qquad E_{\text{dyn}} = \int \bigl(P_{\text{pkg}}(t) - P_{\text{idle}}(T)\bigr)\,\mathrm{d}t, \qquad T \approx \max\!\left(T_{\text{exec}}, \frac{E_{\text{dyn}}}{C}\right)
$$

- **实测参数**：空闲功率 $P_{\text{idle}} \approx 192.8\text{–}207.1\text{ W}$（热态升高），真正可用的动态功耗预算仅 $C \approx 543\text{–}557\text{ W}$。
- **关键推论 1——“省瓦数 = 换频率”**：当整卡顶死 750 W 时，墙上功率读数不会变，但任何减少多余 UB 逻辑访问、无效搬运、冗余向量指令或高翻转率数据通路的改动，都会直接降低每层动态能量 $E_{\text{dyn}}$，触发 DVFS 抬升 AIC/AIV 频率从而缩短墙时！反过来，强行让 AIV 满载或增加冗余预取（如 `#107 FP16-QK` 增加 `+14..+45 W`、`#139E-P1024` 增加 `+13.9 W`）虽然指令级看起来“更紧凑”，却会把整卡频率压垮，导致端到端反而变慢！
- **关键推论 2——双 Die 强耦合与热漂移**：两颗 Die 共享整包功率上限与散热器，且 TP=2 每层存在同步点，整轮墙时被**慢 Rank** 锁死（实测 L2 偏移失配时 R0 `61.19 ms` vs R1 `43.98 ms`，快 Rank 提速毫无意义）；连续 26 轮压测会出现 **`+351 ms` 单调热漂移**，因此**所有微基准与校准都必须做热态预烧（Pre-burn）+ 零间隔 ABBA/BAAB 交替对照 + 以慢 Rank `max(t0, t1)` 为唯一判据**。
- **关键推论 3——SKU 跨档红利衰减真相**：早期 `v18_champ` 在 24-AIC/CANN 9.3 评测机上比本地 20-AIC 快了 `-1.064 s`，而 98% 自研 `.so` 化的 `v28_champ` 仅快了 `-59 ms`（`23.0943 -> 23.0349 s`）。核心原因在于：`v28` 的自研 FA（占 70% 时间）已在 20-AIC 下吃满 750 W TDP，按 $T = E_{\text{dyn}} / 750\text{ W}$，核心数从 20 增至 24 后总 FLOPs 不变且频率被 TDP 压平，同时 FA Workspace 从 `90 MiB` 涨至 `108 MiB` 挤占 L2；而早期 `v18` 包含大量原生 PyTorch/CANN 算子，吃到了 CANN 9.3.0 的算子库升级红利。

> [!IMPORTANT]
> **非功耗墙区域的“免费黄金时间”**：正因为 DiT 内部已被 750 W 锁死，**所有发生在非 750 W 饱和区的开销（CPU RoPE 构造、步间 Patchify/Unpatchify、事件池排空、`av.open` 帧数统计、D2H/MP4 编码、TaskQueue 下发开销）每砍掉 1 ms 就是 100% 净赚 1 ms**！后期 `#148`（`-25~32 ms`）、`#152`（`-70~85 ms`）、`stsz`（`-280 ms`）、`TASK_QUEUE_ENABLE=2`（`-38~63 ms`）全部验证了这一规律。

---

### 2.2 稠密精确 FlashAttention（`v134_fa_release.so`，占 74% FLOPs）

官方 `aclnnLaserAttention` 在 `Ascend910_9362` 上被锁死在 `51.4 ms/层`（`79.7%` 峰值），根因包括：FP32 Cube `diag_matmul` 做在线缩放（比 BF16 慢 4×）、每 4096 token 触发 6 次全流水排空（`EVENT_ID7`）、高达 `353 MiB` 的 GM 工作区（远超 `168 MiB` L2）以及 `rowPerTime=4` 的向量瓶颈。

我们通过自研 Ascend C 发布库 **`v134_fa_release.so`（`d134_ctrl_d8_el1_bt3`）** 将单层压至 **`~41.8–43.5 ms/层`**，核心技术点：

1. **片上存储字节级极限排布（`2Q` 共享 `K/V` + `L0A` 常驻 `Q`）**：
   - 采用 `Br = 256`（`T12_HEIGHT=2`，每次 2 个 `128×128` Q 块共享一次 L1/L0B 的 `K/V` 装载，`V15_K256=1, V15_PV256=1`），搭配 `V15_KEEP_Q=1` + `V15_L0Q=1` 将 Q 常驻 `64 KiB L0A`，把 `Q L1→L0A` 流量从 `~39 GB` 压到仅 `1.315 GB`！
   - `512 KiB L1` 精确切分为：`P ping/pong` `256 KiB` + `K/V 共用双缓冲` `128 KiB` + `常驻 Q0/Q1` `64 KiB` + `K0 独立预取槽` `64 KiB`（正好满打满算 `512 KiB`，这也是为何尝试 `3Q/4Q` 需 `672/832 KiB` L1 而必然爆栈）。
   - `192 KiB UB` 精确分区，将跨段 `O_acc`（`carry0/carry1` 各 `64×128` FP32）常驻 UB，GM 仅传递当前段部分积 `dO`，大幅削减 HBM 写回。
2. **AIC ↔ AIV 硬件异步流水（`FFTS+ mode 2` 无锁票据）**：
   - `SCORE 0/1` 与 `PARTIAL 4/5` 由 AIC `PIPE_FIX` 广播，`PROB 2/3` 由双 AIV `PIPE_MTE3` 汇合；配合 `V49_P_QUARTERS=4` + `V49_SAFE_PROB_LOCKSTEP=1` + `V131_EARLY_L1_REL=1` + `F1_SKIP_PV_EVENT7=1`，实现 AIC 消费 `r-2` 轮 `P` 并发布 `dO` 的同时并行发射本轮 `S`，彻底消灭软件自旋轮询。
3. **AIV 向量双树与零开销跳过机制**：
   - `V73_DUAL_TREE=2` 将上一组 `P` 的 `vadd` 归约树与本组 `S` 的 `vmax` 归约树交错发射，共享 V 管线屏障；
   - `T9_SKIPO=1` 利用 64 位位掩码（`0x7fff7fff7fff7fffULL` 忽略 `-0.0`）压缩行最大值差值，对未更新最大值的 8 行组直接跳过 `alpha` 缩放；
   - `V50_SKIP_DEAD_K=2` 跳过纯 padding K/V 块的无效 MAD 计算；`V90_SHORT_DB_DUAL=1` + `V78_FA_CTRL51=1` 优化短段与入口布局控制位；`V130_GATHER_SREC=1` 收拢统计写回。
4. **数学等价二次幂重参数化 + `BT3` 硬件偏置补偿（合规精度与硬件位宽协同）**：
   - 保持 Q、K、O 严格 BF16，`1/sqrt(128)` 预折入 Q/K 缩放使核心 `score_scale=1.0` 跳过逐元素乘；
   - 针对 910C 硬件 `Mmad` FP16 V 通路，采用数学等价二次幂缩放与 `BT3` 偏置补偿（`input_scale=4.0, q_shift=3.0, k_shift=3.0, v_shift=5.25, beta_const=48.0, V121_V_POW2=1.0`），穷举全部 `65,536` 个 BF16 位型验证：**在两种仿射均生成有限 FP16 中间值的全部 `36,864` 个位型上 0 误差，且额外保护 `256` 个极端大值位型不发生 FP16 溢出**；长序列 `S=49408` 启动探针 `cos_fp32 = 0.999380`、`poison_diff = 0.0`。
5. **双 SKU 原生分发（`V132_DUAL_KERNEL_DISPATCH=1`）**：
   - 同一 `.so` 内置 `20-AIC native`（`78 waves`, `90 MiB WS`）与 `24-AIC static-p20`（`65 waves`, `108 MiB WS`）双启动路径，运行时根据硬件真实核数自动路由，零重新编译且杜绝硬编码核数。

---

### 2.3 L2 Cache 物理地址着色与 SafeSlot v8（`src/v142_l2_safeslot.py`）

昇腾 910C 的 L2 Cache（`168 MiB` on `9362` / `192 MiB` on `9382/9391`）对大张量物理基址的组相联（Set-Associative）冲突极度敏感。我们在 Wave 87 实测：**完全相同的内核二进制、完全相同的输入数据，仅改变 `K/V/WS` 的物理地址偏移，单 Die 延迟就能从 `43.98 ms` 恶化到 `61.19 ms`（+39%！）**。

**SafeSlot v8 工程范式**（双 Rank 总计仅耗 `~16.7 s` 启动标定，收益稳定且 0 位差）：
1. **选择性绕过 L2（UC 策略）**：令低复用张量 `Q` 与最终输出 `O` 走 Uncached（`eff_q_uc=1, eff_o_uc=1`），将宝贵的 L2 容量 100% 留给高复用 `K/V` 与 `80–108 MiB` `S/P` 工作区；
2. **热态预烧（`preburn_reps=28`, `~1.2 s`）**：先打热至 750 W 稳态再测候选，消除冷启高频假信号；
3. **通用 Prompt-Agnostic 5-Shape 网格**：严格对 `range(49152, 50177, 256)`（5 个等距通用序列长度，零用例特判）分别搜索 `(km_mb, vm_mb, wm_mb, ws_policy, k_sub_frac8, v_sub_frac8)`；
4. **联合最慢 Rank 目标函数**：双 Rank 同步执行后对 `median(max(t0, t1))` 寻优，防止单卡最优却拖慢整卡；
5. **持久化 `arena_beta` 闭环**：早期 v7c 仅固定 `K/V/WS` 却漏掉了 `beta_fa`（`1.625 MiB` FP32），导致实跑时 `beta_fa` 物理地址漂移破坏已标定的 L2 相位；v8 将 `arena_beta` 纳入持久化 Arena，彻底对齐标定与实跑物理内存拓扑。

---

### 2.4 QKV、Dense、RoPE 与步间零气泡（`#124` / `#86` / `#148` / `#152`）

- **`#124 QKV Apex` (`v124_qkv_bt_apex.so`, `ctrl_k256_c1_bs`)**：将 QKV 投影（`FRACTAL_NZ` 权重）、FP32 QK-Norm、Half-RoPE、BT3 偏置缩放与跨 Die P2P 准备合为高密度流水，消除 `BetaCopy` 与 `BetaZero` 冗余写零；
- **`#86 Dense Full-Res-A` (`v86_dense_full_res_a.so`) + `#45 Balanced M-tail`**：将 `OutProj + PostNorm1 + Residual` 与 `SharedDown + PostNorm2` 融合为原生 C++ 核，并按 16 行量子平衡 M 维尾块，彻底消除 Triton/PyTorch 碎片核；
- **`#148 DirectHalfRoPE` (`src/v148_direct_half_rope.py`)**：原生实现先构造 `[S, 3]` int64 坐标、做 3 轴 complex64 gather（`25.2 MB`）、再拼全宽 `[1,1,S_fa,128]` H2D（`25.3 MB/rank`）。`#148` 直接将 1D 轴表按 `(32, 48, 48)` 广播写入单个连续 `[2, S_fa, 64]` BF16 缓冲（`12.65 MB`）做**单次异步 H2D**，全布局 `raw-int16 == 0` 逐位一致，纯非功耗墙净省 **`~25–32 ms`**；
- **`#152 OuterDiT-ZeroBubble` (`src/v152_outer_dit_zerobubble.py`)**：
  1. **延迟排空**：去掉 8 步循环内 7/8 次 `LayerEventPool.drain_all()` 主机-设备强制同步，384 层连续流水直到最后统一回收；
  2. **步间本地 Patch 序驻留**：在整个 8 步去噪过程中让 `latents` 保持在各 Rank 本地 Patch 切片 `[n_vid_loc, patch_dim]`（FP32 + 乒乓 BF16），一举砍掉 **7/8 次 `all_gather_into_tensor` 集合通信**、**7/8 次 3.1M 元素 8D unpatchify/patchify 转置**，并将 `v_pred` 读取 + FP32 DMD 更新 + 下一步 BF16 写入融合为单趟连续 1D Triton 核，仅在末步结束后做一次 `all_gather` 进入 VAE；同时在 Rank 1 跳过被 `[:n_video]` 丢弃的 `854–1,245` 行文本/pad `norm_out + proj_out` 死计算。

---

### 2.5 Super-Bridge CATLASS MoE 栈（`#134-MoE`，占 13.8% FLOPs）

LingBot-Video 每层 64 专家 Top-8 路由，在 EP=2 下存在严峻的“路由开销 + 466 GB `gate_up` 显存墙 + 跨卡 P2P 气泡 + 小 M 尾波”四重难题。最终落地的 5 核协同架构：

1. **严格 FP32 Router（`v88_fp32_router_v3.so`）**：显式锁定 `allow_hf32=False` 保障 13 敏感模块合规，开启 `lazy_merge` 延迟归约；
2. **极速索引重排（`v114_ultra_index_route.so`, `3k_packed`）**：3 核打包完成 Top-8 令牌分桶、前缀和与元数据生成；
3. **L2 Ring 融合 GMM1+SwiGLU（`v109a_gmm1_bf16ring.so`, `bf16ring_g4_idxp`）**：借 CATLASS 模板将 `W13` 按无损 `FRACTAL_NZ` 交错排布，通过片上 L2 Ring 直接对接 SwiGLU 激活，**彻底省掉每层 `1.214 GB`（整视频 `466 GB`）的 `gate_up` HBM 往返**；
4. **跨源波对齐 Palindrome GMM2 + RPP `stream2`（`v115_gmm2_merged_prefix.so`）**：
   - 将本地/远端专家按 `3launch`（`rb=0.72, ra=0.625`）切分，利用 `V115B_WAVE_ALIGN=1` 使 `(sum_b_tiles + target_pref_t_a) % aic_cores == 0`，**同时在 20-AIC 和 24-AIC 上 0 位差消除 Cube 尾波**；
   - 通过 `V115B_READY_PREFIX_POST2=1` + `RPP stream2`，切出 `cut = 15,360` 行前缀（占 62.4%），让主干流的 `#86 ShDn+Post2(0..cut)` 与次流的 `G8(A1)` 及回传通信并行重叠；
5. **高吞吐 Gather8 流水（`v47_ep_gather8_ultra_pipe.so`, `w4_b3_pipe`）**：配合双流交错完成 Top-8 加权归约。

> [!WARNING]
> **昇腾 UC 内存一致性铁律**：同一块物理显存缓冲在相邻算子间**绝对不可混用 UC（Uncached）与 L2-Cached 访存模式**，否则轻则 L2 刷回抵消收益，重则读到脏缓存！我们在 `v115b` 中强制 `dn_a` 与 `dn_b` 在全生命周期保持单一缓存域一致（且实测 `V115B_UC_DN_A=0` 反慢 `+52.2 ms`，故保持全 UC 一致）。

---

### 2.6 Wan 3D VAE 全栈优化与“零灰区全宽 `mid_block`”突破

1. **原生 `NDC1HWC0 / FRACTAL_Z_3D` 算子族**：彻底告别 5D `NCDHW` 反复 `.contiguous()` 与 `aclnnConv3d` 布局转换，用 `#51A`（基础算子）、`#84`（`C96/C192/C384` 三联 Conv3D 融合因果 Cache 双写）、`#87`（`up1` 2× 上采样融合）、`#75-R5`（`up2` L1P 帧直连融合）和 `#51E`（`conv_out -> RGB uint8` 直出）全链路驻留 `NDC1HWC0` 硬件原生格式；
2. **`1,10,10,10` 零重编时序分块调度**：121 帧视频对应 31 帧潜变量，首帧 `T=1` 独立走因果冷启，后续严格拆为 `10, 10, 10` 三个等长块，**消除尾块异形触发算子重编译或尾波**；
3. **合规与画质终极破局：`ENABLE_VAE_FULL_MIDBLOCK=1`（Wave 158–159）**：
   - **历史痛点**：早期为实现 2-Die 宽向切分，在进入 `mid_block` 前就切半并加静态 `VAE_HALO=4`。但这截断了 `mid_block` 的全局 2D 自注意力，导致真实权重下与官方 1-Die BF16 VAE 对拍时，中心接缝带（`x=400..432`）`PSNR` 跌至 **`45.11 dB`（最大像素差 `28/255`）**，构成最后一块合规复核灰区。
   - **精确方案**：`post_quant_conv -> conv_in -> mid_block` 仅占 VAE 总算力 `2.03%`。双 Die 先在**完整宽度 `W=104`** 上执行 100% 精确全局 2D 自注意力，进入上采样阶段后再按 3×3 空间卷积精确感受野锥逐级无损裁剪（`104 -> 68 -> 120 -> 224 -> 212 -> 424 -> 416`，`WanRMS_norm` 经核验仅沿通道维归约、零空间耦合）。
   - **实测效果**：全局 PSNR 从 `48.07 dB` 升至 **`55.60 dB`**（`99.22%` 像素差 `<=1/255`），中心接缝带 PSNR 从 `45.11 dB` 飙升 **`+10.96 dB` 至 `56.07 dB`（最大差 `28 -> 4`，肉眼零接缝）**；穷举 `4,066` 组 `(偶数宽 32..4096 × 双 Rank)` 边界全过；因与异步 D2H/MP4 编码流水重叠，30B 端到端仅增 `+81.6 ms`，且 3×5 结束后显存采样值反降 **`-1.32 GiB`**！
4. **CPU 侧 D2H / 色彩转换 / MP4 零气泡流水（Weapon `#29 R4`）**：
   - 持久化每槽 `(ready_event, done_event)` 事件池（`V29SlotEventPool`），**根治连续推理 100+ 视频动态创建 `torch.npu.Event()` 导致的 CANN Event ID 耗尽泄漏**；
   - 严格遵循**主线程非阻塞 D2H 轮询** + `BorrowFrame` 零拷贝帧借用 + 2 线程 `libswscale` (`MT-SWS`) + 4 线程 `libx264`，与 NPU 侧下一分块 VAE 解码并行。

---

## 3. 生态适配篇：CANN、vLLM-Omni 与跨环境 ABI 血泪避雷

> [!CAUTION]
> **血泪经验总纲**：在昇腾真实竞赛与生产交付中，**80% 的线上 0 分与崩溃不是算子写错了，而是跨容器 ABI、框架隐藏契约、`/dev/shm` 限额、环境变量静默覆盖、并发显存争抢导致的**。以下每一条都曾让我们付出过真实 0 分或数小时排雷的代价！

### 3.1 跨 Linux 发行版 ABI 灾难（`v25_champ_r2` 线上静默回退复盘）

- **事故现场**：本地 CANNLab 容器是 **Ubuntu 24.04（`GLIBC 2.39`, GCC 13）**，而官方线上评测镜像 `quay.io/ascend/vllm-omni:v0.34.0-a3` 是 **Ubuntu 22.04（`GLIBC 2.35`）**（部分宿主环境甚至为 openEuler `GLIBC 2.34`）。GCC 13 在默认编译 C++ 时，会将标准 `strtol` 等调用静默重写为 **`__isoc23_strtol@GLIBC_2.38`**，并引入 `GLIBCXX_3.4.32` 与宿主机绝对路径 `RPATH`。
- **最可怕的后果——静默回退**：由于加载器带有 fallback 兜底，线上 `dlopen` 失败时服务不崩，而是悄悄回退到慢速路径——`v25_champ_r2` 有 **`25/39` 个 `.so` 线上未生效**，本地 `23.64 s` 线上竟退化到 `26.54 s`（`84.356 分`）！
- **根治方案（三道二进制硬门禁）**：
  1. **静态 ELF64 门禁（`audit_elf_glibc_gate.py`）**：纯 Python 解析 `.dynamic` / `.gnu.version_r` / `.dynsym`，强制 `29/29 .so` 满足 `EM_AARCH64`、`ET_DYN`、`GLIBC <= 2.34`、`GLIBCXX <= 3.4.29`、`CXXABI <= 1.3.13`、`GCC <= 12.0.0`、`ZERO_RPATH/RUNPATH`、`ZERO_IOS_BASE_RELOC`；
  2. **离线急绑定加载门禁**：执行 `env -u LD_PRELOAD LD_BIND_NOW=1` 逐个 `dlopen` 所有 `.so`（缺任何未定义符号当场暴露，防止惰性解析把崩溃藏到第 40 层推理时！）；
  3. **活体内存映射核验**：启动服务后直接扫描 `/proc/<worker_pid>/maps`，硬断言 **`29/29` 个生产 `.so` 真加载且 `tmp_so == 0`**。

### 3.2 `vLLM-Omni v0.34.0-a3` 生产级无侵入适配（`omni_patch/sitecustomize.py`）

官方评测器 `capture_runtime.py` 强制校验 `:8099` 进程的祖先链必须是真正的 `vllm serve ... --omni --model-class-name LingBotVideoPipeline`，且严禁魔改容器镜像本身。我们通过 `PYTHONPATH="${SCRIPT_DIR}/omni_patch:${SCRIPT_DIR}"` 注入轻量 `sitecustomize.py`，总结出 **6 条可直接复用的 vLLM-Omni 适配黄金模式**：

| 适配难题 | 隐藏深坑 / 失败现象 | 我们的根治工程方案 |
| :--- | :--- | :--- |
| **1. `spawn` 多进程 Hook 与 Pickle 崩溃** | 直接替换 `WorkerProc.worker_main` 会导致 `multiprocessing spawn` 按 qualname pickle 失败；CLI 解析阶段 import `torch` 拖慢启动并污染设备上下文 | 链式执行容器原 `sitecustomize`；用 `sys.meta_path` Finder/Loader 按需拦截模块；只包裹 **`WorkerProc.__init__`** 与 **`recv_message`**（100% pickle-safe），并捕获子进程异常与退出信号写入独立 trace 文件，告别盲猜 `EOFError` |
| **2. 64 MiB `/dev/shm` SIGBUS (-7) 爆死** | vLLM `0.34.0` 将 `MessageQueue` 默认值涨至 `24 MiB × 10 = 240 MiB/队列`（TP=2 三队列需 `720 MiB`）；若返回 `uint8 ndarray`（`145 MiB`）在默认 64 MiB 容器当场 `SIGBUS`！ | 探测 `/dev/shm < 1 GiB` 时自动启用**非对称角色预算**：`broadcast` `2×2 MiB`、`result_r1` `2×2 MiB`、`result_r0` `2×16 MiB`（总计 `40 MiB`，留 `24 MiB` 余量）；同时 Rank 0 **直返预编码 MP4 bytes**（`~2–6 MiB`），100% 走 SHM 零 ZMQ 溢出卡顿 |
| **3. `GET /health` 空体 & FastAPI 0.135+ 失效** | 上游 vLLM `/health` 返回 HTTP 200 空字节，不满足评测契约要求的 `{"status":"healthy","model":"..."}`；FastAPI 0.135+ 改 `route.endpoint` 无效且 `build_app` 会缓存 `middleware_stack` | 注入**纯 ASGI `_LingBotHealthJSONMiddleware`**（非 `/health` 零开销直通、非 200 状态码原样透传）；在 `build_app` / `build_openai_app` 返回后**先置 `app.middleware_stack = None` 再 `add_middleware`** |
| **4. Kunpeng CPU `280 ms` MP4 尾延迟黑洞** | 服务端已预编码 MP4 bytes，`serving_video.count_mp4_frames` 却在事件循环里再调用 PyAV `av.open()` 解封装数帧，白白吃掉 **`~280 ms/请求`**！ | 用纯 Python `struct` 实现**严格 O(1) ISO-BMFF `moov/trak[vide]/mdia/minf/stbl/stsz` 解析器**，耗时从 `280 ms` 压至 **`0.05 ms`**（遇分片 `moof`/`mvex` 或异常格式自动安全回退上游 `count_mp4_frames`） |
| **5. 并发 `EVAL_CARD=1` VBench OOM + 后台线程崩溃** | 线上评测在服务**存活期间**直接在 `Die 1 (npu:1)` 拉起 VBench（约需 `14 GiB` HBM）；若开后台守护线程调 `torch.npu.empty_cache()`，在 CANN/HCCL 下会触发跨线程崩溃！ | 钩住 `WorkerProc.recv_message`，在请求结束后标记 `_idle_cache_pending=True`，调用 `self.mq.dequeue(timeout=5.0, indefinite=True)`——**仅当真正空闲满 `5.0 s` 触发 `TimeoutError` 时，在 `WorkerProc` 主线程自身安全释放缓存！** `3×5` 连发期间 0 次误触发，空闲后双 Die 释放出 `20.24 / 28.33 GiB` 空闲 HBM，55 视频活体并发 VBench 零 OOM |
| **6. CLI 参数跨版本漂移** | 不同小版本 `vllm_omni` 对 `--init-timeout` / `--stage-init-timeout` 支持不一致，硬传即报未知参数直接退出 | `start.sh` 启动前内联检查 `vllm_omni/entrypoints/cli/serve.py` 源码，仅在支持时动态追加超时参数（`1800s`），并自动检测 `vllm` / `vllm_omni` 是否已在激活 venv 中，避免覆盖 venv |

### 3.3 CANN 环境变量、OPP 与容器预设隐蔽暗坑

1. **环境变量软默认被容器预设吃掉（`TASK_QUEUE_ENABLE` 真实踩坑）**：
   - 官方镜像预先设置了 `TASK_QUEUE_ENABLE=1`。我们在 `v28` 的 `start.sh` 写了 `export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-2}"`，结果容器预设把 `=2` 静默覆盖回 `=1`，线上白白暗亏 **`38–63 ms` 延迟 + `+4 s` 启动耗时**！
   - **铁律**：凡经过实测锁定的核心运行时变量（`TASK_QUEUE_ENABLE="2"`, `V121_V_POW2="1.0"`, `ENABLE_VAE_FULL_MIDBLOCK="1"`），**一律硬赋值，绝不用 `:-` 软默认**，且在本地门禁中主动注入 `TASK_QUEUE_ENABLE=1` 模拟官方容器以验证强覆盖生效！
2. **`ASCEND_CUSTOM_OPP_PATH` 污染导致 `EZ1009`**：
   - 某些镜像环境会残留 `eagle` 自定义 OPP 路径，直接导致融合注意力算子报 `EZ1009`。`start.sh` 必须在 Python/ACL 初始化之前，用 `grep -Ev 'eagle'` 清洗残留路径，并动态探测 `mindiesd/ops/vendors/{customize_transformer,aie_ascendc,customize}` 前置注册。
3. **动态 SKU 探测 + 双 Rank 共识（`TP2_CONSENSUS`）**：
   - 切忌写死 20 核或 24 核！我们在引擎初始化最早期通过三层探测识别真实 AIC/AIV 核数并统一广播至全部 18 个 `*_AIC_CORES` 环境变量；所有关键算子探测（如 FA 长序列探针、QKV 冒烟、VAE6 预热）必须经过 `_sync_bool_and` 双 Rank `all_reduce` 一致性共识——**任何一颗 Die 探针失败，双 Die 同步安全回退，绝不出现 Rank 0 走新核、Rank 1 走旧核的 HCCL 永久挂死！**
4. **CPU 线程过载与亲和性**：
   - 线上评测机仅分配 **8 核 CPU 配额**。必须锁定 `OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`、`TOKENIZERS_PARALLELISM=false`、`CPU_AFFINITY_CONF=2`（实测 `=1` 比 `=2` 慢 `+35..+38 ms`），且在本地门禁强制套用 `taskset -c 0-7` 暴露真实 CPU 争抢。

---

## 4. 实硅证伪库：14 项反直觉负向结论（省下数百小时）

在 159 轮实验中，我们严格践行**“假说必须过 ABBA 实硅淘汰门禁，证伪即止损”**。下面这些看似“理应更快”却被实硅打脸的方向，是最宝贵的避坑资产：

| # | 被证伪/淘汰方向 | 理论直觉（为什么当初觉得会快） | 实硅/数学证伪证据 | 根因与教训 |
| :-: | :--- | :--- | :--- | :--- |
| 1 | **`#107 FP16-QK` FA** | QK 用 FP16 可能省功耗或提速 | 功耗暴涨 **`+14..+45 W`**，且打坏 VBench `"a white clock"` | 破坏 Q/K 动态范围且增加转换/翻转功耗，得不偿失 |
| 2 | **`#139E-P1024` 更大分块** | 增大块长降低分段开销 | 实测额外增加 **`+13.9 W`** 功耗，750 W 墙下反慢 | 750 W 墙下只看“瓦数/工作量”，不看单指令数 |
| 3 | **FA `3Q/4Q` (`H3/H4`)** | 更多 Q 行共享 K/V 降流量 | `H3` 需 `608–672 KiB` L1（超 `512 KiB`）、`226 KiB` UB（超 `192 KiB`），旧 `H4` 半 D 显著回退 | 片上硬件容量硬约束，且 K/V 流量在 1 pJ/B 下仅值 `~27 ms` |
| 4 | **`#144-G8B0-Paced` / `#143 Mode A`** | 调整 MoE 通信/计算节拍 | 分别实测回退 **`+40.2 ms`**、**`+53.3 ms`** | 打破原有流重叠相位，增加跨流同步气泡 |
| 5 | **`V115B_UC_DN_A=0`** | 让 `dn_a` 走 L2 缓存提高命中 | 实测回退 **`+52.2 ms`** | 占用宝贵 L2 容量挤出热工作集，大矩阵写回更宜 UC |
| 6 | **`#154 Early-P2P` / `#155` / `#156/#157` / `#158`** | 提前发 P2P 或细化流切分 | 实测全部回退 **`+13.7` ~ `+76.5 ms`** | 切太碎反而增大 ACL/HCCL 启动与调度开销 |
| 7 | **`CPU_AFFINITY_CONF=1`** | 细粒度绑核减少迁移 | 实测比 `=2` 慢 **`+35..+38 ms`** | 与 vLLM-Omni 多进程/多线程编码池产生绑核冲突 |
| 8 | **硬件 DVPP / VENC H.264 编码** | 把 MP4 编码卸到硬件 VENC | 华为 CANN 硬件矩阵明确标注 **910B/910C 不支持 VENC（×）** | 先查硬件规格书！且 CPU 异步 `libx264` 已被完全隐藏 |
| 9 | **BF16 Polyphase `2×2` Conv2d** | 合并上采样与卷积省算力 | CPU FP64 精确，但 **BF16 32 层级联 PSNR 暴跌至 `44.17 dB`** | 7-bit 尾数下重排权重加和会放大舍入误差，BF16 严禁启用 |
| 10 | **BF16 `conv2d_3tap` 拆解** | 拆时间维调 `aclnnConv2d` | BF16 下 32 层级联仅 **`47.11 dB`**（仅 FP32 `127.4 dB` 可用） | 所有数学等价变换在 BF16 下必须跑 32 层级联精度回归！ |
| 11 | **自研 SIO/IPC 替代 HCCL** | 绕过 HCCL 减少通信延迟 | 收益极微却引入 `aclrtIpcMem` 跨进程内存安全与合规风险 | 最终彻底删除全部 3 个 SIO 包装及 `11.6 KB` 引导代码，回归纯 HCCL |
| 12 | **`q_hwt_only` 全局 Q 排序** | 改善数据局部性降功耗 | 逆排后仍有 **`3.21%`** 元素位差 | 改变了跨 wave 在线 Softmax 分段次序，破坏数值保位性 |
| 13 | **EP=2 离线 Trace 专家重排** | 均衡双 Die 专家负载 | 实测 `Bias-Snake` 跨 48 层已在 `98.69%–101.61%`（偏差 `<1.5%`），理论上限 `<45 ms` | 优化前先量化理论天花板，低上限方向果断放弃 |
| 14 | **`catlass_cppgen` / `PTO-ISA` FA** | 高层 DSL 快速写算子 | `catlass_cppgen` GroupedMatmul `is_support_evg=False`；`PTO-ISA` 受限于 `TSTORE` 仅 `120–173 TFLOPS` | 910C 极限算子必须下沉至 C++ `dav-c220` / Ascend C 模板层 |

---

## 5. 工程治理篇：零分根治、合规红线与 12-Gate 交付体系

### 5.1 为什么“不零分”和“过复核”需要靠工程制度而不是靠祈祷？

赛程中期我们经历过 `v21` 0 分与 `v25` 隐形回退，随后建立了一套**全自动、不可绕过**的交付工程铁律，使最终 `v28 / v29 / v30` 彻底告别 0 分与合规隐患：

1. **P0-3 冻结铁律（Gate 后零代码修改）**：
   - 一旦代码包通过 1:1 裸 `start.sh` 端到端门禁，**所有 `src/`、`omni_patch/`、`start.sh`、`inference.py`、`.so` 立即打 tar 封存，后续任何改动（哪怕加一行日志或改一个空格）一律禁止**；
   - 审计发现的文档表述、CSV 精度注记、PNG 标题问题，仅在封存代码包之外的文档层修正，并强制校验 `29/29 .so` 的 SHA-256 与门禁日志逐字节一致。
2. **一发一独立私有仓（零污染防呆）**：
   - 绝不在已提交排队或已出分的仓库上继续 `git push` 或 `push -f`（曾导致队列中版本被覆盖/失败）；
   - 每次提交新建独立私有仓库（`v27 -> v29 -> v30`），推送前用未鉴权 `GET .../info/refs` 验证返回 **HTTP `401`** 确认为真私有，再做**单次原子 `git push origin main`** 并 `ls-remote` 校验远端 SHA 精确一致。
3. **1:1 苛刻本地门禁（比官方更严！）**：
   - 环境模拟：`taskset -c 0-7`（限 8 核）+ 容器预注入 `TASK_QUEUE_ENABLE=1` + 零额外环境变量裸跑 `bash start.sh`；
   - 启动断言：双 Rank `V28_WEAPON_AUDIT ok=True`、`TP2_CONSENSUS resolved=PASS`、`V142_SAFESLOT_V8 OK`、`/proc/<pid>/maps` `29/29` 真加载；
   - 性能与防缓存：`1 warmup + ABC×5 + A->B->C->A repeat` 共 17 条视频 100% 确定性 SHA-256 精确一致；
   - 并发压力与耐力：先测 `IDLE_S=5.0` 在 `3×5` 期间 0 误触发、停顿后双 Rank 主线程释放出 `>20 / >28 GiB` 空闲显存；再连续生成 **55 条完整 5-seed 官方 VBench 视频（累计 72 条，监测进程 RSS 峰值 `12.78 GiB << 32 GiB`）**；服务端**全程不关停**，在 `EVAL_CARD=1` 并发跑完 **16/16 维全量 55 视频 VBench**；最后再补跑第 73 条 `example_1` 核验服务存活与 SHA-256 不变！
4. **双目录镜像 + 12-Gate 自动化签收 + 双独立交叉审计**：
   - 仓库根目录与 `LingBot-Video/` 子目录保持严格镜像，两者均须独立通过 `run_final_v29_signoff.py` 12 道门禁（含官方 `validate_submission.py 20/20`、ELF `GLIBC<=2.34`、`audit_submission_20of20.py`、29 `.so` SHA 一致、`results.csv`/`metrics.csv`/JSON/Trace 四方数值对账、LF 行尾、`+x` 权限、零 `__pycache__`/临时文件/密钥、零 SIO 符号）；
   - 发版前强制执行**两路独立背靠背审计**：一路独立脚本逐字节 Diff 与 12-Gate 复核，另一路调用独立推理模型（Codex `gpt-6.3-astra` `high`）专审代码 Diff、集合通信锁步、边界分辨率穷举（如 4,066 组 VAE 宽度验证）与文档严谨性。

---

## 6. 可复用速查清单：下一代昇腾大模型项目开工即用

### 6.1 算子立项 5 步“快速判死刑”法则
1. **先算理论天花板**：精确统计各模块 Cube FLOPs 与当前端到端占比，上限 `< 50 ms` 的大改动果断放低优先级；
2. **先算 750 W 瓦数账**：在满载区，算清要省 `Δt` 必须砍掉多少焦耳动态能耗 $\Delta E_{\text{dyn}} = C \cdot \Delta t$，无明显降访存/降指令/降翻转机制的改动别赌；
3. **先过 CPU 数学与级联精度门禁**：纯 BF16 场景务必做多层（如 32 层）级联精度回归，单层好看但级联掉到 `< 50 dB` 的立刻枪毙；
4. **零间隔热态 ABBA + 慢 Rank 判据**：一切微基准必须先热烧至稳态、双 Die 同步并发、gap=0、看 `max(t0, t1)`，绝不拿冷态单卡数据做决策；
5. **盯紧非功耗墙“免费时间”**：CPU 预处理、IPC/SHM 序列化、后处理编解码、Event 排空、环境变量下发——这些每优化 1 ms 都是 100% 净收益。

### 6.2 昇腾推理服务上线前 12-Gate 必查清单
- [ ] **ELF ABI**：全部自研 `.so` 满足目标容器 `GLIBC`/`GLIBCXX`/`CXXABI` 上限、`ZERO_RPATH`、无跨系统高版本符号；
- [ ] **急绑定与活体映射**：`env -u LD_PRELOAD LD_BIND_NOW=1` 逐库加载通过，活体 `/proc/<pid>/maps` 100% 命中零静默回退；
- [ ] **动态 SKU 核数**：严禁硬编码 `20/24 AIC` 或 `40/48 AIV`，支持运行时探测 + 多卡共识回退；
- [ ] **硬覆盖关键环境变量**：对 `TASK_QUEUE_ENABLE` 等易被镜像预设覆盖的变量使用硬赋值，不依赖 `:-`；
- [ ] **OPP 路径清洗**：剔除冲突自定义 OPP（如 `eagle`），在 `torch_npu` 初始化前注册所需 vendor OPP；
- [ ] **64 MiB `/dev/shm` 防爆**：多卡 `MessageQueue` 按角色非对称配额，大媒体走预编码 bytes 杜绝 `SIGBUS`；
- [ ] **主线程空闲释显存**：绝不开后台线程调 `torch.npu.empty_cache()`，利用主线程 `dequeue(timeout)` 安全释放，兼顾连发零抖动与同卡并发评测不 OOM；
- [ ] **Event 池化防泄漏**：持久化复用 `torch.npu.Event()`，通过 70+ 次连续推理耐力测试与 RSS 监控；
- [ ] **HTTP 契约与纯 ASGI**：用纯 ASGI 中间件兜底 `/health` JSON 契约，避免框架版本升级导致路由补丁失效；
- [ ] **L2 相位标定闭环**：热态预烧 + 通用多形状网格 + 持久化所有参与算子张量（含 `beta` 辅助缓冲）；
- [ ] **合规零灰区**：确认权重、敏感 FP32 模块（`allow_hf32=False`）、全宽注意力、零跨请求缓存、零私有 IPC 符号；
- [ ] **封版零改动 + 独立原子发布**：通过 1:1 裸 `start.sh` 门禁后封存代码，独立私有仓单次原子推送并核验远端 SHA 与平台回执。

---

### 附：仓库核心源码与工具索引

- 启动入口与框架无侵入补丁：[start.sh](../start.sh) · [omni_patch/sitecustomize.py](../omni_patch/sitecustomize.py) · [src/vllm_omni_lingbot_plugin.py](../src/vllm_omni_lingbot_plugin.py)
- 关键算子 C++/Ascend C 源码与构建：[kernels/README.md](../kernels/README.md) · [kernels/build_all_kernels.py](../kernels/build_all_kernels.py) · [kernels/flash_attention/v134_fa_apex8/](../kernels/flash_attention/v134_fa_apex8/)
- 核心运行时组件：[src/native/v134_fa_release_manifest.json](../src/native/v134_fa_release_manifest.json) · [src/v142_l2_safeslot.py](../src/v142_l2_safeslot.py) · [src/v115_gmm2_30b_loader.py](../src/v115_gmm2_30b_loader.py) · [src/v148_direct_half_rope.py](../src/v148_direct_half_rope.py) · [src/v152_outer_dit_zerobubble.py](../src/v152_outer_dit_zerobubble.py) · [src/v29_vae_instant_d2h.py](../src/v29_vae_instant_d2h.py) · [src/vae_ndc1hwc0_turbo.py](../src/vae_ndc1hwc0_turbo.py)
- 功耗墙分析与二进制门禁：[750W_POWER_WALL_ANALYSIS.md](750W_POWER_WALL_ANALYSIS.md) · [tools/audit_elf_glibc_gate.py](../tools/audit_elf_glibc_gate.py)
