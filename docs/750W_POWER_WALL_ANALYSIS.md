# 910C A3 双 Die 稠密注意力优化方案

**对象**　LingBot Video MoE DMD 30B A3B，832 × 480，121 帧，8 步，guidance 1，TP2，每 Die 8 头，D=128。生产比较点是 `v22_champ / v90_short_db_only`。下文正增益均指基线耗时减候选耗时。GB 按 10⁹ B，KiB 和 MiB 按二进制。功率指整包，字节、MAC 和指令量默认每 Die 每层。

**执行顺序更新至 Wave 89A。** 首轮跑 V 的非零对照，随后验证有实测净差的 #92 双槽与 #65 p2p1。第 3A 节给出最有希望解释秒级差异的 PV 假设，第 4 节的五项仅按可量化的增量估算。第 5 节附实验命令。

## 1　今天需要什么量级的结果

W86 的三个热态 HTTP 耗时为 24.7069、24.9045、25.3964 s，均值 25.0026 s。三条 MP4 与已存 v21 样本匹配。W86 开了 `LINGBOT_PROFILE_LAYER=1` 和 `LINGBOT_STAGE_TIMING_SYNC=1`。正式对照要用关闭二者的原版重新跑。已验证质量 0.804243 沿用团队记录，本轮没有重跑 55 条 VBench。

| 用例 | 有效 / FA / pad | 采样 FA，ms/L | 采样整层，ms/L | W86 CAL 慢 rank，ms | FA 外推，s |
|---|---|---:|---:|---:|---:|
| ex1 | 49213 / 49408 / 195 | 45.64 | 61.29 | 40.98 | 17.526 |
| ex2 | 49470 / 49664 / 194 | 45.68 | 62.02 | 41.29 | 17.541 |
| ex3 | 49996 / 50176 / 180 | 47.16 | 63.06 | 42.81 | 18.109 |
| 算术均值 | | 46.16 | 62.12 | 41.693 | 17.725 |

`distributed_tp2_engine.py` 的 `do_prof` 只取 rank 0、第 2 步、层索引 4 到 7。在 Direct2D 分支，事件间还可能覆盖奇数补齐行清零。`45.64 × 384`、各子阶段和推出来的 1.18 s 都有采样误差。不能把 rank 0 的四层快照当作两 Die 共 384 层的关键路径积分。先在两个 rank 预建 8×48 组事件，仅在原来的流和 join 边界记录，整请求结束再同步。比较每步的 P50/P90、最大 rank、两 rank 偏斜、层首到下层层首间隔和整段 DiT 时间。异步分支按依赖链计算，不相加流水重叠时间。

| 目标 | E2E 净减 | FA 独力需减 | 目标 FA 均值 | 非 FA 实得 0.200 s 后的 FA 目标 | FA 独力需减动态能量 | 等效降功率 |
|---|---:|---:|---:|---:|---:|---:|
| 23.8000 s | 1.2026 s | 3.132 ms/L | 43.028 ms/L | 43.549 ms/L | 1.745 J/L | 37.80 W |
| 23.5000 s | 1.5026 s | 3.913 ms/L | 42.247 ms/L | 42.768 ms/L | 2.180 J/L | 47.23 W |
| 23.2026 s | 1.8000 s | 4.688 ms/L | 41.473 ms/L | 41.993 ms/L | 2.612 J/L | 56.58 W |

这里的 0.200 s 是规划示例。每次拿到新基线都重新计算 `目标 FA = 实测 FA − 1000 × (实测视频秒数 − 目标秒数 − 已兑现非 FA 秒数) / 384`。若当前 CAL 均值能代表同一数据的高频执行下限，完全追回这部分差额约值 1.715 s。23.8 和 23.5 分别要拿回约 70% 和 88%。CAL 的刺激、占空比、采样层及前序算子都不同，41.693 仅用于评估难度。

[W86 热请求与输出](<local-scratch>/w86_xray_profile.log:5) · [CAL 数据](<local-scratch>/w86_xray_profile.log:66) · [三例抽样](<local-scratch>/w86_xray_profile.log:93) · [取样条件](<workspace>/ascend-video-gen-competition/submission/LingBot-Video/src/distributed_tp2_engine.py:5693) · [事件边界](<workspace>/ascend-video-gen-competition/submission/LingBot-Video/src/distributed_tp2_engine.py:3969) · [生产开关](<local-scratch>/run_w86_xray_profile.py:33)

## 2　整包能量与可识别性

在持续饱和、相近温度、电压与工作量下，可用一阶模型做门槛计算。

`C = Pcap − Pidle`，`E_dyn = ∫(Ppkg(t) − Pidle(T))dt`，`T ≈ max(T执行下限, E_dyn/C)`。在 cap 上，`ΔE_dyn ≈ C × Δt`，`ΔW_eq = ΔE_dyn / T旧`。吞吐上升后墙上读数仍可为 750 W。能量按完成一次相同工作计算。改变 DVFS、电压或空闲占比会令每次操作能耗变化。

- W87A 空闲 192.8 W、热后 207.1 W，给出动态余量 557.2 或 542.9 W。按 45.64 ms 持续顶帽计算，整包 34.23 J/L，动态约 24.78–25.43 J/L。以下以 557.2 W 为统一换算值。单点峰值无法证明 30B 每层全程饱和。
- 把 45.64 ms 对应的 25.43 J 压进 40.98 ms，若动态能量固定，需 620.6 W 动态、813.4 W 整包。约 640 W 动态或 835 W 整包仍需独立的电压、频率、能量轨迹支持。
- W87A 同二进制同 offset 的连续标准刺激 49.10/48.26 ms，对应间隔 12 ms 的 41.67/41.32 ms。49.10 相比 41.67 的差能量等效为 4.14 J/L。加 12 ms 等待将单轮墙时推到至少 53.67 ms。只将间隔作为诊断对照。
- 双 Die 互相影响的强证据是偏移失配时 R0 61.19、R1 43.98 ms，原本 R1 为 48.26 ms。整轮由 R0 拖到 61.19 ms。单独加速快 rank 对最终延迟可能没有贡献。`first` 是前四次的中位数。确定 10–50 ms 控制环时间常数需要更细的功率和频率时间轴。
- 同一段 `npu-smi` 中的 749.6 W 与 c0 的 99/99 接近，串行查 c1 时已回到 0/0，后面的 power 查询为 195.6 W。两颗 Die 同时满载的时间占比、等待占比、每单元功率均需单独验证。

### 可复算的单元灵敏度

以下给每种事件的系数。将该行乘上实际有效 pJ 单价，才得到这一项的双 Die W。逻辑操作数、DMA 端口、互连、片上存储和读写端点可能重叠，拟合时要统一事件定义。尤其不能把总 UB 流量与两个子项相加。

| ex1 事件 | 每 Die 每层 | 每 1 pJ/该单位的包级功率 |
|---|---:|---:|
| QK BF16 MAC | 2.49326 T | 109.26 W |
| PV FP16 MAC | 2.49326 T | 109.26 W |
| S/P 四段传送 | 156.031 GB | 6.837 W/(pJ/B) |
| K/V GM 到 L1 | 39.008 GB | 1.709 W/(pJ/B) |
| Q、P、K、V 从 L1 到 L0A/B | 约 79.230 GB | 3.472 W/(pJ/B) |
| FP32 partial O 写回再读入 | 5.262 GB | 0.231 W/(pJ/B) |
| UB 两棵树、sub、exp 的逻辑操作数 | 约 426.55 GB | 18.69 W/(pJ/B) |
| AIV 主体 vector repeat | 约 613.1 M | 0.02687 W/(pJ/repeat) |
| 仅看 FP16 exp 的有效 lane | 19.529 G | 0.856 W/(pJ/lane) |
| 控制、时钟、等待、L0C 内部、未计访存 | 由差分和 PMU 约束 | 尚未识别 |

举例，假如整个 AIV 相关动态功率恰为 80 W 或 150 W，要仅靠这一项达到 23.8，需节约其 47% 或 25%。达到 23.5 分别需要 59% 或 31%。即使把两级 max 最理想的 68.86 GB 逻辑访问全省掉，独力达到 23.8 所需边际能量仍有 12.67 pJ/B。通过实测反推门槛，比给每个模块强分一个瓦数更能决定是否继续。

### 识别功耗的最小实验

1. 每个变体在双 rank 固定地址下测 gap 0 和 12，分别跑足够长的 burst。记录完整区间能量积分、同温空闲、AIC/AIV 实际频率、duration、block、mix block、总 cycles、MAC、MTE1/2/3、Fixpipe、vector、scalar、L2 命中和 HBM 流量。采样率较低时把单臂延长到 5–10 s，按统一时间轴裁掉首尾。PMU 重放单独跑，性能成绩来自关闭 profiler 的进程。
2. 计算 `aic_total_cycles/(20 × 墙时)`、`aiv_total_cycles/(40 × 墙时)`，核查 profiler 的时间是否由固定标称时钟换算。此比值可能含空闲。用芯片频率读取交叉检查。同工作量 cycles 近似不变且墙时明显变化，优先查频率。cycles 同步升高则追事件等待、bank、地址与长尾。
3. 在诊断构建中给每核少量选定分段的 `wait_flag_dev` 前后加时间戳，先扣空探针开销，退出时批量写回，另记 SKIP_O 空组比例、FULL/SHORT 命中和预取命中。以相同真实 Q/K/V 比较旧树与新树，再以同一树改变地址或 Q/K 表示。仅有同一个形状三组近似共线的工作量无法拆开 MAC、S/P 和 UB。要估计分项，在独立离线微基准分别重放相同的矩阵、DMA、UB 运算，加入不同区段数与地址条件，据独立 holdout 的能量预测误差决定是否发布系数。

[W87A 遥测与时延](<local-scratch>/w87a_fa_gap_xray.log:65) · [刺激与 burst 实现](<local-scratch>/run_w87a_fa_gap_xray.py:114) · [历史 t13 PMU](<local-scratch>/pmu_moe_xray.log:45)

## 3　编译后的真实路径

按 `ARMS["v90_short_db_only"]` 的宏预处理。生产组合包括 H2、KX32、ROWS4、KEEP_Q、L0Q、K256、PV256、`V73_DUAL_TREE=2`、`V90_SHORT_DB_DUAL=1`、`V90_TAIL_QROW16=0`、`V50_SKIP_DEAD_K=2`。CTRL51 还受编译探针控制。`V22_V0_PREFETCH=1` 同时遇到 `V49_V_QUARTERS=0`，当前 `allow_v` 条件阻止对应 V 前取，不能靠宏名统计活跃路径。

### Cube 和 L2

- BF16 Q/K 已预缩放，常规 `scale=1`。QK 的 FP32 L0C 结果经 `copy_matrix_cc_to_gm(... F322F16 ...)` 变成 FP16 S。AIV 以 half 读取 S，写回同址 FP16 P。PV 为 half × half、FP32 累加，partial O 以 `NoQuant` 写 FP32，最终按 `outScale/lj` 缩放、RINT 写 BF16。每个分数的四趟均为 2 B。156.23 GB 已经包含半精度收益，假设 FP32 S 才会变为约 234.35 GB。
- `Br=256` 是 2×128 行。MAD 基元 128×128×128，K256 和 PV256 是两块 128 的搬运/调度组合。KX32 对应一个最多 4096 列的在线 softmax 区段。增大 Br 主要省 K/V 重读，S/P 元素总量由 QK 的有效 token 对决定。增大区段长度主要影响 partial O 和跨段更新。
- 当前 L1 分配为 P 双缓冲 256 KiB、共享 K/V 双缓冲 128 KiB、Q 64 KiB、K0 64 KiB。合计 512 KiB。H3 保持既有 PV256 双缓冲即使撤 K0 仍需 384 + 128 + 96 = 608 KiB。64 KiB L0A 仅容两块 Q。128 KiB L0C 仅容两个 FP32 128²。H4 需重新切 D、P 与输出缓冲。假设每个 K/V 只读一次，H3/H4 的 K/V 约降至 26.0/19.5 GB。仅省 19.5 GB 在 1 pJ/B 时约值 26.9 ms/视频。旧 H4 半 D 已有明显回退。
- `KEEP_Q/L0Q/K256/PV256`、H2 和三 UB bank 互相受静态断言约束。Q 从 GM 到 L1 约 0.101 GB，Q L1→L0A 约 1.315 GB，关闭 L0Q 可能把后者推到约 39 GB。P L1→L0A 与 K/V L1→L0B 各约 38.957 GB。CTRL51 是 Cube 入口和退出的布局位设置，退出有一次全管线收尾。不能把它当作 AIV 每块循环的能耗。
- 20 核最低预留 90 MiB，估算使用 93,102,080 B，约 88.79 MiB，其中 S/P 双槽 80 MiB。生产 arena 可给 108 MiB。将预留量降到最低不会自动消掉 80 MiB 的热工作集。Q 和最终 O 有 UC 选择，K/V/WS 保持复用。直接对 S/P 使用绕 L2 的写策略存在把关键读后写数据推向 HBM 的风险。尚无此 C220 路径可直接把 L0C 跨 AIC/AIV 送 UB 再从 UB 送 L1 的已验证接口。先查相同物理地址下的 L2 事务与访问频次。

| 工作量/Die | ex1 | ex2 | ex3 |
|---|---:|---:|---:|
| 128 列块数 | 386 | 388 | 392 |
| 8 头 Q pair 数 | 1544 | 1552 | 1568 |
| 计划区段片段数 | 20072 | 20176 | 20384 |
| FULL 覆盖的 score | 91.73% | 91.78% | 91.88% |
| QK + PV，TFLOP | 9.973 | 10.077 | 10.286 |
| S/P 逻辑传送，GB | 156.031 | 157.653 | 160.923 |
| K/V 逻辑传送，GB | 39.008 | 39.413 | 40.231 |
| 主要 vector repeat，M | 613.09 | 618.21 | 629.41 |

可按 `B=S_fa/128`，`N=8×S_fa/256` 复算。三例 pad 均超过 128，数学上每个 Q pair 执行 `B−1` 个 K 块，QK 和 PV 合计 `4N(B−1)` 个 MAD。AIV 逻辑分数数目 `8×S_fa²`，Cube 有效矩形 `8×S_fa×(S_fa−128)`。S/P 模型为两个矩形各乘 4 B，K/V 为 `N×128×128×2×(2B−1)`。个别提前发起的票据可能额外读到完整双块。实际 L2 和 HBM 字节由 PMU 决定。

[编译参数](<local-scratch>/handoff_pack/v90_fa_qrow_tail16/build_v90_fa_qrow_tail16.py:48) · [设备分支](<local-scratch>/handoff_pack/v90_fa_qrow_tail16/v15_laser_l1d_dev.cpp:35) · [QK Fixpipe](<local-scratch>/handoff_pack/v90_fa_qrow_tail16/CubeForward_l1d.h:716) · [PV 输出](<local-scratch>/handoff_pack/v90_fa_qrow_tail16/CubeForward_l1d.h:682) · [L1 布局](<local-scratch>/handoff_pack/v90_fa_qrow_tail16/CubeForward_l1d.h:66) · [静态条件](<local-scratch>/handoff_pack/v90_fa_qrow_tail16/v15_config.h:568) · [UC 地址](<local-scratch>/handoff_pack/v90_fa_qrow_tail16/v15_laser_l1d_api.cpp:169) · [旧 H4](<local-scratch>/t12_final.txt:11)

### AIV 的 99% 究竟是什么

`wait_flag_dev` 和 `ffts_cross_core_sync` 是硬件事件。此热路径未找到读 GM 标志反复自旋的 C++ 循环。现有证据能排除显式软件轮询，尚不能分解硬件等票时间、门控状态或同时活跃的 80 核。旧 `t13_ref` 的向量流水约 77.7%，scalar 41.2%，MTE2 37.1%，MTE3 35.7%，Cube 的 MAC 92.4%、MTE1 43.9%、MTE2 74.5%、Fixpipe 53.3%。这些比例彼此重叠，且属于旧二进制。

典型 FULL 分段中一个 AIV 对一个 128 行槽处理 64 行，按 4 行一组推进 16 组。先预取两组 S，首组建立 max，稳态交错计算上组 P 的 sum 与本组 S 的 max，尾声补最后的 sum。

| 稳态四行 × 4096 列 | 具体 ISA | 主要 repeat |
|---|---|---:|
| 当前 S 树 | `vmax` 五层 64+32+16+8+4，`vcmax` 4 | 128 |
| 上组 P 树 | `vadd` 同形，`vcadd` 4 | 128 |
| 行最大值与广播 | 非首段 mask 4 的 `vmax`，`Brcb` | 另计 |
| 去最大值 | 4 条 `vsub`，各 32 repeat，广播源 stride 0 | 128 |
| 指数 | 原位 `vexp` | 128 |
| 搬运和依赖 | MTE2 读 S，MTE3 写 P，两树共享 6 道 V barrier，加 running max、广播、减法与 exp 的依赖 | 另计 |

主干合计约 512 vector repeats/组。ex1 每 Die 有 1,093,376 个 FULL 组。每棵树按 `124×128×6 + 4×(128×2+2)` 约 96,264 B/组。估算两树合计 231.26 GB，sub+exp 若把广播也按逐 lane 计约 195.29 GB，总计 426.55 GB。若把 stride 0 广播只按复用源数据计，主干会接近 387.5 GB。再加 S/P 的 UB 端读写约 78.12 GB。物理 bank 激活和实际端口供电取决于广播与数据通路实现。

`T9_SKIPO` 已经将当前 max 与历史 max 的 half 差压成 8 行活跃掩码，空组直接跳过 O 缩放。全活跃时最多约 607 M 个 FP32 O 乘法，单独 carry 读写约 4.86 GB。alpha 不等于 1 时必须计算 `O_new = alpha × O_old + PV`，不能跳过或擅自改成单次舍入 FMA。段内两树已经是 half，跨段 lj 转 FP32 并备份，主体没有全矩阵 FP32 转 half 的冗余拷贝。`vexp` 已是原生向量指令。额外乘 log2(e) 并改 exp2 会改舍入。没有依据通过这些开关让 40–60% 的 AIV 空闲且保持吞吐。

具体的 alpha 分支读两段 64 位字，用 `0x7fff7fff7fff7fffULL` 忽略零的符号，把任一非零差值扩展为整组 8 行的 live mask。对活跃行执行 `vexp → vadds(FP16_SMALL_NUM) → vconv_f162f32`，段尾按需 `backupMaxandSum`。当前基线的微小补偿和跨段备份都要纳入逐位比较。改变掩码粒度的收益受额外标量压缩和 S→V 事件限制。

[事件](<local-scratch>/handoff_pack/v90_fa_qrow_tail16/VectorForward_l1d.h:1579) · [FULL 分派](<local-scratch>/handoff_pack/v90_fa_qrow_tail16/VectorForward_l1d.h:2990) · [双树稳态](<local-scratch>/handoff_pack/v90_fa_qrow_tail16/VectorForward_l1d.h:3457) · [短段与掩码](<local-scratch>/handoff_pack/v90_fa_qrow_tail16/VectorForward_l1d.h:3754) · [alpha 掩码](<local-scratch>/handoff_pack/v90_fa_qrow_tail16/VectorForward_l1d.h:4368) · [O 更新](<local-scratch>/handoff_pack/v90_fa_qrow_tail16/VectorForward_l1d.h:1317) · [UB 布局](<local-scratch>/handoff_pack/v90_fa_qrow_tail16/ub_layout.h:46)

## 3A　Wave 89A 将第一轮排查移到 PV 和输出侧

这是目前最大的可重复差分信号。八个不同的合成头，固定地址，先看 `max_block_ms`，单位为 ms/L。这里使用慢 rank 的整段均摊时长，日志另列逐次最大值的中位数。两种统计量的结论一致。

| 条件 | 整段 ms/L | 相对 D0 | 若持续封顶，对应 ΔE_dyn / W_eq |
|---|---:|---:|---:|
| D0 合成 Q/K/V | 49.0274 | — | — |
| D1 固定 Q/K，V 全零 | 41.0896 | 7.9378 | 4.423 J / 90.21 W |
| D2 K 重复第一帧，保留 Q/V | 48.9281 | 0.0993 | 0.055 J / 1.13 W |
| D3 全零 | 40.4920 | 8.5354 | 4.756 J / 97.01 W |

D0 与 D1 的 QK、max、P、sum、alpha 和 SKIP_O 判定相同。可变部分集中在 V 读入、L0B、FP16 PV 的乘积与 FP32 累加、partial O 写回及 AIV 的 O 更新和最终输出。D1 比 D3 仅慢 0.598 ms/L，说明 V 全零已经接近此形状的执行下限。D1、D3 可能脱离功耗封顶，表中的 90.21 W 只能用来比较时间量级。它无法识别各单元真实耗电，也不能从 7.94 ms 推出可合规回收 3 s/视频。D2 还改变了 S/P 和 PV 的输入分布，不能用于扣算 K 的全部功率。

八头布局实测也限制了方向。`q8x16` 和 `v_evenodd` 在有效行逐位一致，整段为 48.9961 和 49.0310 ms，对照 48.9841 ms，分别慢约 4.6 和 18.0 ms/视频。`q_hwt_only` 在逆排后仍有 3,239,389 个 16-bit 元素不同，约占两 rank 有效输出的 3.21%。这与跨 wave 改变在线分段的风险一致。停止把全局 Q HWT 视为保位实现。

**立即做五个 V 刺激。** 实验包提供 `v_zero`、`v_const`、`v_row`、`v_tile`、`v_sign`，均固定启动拓扑、Q/K、所有有效 token 的计算以及 pad。依次为全零、每头 RMS 匹配的非零常量、逐头重复第一行、逐头重复前 128 行、保留原符号而每头幅值固定。它们只用于离线因果诊断，输出不会被当作模型结果。按 D0 同一批输入比较，先做一次真实 KV capture，再用不同 step/layer 复核。W89A 对随机 V 连续两次乘 0.25，且直接从 FP32 转 half。生产 #65 是 BF16 源乘 0.25 转 half，幅度与尾数熵都需重新核实。

- 如果仅零值明显快，先查零值数据通路和零累加器活动。普通非零重排缺少同级收益依据。
- 若非零常量和重复行都快，重复 128 行恢复大部分成本，则优先查 V 在行内或相邻 16 列组之间的切换。若重复 128 行仍快，优先查块间的 L0B 取数、累加与写回。`v_sign` 与 `v_const` 的差还包含正负抵消和累加器变化。
- 分离乘法与输出时，将 `CubeForward_l1d.h::pv_pass` 的诊断构建保留相同 `load_pv_p/load_v_half/mad` 和 128 归约次序。另做仅在最后一次 MAD 后对 Fixpipe 输出改用专用、事先清零的独立实验缓冲的微基准。此实验需单独的 L0C 生存期设计，不能覆盖生产的两个活跃 acc，也不能在生产 FA 中丢弃结果。更便宜的第一步是等次数 128³ PV-only 与全 FA 同时测 V 四种非零刺激，外加静态 partial O 的 AIV merge-only 重放。独立微基准的吞吐差不能直接相加。
- **有条件的保位大改。** 在 PV-only 微基准比较 `P·V` 和 `Vᵀ·Pᵀ`，保留每个输出的 128 维 K 次序与区段顺序，测试乘法器 A/B 输入交换的功耗非对称性。仅在硬件打包允许时，用 `load_cbuf_to_ca` 读预排好的 Vᵀ，`load_cbuf_to_cb` 读 P 的反向布局，原有 `mad` 仍用 FP16 输入、FP32 L0C。第一版在计时区外物理转置，用全量 RAW 比较 `transpose(C′) == C`。若 PV-only 收益不足覆盖输出转置和新 MTE1 成本，停止。进入全 FA 时，FP32 partial O 必须先恢复每个原 Q 行的 D 顺序才能复用当前 carry 与 alpha。每个 Die 多一次 partial 读写约 5.26 GB，实际要计入时间。此项为待验证的结构假设，未发现现成 C220 Fixpipe 免费矩阵转置接口，现有代码对 L0A/L0B 的事件和复用也要重排。

要靠 V 侧单独补 23.8 或 23.5，要求在真实非零输入上回收 W89A 人工零值差的约 39.5% 或 49.3%。若系统实得 0.2 s，比例仍有 32.9% 或 42.7%。更现实的判断是先兑现下表的小项，再要求新的 V 侧方案提供约 1.79–2.57 ms/L 的独立净收益。只有真实 QKV、完整输出和完整计时区达标，才计入预算。

[W89A 日志](<local-scratch>/w89a_w88hot_power.log:12) · [合成输入和消融](<local-scratch>/run_w89a_w88hot_and_power_split.py:65) · [配对与逆排](<local-scratch>/handoff_pack/w88_gap0_exact_layout/w88_hot.py:22) · [PV 的 A/B 与写回](<local-scratch>/handoff_pack/v90_fa_qrow_tail16/CubeForward_l1d.h:631)

## 4　五条工程路线和下注条件

现有日志没有五个相对 v22 在相同真实负载上获胜的方案。在可比的 gap=0 证据上，优先级是校准后的 #92 净差 +120.5 ms/视频、仅 KV HWT 毛差 +80.6 ms/视频、QKV p2p1 毛差 +27.3 ms/视频。三项使用不同的刺激和区间。下面按新增实验的潜力排序。表中保守值是当前允许记入交付承诺的收益。冲刺值是用于分配实验时间的门槛情景，由指定假设计算，可能出现负增益。功率栏把同样时间折到 46.16 ms 的 FA 窗口，方便比较量级。跨阶段编排要用真实全包积分，不能当作 FA 单元节能。

| 优先级 | 候选 | 保守 / 冲刺，ms/视频 | 冲刺等效 J/L 与 W | 形成冲刺数值的假设 |
|---|---|---:|---|---|
| 1 | FULL max 改写，保留 sum 顺序 | 0 / 190 | 0.276 J，5.97 W | 省 68.86 GB/Die，净边际 2 pJ/B，水平归约无额外延迟 |
| 2 | 双槽 CAL 与 #92 POST | 0 / 121 | 0.176 J，3.80 W | 在所有形状兑现 W88C 里 A 到 D 的合成 ex1 净差 |
| 3 | 输入位翻转与同相位 Q 调度 | 0 / 81 | 0.118 J，2.55 W | 重现 W87B 的 0.21 ms/L，包含格式转换后仍能保留全部收益 |
| 4 | 真正的逐头尾 Q 裁剪和剩余 dead-K DMA | 0 / 65 | 0.094 J，2.04 W | 每个被省去的 dummy Q 都按平均工作量线性缩时 |
| 5 | #93/#65、#82 与 VAE 的增量 | 0 / 60 | 0.087 J，1.89 W | QKV 27 ms、MoE 26 ms 目标、VAE 7 ms；后两项仍需 30B 复测 |

即使这五个情景都兑现且完全独立，也仅约 0.52 s，推至 24.49 s 左右。达到 23.8 还差约 0.69 s，即 1.79 ms/L，达到 23.5 仍差约 0.99 s。这个算式用于尽早判断当前路线是否足够。若要靠一个新改动填平缺口，必须在真实链路额外发现这一量级的信号。把 CAL 相对错误零偏移的收益、PULL 相对 IPC 的优势、已部署的 prefix 收益重复累加会大幅高估结果。

### 1　AIV FULL max 的具体改法

现有 `V67_MAX2_MODE` 在旧路径，`ran_v73` 成功后热循环绕开它。实验包单独在 DB_DUAL 的序言和稳态引入 `V90_FULL_MAX_MODE`，保留位于 `sumScratch` 的五层 `vadd`、`vcadd` 顺序、上组 bank 释放、Brcb、在线运行最大值和全部短段路径。编译臂分别为 `v90_db_max32` 和 `v90_db_fold16`。

| 每组 max | 逻辑 UB 访问 | ex1 每 Die 节省 | 主要 repeat |
|---|---:|---:|---:|
| 旧五层树加叶归约 | 96,264 B | — | 128 |
| 直接横归约 32 块 | 33,288 B | 68.856 GB | 132 |
| 先对折 32→16 | 65,800 B | 33.309 GB | 132 |

- 直接版对 r=0..3 调用 `vcmax(maxScratch+r*32, cur_buf+r*128, 32,1,1,32,(Order_t)0b10)`。V barrier 后 mask=32，`vcmax(maxJ+g*16, maxScratch,4,1,1,2,...)`，恢复全 mask。每行只产出一个最大值。
- 对折版保留首条连续 `vmax`，再将每行 16 个结果放至 `brcBuf+r*16`，最终 mask=16、stride=1。此临时区在最终归约后才被 Brcb 使用。两版的稳态仍受 sum 树的共享 barrier 约束。
- 有限普通数的 max 对分组不敏感，sum、PV 顺序都保留。NaN、正负零、设备 mask、FTZ 和读写冒险依靠专门的设备边界样本核验。历史 #67 的直接版、对折版 burst 曾分别回退约 235、115 ms/视频。优先试对折，任何新臂若真实三例稳定回退即删。只有逻辑 UB 减量，没有 30–60% 的指令削减。
- 继续条件为 3 例有效行双 rank RAW-INT16 全等、每例无稳定退化、慢 rank 加权平均至少 0.15 ms/L，且全链路收益大于 A/A 噪声。若旧树的 `aiv_vec` 已下降而 `aic_mac`、总 cycles 与窗口耗时不变，记录为节能假设未兑现。

[旧 max 分支](<local-scratch>/handoff_pack/v90_fa_qrow_tail16/VectorForward_l1d.h:2500) · [应改动的 FULL 路径](<local-scratch>/handoff_pack/v90_fa_qrow_tail16/VectorForward_l1d.h:3460) · [历史 #67 结果记录](<local-scratch>/gpt_turn20_prompt.md:44)

### 2　双槽 CAL 与 #92 POST

**最新 W88C 校准后出现了反转。** A 原 arena+A2A 为 47.182 ms/L，C 为 46.967，D 为 46.868。A 到 D 净减 0.314 ms/L，折 120.5 ms/视频。A 到 C 约 82.7 ms，C 到 D 约 37.8 ms。两 rank 的 sub1 和 peer 样本相同。仅两个对称轮次，A 和 D 的两次配对差为 0.120 和 0.508 ms/L，分散明显。A 与 D 各自校准了工作区，D 只用 slot0 校准，实际会轮转。该脚本仍为合成 ex1，尚缺真实两槽与 Post1 消费完成的结果。优先将该版本复测到全链路。

W88B 运行 4 代非零 offset 测试，输出 UC 请求 0 和 1 都通过 dirty-slot 的 sub1 及 peer RAW 比较。合成 ex1 连续测试读数如下。

| 路径 | ms/L | 相对 A，ms/视频 |
|---|---:|---:|
| A 原 arena + A2A | 63.819 | 0 |
| B 原 arena + P2P | 64.367 | −210.2 |
| C IPC slot0 + A2A | 64.323 | −193.3 |
| D IPC 双槽 + 1H_PULL | 63.898 | −30.4 |

C 对 D 的 162.9 ms 是毛差。C 固定 slot0，D 轮转双槽，还混入槽位影响。这个脚本直接分配 Q/K/V 与 WS，缺少 v22 的 CAL_V7，且只计到 local OutProj 与 peer ready。真实基线要测到 peer OutProj + Post1 消费完成。

- 使用 `v86_dense_full_res_a.outproj_local_fla_b3`。W88A 调了缺少 `fla` 的名字。W88C 首次运行的 `require_local_reader_mark` 报错与 import 优先级相符，调整后已跑通，连续两次 `sys.path.insert(0, ...)` 把 V22_SRC 放到了 V92_DIR 之前。新进程使用 `sys.path[:0] = [str(V92_DIR), str(V22_SRC)]`，先打印 `v76c_sio_1hop_pull_bridge.__file__` 并检查构造签名。保留 `require_local_reader_mark=True`，确保本地 OutProj 读完才复用。
- `V92Direct2DPostPullContext` 给每槽 104 MiB，两槽每 Die 208 MiB。同一进程的 arena、slot0、slot1 都按 `S_fa, pad_class, UC, 地址/代号` 校准，`calibrate` 与 `views_for` 都传正确 pad，真实 #65 producer 用 `qkv_producer_fn`，候选热排名用连续 burst 复核。对 C 和 D 均使用相同两槽轮转。单一 QKV/WS 偏移方案按两槽较慢者选，若按槽设两组偏移，必须在 QKV 写入前确定本次槽位。
- V8 的 `_timed_once` 即使 hot_gap_ms=0 也逐次 sync、barrier 与 all_gather。用它初筛 L2 冲突可以缩短搜索，最终排名仍以真实连续入队和双槽轮换为准。[V8 计时](<<local-scratch>/handoff_pack/v92_wave86_arsenal/l2_coloring_arena_v8.py:655>)
- `s_local=ceil(S_real/2)`，远端 offset 为 `rank·s_local·2048` B，单向 ex1 约 50.395 MB。奇数例清零第 49214 行后发可读信号。TX 等两代前 credit 和本地读者完成，MTE pull 与本地 OutProj 重叠，RX 在 peer OutProj 最后一次读取后释放。对比真实 FA→Post1 的净差，至少 0.07 ms/L、双槽均无尾部退化才并入。
- 关掉 `V41_FA_OUT_UC` 曾得 49.63，对照开启 49.71 ms。单次差值不足以改生产。分进程配合 `V41_FA_UC_LOG=1` 确认生效地址。`T14_AIC_CORES=16..19` 由 `core_config.h` 全部落到 20，API 也仅接收 20/24。旧核数 sweep 不具备判别力。

[W88B](<local-scratch>/w88b_v92_4arm.log:9) · [W88C](<local-scratch>/w88c_v92_cal_v8.log:16) · [路径顺序](<local-scratch>/run_w88c_v92_cal_v8.py:17) · [双槽实现](<local-scratch>/handoff_pack/v92_wave86_arsenal/v92_direct2d_post_pull_bridge.py:239) · [V8 热筛选](<local-scratch>/handoff_pack/v92_wave86_arsenal/l2_coloring_arena_v8.py:415) · [实际算子 schema](<local-scratch>/handoff_pack/v86_dense_full_res_a/v86_dense_host.cpp:446) · [核数](<local-scratch>/handoff_pack/v90_fa_qrow_tail16/core_config.h:9)

### 3　位翻转、顺序与数值等价

视频顺序为 31×30×52=48,360，W 变化最快，随后是 853、1110、1636 个文本 token，再加 pad。保留原始坐标的 RoPE。对同一个排列矩阵 Π，实数下 `softmax(QKᵀΠᵀ)ΠV = softmax(QKᵀ)V`。在当前实现中改变 KV 顺序会改变每段 max、half exp 的输入、half 加法树、跨段 alpha 和 FP32 PV 累加顺序。逐位要求的默认路径仍用原序。Q-only 可以搬动整组工作并原地址写回，要维持每行 K 顺序与 `(wave × blocks) % 32`。三例等相位波次间隔为 16、8、4。包内 `snake` 仅将奇数 wave 内的 Q pair 逆序，用 `run_seg` 一次提交整段，保持所有 wave 的成员、相位和写回位置。

W87A 中的 spatiotemporal_real 实为 32 个生成帧、重复头、随机 V 的合成分布。mono 还同时改变 Q、K 的幅度与通道重复度、S、P、partial O。`49.35→46.83→41.95` 不能分离 lag 1 的独立作用。W87B 用同一 AR(1) 输入，THW、仅 KV HWT、全 HWT 分别为 49.38、49.17、49.29 ms/L，慢 rank 毛差 80.6 或 34.6 ms/视频。仅 KV 的差相当于旧 49.38 ms 窗口的 2.37 W。重排在计时区外。随机臂每次调用 `_fmt` 都生成不同的 randperm，破坏 K/V 配对，排除。

**本地 CPU 复刻 W87B rank 0**，按 seed 777 和脚本生成 BF16 K 与 FP16 V，只统计视频段，单位为同一通道两个 16-bit 字的平均 XOR popcount。16T 与 128T 分别对每帧的 16、128 个连续空间位置块按时间遍历，剩余 8、24 个位置保留帧序并排在视频段末。HWT 等价于宽度 1。

| 布局 | K lag 1 / 16 / 128 | V lag 1 / 16 / 128 |
|---|---|---|
| THW | 5.384 / 5.399 / 5.399 | 6.944 / 6.945 / 6.944 |
| HWT | 4.604 / 5.334 / 5.399 | 6.088 / 6.877 / 6.943 |
| 空间蛇形 | 5.384 / 5.399 / 5.399 | 6.944 / 6.944 / 6.943 |
| 16T | 5.385 / 4.605 / 5.214 | 6.944 / 6.089 / 6.732 |
| 128T | 5.384 / 5.399 / 4.614 | 6.944 / 6.945 / 6.099 |

HWT 的 K lag 1 少约 14.5%，lag 128 几乎不动。QK 的 K-token 是 N 维，D 才是归约维。PV 的 token 才沿归约维推进。K/V 的 L1→L0B fractal、转置、16×16 分块和内部 lane 复用均会改变相邻发射值。这些数字只给探针选取间距，不能直接当作物理功率比例。真实 capture 再把 sign、exponent、mantissa 分开统计。比较 `kv1/kv16/kv128` 后才考虑 Morton 和 Hilbert。单独重排读写 K/V 已约 405 MB/Die，若只赚 0.21 ms/L，带宽门槛约 1.93 TB/s，且未计非连续访问。可行实现要在 #65 生产端按原 RoPE 坐标计算再变换目标地址。

**隔离 QK 输入表示。** 对实际 BF16 输入做 `Q′=Q·2ʲ`、`K′=K·2⁻ʲ`，先限制 j=±1，逐值检查有限正规数或带符号零、可逆和原始位回环。若乘积和中间范围均安全，乘积值与累加顺序一致。再在设备调试版核对 S/P/partial O 原始位。包内只包含 FA 输出门禁。采样上若有明显收益，才考虑在 #65 的 BF16 输出边界实现并重新验证，避免提前改变归一化或 RoPE 舍入。对照组也可固定 Q 为 2 的幂，每对 K 通道为 (u,−u) 使 S 固定为零，固定 V，只改变 K 顺序并核对 S 确实相同。

**dtype。** 旧双 Die GEMM 在 FP16 约 1.20 ms、750 W，BF16 约 1.12 ms、730 W。QK 已是 BF16。生产 V 从 BF16 经 float 乘 0.25 再转 half，正常可表示时 half 尾数低 3 位通常为零。旧 W87B 的 V 则直接从随机 FP32 转 half。改成 BF16 PV 还要改变 P 的表示和 Cube 操作数类型，P 舍入将变化。旧 #18 的加偏置右移也不等价于 ties-to-even。API 对 out_scale 仅接受 1 和 4，原 V sweep 首臂传 16 就退出。保留现有 BF16 Q/K、FP16 V、out_scale=4 和 IEEE FP32 敏感路径。W87C 的 v90 46.95、MindIE BF16 QK 51.31、全 FP16 51.19 ms，MindIE 与 v90 样本 max_abs 达 0.00781。不同实现无法保证一般小于 10⁻³。

[视频序列](<workspace>/ascend-video-gen-competition/submission/LingBot-Video/src/distributed_tp2_engine.py:5643) · [RoPE](<workspace>/ascend-video-gen-competition/submission/LingBot-Video/src/distributed_tp2_engine.py:5785) · [Q 调度](<local-scratch>/handoff_pack/v90_fa_qrow_tail16/head_schedule.h:329) · [映射 API](<local-scratch>/handoff_pack/v90_fa_qrow_tail16/v15_laser_l1d_api.cpp:273) · [L0B](<local-scratch>/handoff_pack/v90_fa_qrow_tail16/CubeForward_l1d.h:260) · [W87B](<local-scratch>/w87b_750w_shootout.log:23) · [生成器](<local-scratch>/run_w87b_750w_shootout.py:125) · [W87C](<local-scratch>/w87c_native_fa_deathmatch.log:24) · [历史 GEMM](<local-scratch>/power_abba.log:8) · [V 来源](<local-scratch>/handoff_pack/v65_qkv_dualhead_qknorm/v65_qkv_dualhead_dev.cpp:793)

### 4　逐头真实尾 Q 裁剪与 dead-K DMA

`V90_TAIL_QROW16` 分配最后余波的 Q 行，`v90Tail16Slice` 没有读取 pad。`V50_LIVE_Q` 另有 128 行粒度的任务迁移。二者均与以下逐头裁剪有区别。W87B 中 short_db、base_lj_ctrl、base_noc51、tail16_pure、tail16_short 分别为 49.41、49.49、49.53、49.56、49.53 ms/L。保留当前 short_db 和有效 CTRL51，单看同基线的 CTRL51 差约 0.04 ms/L。

在 `head_schedule.h::mapHead` 常规 tile 分支的 `part.qRowOff` 后加独立编译臂。保持 `V90_TAIL_QROW16=0`、`V50_LIVE_Q=0`，不改变 wave、head 或物理槽位。下面是改动规格，未包含在实验包。

```cpp
const int live = blocks * 128 - pad - part.qRowOff;
const int rows = live >= 256 ? 256 : ((live + 15) / 16) * 16;
part.mRows = rows;
part.ky = (rows + 127) / 128;
part.k = 2 * width;
```

API 保证整长是 256 的倍数且 pad 在 0..255，正规 Q pair 的 live 最小为 1。三例末 pair 真实剩余 61、62、76 行，取整到 64、64、80。逐头去掉 192、192、176 行。把 `AddressMappingForwardOnline_l1d.h` 和 `AddressMappingVectorForwardOnline.h` 的 partial-M 条件从仅余波开关拓展到新开关。Cube Q DMA、MAD 的 M、Fixpipe 的 srcStride 和 dstStride、PV、向量 laneRows、g 循环上界、尾声 bank、跨核 ACK 必须共同使用这份 M。若 Q 输出补齐行未写，仍保证后续 S_pad 的奇数行清零。验证 pad=0/1/127/128/129/195/240/255，BNSD 与 direct2d，特别检查只有 16 行时每 AIV 8 行与两组的排空。

ex1 比率 192/49408 = 0.389%，ex3 为 176/50176 = 0.351%。按均匀速度估算只有 61–68 ms/视频，节约工作落到已有空闲的 core 还可能得不到关键路径收益。逐头裁剪需至少净得 0.04 ms/L。细化 tail 造成热循环分支或 register spill 时立即回退。

`V50_SKIP_DEAD_K=2` 已按 `deadKTail` 缩短 QK、PV 数学，普通 P 读也已剪。短段向量仍会从 S 读、向 P 写满 B 块。`V55_DEAD_V_HALF=1` 可先单独测，ex1 至多省约 50.6 MB。再对完全死的一块使用传输长度 `dma_blocks=B−1`，保持逻辑 B、物理 pitch、sentinel、树形、masked exp、事件和 ACK。审核 `issue_k0`、P0、PV1 对 B=2 的预取票据，保证被跳过写回的区域不会再作为有效 P 消费。两趟 AIV 最多另省约 202 MB，合计只占 S/P+KV 的 0.13%。没有足够理由改有效 K 的处理顺序。

[尾波与调度](<local-scratch>/handoff_pack/v90_fa_qrow_tail16/head_schedule.h:102) · [QK 映射](<local-scratch>/handoff_pack/v90_fa_qrow_tail16/AddressMappingForwardOnline_l1d.h:288) · [PV 映射](<local-scratch>/handoff_pack/v90_fa_qrow_tail16/AddressMappingForwardOnline_l1d.h:529) · [PV 有效长度](<local-scratch>/handoff_pack/v90_fa_qrow_tail16/CubeForward_l1d.h:355) · [Score DMA](<local-scratch>/handoff_pack/v90_fa_qrow_tail16/VectorForward_l1d.h:623) · [W84 消融](<local-scratch>/w84_v90_c384.log:54)

### 5　#65/#93、#82 和 VAE

- **QKV。** 最新 W87D 已将 gamma 修为 [128] FP32、cos/sin 修为 [S_fa,64] BF16。单独 `a2a2/a2a1/p2p2/p2p1/ag` 为 3.002/2.979/2.957/2.931/2.985 ms，`p2p1` 毛收益 0.071 ms/L，折 27.3 ms。原 a2a2 下 QKV+FA 的 KVC 0/2/4/8 依次 51.239/51.002/51.097/51.077 ms，零偏移 KVC2 达 62.904 ms。优先保持 `kvc=2`，比较 `V20_QKV_COMM_MODE=a2a2` 与 `p2p1` 的真实 pre→FA。W87D 采用恒等旋转、随机权重，不能直接推成生产收益。双段默认切分 15360，实测 sweep 没有大的新机会。
- **#93。** 先确认现有 p2p1 能否保住 0.04 ms/L。若通信暴露明显，首层 AdaLN、后续上一层 ShDn+Post2 直接写可复用的 TX 双槽。`x=[S_local,2048]` BF16，起点 0，单方向约 100.79 MB。异步 PULL 与 local #65 重叠，peer 到达后续原本的 peer QKV。保留本地/远端行位置、原始 RoPE、EOS 和奇数尾零。测 `Post2→pre→FA`，P2P 与 PULL 取胜者，避免同一通信空洞记两份。
- **#82。** W86 早已使用 `ab/.65/palindrome/OffsetDiff`。旧 G2→G8 的 1.733→1.617 ms 是相对未部署 prefix 的旧对照。保留 top8 与汇总顺序，做 `V82_MOE_PREFIX_ARM=ab/a0` × `V25_MOE_G8_STREAMS=2/3`。两流时 `G=U`，观察 B 的输出是否挡住 A 的 Gather8。把 G2 prefix 命中、META、work_out、事件等待与 Route→Post2 全程一起测。三例每例核对 expert token 计数、offset diff、DN、G8、post2 输出。净减至少 0.04 ms/L 再入组。原有热点 MoE 的成本大，若要仅靠它补 0.69 s，需再减 1.80 ms/L，约 19%。
- **VAE。** W85B 的 P2 实际 25.2088 s，三条 PSNR 40.31、40.83、41.35 dB。W87E 把 R4 写死且没传新 kwargs。W88A 正确传参之后，单开 C384 Up0 和全 P2 在同一合成 latent 都是 57.58 dB，c0 完全相同，c1–3 最大 RGB 差为 4、3、3。#87 单开及 #84 的 fused_cache 0、1 均相同。W88B 的 R5+87+84、Up0 关闭组合为 1022.96→1016.10 ms，RGB8 逐位相同，毛收益 6.87 ms/视频。仅在这个 rank 0、合成 latent、四段裁剪用例成立。生产复查两 rank 的真实输入与编码前帧。
- **Up0 排查点。** `_make_c384_up_fwd(... require_t_ge_2=True)` 在首段 T=1 直接回退，所以 c0 一致符合分派逻辑。对 c1 依次截取 `_ensure_ndc` 前后、`r0.norm1` 与 `ndc_rmsnorm_tpad` 结果、来自上一段的 `prev0` 和 `co0`、conv1、第一轮融合 conv/norm、残差相加、重采样。每处将硬件布局转为同一逻辑视图再比 BF16 位，查首次偏差和 cache 索引增长。57.58 dB 的合成样本能锁定触发分支，具体指令及生产 40 dB 的放大来源还待定位。保留 `ENABLE_V51D_C384_UP0=0`。编码的约 131–135 ms 已与解码重叠，末端 flush 约 0.7 ms。

[W87D](<local-scratch>/w87d_qkv_vae_bisect.log:9) · [#65 通信](<workspace>/ascend-video-gen-competition/submission/LingBot-Video/src/v65_qkv_dualhead_bridge.py:227) · [#93 接口](<local-scratch>/handoff_pack/v92_wave86_arsenal/v92_direct2d_post_pull_bridge.py:327) · [#82 实际接线](<local-scratch>/w83_patch_v22.py:272) · [两流分支](<workspace>/ascend-video-gen-competition/submission/LingBot-Video/src/v25_moe_super_w19_bridge.py:1045) · [历史 MoE](<local-scratch>/w82d_v82_moe.log:8) · [W88A](<local-scratch>/w88a_v92_vae_bisect.log:96) · [W88B](<local-scratch>/w88b_v92_4arm.log:37) · [Up0 分派](<workspace>/ascend-video-gen-competition/submission/LingBot-Video/src/vae_ndc1hwc0_turbo.py:995)

## 5　24 小时执行顺序

### 第一步　0–2 小时，先做约 90 秒的单形状筛查

将独立实验包解压到 CANN 环境。下列命令在 `v90_power_probe` 目录执行。`--so` 指向生产现有文件，使用一个新进程。第一轮默认是 CPU 生成的独立各头合成数据，主要测 A/A 抖动与 V 的响应，时间按一次 CAL 和 768 次含预热的 FA 估算。90 秒是目标预算，具体取决于校准、初始化与主机传输。

```bash
torchrun --standalone --nproc_per_node=2 probe_v90.py \
  --so /mnt/workspace/lingbot_video_comp/v22_champ/LingBot-Video/src/native/v90_fa_qrow_tail16.so \
  --cases ex1 --arms aa v_zero v_const v_row v_tile v_sign --iters 12 --rounds 2
```

生产重放在 `_v15_laser_op` 前、原始 cos/sin 和缩放已经应用后，诊断进程每个 rank 保存同一层的 CPU 字典 `{"q": q.cpu(), "k": k.cpu(), "v": v.cpu(), "pad": int(pad)}`。每个采样点单独一个目录，名称 `ex1_r0.pt`、`ex1_r1.pt`，其余类推。Q/K BF16、V FP16，三者均为 [1,8,S_fa,128]。至少覆盖早中晚、文本较短与较长输入。离线重放仅用于性能和正确性试验，生产每个 step 各自重新计算。

- 同一进程、同一地址、两 rank 预热后连续 enqueue，整 burst 只计一次开始和结束。每个 burst 的读数是两 rank 本地总时长除次数后的较大值。A/B 顺序交替 ABBA、BAAB。观测对象是持续吞吐，HCCL 每层重新同步时的关键路径另用真实链路核对。`--capture 目录` 可在以上命令尾部加入。
- 第二轮直接复用该命令，把参数换成 `--arms aa snake q_up q_down --iters 16 --rounds 2`。完成 V 诊断之后，再单独筛查等相位 Q 调度、Q/K 可逆指数移位。两组使用同一份 capture。
- 诊断 KV 用 `--arms kv1 kv16 kv128 --capture 目录`。同一排列作用 K、V，Q 不动。程序报告 raw 差异与 max_err，允许有限的不同结果进入诊断计时。出现差异的臂不通过逐位上线门禁。重排和反向缩放在计时区外，净差还需扣除 producer 成本。
- 两轮只作筛选。后续至少 8 个独立配对块，使用块级差值和置信区间，不能把同一 burst 的 16 次视作 16 个独立样本。若 A/A 的绝对偏差接近或超过 0.10 ms/L，优先控制温度、地址以及运行时抖动。收益小于 A/A 噪声时延长 burst 再判。若所有表示实验都小于 0.2 ms/L，停止从位翻转路线预支秒级收益。

### 第二步　2–12 小时，编译和淘汰

```bash
python3 build_v90_fa_qrow_tail16.py --jobs 3
torchrun --standalone --nproc_per_node=2 probe_v90.py \
  --cases ex1 ex2 ex3 --arms aa fold16 max32 --iters 24 --rounds 8 \
  --capture /path/to/one_capture_set
```

默认编译同一实验 .so 的三个臂。核对 `build/manifest.json` 的 has_ctrl51、编译优化开关、对象哈希和 built_arms。独立进程加载，避免同一个 Torch namespace 重复注册。优先测 fold16。合并条件为设备全有效行 RAW-INT16 一致、tail poison、有限性、换槽、多轮运行无错、慢 rank 的配对差显著为正。对照进入 `pre→FA→Post1`，再加入 #82，三例分别测。任何保位候选的非零位差立即淘汰。PULL 的自测要覆盖 remote offset、旧槽本地读者、RX 生命周期与单进程重复请求。

原版 `bench_v90_fa_qrow_tail16_npu.py` 形状写成 195/127/195，第二例会改变 dead-K 类别，且 gap=0 时仍逐次 synchronize、barrier、all_gather。实验包的 `probe_v90.py` 已使用 195/194/180 和生产 short_db 对照。CPU 可运行 `python verify_cpu.py`，要求支持 _Float16 的 g++。该模型在每 16 维 MAD 中只抽 0 和 15 两个分量，可验证多线程票据、边界、映射和输出哈希，无法证明真实 128 维算术和芯片性能。

在第 12 小时按真实整段测量重算缺口。若完整非 FA 已节约 0.200 s，则两 rank 的平均 FA 至少需减 2.611 ms/L 才足够 23.8，3.392 ms/L 才足够 23.5。再跑小改动之前，先定位尚未解释的层间间隙、慢 rank 偏斜、长尾或新的主通路机会。

### 第三步　12–24 小时，30B 验收

源码合规边界还需处理。当前本地引擎在 `_intra_req_cache` 中按形状保存 RoPE 表，在请求开始与 DiT 结束时清空。它在同一请求内跨 step 复用位置常量，内容是 rotary 表。按本次“零跨步缓存”的字面要求，严格验收构建应在每个 step 重建该表，跳过 `cache.get` 和第 5866 行的写回，保留当步内 48 层共享，独立复测耗时和哈希。另核对实机部署的 v22 源文件。此处是静态审查，尚无整包合规审计结论。[读取](<<workspace>/ascend-video-gen-competition/submission/LingBot-Video/src/distributed_tp2_engine.py:5792>) · [写回](<<workspace>/ascend-video-gen-competition/submission/LingBot-Video/src/distributed_tp2_engine.py:5866>) · [请求入口](<<workspace>/ascend-video-gen-competition/submission/LingBot-Video/src/distributed_tp2_engine.py:6131>) · [清空](<<workspace>/ascend-video-gen-competition/submission/LingBot-Video/src/distributed_tp2_engine.py:6270>)

1. 保持所有权重 BF16、13 个敏感模块 IEEE FP32，完整 8 步 × 48 层与全部有效头和 token。所有有效 K 都做 QK、softmax 和 PV。硬件布局变换后核对逻辑索引。逐步比较 QKV、FA、MoE、latent、VAE RGB8 和 MP4。测试额外长度、prompt 与 seed，禁止按内容选择实现。
2. 关闭 profile 与 stage sync。相同容器、同一服务进程、同一双 Die，三个正式 case 分别连续 5 次，按后 3 次计算 HTTP 发起到完整 MP4 接收的 9 次均值。三条历史指纹前缀为 `ffd73c900c7cd66b`、`e10ef28d97ea44ab`、`821289ecf170e258`。另用完整哈希、逐帧原始输出与双 rank 中间值确认。记录冷启动、重复热态和分位数。
3. 所有非逐位候选均需单独验证数学合规和全量质量，不能仅靠小样本 max_err。按本地配置跑 55 条 VBench，官方门槛 `0.7977×0.99=0.789723`，保留团队已验证的 0.804243 为内部参照。结果应同时满足约定的精度标准和速度标准。

假设材料 20 分、质量通过、采用本地评测配置，`score=100−80×T_Judge/135.74`。按历史估计 `T_Judge/T_Lab=0.961256`，86.467351 对应 22.9615 s Judge、23.8870 s Lab。23.8/23.5/23.2 s Lab 约为 86.517/86.687/86.857。目标 86.7 与 87.2 对应约 23.476 和 22.594 s Lab。线上硬件比例与最终评分以实际评测为准。

[原基准脚本](<local-scratch>/handoff_pack/v90_fa_qrow_tail16/bench_v90_fa_qrow_tail16_npu.py:35) · [CPU 模型简化](<local-scratch>/handoff_pack/v90_fa_qrow_tail16/verify_v90_fa_qrow_tail16_cpu.py:136) · [赛制和门槛](<local-scratch>/community_intel/eval_pre_repo/evaluation/config.json:1) · [历史校准比例](<local-scratch>/astra_nonfa_system_prompt.md:14)

## 6　本轮交付验证

- 独立包 `v90_power_probe.zip` 只提供实验源码和计时工具。生产仓库及原 handoff 包均未应用这些候选。SHA-256 为 `c960a835faedb87f705e62146f089f1fce02ab9deb63f48291b4953389e42872`。
- Windows 本地 g++ 三线程简化模型编译了原有 6 臂和 2 个新臂，7 组 fixture 通过，覆盖 MONO、SPAN、BNSD、NaN dead-K、M0/M16 和事件排空。另测 16,384 个行最大值获胜位置、三形状 Q map 双射与相位、三种 KV 同置换、64,514 个可安全双向移位的 BF16 模式及带符号零。 已复核五个 V 刺激保持 Q/K 和 pad，原输入未被原地修改。
- 实验包尚无 bisheng 编译、910C 实测、v90 专属 PMU、30B 复测或新 VBench 结果。上文硅片数据均来自工作区日志。候选的 W、J 和视频收益为明确假设下的等效量或历史测量，不能用作新成绩。

