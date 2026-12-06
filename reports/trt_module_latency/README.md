# H009 行动报告：limr_aebad_1120 固定模型推理的模块耗时与尾延迟（A012 冻结口径）

> **一句话结论**：在 RTX 3060 + TensorRT 11.1.0.106、生产部署 DLL 的固定模型（`limr_aebad_1120`，输入 1×3×1120×1120）上，**Student（encoder）占可归属层累计时间的 55.41%，是唯一占比过半的模块组**；单层最大热点是异常图生成里的 **33×33 高斯平滑 `/model/Conv`（9.00%）**；**尾延迟不是某个模块的局部异常**（P95/P50 仅 1.02–1.03；慢迭代增量按模块看 Student 占 51.5%（≈其 55.4% 均值占比，按占比分配）、子模块级最大 20.5%，31 个子模块 19 正 12 负）——它更像全局/系统级抖动叠加在原本就大的模块上。预注册 6 条假设：3 条 Supported、3 条 Partially Supported、0 条 Rejected。
>
> 状态：**只做测量与假设验证，未提出、未实施任何优化**。A012（精度边界）**尚未验收**（容差仍为提案）；本轮数值策略取 A012 的 R0（现网行为：FP32 存储 + TF32 计算），不涉及 F2 候选。**语料非 AeBAD-S 评测协议**（数据集缺失，见 §11）。
> 预注册（采集前冻结）：[pre_registration.md](pre_registration.md) sha256 `2B2AE3A8AA20D0710D2E2D6F6127B693C683F6386FC7BF7F2FF7C4FB86F2B79A`。
> 资产/环境审计：[manifest_assets.json](manifest_assets.json)、[provenance.md](tools/_audit/provenance.md)、[hashes.txt](tools/_audit/hashes.txt)。

---

## 1. 范围与前提（用户 2026-11-12 确认）

| 项 | 取值 |
|---|---|
| 目标链路 | **生产部署链路**：`lmr_infer.dll` + TensorRT 引擎 `limr_aebad_1120`（输入 1×3×1120×1120） |
| 数值策略 | A012 = `reports/trt_precision_boundary`（H1-PB）的 R0 `tf32_ref`：FP32 张量存储 + TF32 张量核计算 = 现网行为；F2（fp16_minfix）为候选、未验收，本轮不测 |
| 样本 | A012 冻结语料：8 张 `workshop_1120` 引擎输入 `.f32`（B1/模块）；48 张真实产线帧 `.bgr`（B2 全路径） |
| 明确不做 | 优化措施、架构替换、完整重训、DLL 上线、四档分辨率扩展、跨数据集/跨 GPU 外推 |
| AeBAD-S | 数据集与 `aebad_s_1120` checkpoint 独立复核均**缺失**（I: 未挂载、H:/LiMR-/datasets 无 AeBAD、output_limr 只有 448/768）→ 本轮结论只覆盖“固定模型 + A012 冻结语料”，**不得外推为 AeBAD-S 域结论** |

---

## 2. 冻结对象与环境

| 对象 | 路径 | sha256（前 12） | 字节 |
|---|---|---|---:|
| 生产引擎（B1/B2 主） | `H:\trans\limr_aebad_1120.fp16.1120x1120.onnx-b63b56eaa37c1cb6.engine` | `62802f11d82d` | 128,214,204 |
| 详细引擎（模块剖析） | `reports/trt_precision_profiling/engines/limr_aebad_1120_default_detailed.engine` | `fc67cff14156` | 129,659,908 |
| ONNX | `H:\trans\limr_aebad_1120.onnx` | `cc9f77aabd38` | 103,403,365 |
| 部署 DLL（B2 主） | `D:\exe\lmr_infer.dll` | `ac7e3c1cf541` | 151,552 |
| 仓库构建 DLL（B2 交叉核对） | `H:\trans\lmr_infer_dll\build\Release\lmr_infer.dll` | `601daa3a8a19` | 155,136 |
| A012 契约 | `reports/trt_precision_boundary/frozen/contract_v2.json` | `2c72037b45b9` | 9,017 |
| A012 容差（提案） | `reports/trt_precision_boundary/frozen/tolerance_v2.yaml` | `68b879f2b06e` | 7,835 |

环境：NVIDIA RTX 3060 12 GB（sm_86，UUID `GPU-47a69aea-79aa-4b5e-c567-31a65f2a2735`），驱动 610.88，WDDM，非独占（桌面进程 0.67–1.8 GB）；TensorRT 11.1.0.106（`C:\deps\TensorRT-11.1.0.106` + `run_1120/_trtpy` 解包 wheel）；CUDA runtime：**DLL/C++ 链 12.4 (12040)，Python/torch 链 12.6（torch 2.8.0+cu126 自带 12060）**；Python 3.12.6；Windows 11 25H2 26200.9457；i7-11700 / 32 GB。详见 `manifest_assets.json`。

引擎 IO：`input [1,3,1120,1120] fp32` → `pred_score [1] fp32`、`pred_label [1] bool`、`anomaly_map [1,1120,1120] fp32`、`pred_mask [1,1120,1120] bool`。引擎内建预处理：Resize 1120→1280 + CenterCrop 1280→1120 + ImageNet mean/std（`/pre_processor/export_transform/*`）。DLL 侧：整帧 BGR H2D → NPP resize 到 1120×1120 → layout/255 → 引擎 → 4 输出回拷 → 同步。

---

## 3. 方法与口径（采集前冻结于 pre_registration.md）

### 3.1 三个边界（分开报告，不混口径）

| 边界 | 定义 | 计时 | 计时窗口 |
|---|---|---|---|
| **B1 模型边界** | device 输入张量 → 模型 4 输出（不取回 host） | CUDA Events（同 stream，enqueue 前后） | 不含 H2D、不含 host 预处理；含引擎内建预处理与 aux streams 并发 |
| **B1-C++ 对照** | 同上，C++ 直连 TRT（与 B1 相同边界，验证 harness 影响 + 作为插桩扰动的同 harness 底） | CUDA Events | 同上 |
| **B2 全路径** | 高分辨率 BGR 帧（host）→ DLL 返回 mask/score/label（host） | `perf_counter` 包住 `lmr_infer`（接口内部同步；空调用开销 2.4–3.8 µs，可忽略） | 含 H2D + NPP resize + layout/255 + 引擎 + 回拷 + 同步；不含读盘/解码/指标/可视化 |

### 3.2 采样协议（冻结）

- 3 组独立进程（每次重新加载引擎/CUDA context）；每组 **预热 30 + 正式 200** 次（C++ profiled 预热 20）；batch=1（1 张图/次）。
- 输入：B1 循环 8 张冻结 `.f32`；B2 循环 48 帧 `.bgr`。组间交替 B1→C++base→C++prof→B2 以摊薄温度漂移；每组前后记录 `nvidia-smi` 快照（`raw/gpu_states.csv` 只覆盖 g3 时段 8 条；g1/g2 的快照在 `raw/run_measurements*.log` 的 `[gpu:…]` 行）。
- **排除规则**：只排除预热，200 次正式点**未剔除任何点**；未出现 rc≠0/非有限输出，无异常中止。原始逐迭代数据全部保留在 `raw/`。
- 吞吐按实际计时窗口：`images/s = 200 / Σt`（batch=1）。

### 3.3 模块归属（父子、inclusive/exclusive、残差）

层→模块归属取 kDETAILED 引擎 Inspector 的 `Metadata: [ONNX Layer: …]`（463 层全部有归属，0 个未归类、0 个重名层）。模块树与代码命名对应：

```
引擎
├─ 引擎内置预处理       /pre_processor/export_transform/*（Resize/Cast/Sub/Div）
├─ Teacher              /model/teacher/feature_extractor/layer{1,2,3}（ResNet34 特征层；含 conv1+pool）
├─ Student（encoder）   /model/encoder/stem, stage0..stage4
│    └─ 每个 stage 内：stageN 卷积块；stage2/3/4 另含 local_rep（局部表示重建）
│       与 global_rep（MobileViTv2 线性注意力/全局表示重建；代码 layer_3/4/5 对应 stage2/3/4）
├─ Decoder / FPN        /model/decoder/bottomup_conv.{0,1,2}（反卷积上采样“重建路径”）
│                       + conv_proj.{1,2,3}（1×1 侧向投影 + 3×3 depthwise，输出 3 个尺度特征）
├─ 异常图生成           /model 顶层：余弦残差(3 尺度) → Resize 上采样到 1120² → 尺度融合(Add)
│                       → Pad → 33×33 高斯平滑 /model/Conv
├─ 分数/掩码后处理      /post_processor/*：Flatten+ReduceMax → pred_score → 阈值 → pred_mask（4 层）
├─ 跨模块融合           一个 TRT 融合层同时服务多个模块（3 层：Decoder 的 Conv_LayerNorm 融合块）
└─ 调度/同步            signal/wait（16 层，非计算，profiled 时间 0）
```

- **Inclusive** = 模块（含子模块）全部层时间之和；**Exclusive** = inclusive − 已归属子模块。只有 Student 有嵌套子模块：inclusive 49.056 ms，子模块合计 49.056 ms，**exclusive ≈ 0**（无嵌套外的自有耗时）。Teacher/Decoder/异常图/后处理不嵌套，两者相同。
- **占比分母** = 同组全部 profiled 层时间累计（含数据重排/跨模块融合/调度）；占比使用同批采样（3 组）的累计时间计算。模块分位数（P50/P95）来自逐迭代模块时间分布，**不相加还原总 P95**；总 P95 一律取 B1/B2 逐迭代墙钟。
- **未归属残差**：profiled 墙钟均值 88.974 ms − 全部层累计均值 88.524 ms = **+0.449 ms（0.51%）**；aux streams 下逐层时间本就可能重叠，残差不分配给任何模块。
- **数据重排（Reformat）**：共 18 层（B1 引擎 463 层中的 `Reformatting CopyNode`：预处理 3 + Student 13 + Teacher 1 + Decoder 1）按“服务对象”归入所属模块，不单列；其耗时已含在模块值内。

### 3.4 插桩与输出一致性护栏

- 模块剖面：C++ 直连 TensorRT + `IProfiler`（TRT 11.1 的 Python binding 未暴露 `setProfiler`，已实测），引擎为详细引擎；profilered 与 unprofiled 各 3 组。
- 输出一致性：同引擎同一 8 张冻结输入，`profiler=0/1` 两种模式各 dump 全部 4 个输出张量做逐位比较；生产引擎 vs 详细引擎做数值差异量化；DLL 全路径 vs 引擎边界只在 8 个同源帧上做口径衔接（预处理实现不同，见 §7.3）。

---

## 4. 无 profiler 基准（全部数字来自 `raw/`，脚本 `tools/analyze.py`）

### 4.1 基准总表（每组 200 次，batch=1）

| 口径 | 组 | P50 (ms) | P95 (ms) | mean (ms) | min–max | 吞吐 (img/s) |
|---|---|---:|---:|---:|---|---:|
| **B1 Python（生产引擎）** | g1 | 89.222 | 91.293 | 89.194 | 86.27–92.96 | 11.21 |
| | g2 | 90.296 | 91.940 | 90.245 | 87.80–92.64 | 11.08 |
| | g3 | 88.071 | 89.486 | 88.169 | 86.70–90.57 | 11.34 |
| **B1 Python（详细引擎，等价性）** | g1 | 89.241 | 91.068 | 89.252 | 85.97–92.28 | 11.20 |
| **B1 C++（详细引擎）** | g1 | 88.100 | 89.902 | 88.199 | 85.58–90.79 | 11.34 |
| | g2 | 88.088 | 89.946 | 87.990 | 85.02–90.74 | 11.36 |
| | g3 | 86.487 | 87.857 | 86.533 | 84.93–88.75 | 11.56 |
| **B2 DLL（部署件 D:\exe）** | g1 | 92.617 | 95.008 | 92.685 | 89.94–97.46 | 10.79 |
| | g2 | 90.648 | 92.863 | 90.602 | 87.63–94.79 | 11.04 |
| | g3 | 90.328 | 92.265 | 90.322 | 87.87–92.98 | 11.07 |
| **B2 DLL（仓库构建件，交叉核对）** | g1 | 90.518 | 92.826 | 90.601 | 87.79–93.39 | 11.04 |

组间中位与范围：B1-Python P50 中位 **89.222**（88.071–90.296，极差 2.5%）；B1-C++ P50 中位 **88.088**（86.487–88.100，1.9%）；B2 部署件 P50 中位 **90.648**（90.328–92.617，2.5%）。吞吐约 **10.8–11.6 img/s**（B1 11.1–11.6；B2 10.8–11.1）。

> 口径说明：B2 是“批=1”的单帧全路径延迟，吞吐按实际计时窗口换算；**没有**把批延迟除以 batch 冒充分项延迟（本轮 batch=1，仍显式声明）。B1-Python 与 B1-C++ 的 1.0–2.3 ms 差异（P50 差 1.12–2.21 ms、mean 差 1.00–2.26 ms）来自 harness（torch 事件/legacy stream + CUDA 12.6 runtime vs C++ + CUDA 12.4），不是引擎差异（见 §4.6）。

### 4.2 全路径 vs 模型边界（口径衔接）

以组中位 P50 计：**B2 (90.648) − B1-Python (89.222) = +1.43 ms（+1.6%）**；**B2 (90.648) − B1-C++ (88.088) = +2.56 ms（+2.9%）**。该差值即 H2D + NPP resize + layout/255 + 4 路回拷 + 同步的非模型开销（随帧尺寸变化，见 4.3）。`lmr_infer` 的空调用开销下限 2.4–3.8 µs，可忽略；`lmr_create`（引擎加载+缓冲分配）381–436 ms，属一次性成本，不计入单帧延迟。

### 4.3 B2 按帧尺寸（3 组合并；48 帧 = 1624×600 12 帧 / 1624×1240 12 帧 / 2592×1600 6 帧 / 2592×2048 18 帧，循环）

| 帧尺寸 | 每帧像素 | 组 P50 范围 (ms) | 组 P95 范围 (ms) | n（3 组） |
|---|---:|---|---|---:|
| 1624×600 | 0.97 MP | 89.17–91.25 | 90.44–92.68 | 168 |
| 1624×1240 | 2.01 MP | 89.60–92.42 | 91.06–93.58 | 144 |
| 2592×1600 | 4.15 MP | 90.65–93.01 | 92.21–95.46 | 72 |
| 2592×2048 | 5.31 MP | 91.61–93.86 | 92.79–95.48 | 216 |

帧越大 → H2D/NPP 开销越大 → 全路径越慢（大帧比小帧 P50 高约 2–3 ms），与“模型边界与输入帧尺寸无关”一致。

### 4.4 峰值显存（分开报告，不混用）

| 口径 | 数值 | 说明 |
|---|---|---|
| B1 Python torch allocator | peak allocated **121.3 MiB**，peak reserved **150.0 MiB** | 8 张输入 + 4 输出 + 临时；**不含** TRT 引擎自身 device memory |
| 生产引擎 device memory | **677.1 MiB**（`device_memory_size_v2` = 709,990,400 B） | TRT 声明值，单列 |
| 详细引擎 device memory | **727.3 MiB**（762,675,200 B） | 比生产引擎多 50 MiB（融合差异） |
| B2 DLL 设备级 | 创建后设备已用增量 **862 MiB**（`cudaMemGetInfo`：11255→10393 MiB） | 含引擎 677 MiB + context/workspace；接口每次调用不增长 |
| 设备总量/余量 | 12288 MiB；采集时余量约 10.2–11.3 GiB（非独占，桌面进程占用） | 见 `raw/gpu_states.csv` |

### 4.5 组间噪声与漂移

- 组内标准差 0.73–1.45 ms（0.8–1.6%）；组内 P95/P50 = 1.016–1.023（B1）/1.021–1.026（B2）。
- **组间漂移大于组内尾部**：同一口径 3 组的 P50 极差 1.9–2.5%，而组内 P95/P50 只有 ~2%。`nvidia-smi`/运行日志快照显示采集期间温度 42→67 °C、功耗 35→141 W、SM 时钟在 1777/1890/1905/1920 MHz 间变化（`raw/gpu_states.csv` 只覆盖 g3 时段，g1/g2 见 `raw/run_measurements*.log`），`b1_prod g1` 组内前/中/后三分位中位数为 87.65/89.59/90.19 ms（热+时钟爬升），这解释了 g1 偏高与组间差异。
- 所有正式采集中**没有**出现 rc≠0、非有限输出（`raw/*_meta.json` 的 `nonfinite=0`），未剔除任何迭代。

### 4.6 生产引擎 vs 详细引擎（详细引擎代表生产引擎）

- 性能：同一边界（B1-Python）P50 89.222 vs 89.241 ms（差 0.02%）；B1-C++ 88.10/88.09/86.49 vs 生产引擎 89.22/90.30/88.07（跨 harness 差 1–2.5%，见 §4.1 口径说明）。
- 数值（同 8 张冻结输入，均无插桩）：`anomaly_map` max|Δ| **1.68e-3**、`pred_score` max|Δ| **6.43e-4**、mask 分歧像素最多 **255 / 1,254,400（0.02%）**、Jaccard 分歧 ≤ **0.0011**、label 翻转 **0**、非有限 **0**。
- 结论：详细引擎在性能与数值上均可代表生产引擎（差异远小于 A012 提案容差），因此**模块归属与排序取自详细引擎**，端到端数字取自生产引擎/部署 DLL。

---

## 5. 模块耗时表（Q1；profiled 3 组 × 200 迭代）

### 5.1 模块组表

| 模块组 | 层数 | 调用次数/迭代 | mean (ms) | P50 (ms) | P95 (ms) | 占比（同批累计） | 组间占比范围 |
|---|---:|---:|---:|---:|---:|---:|---|
| **Student（encoder）** | 337 | 337 | 49.056 | 48.654 | 49.614 | **55.41%** | 55.40–55.43% |
| **Teacher（ResNet34）** | 34 | 34 | 15.317 | 15.099 | 15.928 | 17.30% | 17.28–17.31% |
| **Decoder（FPN）** | 41 | 41 | 14.401 | 14.220 | 15.498 | 16.27% | 16.22–16.30% |
| **异常图生成** | 20 | 20 | 8.695 | 8.507 | 9.644 | 9.82% | 9.81–9.83% |
| 跨模块融合（Decoder 融合块） | 3 | 3 | 0.607 | 0.483 | 0.985 | 0.69% | 0.67–0.69% |
| 引擎内置预处理 | 8 | 8 | 0.388 | 0.377 | 0.424 | 0.44% | 0.43–0.45% |
| 分数/掩码后处理 | 4 | 4 | 0.062 | 0.061 | 0.068 | 0.07% | 0.07–0.07% |
| 调度/同步（signal/wait） | 16 | 16 | ~0 | ~0 | ~0 | 0.00% | 0.00% |
| **合计** | 463 | 463 | **88.524** | — | — | 100% | — |

- 分母 = 全部层累计（含数据重排、跨模块融合、调度）；墙钟均值 88.974 ms，残差 +0.449 ms（0.51%）。
- 占比在 3 组间极稳（最大极差 0.083 pp 出现在 Decoder，其余 ≤0.032 pp），说明**模块排序与占比不受组间时钟/温度漂移影响**；绝对值随组波动（见 §4.5）。

### 5.2 父子归属与 inclusive/exclusive（只有 Student 有嵌套）

| 层级 | 值 |
|---|---|
| Student inclusive | **49.056 ms**（55.41%） |
| Student 子模块合计 | 49.056 ms（stage0 4.548 + stage1 11.705 + stage2 13.355 + stage3 10.904 + stage4 7.785 + stem 0.759） |
| Student exclusive | **≈0 ms**（无嵌套外的自有耗时） |
| Teacher | 无嵌套，inclusive = exclusive = 15.317 ms（layer3 6.467 + layer2 4.166 + layer1 3.528 + conv1/pool 1.156） |
| Decoder/FPN | 无嵌套，inclusive = exclusive = 14.401 ms（上采样路径 10.403 + 侧向投影路径 3.998） |
| 异常图生成 / 后处理 | 无嵌套，inclusive = exclusive（8.695 / 0.062 ms） |

### 5.3 子模块表（耗时降序，mean/P50/P95 单位 ms）

| 模块 | 子模块 | 层数 | mean | P50 | P95 | 说明 |
|---|---|---:|---:|---:|---:|---|
| Student | **stage1**（layer2，560² 高分辨率卷积） | 16 | **11.705** | 11.625 | 12.764 | Student 内最大子模块 |
| 异常图生成 | **平滑（33×33 高斯）** | 1 | **7.971** | 7.709 | 9.154 | 单层最大热点（Pad 为独立层，单列 0.038 ms，未融合进该层） |
| Student | stage2.global_rep（线性注意力） | 73 | 7.570 | 7.150 | 8.783 | stage2 = layer3 |
| Student | stage3.global_rep | 111 | 7.208 | 6.831 | 8.367 | stage3 = layer4 |
| Teacher | layer3 | 14 | 6.467 | 6.062 | 7.697 | ResNet34 /16 特征 |
| Decoder | bottomup_conv.2（反卷积 140²→280²） | 5 | 6.079 | 5.698 | 7.331 | 上采样重建路径 |
| Student | stage4（layer5 主块） | 14 | 5.080 | 4.725 | 6.304 | /32 特征 |
| Student | stage2（layer3 主块） | 14 | 4.845 | 4.533 | 6.003 | |
| Student | stage0（layer1） | 9 | 4.548 | 4.208 | 5.839 | 560² |
| Teacher | layer2 | 11 | 4.166 | 3.905 | 5.379 | |
| Teacher | layer1 | 7 | 3.528 | 3.308 | 4.652 | 280² |
| Student | stage3（layer4 主块） | 12 | 3.213 | 2.994 | 4.257 | |
| Decoder | bottomup_conv.1（反卷积） | 4 | 2.972 | 2.799 | 4.017 | |
| Student | stage4.global_rep | 75 | 2.530 | 2.422 | 3.162 | |
| Decoder | conv_proj.3（280² 输出投影） | 9 | 1.994 | 1.863 | 3.149 | |
| Decoder | bottomup_conv.0（反卷积 35²→70²） | 4 | 1.352 | 1.234 | 2.299 | |
| Decoder | conv_proj.2（140²） | 9 | 1.216 | 1.066 | 1.746 | |
| Teacher | conv1+pool（stem） | 2 | 1.156 | 1.089 | 1.495 | |
| Student | stage2.local_rep | 5 | 0.940 | 0.865 | 1.312 | |
| Decoder | conv_proj.1（70²） | 10 | 0.788 | 0.719 | 1.154 | |
| Student | stem | 2 | 0.759 | 0.708 | 1.038 | |
| 跨模块融合 | Decoder+异常图 | 2 | 0.525 | 0.422 | 0.890 | |
| 异常图生成 | 余弦残差（3 尺度） | 14 | 0.500 | 0.505 | 0.528 | |
| Student | stage3.local_rep | 3 | 0.483 | 0.440 | 0.738 | |
| 引擎内置预处理 | — | 8 | 0.388 | 0.377 | 0.423 | Resize+归一化/格式 |
| Student | stage4.local_rep | 3 | 0.175 | 0.171 | 0.182 | |
| 异常图生成 | 尺度融合 Add | 1 | 0.101 | 0.098 | 0.127 | 3 尺度相加 |
| 异常图生成 | 上采样 Resize×3 | 3 | 0.085 | 0.080 | 0.102 | 到 1120² |
| 异常图生成 | 填充（Pad） | 1 | 0.038 | 0.038 | 0.038 | 33×33 卷积的 replicate padding |
| 跨模块融合 | Decoder+异常图+Teacher | 1 | 0.082 | 0.061 | 0.069 | |
| 分数/掩码后处理 | tail 4 层 | 4 | 0.062 | 0.061 | 0.068 | Flatten/ReduceMax/阈值/Clip |
| 调度/同步 | signal/wait | 16 | 0.000 | 0.000 | 0.000 | 非计算，profiled 计时为 0 |

按代码命名对应：Student `stage0..stage4` = `LiMREncoder` 的 `layer_1..layer_5`；`local_rep/global_rep` 是该 stage 内的局部/全局表示重建分支；`Decoder.bottomup_conv.*` = `FPN.bottomup_conv`（ConvTranspose2d 上采样重建）；`conv_proj.*` = `FPN.conv_proj`（1×1 + Conv_LayerNorm + 3×3 depthwise）；Teacher `layer1/2/3` = `layers_to_extract_from`；异常图 = `LiMRModel._compute_anomaly_map` 的余弦残差→上采样→尺度相加→Pad→33×33 高斯；后处理 = ONNX `/post_processor`（pred_score/pred_label/pred_mask）。

### 5.4 单层热点 Top-10（占总 profiled 累计）

| # | mean (ms) | 占比 | 模块 | 层 |
|---:|---:|---:|---|---|
| 1 | **7.971** | **9.00%** | 异常图生成 | **`/model/Conv`（33×33 高斯，单通道 dense conv）** |
| 2 | 3.487 | 3.94% | Student | `__myl_IotaCastReshCastGathGathReshSubMulMean_myl260_1`（位置编码/均值融合块，stage4.1 全局表示） |
| 3 | 2.683 | 3.03% | Decoder | `bottomup_conv.2.0/ConvTranspose`（140²→280²） |
| 4 | 2.651 | 2.99% | Decoder | `__myl_SubMulMoveMean_myl342_2`（Conv_LayerNorm 融合块） |
| 5 | 1.842 | 2.08% | Decoder | `bottomup_conv.1.0/ConvTranspose`（70²→140²） |
| 6 | 1.786 | 2.02% | Student | `__myl_MoveMulLtSele_myl21_0` |
| 7 | 1.597 | 1.80% | Student | `stage1.0/block/exp_1x1/Conv`（560²） |
| 8 | 1.541 | 1.74% | Student | `stage1.1/block/exp_1x1/Conv` |
| 9 | 1.518 | 1.71% | Student | `stage2.0/block/exp_1x1/Conv` |
| 10 | 1.498 | 1.69% | Student | `stage1.1/block/red_1x1/Conv + Add` |

> 完整 463 层见 `results/top_layers.csv`。**注意**：单层耗时受 2 条 aux streams 重叠影响，排序用于定位，不用于“省掉某层能省多少 ms”的算术。

### 5.5 总时间归属核对

- 全部层累计均值 88.524 ms；profiled 墙钟均值 88.974 ms；**残差 +0.449 ms（0.51%）**，不分配给任何模块。
- 模块合计 100.00% 覆盖 463 层，无“未归类”层（0 个）。
- 与无插桩 B1-C++（88.09 ms 中位 P50）对照：profiled 均值 88.97 ms 略高，属插桩扰动（§7.1）。

---

## 6. 尾延迟与慢迭代（Q2）

### 6.1 无插桩尾部分布（每组的 P95/P50）

| 口径 | g1 | g2 | g3 | 说明 |
|---|---:|---:|---:|---|
| B1 Python（生产引擎） | 1.023 | 1.018 | 1.016 | P95−P50 ≈ 1.4–2.1 ms |
| B1 C++（详细引擎） | 1.020 | 1.021 | 1.016 | P95−P50 ≈ 1.4–1.9 ms |
| B2 DLL（部署件） | 1.026 | 1.024 | 1.021 | P95−P50 ≈ 1.9–2.4 ms |

> 全路径/模型边界的尾部都只有 **~1.6–2.6%**；最大单点（max）比 P95 再高 0.5–2.5 ms。**这是“短尾”**，不是长尾（无 >1.5×P50 的离群迭代）。

### 6.2 慢迭代分解（同一迭代关联；profiled 3×200=600 迭代合并）

slow = 墙钟 ≥ P95（31 次，5.2%）；typical = |T−P50| ≤ 1 ms（310 次）。slow 均值 91.950 ms vs typical 88.522 ms → **Δ = +3.428 ms**。

**模块树口径（预注册判定用的粒度：Student/Teacher/Decoder/异常图/… 为“模块组”）**：

| 模块组 | slow mean (ms) | typical mean (ms) | Δ (ms) | 占 Δ 贡献 | 贡献/均值占比 |
|---|---:|---:|---:|---:|---:|
| **Student** | 50.583 | 48.818 | **+1.765** | **+51.5%** | 0.93 |
| 异常图生成 | 9.373 | 8.652 | +0.721 | +21.0% | 2.14 |
| Teacher | 15.815 | 15.242 | +0.574 | +16.7% | 0.97 |
| Decoder(FPN) | 14.508 | 14.309 | +0.199 | +5.8% | 0.36 |
| 跨模块融合 | 0.578 | 0.607 | −0.029 | −0.8% | — |
| 引擎内置预处理 | 0.413 | 0.393 | +0.020 | +0.6% | — |
| 分数/掩码后处理 | 0.062 | 0.062 | +0.0003 | +0.009% | — |

**子模块口径（补充粒度）**：

| 子模块 | slow mean (ms) | typical mean (ms) | Δ (ms) | 占 Δ 贡献 | 模块 P95/P50 |
|---|---:|---:|---:|---:|---:|
| 异常图生成/平滑(33×33) | 8.622 | 7.919 | +0.704 | +20.5% | 1.187 |
| Student/stage0 | 5.173 | 4.510 | +0.663 | +19.3% | 1.388 |
| Student/stage3.global_rep | 7.784 | 7.139 | +0.645 | +18.8% | 1.225 |
| Teacher/layer1 | 4.028 | 3.485 | +0.542 | +15.8% | 1.407 |
| Student/stage2 | 5.332 | 4.793 | +0.539 | +15.7% | 1.324 |
| Teacher/layer2 | 4.443 | 4.144 | +0.299 | +8.7% | 1.378 |
| Decoder/bottomup_conv.0 | 1.621 | 1.337 | +0.284 | +8.3% | 1.863 |
| Student/stage2.global_rep | 7.344 | 7.556 | −0.212 | −6.2% | 1.228 |
| Student/stage4 | 4.869 | 5.071 | −0.202 | −5.9% | 1.334 |
| Teacher/layer3 | 6.255 | 6.440 | −0.185 | −5.4% | 1.270 |

- **模块级**：Slow 增量中 **Student 占 +51.5%（1.765 ms）**，恰好与它 55.4% 的均值占比相当（贡献/占比 = 0.93，≈按占比分配）；异常图生成 21.0%（2.14× 其占比，平滑层放大最明显）、Teacher 16.7%（0.97×）、Decoder 5.8%（0.36×）。按预注册“单一模块贡献 ≤40% 为支持、40%–60% 为部分支持”的判据，Student 51.5% 落在**部分支持**区间——但这不是 Student 自身“变慢”，而是它本来就占 55.4%。
- **子模块级**：最大单子模块贡献 20.5%（平滑层）；31 个子模块中 19 个正贡献、12 个负贡献（stage2.global_rep −6.2%、stage4 −5.9%、layer3 −5.4% 等），slow/typical 膨胀率从 −4.0% 到 +21.2%（bottomup_conv.0 最高）——**增量分散、正负混合**，不是“所有模块一起按同一比例膨胀”。
- 贡献排序≈模块大小 × 各自膨胀率：平滑层相对膨胀最明显（约 2.3× 其占比），Student/Teacher 近似按占比，Decoder 低于占比。


### 6.3 慢迭代形态（为什么是全局抖动）

- 慢迭代在 200 次序列中**散布**，但存在连续簇：`b1_prod g1` 的 159–179 这个 21 个索引的窗口内出现 7 次慢迭代（该组 11 次慢迭代有 7 次集中于此）；`cpp_base g2` 的 171–191 窗口内出现 5 次（该组 11 次中的 5 次）。与后台进程/时钟/温度事件一致，而非固定位置。
- 组内漂移（前/中/后三分位：g1 87.65→90.19 ms）本身就与 P95−P50（~2 ms）同量级甚至更大 → **组间/时段级抖动 > 迭代级尾部**。
- 结论与 §6.2 一致：尾延迟来源是**全局/系统级抖动**（GPU 时钟/温度/桌面进程共享/OS 调度），叠加在原本就大的 Student、Teacher、Decoder、平滑层上；不是某个模块的局部行为。

### 6.4 Q2 结论

**造成慢迭代与 P95 尾延迟的不是某个模块的局部异常**：按模块树口径，Student 占慢迭代增量 51.5%，但这与它 55.4% 的均值占比相当（≈按占比分配）；异常图生成 21.0%（平滑层放大最明显，约 2.3× 其占比）、Teacher 16.7%、Decoder 5.8%；子模块级最大贡献 20.5%，31 个子模块中 19 正 12 负。无插桩下 P95/P50 仅 1.02–1.03，慢迭代呈散布+连续簇，组内时段漂移与尾部同量级 → 来源是**全局/系统级抖动**，不是某个模块自身变慢。若按绝对毫秒排序“尾延迟绝对贡献”，顺序为：33×33 高斯平滑 > Student stage0 > stage3.global_rep > Teacher layer1 > Student stage2 —— 与均值占比排序基本同构，**不构成新的“尾延迟瓶颈模块”**。

---

## 7. 插桩扰动与输出一致性

### 7.1 有/无插桩的计时扰动（同引擎、同协议、3 组）

| 组 | base P50 (ms) | profiled P50 (ms) | P50 膨胀 | P95 膨胀 | mean 膨胀 |
|---|---:|---:|---:|---:|---:|
| g1 | 88.100 | 90.595 | **+2.83%** | +2.40% | +2.71% |
| g2 | 88.088 | 88.165 | +0.09% | −0.76% | +0.14% |
| g3 | 86.487 | 88.157 | +1.93% | +1.86% | +1.95% |

中位膨胀 **+1.93%**（P50），均值 +1.60%。＜预注册预测的 5–20%：本协议每次迭代都做 event 同步，IProfiler 的额外扰动被限制在个位百分比；g1 的 2.83% 与当时温度/功耗较高（91–140 W）混叠，单组无法分离，故以 **3 组中位 +1.93%** 作为扰动口径。该量级小于组间漂移（1.9–2.5%），**不改变模块排序与占比结论**。

### 7.2 有/无插桩的输出一致性（同引擎、同 8 张冻结输入）

- `anomaly_map`、`pred_score`、`pred_mask`：**8/8 输入逐位一致**（bitwise equal），shape 完全一致、非有限值 0、label 翻转 0、mask 分歧像素 0。
- 结论：**IProfiler 插桩未改变推理路径、数值策略或模型状态**。

### 7.3 其它一致性检查（口径衔接，不作为验收门限）

| 对照 | 结果 | 解释 |
|---|---|---|
| 生产引擎 vs 详细引擎（同输入，无插桩） | max\|Δscore\| 6.43e-4；max\|Δmap\| 1.68e-3；mask 分歧 ≤255 px（0.02%）；Jaccard ≤0.0011；翻转 0；非有限 0 | 两次构建的差异，远小于 A012 提案容差；详细引擎可代表生产引擎 |
| DLL 全路径 vs 引擎边界（同源 8 帧） | max\|Δscore\| **0.0210**；max mask Jaccard 分歧 **0.2017**；分歧像素最多 51,812；翻转 0；非有限 0 | 输入字节不同（cv2 INTER_LINEAR vs NPP 的 1120 resize，已知 ≤1 LSB 输入差）；1120 模型 mask 边界对输入敏感；**A012 容差只适用于同输入字节的引擎对照**，不适用于跨预处理对比（若机械套用，mask Jaccard 0.2017 会超过提案门限 0.15——这正是不能跨口径套用的原因）。生产输出以 DLL 全路径为准 |
| 部署 DLL vs 仓库构建 DLL | P50 90.52 vs 90.33–92.62 ms（在组间波动内）；两者 ABI 4/4 导出相同 | 构建来源不同（见 §11），性能无可分辨差异 |

---

## 8. 预注册假设验证

| ID | 预注册假设（摘要） | 判定 | 证据与解释 |
|---|---|---|---|
| **H9-M1** | Student 占比最高且 >50% | **Supported** | 55.41%（3 组 55.40–55.43%），排名 1；见 §5.1 |
| **H9-M2** | 排序 Student > Teacher > Decoder > 异常图 > 后处理 | **Supported** | 观测 Student(55.41) > Teacher(17.30) > Decoder(16.27) > 异常图(9.82) > 跨模块融合(0.69) > 预处理(0.44) > 后处理(0.07)；前四名完全一致 |
| **H9-M3** | `/model/Conv` 是最大单层，占比 5–10% | **Supported** | 单层第 1，占 9.00%（7.971 ms / 88.524 ms） |
| **H9-S1** | Student 内部前三 = Stage2/3/1，且 Stage4>Stage0>Stem | **Partially Supported** | 前三集合正确（stage2 13.36 > stage1 11.71 > stage3 10.90 ms），但次序为 stage2>**stage1**>stage3（预测 stage2>stage3>stage1）；stage3 与 stage1 仅差 1.16 pp，按预注册“两两差 <2 pp 视为并列/部分支持”判部分支持。后半序 stage4(7.79)>stage0(4.55)>stem(0.76) 与预测一致。原因：stage1 在 560² 上的高分辨率卷积+访存层比预测更重 |
| **H9-T1** | 尾延迟无单一模块主导；P95/P50∈[1.05,1.20]；单模块贡献≤40% | **Partially Supported** | 归因部分成立但需分粒度：**模块级 Student 贡献 +51.5%**（落预注册 40%–60% 部分支持区间，与其 55.4% 占比相当≈按占比分配）、异常图 21.0%、Teacher 16.7%、Decoder 5.8%；子模块级最大 20.5%，31 子模块 19 正 12 负。**量级预测不成立**：实测 P95/P50 **1.03**（无插桩 1.016–1.026），尾部小于预测区间 → 部分支持 |
| **H9-I1** | 插桩扰动 +5–20%，输出不改变 | **Partially Supported** | 输出逐位一致（8/8，强支持）；但扰动仅 **+1.60%（中位 +1.93%）**，低于预测 5–20% → 数值护栏成立、量级预测不成立 |

---

## 9. 分别回答两个问题

**① 哪个模块耗时占比最高？**
- **Student（encoder）55.41%**，其中最大子模块是 **stage1 11.71 ms（560² 高分辨率卷积）** 与 **stage2/3 的 global_rep 注意力路径 7.57/7.21 ms**；Student 内部次序 stage2(13.36) > stage1(11.71) > stage3(10.90) > stage4(7.79) > stage0(4.55) > stem(0.76)。
- 其后：Teacher 17.30%（layer3 6.47 最大）、Decoder/FPN 16.27%（上采样路径 10.40 + 侧向投影 4.00）、异常图生成 9.82%（**平滑单层 7.97 ms 占 9.00%**）、跨模块融合 0.69%、预处理 0.44%、后处理 0.07%。
- 单层第一热点：**`/model/Conv`（33×33 高斯平滑）9.00%**；它虽然只有一个卷积，却是全引擎最大的单层固定开销。

**② 哪些模块造成慢迭代及 P95 尾延迟？**
- **没有单一模块“造成”尾延迟**。P95/P50 仅 1.02–1.03（无插桩），慢迭代（≥P95）相对典型迭代多 3.43 ms。按模块级：Student +1.765 ms（51.5%，≈其 55.4% 占比）、异常图生成 +0.721 ms（21.0%，平滑层放大最明显）、Teacher +0.574 ms（16.7%）、Decoder +0.199 ms（5.8%）；子模块级最大 20.5%，31 个子模块 19 正 12 负（−4.0%~+21.2%）。即**增量分散、正负混合，没有某模块自身异常膨胀**；Student 之所以绝对贡献最大，只是因为它本来就占 55.4%。
- 慢迭代呈散布+连续簇，且组内时间漂移（~2.5 ms）与尾部（~2 ms）同量级 → 尾延迟来源是**全局/系统级抖动**（时钟/温度/后台占用），不是模块内部行为；按绝对毫秒看，尾增量主要落在“本来占比就大”的模块上。

---

## 10. 与 A012 / 旧一轮剖析的关系

- 本轮数值策略按 A012 `contract_v2.json` 的 R0（现网行为）执行，未采用 F2 候选；A012 的容差文件是**提案、未验收**，本轮只用其 5 条门限作为“测量设施不改数值”的护栏（同输入引擎对照中偏差为 0，远严于门限）。**本轮不构成放行依据，不决定精度策略。**
- 与 2026-10-15 `reports/trt_precision_profiling`（trtexec 层剖析）对照：旧一轮 1120 模块占比 Student 56.4%、Teacher 17.4%、Decoder 15.8%、后处理 9.4%，最大层 `/model/Conv` 9.07%；本轮 55.41%、17.30%、16.27%、9.82%、9.00%。**排序一致、量级差 ≤1.0 pp**（Student 0.98 pp、Decoder 0.49 pp、后处理 0.42 pp），本轮是更严格协议（3 组独立进程、逐迭代原始数据、P50/P95、尾部分解、插桩/输出一致性护栏）下的复测；差异主要来自分组边界（本报告把 `/post_processor` 4 层单列）与采样波动。

---

## 11. 已知限制与缺口（必须与结论同读）

1. **非 AeBAD-S 协议**：语料是 A012 冻结的真实产线帧（8 张 1120 引擎输入 + 48 帧全路径），不是 AeBAD-S 数据集；AeBAD-S 数据集与 `aebad_s_1120` checkpoint 独立复核均缺失。本报告只对“limr_aebad_1120 固定模型 + 同尺寸输入”成立，不宣称 AeBAD-S 域。
2. **生产配置不一致**：`D:\exe\params.cfg` 当前 LiMR 指向 224 模型且 `f_LiMR_Enble=0`；`D:\exe\lmr.log` 13 次 engine loaded 全为 672 引擎（最新 10-14）→“1120 引擎是否在产线生效”为 **unverified**。本报告测的是“部署 DLL + 卡片指定的 1120 固定模型”能力，不等于当前产线已用该引擎。
3. **DLL 两个构建件**：部署件 `ac7e3c1c…` 151,552 B 与仓库构建件 `601daa3a…` 155,136 B 不同（构建 commit/日志无记录；导出 ABI 4/4 相同）。主测部署件，仓库件仅 1 组交叉核对（P50 90.52 vs 90.33–92.62，组间波动内）。
4. **引擎不可逐位复现**（A012 已记录）：生产引擎与详细引擎是两次构建，输出差异极微但不逐位相同；详细引擎 device memory 多 50 MiB。引擎名含 `fp16` 但 TRT 11 不设 `kFP16`，R0 实为 FP32 存储 + TF32 计算（A012 逐层 tactic 证据）。
5. **aux streams 与 profiler**：引擎有 2 条辅助流，逐层时间可重叠（本机 profiled 累加与墙钟差 +0.5%，说明重叠与打点扰动大致抵消）；profiler 会同步化执行，Q2 的模块分解只在“profiler 协议下”成立，已用无插桩尾部交叉核对。
6. **CUDA runtime 双版本**：B1-Python 走 torch 自带 CUDA 12.6 runtime，B1-C++/B2-DLL 走 CUDA 12.4(12040)；跨 harness 的 1–2.5% 差异包含该因素，未单独拆分。
7. **GPU 非独占**：桌面进程占 0.67–1.8 GB、温度 42→67 °C、时钟 1777–1920 MHz 波动；未锁频、未独占。组间波动（1.9–2.5%）应视为环境噪声下限，不是引擎属性。
8. **单 GPU / 单 TRT 版本 / 单 model size**：RTX 3060 12GB、TRT 11.1.0.106、input 1120 固定；不外推到其他硬件、其他分辨率（四档）或其他模型（print_672 未测）。
9. **输入为 8bit 灰度产线帧**（A012 已证 107 张严格灰度）；彩色通道语义不在本轮范围。
10. **A012 未验收**：其 tolerance 为提案；本轮不构成放行/验收依据。

---

## 12. 偏离预注册记录

1. **采集中断与续跑**：正式采集驱动在第 1 轮全部主组完成后，因可选的 B2-repo 交叉核对加载 `cudart64_12.dll` 失败而中止（exit 1）；主组数据完整，修复脚本后以 `-From 2 -To 3` 续跑第 2/3 轮，随后单独补跑 B2-repo 1 组。轮内交替顺序未变；跨轮存在时间间隔，已由 `raw/gpu_states.csv` 记录。
2. **B2-repo 组位置**：原计划在第 1 轮内，实际在修复后单独运行（仅交叉核对，不影响主结论）。
3. **g1 profiled 的扰动读数偏高（+2.83%）**：该组运行时温度/功耗较高（91–140 W，g2/g3 为 ~98% 利用率但温度相近），与时钟状态混叠；扰动以 3 组中位 +1.93% 报告。
4. **模块归属修正**：`/post_processor` 命名空间的 4 层从“跨模块融合/未归类”改归“分数/掩码后处理”（来源：跨模块融合 2 层 layer 461/462 + 未归类 1 层 layer 459 reformat + 异常图生成边界 1 层 layer 460）；这是按预注册 §3.3 的“属主优先”原则修正，修正后后处理 0.062 ms（0.07%），异常图生成 8.695 ms（9.82%）。不改变 Q1/Q2 结论。
5. **B1-Python 采用 torch CUDA Events**（更快落地），并额外用 B1-C++（同 B1 边界、CUDA 12.4）交叉核对；两者差异（1–2.5%）已单列，不隐藏。
6. **额外运行 1 组 B2-repo 交叉核对**（预注册已允许“仓库构建件 1 组交叉核对”）。
7. **模块表分母**：`share_of_attributed` 与 `share` 相同（本报告所有层均有归属，无未归类残差层），仅调度层耗时为 0。

---

## 13. 复现入口

前置：`PATH` 加 `C:\deps\TensorRT-11.1.0.106\bin`；`PYTHONPATH` 加 `H:\trans\lmr_infer_dll\run_1120\_trtpy`；Python 用 `H:\LiMR-\.venv\Scripts\python.exe`；C++ 计时工具已随仓库构建（`build/Release/limr_layer_profile.exe`，源码 `tools/limr_layer_profile.cpp`，CMake 目标 `limr_layer_profile`）。

```powershell
# 0) 结构映射（采集前登记用；无计时）
python reports\trt_module_latency\tools\structure_map.py
python reports\trt_module_latency\tools\structural_agg.py

# 1) 正式采集（3 轮、交替 B1/B1-C++/profiled/B2；约 8 分钟）
powershell -NoProfile -ExecutionPolicy Bypass -File reports\trt_module_latency\tools\run_measurements.ps1

# 2) 汇总与判定（从 raw/ 原始 CSV 生成 results/）
python reports\trt_module_latency\tools\analyze.py
python reports\trt_module_latency\tools\report_numbers.py

# 3) 独立复核（可选）
python reports\trt_module_latency\tools\_verify\scripts\verify.py          # 独立重算（result-verifier 生成，Lead 收纳）
python reports\trt_module_latency\tools\_verify\scripts\readme_check.py    # README 数字/叙述核对

# 4) 单文件离线 HTML 报告（本 README → report.html，无外部依赖）
python reports\trt_module_latency\tools\make_report_html.py
```

原始数据：`raw/b1_prod_g{1,2,3}.csv`、`raw/cpp_base_g{1,2,3}_iter.csv`、`raw/cpp_prof_g{1,2,3}_iter.csv`（+`_layers.csv` 逐层逐迭代）、`raw/b2_g{1,2,3}.csv`、`raw/b2_repo_g1.csv`、`raw/dumps/`、`raw/gpu_states.csv`。汇总：`results/`。

---

## 14. 产物清单

| 产物 | 路径 | 说明 |
|---|---|---|
| 预注册 | [pre_registration.md](pre_registration.md) | 采集前冻结（sha256 见首部） |
| 资产/环境清单 | [manifest_assets.json](manifest_assets.json) | 19 项 artifacts + 冻结输入清单、14 条 known_gaps；逐项 sha256 见 `tools/_audit/hashes.txt`（75 行） |
| 协议 manifest | [manifest.json](manifest.json) | 环境/引擎/样本/预热/重复/边界/复现入口 |
| 结构映射 | `raw/layer_module_map_aebad_1120_detailed.csv`、`results/structure_summary_*.json`、`results/structure_by_submodule.json` | 463 层→模块 |
| 原始计时 | `raw/*.csv`、`raw/dumps/`、`raw/gpu_states.csv` | 逐迭代/逐层/输出二进制 |
| 基准表 | `results/baseline_groups.json` | 5 个臂 × 11 组（主臂各 3 组；b1_det 1、b2_repo 1；B2 含帧尺寸分层） |
| 模块表 | `results/module_table.csv`、`results/module_table_groups.json`、`results/submodule_table.csv`、`results/top_layers.csv` | 含占比/分位数/波动 |
| 尾部 | `results/tail_analysis.json`（含 `by_module`）、`results/tail_attribution.csv`、`results/tail_by_module.csv` | 慢迭代同迭代分解（模块级 + 子模块级） |
| 扰动/归因 | `results/perturbation.csv`、`results/attribution.json` | 残差 0.449 ms |
| 一致性 | `results/consistency.json` | 插桩/引擎/DLL 三组对照 |
| 假设判定 | `results/hypothesis_check.json` | 6 条判定 |
| 审计 | `tools/_audit/{provenance.md,hashes.txt}` | 只读 provenance |
| 独立复核 | `tools/_verify/` | 见 `verify_notes.md` |
| H009 证据草稿 | [H009_evidence_update.md](H009_evidence_update.md) | 供 TickTick/证据面板更新 |
| **HTML 报告** | [report.html](report.html) | 单文件离线（由本 README 渲染；`tools/make_report_html.py`） |

> 报告数字全部由 `tools/analyze.py` 从 `raw/` 原始 CSV 生成（无手工誊抄）；`tools/report_numbers.py` 可重放本报告引用的数值。`results/tail_by_module.csv` 与 `tail_analysis.json` 的 `by_module` 段给出模块级尾增量。

---

## 15. 独立复核

- 复核人：`result-verifier`（共享任务 task-2；只读 raw/results/README，用独立脚本重算，未复用 `analyze.py` 逻辑，未运行 GPU 基准）。
- 产物：[verify_metrics.json](tools/_verify/verify_metrics.json)（22 项数据重算 + 76 项 README 表格核对 + 21 项叙述核对 + unverified 清单）、[verify_notes.md](tools/_verify/verify_notes.md)；复核脚本收纳于 `tools/_verify/scripts/`。
- 数据侧结论：**19 PASS / 3 WARN / 0 FAIL**。基准 186 个字段、模块表、子模块表、尾延迟分解、插桩扰动、三组一致性（含二进制逐位比较）与 `results/` 全部一致（最大偏差 0）；唯一差异是占比分母取 iter CSV 4 位小数 `sum_layer_ms`（逐层全精度少 2.1e-6 ms → share 差 ≤1.3e-8），无实质影响。
- README 核对（对 17:41 版）：表格 76 项中 73 项一致、叙述 6 PASS / 15 WARN / **0 FAIL**，未发现编造数字，6 条判定与 `hypothesis_check.json` 一致，DLL-vs-引擎未被误当验收门限。
- 3 个 WARN 均为“预注册预测未命中”的事实（不是数据错误）：无插桩 P95/P50=1.0158–1.0258（预测 1.05–1.20）、插桩扰动 +1.60%（预测 5–20%）、DLL-vs-引擎 Jaccard 0.2017 超 A012 提案 0.15（预注册已声明不适用）。
- 复核提出的实质问题已在本版修正：①尾延迟改按模块树粒度报告（Student 51.5%，子模块最大 20.5%），不再写“所有大模块同比例膨胀”；②慢迭代簇数字改为 7 次≥P95 / 21 索引窗口；③`myl260_1` 注释改 stage4.1、Pad 独立层单列、§5.3 补 3 行；另修正 §10 ≤1.0 pp、§3.3 Reformat 18 层、§5.1 极差 0.083 pp、2 处 min–max 舍入、§14 哈希/臂数、§3.2/§4.5 出处、§12.4 来源、§13 复核脚本路径。
- 未核验项（复核注明 unverified，本报告已标注）：1120 引擎在当前产线是否生效、温漂对 g1 扰动 +2.83% 的因果、两份 DLL 的构建 commit、A012 容差验收状态。
