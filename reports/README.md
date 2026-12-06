# `reports/` 实验索引

> 本文件是 `lmr_infer_dll/reports/` 的导航入口，不是结论来源。
> 每个子目录是一次独立实验的可复现交付物（README + report.html + tools/ + frozen/ + bench/），
> 数字以目录内 CSV 与 README 为准；本文件只做「哪个实验、回答什么、结论落在哪、能否用」的索引。

---

## 0. 一句话

六次实验回答同一个问题：**limr_aebad / limr_print / limr_zipper2 这套 TRT 引擎，能不能更准、能不能更快。**
结论是：精度侧确实有一条 **~1.6–2× 的 FP16 提速路径（fp16_minfix）**，但放行需要产线签字；
性能侧**没有便宜的提速点**（aux streams 无效、可分离高斯只到数学证明、现网数值策略 R0 已是 TF32）。

---

## 1. 总览

| 实验目录 | 行动编号 | 日期 | 回答的问题 | 一句话结论 | 状态 |
|---|---|---|---|---|---|
| [trt_precision_profiling/](trt_precision_profiling/README.md) | —（审计） | 2026-10-15 | 文件名带 `fp16` 的引擎到底是什么精度？瓶颈在算力还是访存？ | 实为 **FP32 存储 + TF32 计算**；Student 56.4%、33×33 高斯单层 9.07%、算力仅峰值 34%；fp16 各变体全部不可用（672 全 NaN，`notail` 直接构建失败） | 完成·只读审计 |
| [trt_fp16_debug/](trt_fp16_debug/README.md) | **H1-E** | 2026-10-15 ~ 10-16 | fp16 为什么（672）全 NaN、（1120）指标崩？ | 余弦链 `Σa² × Σb²` 溢出 fp16 上限 65504：672 首爆 `stage2.0/conv_3x3`（2970 个 Inf），1120 首爆 `/model/Mul_7`（Inf÷Inf→0→1−cos=1，无 NaN，静默过分割 IoU 0.605） | 定论·产线真机未验证 |
| [trt_fp16_minfix_validation/](trt_fp16_minfix_validation/README.md) | **H1-F1** | 2026-10-17 | fp16_minfix 走真实 DLL 路径能否替代 fp32？ | 三语料标签翻转 **0/59、0/48、0/48**，\|Δscore\| ≤ 0.022989；但有三个限定（见 §4.3），且 1120 无评测集精度验证 | 候选·待产线签字 |
| [tensorrt_aux_streams/](tensorrt_aux_streams/README.md) | — | 2026-10-14 ~ 10-15 | `setMaxAuxStreams` 能否提速？ | 672 上 A3 只快 2.4%（30.09 vs 30.83 ms），1120 上 A3 反而慢于默认 2 条（85.28 vs 83.54 ms），而 device 显存 260→**1806 MiB**、727→**4980 MiB** | 完成·维持默认 2 条 |
| [trt_module_latency/](trt_module_latency/README.md) | **H009** | 2026-11-12 | 1120 的模块耗时排序、单层热点、尾延迟由谁主导？ | 端到端 P50 **90.65 / P95 92.86 ms**、10.8–11.1 img/s；Student 55.41%（49.056 ms）> Teacher 17.30% > Decoder 16.27% > 异常图 9.82%；**尾延迟是系统级抖动**，非单模块主导 | 完成·本轮不优化 |
| [trt_precision_boundary/](trt_precision_boundary/README.md) | **H1-PB** | 2026-11-12 | 误差零点在哪？首个偏差落在哪个张量？最小保护集是几个节点？ | 现网 R0 不是真值（vs 真 FP32 最坏 0.023533）；F2（fp16_minfix）双锚点 6/6 全过；**三个保护簇在 672 全部承重、零冗余**；F1 与全部单簇消融、BF16 均否 | 完成·候选待签字 |

时间上先有 10-14~10-17 的四份，后有 11-12 的两份；编号 H1-E / H1-F1 / H1-PB 属同一精度主线，H009 属性能主线。

---

## 2. 依赖关系（读之前先看这里）

```
trt_precision_profiling  审计：引擎真实精度 = FP32 + TF32，谁是瓶颈
        │
        ▼
trt_fp16_debug           根因：fp16 为什么溢出，最小修复保护哪些节点（28 / 4）
        │
        ▼
trt_fp16_minfix_validation  验证：minfix 走真实 DLL 是否可用（三条限定）
        │
        ▼
trt_precision_boundary   边界：真 FP32 零点、首爆点、消融矩阵、最小充分保护集

tensorrt_aux_streams     旁支：构建期并发流是否有收益（否）
trt_module_latency       旁支：H009 模块耗时/热点/尾延迟，数值口径显式引用 H1-PB 的 R0
（仓库根）docs/report/LiMR_延迟与显存综合分析.html   旁支：H009 延迟 × H023-H1（PyTorch 显存），探索性对照
（仓库根）zipper2_fp32_build/   旁支：11-18 交付 zipper2 真 FP32 引擎，不在本目录、同属引擎体系
```

**跨实验引用是硬约束**：H009 与 H1-F1 都明确锁定 A012（= H1-PB 的 `R0`）为数值基线，
F2 是候选、未验收，所以性能类实验测的始终是 R0，不能把 fp16 的速度拿来对比 fps。

---

## 3. 统一口径

| 项 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 3060 12 GB（sm_86, 28 SM） |
| 驱动 | 610.88（driver API 8.6） |
| TensorRT | 11.1.0 build 106（`C:\deps\TensorRT-11.1.0.106`，strongly-typed） |
| CUDA | 12.4（12040） |
| 默认 batch / Graph | batch = 1；CUDA Graph 默认关（graph 模式另测 −0.7 ms） |
| 默认数值策略 | **R0** = FP32 张量存储 + TF32 张量核（现网行为） |
| 被测 DLL | 生产 `D:\exe\lmr_infer.dll`；关键实验另用仓库构建 DLL 交叉核对 |
| 语料 | A012 冻结：8 张 workshop_1120 `.f32` + 48 帧真实产线 `.bgr`；H1-F1 另加 print1 59 张、workshop 48 张（672/1120） |
| 数字来源 | 报告数字均由脚本从 `bench/*.csv` 生成，无手工誊抄 |

---

## 4. 各实验要点

### 4.1 trt_precision_profiling（2026-10-15，审计）

- 四个 fp16 变体：`fp16_full`、`fp16_mixed`、`fp16_normfp32`（`fp16_notail` 构建失败）。
- **引擎名不可信**：`limr_print_672.fp16.*` 实测显存 260 MiB、逐元素与 fp32 一致 → 它是 FP32 级引擎；
  真 fp16 只需 97.8 MiB。
- 逐层合计 32.98 / 87.71 ms，无侵入 30.03 / 83.45 ms（672/1120）；Student 57.9 / 56.4%。
- 单层热点 `/model/Conv`（33×33 高斯）8.84 / 9.07%；SVD 秩 = 1、σ≈4.0，可分离重构误差 6e-10，
  拆成 33×1 + 1×33 后算术量降到 1/16.5 —— **仅数学证明，未建引擎验证**。
- fp16_full：672 全 NaN（451584 像素）、1120 IoU 0.605。

### 4.2 trt_fp16_debug（2026-10-15 ~ 10-16，根因）

- fp16 上限 65504，而 LayerNorm 平方步实际到 **5.4e8**、范数积 **2.6e6**。
- 672 的首爆点是 `stage2.0/block/conv_3x3/Conv`（2970 个 Inf）；1120 一路干净到 `/model/Mul_7`。
- **1120 更危险**：Inf 被 `Inf/Inf=0 → 1−cos=1` 洗白，输出无 NaN、`pred_label` 仍为 1，但掩膜过分割 1.65×。
- 最小修复：672 保 28 节点、1120 保 4 节点为 fp32；`fp16_minfix` 20.21 / 44.12 ms（fp32 为 32.15 / 86.59 ms），
  IoU 0.9596 / 0.9692。
- 同一 fp16 ONNX 在 ORT 上数值正常 → **不是转换错误，是 TRT 执行期溢出**。

### 4.3 trt_fp16_minfix_validation（2026-10-17，验证）

- 三条必须与「0 翻转」一起读的限定：
  1. **0 翻转 ≠ 裕度充足**：1120 最贴阈值样本余量 0.0065 < 该臂最大偏差 0.0176，存活靠偏差符号；
  2. **672 掩膜系统性偏小 5~6%**（print1 76/76、workshop 96/96 全部变小，中位面积比 0.9399 / 0.9500）；
  3. **print1 指标饱和**（fp32 参考本身 AUROC/AUPR/F1Max = 1.0），可迁移证据是偏差带而非 AUROC。
- `mask_mode 0/1` 在本语料上**不是独立对照轴**：图内 `Greater(anomaly_map, 0.5)` 与 DLL 侧
  `threshold=0.5` 数学等价；已补 `--threshold` 并做阈值扫描证明参数确实生效。
- R/B 通道顺序问题**既未验证也未证伪**：语料 107 张逐张 `max|R−B| = 0`，对调后输入逐字节相同。
- 掩膜一致性旧口径（全图像素分母）给出 0.0621%，按掩膜并集归一化后是 **3.3747%**（最大 7.4627%）。
- 未覆盖：AeBAD_S 与 `aebad_s_1120` checkpoint 不在本地 → 1120 只能做产线帧一致性；print1 无像素级 GT。

### 4.4 tensorrt_aux_streams（2026-10-14 ~ 10-15）

| 臂 | 672 engine_gpu 均值 | 1120 engine_gpu 均值 | device 显存 (MiB) 672 / 1120 |
|---|---|---|---|
| P（TRT 默认，实际 2 条） | 30.498 ms | **83.537 ms** | 260 / 727 |
| A0（0 条） | 30.834 ms | 85.091 ms | 260 / 727 |
| A1 | 31.628 ms | 87.162 ms | 351 / 1027 |
| A2 | 31.337 ms | 85.820 ms | 437 / 1219 |
| A3 | **30.091 ms** | 85.282 ms | 1806 / 4980 |

- 结论：A3 只在 672 上快 2.4%，1120 反而慢于 P；显存 7×/7×。数值一致（map ≤1.4e-3，label 全同）。
- 672 的 graph 模式另测 29.7 ms、DLL 端到端 35.2 ms。

### 4.5 trt_module_latency（H009，2026-11-12）

- 预注册 6 条假设（采集前冻结）：M1 Student > 50%、M2 模块排序、M3 高斯单层 5–10%、
  S1 Student 内 stage 排序、T1 尾延迟非单模块主导、I1 插桩扰动 5–20% 且输出逐位一致。
- 结果：**3 Supported + 3 Partially Supported、0 Rejected**；插桩扰动仅 +1.93%、8/8 输出逐位一致。
- B1 模型边界 P50 89.22（Python）/ 88.09（C++）；B2 全路径 P50 90.65、P95 92.86；残差 0.449 ms（0.51%）。
- P95/P50 = 1.016–1.026，慢迭代 +3.43 ms，Student 占增量 51.5% ≈ 其均值占比 → 系统级抖动。
- 本轮**不提出、不实施任何优化**。

### 4.6 trt_precision_boundary（H1-PB，2026-11-12）

- 臂：R0 `tf32_ref`（现网）、R1 `fp32_true`（`clear_flag(TF32)`，真零点）、F1 `fp16_full`、F2 `fp16_minfix`，
  外加 A1（LN 平方 17 节点）、A2（余弦范数 6）、A3（首爆 Conv 5）及其两两组合、BF16 探针。
- R0 vs 真 FP32 最坏 \|Δscore\| = 0.023533（workshop@672）→ **现网基线本身不是真值**。
- F2：两锚点 × 三语料 × 两 mask_mode **6/6 全过**，vs 真 FP32 最坏 0.016436（小于现网自身偏差）。
- 最小充分保护集 = F2 全 28 节点，**过度保护 = 0**；672 上任何真子集都不过容差。
- F1：672 有 101/166 行出现非有限值；1120 静默失真 0.573489、2/48 翻转。
- BF16：sm_86 + TRT 11.1 构建失败（`bf16 ConvTranspose` 类型推断），不纳入矩阵。
- `bench/verification.json` 31/31 通过；容差 `frozen/tolerance_v2.yaml` 仍是**提案、未验收**，不据此放行。

---

## 5. 结论可信度分级

| 级别 | 内容 | 可引用方式 |
|---|---|---|
| **定论（可复现、数字入 CSV）** | 引擎真实精度 = FP32+TF32；fp16 溢出根因与首爆点；aux streams 无收益；模块占比与尾延迟归因；R0 偏差带；最小保护集 28 节点 | 可直接写进设计/汇报 |
| **候选（数据齐、未签字）** | fp16_minfix 上线；1120 的 4 节点保护集（证据厚度弱于 672） | 必须带「待产线签字」限定 |
| **提案（未确认）** | 容差门限（`tolerance_v2.yaml`）、A012 容差 | 不能作为放行依据 |
| **已否** | fp16_full、fp16_mixed、fp16_normfp32、fp16_notail（构建失败）、BF16、单簇消融 A1/A2/A3 | 不要在后续实验里重试，除非前提变化并写明 |
| **悬空** | 可分离高斯（只到数学证明）；R/B 通道顺序（语料不可观测）；H023-H1 原始数据；1120 评测集精度 | 引用时必须写明未验证 |

---

## 6. 证据与产物约定

每个实验目录的常见结构（个别实验略有差异，如 `tensorrt_aux_streams/` 把 CSV 放在目录根部、
`trt_module_latency/` 用 `pre_registration.md` + `manifest.json` 代替 `design.md`）：

```
README.md           结论、设计、结果、证据边界、复现步骤（人读入口）
report.html         单文件离线报告（数字由 tools/ 从 CSV 生成）
design.md / pre_registration.md / architecture_audit.md   实验前冻结的设计与假设
frozen/             冻结契约、容差、版本、样本清单（结论可追溯的根）
bench/              实测 CSV 原始行 + 自动生成的 md 表
tools/              可复算脚本（每个都带 --help）
engines/ exp_onnx/ tensors/ cache/   大件，按 .gitignore 不入库
```

**大件不入库的规则**（见仓库根 `.gitignore` 注释）：`*.engine`、实验 ONNX、逐张量 dump、裸 BGR 缓存
合计 1 GB+，由 `frozen/versions.json` 与 `engines/*.json` 里的 sha256 + 构建配置重建。
`*.json` 元数据必须保留——它记录引擎来源 ONNX 的哈希、精度策略、TRT/CUDA 版本、构建耗时。

---

## 7. 缺口与待办

1. **H1-F1 缺 1120 的评测集精度验证**（AeBAD_S 不在本地），只有产线帧一致性；`print1` 无像素级 GT。
2. **fp16_minfix 未签字、未接生产**：落盘前的硬约束是 `d:\exe\params.cfg` 的引擎路径与四个尺寸参数必须同步改，
   否则 `lmr_create` 返回 NULL 且 LiMR 被**静默禁用、不报错**（见 H1-F1 README 第 5 节）。
3. **现网仍指旧引擎**：`d:\exe\params.cfg` 当前为 `limr_aebads.fp32.224x224`、`f_LiMR_Enble=0`。
   `d:\exe\lmr.log`（2026-10-12 起，14602 帧）只加载过 `limr_print_672.fp16.672x672`（10-12 调试）
   与 `limr_zipper2_672.fp32.672x672`（11-18 调试），**1120 这一代从未在客户端配置里生效**。
4. **现场与 bench 口径未对齐**：`lmr.log` 里 `lmr_ms`（仅 DLL 调用，见 `clientX20260213ok/IPP/LiMRBridge.cpp:685`）
   在 zipper2 672 fp32 运行中最近 500 帧均值 83.1 ms / P50 78.8 ms，而 bench 上 672 fp32 的 DLL 端到端是
   35.2–36.5 ms。差 2× 的原因未查明（输入尺寸、client 侧竞争、调试构建都可能），引用性能数字前必须先对齐口径。
5. **H009/H1-PB 两份报告尚未提交**：工作区当前在分支 `exp/trt-precision-boundary`，
   `reports/trt_precision_boundary/`（除 `.gitignore`）与 `reports/trt_module_latency/` 都是 untracked；
   H009 的计时工具也留在工作区：`CMakeLists.txt` 有未提交的 `limr_layer_profile` 增量、`tools/limr_layer_profile.cpp` untracked。
   `master` 上没有这些内容——**换机器/克隆会直接丢失两份最新实验**。
6. **H023-H1（PyTorch 显存剖析）原始数据未落盘**，只存在于 `docs/report/LiMR_延迟与显存综合分析.html`。
7. **可分离高斯未实现**：只证明可省该层约 94% 算术，未建引擎、未测精度。
8. **根目录 3 组模型产物无清单**（`limr_aebad_1120` / `limr_print_672` / `limr_zipper2_672` 的 onnx+engine）。

---

## 8. 新增实验登记模板

新增一次实验时，按以下顺序补：

1. 目录名用主题式小写：`trt_<主题>/`（不要在已有目录里追加新实验）。
2. 先写 `design.md` 或 `pre_registration.md`（问题、臂、冻结判据），**在任何正式计时/采集之前冻结**。
3. 结果写入 `bench/*.csv`（原始行）+ `frozen/`（契约、版本、容差）。
4. `report.html` 与 README 里的数字由脚本生成，禁止手工誊抄。
5. 大件按 `.gitignore` 排除，只留 sha256 元数据。
6. 在本文件 §1 总览表加一行，并在 §5 标注结论级别（定论/候选/提案/已否/悬空）。
7. 与索引同一提交：索引和报告分两次提交会让下一个人先踩一遍同样的坑。
