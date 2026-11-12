# 敏感算子 / 精度边界证据链 —— 设计规格

- **状态**：设计已获用户口头确认（2026-11-12），本文为待审查的书面规格
- **分支**：`exp/trt-precision-boundary`
- **仓库**：`h:/trans/lmr_infer_dll`（引擎构建、DLL 路径对照、报告全部在此）
- **跨仓只读依赖**：`h:/LiMR-`（checkpoint / 数据集，本轮不训练、不改动）
- **不做**：DLL 上线、AeBAD-S 与跨数据集确认、重训对照、重开 RQ1

---

## 0. 这一轮要回答的问题

已有结论是「fp16_minfix 在 59/48/48 全量上 0 次标签翻转」。本轮不重复它，而是回答三个更底层的问题：

1. **误差零点在哪** —— 现有 ref 引擎是「FP32 存储 + TF32 计算」（[architecture_audit.md:21](../trt_precision_profiling/architecture_audit.md#L21)），不是一个已知的真值。必须先测出 ref 自身的偏差带，否则任何容差都是拍出来的。
2. **5~6% 从哪来** —— 672 上 fp16_minfix 掩膜 76/76、96/96 全部同向偏小（中位 0.9399 / 0.9500）。TF32 与 FP16 的**输入舍入尾数同为 10 位**（`NvInfer.h` kTF32 注释明示 10-bit mantissa，累加均为 FP32），二者主要差指数范围。若 ref 与 cmp 尾数同宽，则「范围」解释不了这个系统性方向偏差——它更可能来自未被提升的节点，或 Myelin 把 fp16/fp32 边界融合后的隐式类型改变。
3. **最小充分保护是哪几个节点** —— 672 的 minfix 提升 28 个节点、1120 提升 4 个。哪些是承重的、哪些是冗余的，目前没有消融证据。

---

## 1. 实验臂矩阵

全部走已冻结的裸 BGR 缓存与真实 DLL 路径（`limr_aux_bench --mode batch-dll`，同进程、同 CUDA stream、ref 与 cmp 读同一份字节）。

| 臂 | 标签 | 构成 | 现有产物 / 新构建 |
|---|---|---|---|
| **R0** | `tf32_ref` | 现成详细构建引擎 | 已有：`../trt_precision_profiling/engines/limr_{print_672,aebad_1120}_default_detailed.engine` |
| **R1** | `fp32_true` | 同一 fp32 ONNX，builder `clearFlag(BuilderFlag::kTF32)` 后构建 | **新构建**（见 §7） |
| **F1** | `fp16_full` | 全可转算子转 fp16，IO 保持 fp32 | 已有：`../trt_precision_profiling/engines/*.fp16_full_default.engine` |
| **F2** | `fp16_minfix` | 672 保 28 节点 / 1120 保 4 节点 | 已有：`../trt_fp16_debug/engines/*.fp16_minfix_default.engine` |
| **A1** | `abl_ln_sq` | 只把 LayerNorm 的 `Mul(x,x)` 这一簇保 fp32 | **新构建**，从 `make_minfix_onnx.py` 派生 |
| **A2** | `abl_cos_norm` | 只把余弦链的 `Mul(‖a‖²,‖b‖²)` 这一簇保 fp32 | **新构建** |
| **A3** | `abl_conv` | 只把首爆 Conv 通路保 fp32 | **新构建** |
| **A4** | `abl_all` | 等价于 F2（校验消融框架本身的正确性） | 复用 F2 产物，若重建则须与 F2 逐位一致 |
| **B1** | `bf16` | 条件性探针 | 见 §3 |

**臂数上限**：8 个新引擎（R1×2 个模型 + A1~A3×2 个模型，A4 复用 F2 产物）。每个引擎的构建参数与实际耗时逐条记录到 `frozen/versions.json`。

### 1.1 尺寸与语料

- `print1 @ 672`：59 张（train/good 15、test/good 5、test/defective 39）
- `workshop @ 672`：48 张
- `workshop @ 1120`：48 张
- `mask_mode` 0 与 1 各跑一遍；掩膜口径沿用 tolerance.yaml 中纠正过的定义。

---

## 2. 首偏定位方法

**不用**「找第一个 NaN/Inf」作为主判据——那只能抓到 fp16_full 的两种病理（672 响亮崩溃、1120 静默失真），抓不到 minfix 引发的那类未溢出偏差。改为**相对偏差抬头**：

```
对每个被 dump 的中间张量 t：
    rel(t)      = ‖x_arm(t) − x_R1(t)‖₂ / ‖x_R1(t)‖₂
    eps         = 2^-11                        # 10 位尾数的相对舍入界（fp16 / TF32 输入同宽）
    flag(t)     = max_abs_err(t) > 8 × eps × max|x_R1(t)|   # 8 倍为提案系数，写 tolerance_v2 时可调
非有限值单独统计：inf_count(t) / nan_count(t)，记为「溢出」，与「明显偏差」分开列
```

产出 `bench/first_divergence.csv`：`arm, tensor, node, op_type, rel_err, max_abs_err, inf, nan, is_first_flag`。

判定顺序：
1. 先算 R0 vs R1 —— 得到 **ref 的不确定带**（`uncertainty_ref`）。
2. 再算各 F/A 臂 vs R1 —— 得到相对真 FP32 的偏差。
3. `uncertainty_ref` 大于任何一臂的偏差时，说明当前 ref 本身比被测臂还"脏"，容差必须改锚（见 §4 的停止条件）。
4. `first_divergence.csv` 的 `is_first_flag` 行，与 `root_cause.md` 已有的首爆节点表交叉核对；不一致时以本轮实测为准并记录差异原因。

逐层实际执行精度用已有的 [parse_layerinfo.py](../../run_prec/parse_layerinfo.py) + Inspector kDETAILED 战术名复核，确认关掉 TF32 后卷积战术是否真的从 `tf32f32` 变成 `f32f32`（Myelin 融合可能保留 tensor core 路径，见 §6 风险 1）。

---

## 3. BF16 探针（条件性，不设必做）

B1 的纳入条件是**四关全过**，任一关失败即结案「sm_86 上不支持」，不做降级尝试：

| 关 | 检查 | 失败处理 |
|---|---|---|
| G1 导出 | 能否生成 bf16 类型权重的 ONNX（`onnxconverter-common` 不支持 bf16，需自写 Cast/初始化器改写） | 记 `unsupported: export` |
| G2 解析 | TRT 11.1 ONNX parser 能否接受该模型（`kBF16` 数据类型在 `NvInfer.h` 有声明，但 parser 覆盖面另行实测） | 记 `unsupported: parse` |
| G3 构建 | 能否 build 出引擎且不落回 fp32 | 记 `unsupported: build` |
| G4 跑通 | 单张输入能否产出非全零、非全 NaN 的输出 | 记 `unsupported: run` |

**为什么值得做**：BF16 与 FP32 同为 8 位指数，不会在 5e8（LayerNorm 平方峰值）上溢。它能把「范围失效」与「尾数精度失效」两类机制分开——这正是 `root_cause.md` 已定性但未定量的区分。若 G1~G4 全过，B1 参与 §5 的全部对齐指标；否则只在报告中留一行"不支持"，不占用后续矩阵。

---

## 4. 对齐指标与验收口径

### 4.1 四维对齐

| 维度 | 指标 | 口径来源 |
|---|---|---|
| 异常图 | 逐像素 rel 偏差、Jaccard 分歧率、掩膜面积比 | tolerance.yaml 中已纠正：**禁用** batch-dll 自带的 `mask_mismatch_pct`（分母整图，print1@672 上给出 0.0621%，正确值 3.3747%，差两个数量级） |
| raw image score | \|Δscore\| max / mean、决策翻转数、**贴近阈值余量** | 阈值 0.5 写死在 ONNX `/post_processor/Greater_1`，mask_mode 0 不可靠调阈值补偿 |
| 排序 | Spearman ρ、top-k（k=5/10）排序一致率 | 本仓库此前未测；分数偏差小但排序乱同样是检测风险 |
| 检测指标 | AUROC / AUPR / F1Max / 掩膜 IoU | 仅 print1 有图级标签；5 张 test/good 使指标饱和（1.0），结论中必须标注"不构成困难样本证据" |

### 4.2 验收条件（缺一不通过）

1. 每个 (语料 × 尺寸 × mask_mode × 臂) 组合都有行，行数对得上；缺行即判失败，不允许静默跳过。
2. 每臂给出非有限值计数（inf/nan），不允许只报翻转数。
3. `first_divergence.csv` 对每臂给出首个 flagged 节点；无 flagged 节点时明确写"全程未超 8×ulp"。
4. `uncertainty_ref` 必须报告，且与各臂偏差同表对比。
5. 最小充分保护集：求 `D ⊆ {LN 平方, 余弦范数, Conv}`，使全部样本满足冻结容差；报告 `|D|` 与 F2 的实际节点数之差（差值为「过度保护」量化）。
6. 每个臂给出 `保留 / 调整` 决定，并指明支撑它的 CSV 行；不得用"导出成功""少量 smoke"替代。
7. 全部数字由脚本从 `bench/*.csv` 生成，报告中不出现手工誊抄值。

### 4.3 停止条件（遇到即停下报告，不继续烧算力）

| 条件 | 动作 |
|---|---|
| R0 vs R1 的偏差带 > 0.05（拟议容差上限） | 立即停：说明现行 ref 不足以当零点，容差要重新锚定，属于需上报的结论 |
| `fp32_true` 单张耗时 > 2 s | 该臂限量到每语料 20 张，并在所有相关结论行标注子集范围 |
| BF16 任一关失败 | 按 §3 结案，不进入矩阵 |
| 关 TF32 后引擎构建失败 | 记录 parser/builder 报错原文，改用 `kOBEY_PRECISION_CONSTRAINTS` 等替代手段前必须先报告 |

---

## 5. 容差策略

产出 `frozen/tolerance_v2.yaml`，**双零点**：

```yaml
status: 提案，未获确认        # 与 v1 同：未经用户/产线负责人签字不得当放行标准
anchors:
  vs_tf32_ref:   {...}        # 与现网 ref 引擎比，用于"替换引擎会不会变行为"
  vs_fp32_true:  {...}        # 与真 FP32 比，用于"这个精度本身能不能用"
decision_basis: vs_fp32_true  # 显式写明放行依据取哪一套，不允许两套混用
```

v1 的 `proposed_tolerance`（0.05 / [0.75,1.10] / 0.15）作为**候选**而非起点，只有在本轮判别力复算通过后才沿用；若新臂使旧的判别力检查失效，必须重算并说明。

---

## 6. 目录与产物

```
reports/trt_precision_boundary/
├── design.md                     # 本文件
├── README.md                     # 结论摘要（结果出来后写）
├── report.html                   # 单文件离线报告，数字由 make_report.py 生成
├── frozen/
│   ├── contract_v2.json          # 复用 v1 契约字段，新增臂定义与零点声明
│   ├── tolerance_v2.yaml         # 双零点容差提案
│   ├── versions.json             # 引擎/ONNX/脚本 sha256 + 仓库 commit + 环境
│   └── dataset_manifest_*.jsonl  # 直接引用 ../trt_fp16_minfix_validation/frozen/ 的清单并校验 sha256
├── engines/                      # 本轮新建引擎 + 同名 .json 构建参数
├── exp_onnx/                     # 消融用 ONNX（不动生产文件）
├── tools/
│   ├── build_arms.py             # 统一构建（含 kTF32 clearFlag）
│   ├── make_ablation_onnx.py     # 从 make_minfix_onnx.py 派生的 A1~A3
│   ├── probe_bf16.py             # §3 四关探针
│   ├── run_matrix.py             # 调 limr_aux_bench batch-dll 跑全部臂
│   ├── first_divergence.py       # §2 逐张量相对偏差 + 首偏标记
│   ├── make_report.py            # CSV → md/html
│   └── (freeze_hash 不复制，直接调用 ../trt_fp16_minfix_validation/tools/freeze_hash.py)
└── bench/                        # 矩阵原始 CSV、首偏表、指标表
```

**不写进本目录**：裸 BGR 缓存沿用 `../trt_fp16_minfix_validation/cache/`（数 GB，已在 `.gitignore`），只在 `contract_v2.json` 里记路径与 sha256。

---

## 7. 构建与复现前置

- `C:\deps\TensorRT-11.1.0.106\bin` **必须在 PATH**，否则 `batch-dll` 静默退出、零输出（已在 v1 踩过）。
- Python 用 `h:/LiMR-/.venv/Scripts/python.exe`（Windows 原生，路径写 `h:/...` 而非 `/h/...`）。
- `msbuild build/limr_aux_bench.vcxproj -p:Configuration=Release -p:Platform=x64` 重编工具。
- **陷阱**：`convert_onnx_to_engine.py --fp16` 里的 `trt.BuilderFlag.FP16` 在 TRT 11 已不存在（`NvInfer.h` 枚举中 `kFP16`/`kINT8` 命中 0 次），该脚本的 fp16 分支是死代码；本轮 fp16 臂一律复用既有 ONNX 产物，不重跑该脚本。
- R1 构建脚本必须显式 `config.clear_flag(trt.BuilderFlag.TF32)`，并在引擎 `.json` 里记录该 flag 的实际状态；仅写"关掉了"不算证据。

---

## 8. 风险与缓解

| # | 风险 | 缓解 |
|---|---|---|
| 1 | 关 TF32 后 Myelin 融合策略改变，R1 与 R0 的**图结构**不同，比较对象从"精度"变成"引擎" | 用 Inspector 逐层导出两臂的层列表与战术名做 diff，把层差写进 `bench/layer_diff_R0_R1.csv`；层差较大时在结论里降级表述为"引擎级差异" |
| 2 | R1 用 SIMT fp32 卷积，82 层卷积变慢，全量 155 张 × 多臂耗时不可控 | 先测单张耗时；超 2 s/张触发 §4.3 限量 |
| 3 | 消融臂的 ONNX 改写引入非预期差异（A4 与 F2 不一致） | A4 必须先验证与 F2 **逐位一致**，否则消融框架不可信，先修框架再谈消融 |
| 4 | print1 指标饱和，检测影响无法从 AUROC 体现 | 以偏差带 + 掩膜判据 + 排序一致性为主证据，AUROC 只作旁证并标注饱和 |
| 5 | BF16 在 sm_86 的结论不外推到其他卡 | 报告首行写明"仅 RTX 3060 / sm_86 / TRT 11.1.0.106" |

---

## 9. 已知缺口

| 缺口 | 影响 | 本轮处理 |
|---|---|---|
| AeBAD-S 数据集与 `aebad_s_1120` checkpoint 均缺失（`/h/datasets` 只有 `material`；`output_limr` 只有 `aebad_s_448/768`） | 1120 腿只能用 workshop 实拍帧做一致性，无法在 AeBAD-S 上算指标 | 用户已确认本轮不阻塞，用现有两套语料；缺口写入 `contract_v2.json` 的 `known_gaps` |
| A006 / A008 协议笔记不在 `h:\trans`（全库 grep 0 命中） | 协议检查无法按笔记逐条复用 | 本轮以 `contract.json` + `tolerance.yaml` 的既有口径替代，并在文档中标注"协议检查待补"；用户给出路径后补一轮核对 |
| fp32 引擎 vs PyTorch 的误差 | 容差零点仍不是"数学真值" | 每语料抽 8 张做 PyTorch fp32 抽样校验（只读 `h:/LiMR-`），不全量跑；结果决定 R1 能否当零点 |
| print1 无像素级 GT | Pixel AUROC / AUPRO / Mask IoU 不可算 | 只报图级指标，掩膜用相对口径 |
