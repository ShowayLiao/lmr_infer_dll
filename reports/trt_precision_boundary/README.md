# 敏感算子 / 精度边界证据链（H1-PB）

> 生成：`tools/make_report.py`（数字全部来自 `bench/*.csv`，无手工誊抄）｜分支 `exp/trt-precision-boundary`｜仓库 commit `ffe598881091`

**一句话结论**：在现有两套语料（print1@672 59 张、workshop@672/@1120 各 48 张）上，**F2（fp16_minfix）双锚点全部门限通过，可作为候选保留**；F1（fp16_full）不保留；三个保护簇（LN 平方 / 余弦范数 / 首爆 Conv）在 672 上**全部承重、零冗余**；BF16 在 sm_86 + TRT 11.1 上**构建失败（unsupported: build），不纳入矩阵**。结论边界见第 8 节，放行仍需产线签字。

---

## 1. 这一轮回答什么

| 问题 | 本轮答案 | 证据 |
|---|---|---|
| 误差零点在哪 | 现网 R0 = FP32 存储 + TF32 计算，**不是真值**；R1（关 TF32）已建成，逐层 tactic 由 `tf32f32` 全部变 `f32f32` | `frozen/contract_v2.json` 的 zero_points；`engines/*.fp32_true.detailed.json` |
| 首发明显偏差落在哪 | 672 的 F1 首个**非有限值**因语料而异：workshop 在 stage2.0 的 3×3 Conv 输出（v1 首爆节点），print1 在 LayerNorm 平方步 `global_rep.0/pre_norm_attn.0/Mul`（v1 次生肇事节点）；1120 首个超参考 3 倍的张量在 stage4.1 `global_rep.3/Mul`，随后余弦链 | 第 4 节；`bench/first_divergence*.csv` |
| 最小保护集是什么 | 672 上任何真子集都不过冻结容差 → **D = 三簇全保 = F2 的 28 节点，过度保护 = 0**；1120 的三簇退化为单一余弦簇（4 节点），与 F2 逐位等价 | 第 5 节；`bench/minimal_protection_set.json` |
| 对检测的影响 | F2：0 翻转、max|Δscore| 见第 6 节、掩膜面积比见第 6 节；F1：672 崩溃、1120 静默失真 | 第 6 节；`bench/aligned_all.csv` |
| 保留还是调整 | F2 保留（候选，待签字）；F1 与 A 系列不保留；BF16 不支持 | `bench/decisions.md` |

## 2. 实验臂矩阵

| 臂 | 语义 | 来源 |
|---|---|---|
| R0 `tf32_ref` | FP32 存储 + TF32 张量核（现网行为） | v1 复用 |
| R1 `fp32_true` | `clear_flag(TF32)` 纯 FP32 SIMT（真零点） | 本轮新建 |
| F1 `fp16_full` | 全转 fp16（已知失败对照） | v1 复用 |
| F2 `fp16_minfix` | 28/4 节点保 fp32 的最小修复（候选） | v1 复用 |
| A1/A2/A3 | 只保护 LN 平方簇 / 余弦范数簇 / 首爆 Conv 通路 | 本轮新建（672） |
| A1A2/A1A3/A2A3 | 两两组合 | 本轮新建（672） |
| A4 | 三簇全保，须与 F2 逐位一致 | 复用 F2 + ONNX 逐位校验 |
| B1 `bf16` | 条件探针，四关全过才纳入 | 结案：G3 构建失败 |

## 3. 双零点与参考不确定带

**复用核对**（`frozen/audit_v1_reuse.json`）：v1 产物哈希 **11/11** 一致、样本清单↔缓存一一对应、v1 精度产物行数 236/192/192 全对；缺口与 design §9 一致。

R0 相对 R1 的实测偏差带（即「现网引擎自己离真 FP32 有多远」）：

| 语料 | max|Δscore| | mean|Δscore| | max Jaccard | 翻转 | 面积比范围 |
|---|---|---|---|---|---|
| print1_672 | 0.001384 | 0.000356 | 0.0091 | 0 | 0.9900 ~ 1.0087 |
| workshop_672 | 0.023533 | 0.001866 | 0.0556 | 0 | 0.9092 ~ 1.0521 |
| workshop_1120 | 0.005387 | 0.000839 | 0.0087 | 0 | 0.9851 ~ 1.0060 |

**要点**：参考带不是 0。最坏的一行（见上表）已占掉拟议分数容差（0.05）的近一半，所以「vs_tf32_ref 偏差小」里有一部分其实是现网引擎自己的 TF32 误差——这正是 v2 要引入真 FP32 锚点的原因。

## 4. 首发偏差（逐张量）

判据：`rel(t)=‖x_arm−x_R1‖₂/‖x_R1‖₂`；`8×eps×max|x_R1|`（eps=2⁻¹¹）为严格门限；另设「超过参考自身误差 3 倍」判据来区分 fp16 额外引入的偏差（严格门限连 TF32 参考自己都会在早期层超限）。672 两语料各 6 张、1120 6 张分层抽样，输入为所有臂共享的同一份字节。

| 语料 | 臂 | 张量行 | 严格 flag 行 | 首发 flag 张量 | rel | 非有限张量行 | 首个非有限张量 |
|---|---|---|---|---|---|---|---|
| print1_672 | r0diag | 224 | 170 | /model/encoder/stage1.1/block/conv_3x3_act/LeakyRelu_output_0 | 0.0483 | 0 | — |
| print1_672 | f1diag | 224 | 224 | /model/encoder/stage1.1/block/conv_3x3_act/LeakyRelu_output_0 | 0.0556 | 101 | /model/encoder/stage2.1/global_rep/global_rep.0/pre_norm_attn/pre_norm_attn.0/Mul_output_0 |
| print1_672 | f2diag | 224 | 198 | /model/encoder/stage1.1/block/conv_3x3_act/LeakyRelu_output_0 | 0.0556 | 0 | — |
| workshop_1120 | r0diag | 144 | 60 | /model/Sub_2_output_0 | 0.0023 | 0 | — |
| workshop_1120 | f1diag | 144 | 143 | /model/encoder/stage4.1/global_rep/global_rep.3/Mul_output_0 | 0.0114 | 27 | /model/Mul_11_output_0 |
| workshop_1120 | f2diag | 144 | 141 | /model/encoder/stage4.1/global_rep/global_rep.3/Mul_output_0 | 0.0115 | 0 | — |
| workshop_672 | r0diag | 192 | 64 | /model/encoder/stage1.1/block/conv_3x3_act/LeakyRelu_output_0 | 0.0189 | 0 | — |
| workshop_672 | f1diag | 192 | 182 | /model/encoder/stage1.1/block/conv_3x3_act/LeakyRelu_output_0 | 0.0221 | 166 | /model/encoder/stage2.0/block/conv_3x3/Conv_output_0 |
| workshop_672 | f2diag | 192 | 95 | /model/encoder/stage1.1/block/conv_3x3_act/LeakyRelu_output_0 | 0.0221 | 0 | — |

「超过参考 3 倍」的首发张量：

| 语料 | 臂 | 首发张量 | rel(臂) | rel(R0) | 倍数 |
|---|---|---|---|---|---|
| print1_672 | f1diag | /model/Add_2_output_0 | 55.4406 | 0.0044 | 12515.56 |
| print1_672 | f2diag | /model/Mul_3_output_0 | 0.0019 | 0.0006 | 3.01 |
| workshop_1120 | f1diag | /model/encoder/stage4.1/global_rep/global_rep.3/Mul_output_0 | 0.0056 | 0.0009 | 6.50 |
| workshop_1120 | f2diag | /model/encoder/stage4.1/global_rep/global_rep.3/Mul_output_0 | 0.0057 | 0.0009 | 6.59 |
| workshop_672 | f1diag | /model/encoder/stage2.0/block/red_1x1/Conv_output_0 | 0.0019 | 0.0006 | 3.17 |
| workshop_672 | f2diag | /model/encoder/stage2.1/global_rep/global_rep.1/pre_norm_attn/pre_norm_attn.0/Mul_output_0 | 0.0022 | 0.0007 | 3.06 |

**读法**：
- F1 的硬失败是**非有限值**（672 上 101/166 行、1120 上 27 行）：workshop@672 首发在 stage2.0 的 3×3 Conv（与 v1 `root_cause.md` 的首爆节点一致），print1@672 首发在 LayerNorm 平方步（v1 的次生肇事节点，5.386e8）——两者都是 v1 已定性的机制，只是在不同语料上谁先触发不同；
- F2 全程**零非有限值**，它的偏差是「未溢出的相对偏差」，最大出现在 anomaly_map（见第 6 节），这正是设计里所说「只找 NaN 抓不到 minfix 那类偏差」的实例；
- TF32 参考自己在早期相消重的层就有 rel≈数 %（见 `bench/tensor_rel_table.csv`），所以「首发偏差」必须相对参考带判定，不能绝对值判定。

## 5. 保护消融与最小充分保护集

- 672 分区：A1 = 17 节点、A2 = 6 节点、A3 = 5 节点，三簇并集恰为 F2 的 28 节点（脚本断言）；
- 最小充分集：**F2_fp16_minfix**，过度保护节点数 = **0**；
- 结论：D = 全三簇（F2 的 28 个节点一个都不能少；不存在更小的通过子集）

各消融臂在 672 两语料上的判定（5 条门限，任一语料任一 mode 越界即失败）：

| 臂 | 通过行 | 判定 | 首个失败项（vs_tf32_ref） |
|---|---|---|---|
| A1_ln_sq | 0/4 | 不通过 | score 1.000000&gt;0.05; flips 21&gt;0; area [42.6304,3926.8174] 出界; jaccard 1962.9087&gt;0 |
| A2_cos_norm | 0/4 | 不通过 | score 0.432617&gt;0.05; area [0.8454,1.6104] 出界; jaccard 0.4222&gt;0.15 |
| A3_first_conv | 0/4 | 不通过 | score 1.000000&gt;0.05; flips 21&gt;0; area [42.6304,3926.8174] 出界; jaccard 1962.9087&gt;0 |
| A1A2 | 2/4 | 不通过 | score 0.966545&gt;0.05; flips 33&gt;0; area [0.0000,0.9853] 出界 |
| A1A3 | 0/4 | 不通过 | score 1.000000&gt;0.05; flips 21&gt;0; area [42.6304,3926.8174] 出界; jaccard 1962.9087&gt;0 |
| A2A3 | 0/4 | 不通过 | score 0.432617&gt;0.05; area [0.8454,1.6061] 出界; jaccard 0.4265&gt;0.15 |
| F2_fp16_minfix | 6/6 | 通过 | — |

**关键反例**：A1A2 只在 print1 上通过（0 翻转、max|Δscore| 很小），在 workshop@672 上崩溃——**单语料验收会把保护不足的臂误判为合格**，这是「完整预定样本」硬性要求的直接证据。

## 6. 四维对齐（异常图 / 分数 / 排序 / 检测指标）

### 6.1 异常图 + raw score（真实 DLL 路径，mask_mode 0；mode 1 逐行相同）


**print1_672（vs 真 FP32）**

| 臂 | n | max|Δscore| | mean|Δscore| | 翻转 | max Jaccard | mean Jaccard | 面积比中位 | 非有限 | 近阈值风险行 |
|---|---|---|---|---|---|---|---|---|---|
| F1_fp16_full | 59 | 1.000000 | 0.524773 | 21 | 1945.9828 | 127.4038 | 50.4400 | 0 | 53 |
| A1_ln_sq | 59 | 1.000000 | 0.524773 | 21 | 1945.9828 | 127.4038 | 50.4400 | 0 | 53 |
| A3_first_conv | 59 | 1.000000 | 0.524773 | 21 | 1945.9828 | 127.4038 | 50.4400 | 0 | 53 |
| A1A3 | 59 | 1.000000 | 0.524773 | 21 | 1945.9828 | 127.4038 | 50.4400 | 0 | 53 |
| A2_cos_norm | 59 | 0.432617 | 0.066315 | 0 | 0.4155 | 0.0507 | 0.9220 | 0 | 0 |
| A2A3 | 59 | 0.432617 | 0.066285 | 0 | 0.4198 | 0.0506 | 0.9224 | 0 | 0 |
| A1A2 | 59 | 0.004785 | 0.001213 | 0 | 0.0775 | 0.0217 | 0.9424 | 0 | 0 |
| F2_fp16_minfix | 59 | 0.005762 | 0.001206 | 0 | 0.0746 | 0.0219 | 0.9426 | 0 | 0 |
| R1_fp32_true | 59 | 0.000000 | 0.000000 | 0 | 0.0000 | 0.0000 | 1.0000 | 0 | 0 |

**workshop_672（vs 真 FP32）**

| 臂 | n | max|Δscore| | mean|Δscore| | 翻转 | max Jaccard | mean Jaccard | 面积比中位 | 非有限 | 近阈值风险行 |
|---|---|---|---|---|---|---|---|---|---|
| F1_fp16_full | 48 | 0.966557 | 0.622223 | 33 | 378.3456 | 158.1077 | 0.0000 | 0 | 47 |
| A1_ln_sq | 48 | 0.966557 | 0.622223 | 33 | 378.3456 | 158.1077 | 0.0000 | 0 | 47 |
| A3_first_conv | 48 | 0.414323 | 0.267879 | 0 | 378.3456 | 58.1192 | 26.8205 | 0 | 32 |
| A1A3 | 48 | 0.414323 | 0.267879 | 0 | 378.3456 | 58.1192 | 26.8205 | 0 | 32 |
| A2_cos_norm | 48 | 0.966557 | 0.538687 | 33 | 3.6275 | 1.2585 | 0.0000 | 0 | 33 |
| A2A3 | 48 | 0.128213 | 0.062470 | 0 | 4.5525 | 0.7935 | 1.8965 | 0 | 0 |
| A1A2 | 48 | 0.966557 | 0.522041 | 33 | 0.1365 | 0.0703 | 0.0000 | 0 | 33 |
| F2_fp16_minfix | 48 | 0.010425 | 0.003070 | 0 | 0.1340 | 0.0416 | 0.9504 | 0 | 0 |
| R1_fp32_true | 48 | 0.000000 | 0.000000 | 0 | 0.0000 | 0.0000 | 1.0000 | 0 | 0 |

**workshop_1120（vs 真 FP32）**

| 臂 | n | max|Δscore| | mean|Δscore| | 翻转 | max Jaccard | mean Jaccard | 面积比中位 | 非有限 | 近阈值风险行 |
|---|---|---|---|---|---|---|---|---|---|
| F1_fp16_full | 48 | 0.573489 | 0.098310 | 2 | 0.6903 | 0.3255 | 1.7038 | 0 | 8 |
| F2_fp16_minfix | 48 | 0.016436 | 0.003490 | 0 | 0.0262 | 0.0110 | 1.0002 | 0 | 1 |
| R1_fp32_true | 48 | 0.000000 | 0.000000 | 0 | 0.0000 | 0.0000 | 1.0000 | 0 | 0 |

### 6.2 行为替换视角（vs 现网 R0，仅列 F2）

| 语料 | max|Δscore| | mean|Δscore| | 翻转 | max Jaccard | 面积比中位 |
|---|---|---|---|---|---|
| print1_672 | 0.005689 | 0.001259 | 0 | 0.0746 | 0.9399 |
| workshop_672 | 0.022989 | 0.002907 | 0 | 0.1293 | 0.9500 |
| workshop_1120 | 0.017643 | 0.003480 | 0 | 0.0254 | 0.9986 |

**复现性交叉核对**：上表 workshop_672 的 max|Δscore| 与 v1 的实测值逐字节一致（v1: 0.022989），说明本轮矩阵与 v1 口径可复现；差异只来自新增的 vs_fp32_true 锚点。

### 6.3 排序与检测指标（vs 真 FP32）

| 语料 | 臂 | n | Spearman | top5 | top10 | AUROC | F1Max | F1@0.5 |
|---|---|---|---|---|---|---|---|---|
| print1_672 | A1A2 | 59 | 0.9986 | 0.80 | 1.00 | 1.0000 | 1.0000 | 0.9870 |
| print1_672 | A1A3 | 59 | — | 0.00 | 0.20 | 0.5000 | 0.7959 | 0.7959 |
| print1_672 | A1_ln_sq | 59 | — | 0.00 | 0.20 | 0.5000 | 0.7959 | 0.7959 |
| print1_672 | A2A3 | 59 | 0.9764 | 1.00 | 1.00 | 1.0000 | 1.0000 | 0.9870 |
| print1_672 | A2_cos_norm | 59 | 0.9762 | 1.00 | 1.00 | 1.0000 | 1.0000 | 0.9870 |
| print1_672 | A3_first_conv | 59 | — | 0.00 | 0.20 | 0.5000 | 0.7959 | 0.7959 |
| print1_672 | F1_fp16_full | 59 | — | 0.00 | 0.20 | 0.5000 | 0.7959 | 0.7959 |
| print1_672 | F2_fp16_minfix | 59 | 0.9988 | 1.00 | 1.00 | 1.0000 | 1.0000 | 0.9870 |
| print1_672 | R1_fp32_true | 59 | 1.0000 | 1.00 | 1.00 | 1.0000 | 1.0000 | 0.9870 |
| workshop_672 | A1A2 | 48 | -0.4084 | 0.00 | 0.10 | — | — | — |
| workshop_672 | A1A3 | 48 | — | 0.00 | 0.10 | — | — | — |
| workshop_672 | A1_ln_sq | 48 | -0.5175 | 0.00 | 0.10 | — | — | — |
| workshop_672 | A2A3 | 48 | 0.8527 | 0.80 | 0.80 | — | — | — |
| workshop_672 | A2_cos_norm | 48 | -0.4334 | 0.00 | 0.10 | — | — | — |
| workshop_672 | A3_first_conv | 48 | — | 0.00 | 0.10 | — | — | — |
| workshop_672 | F1_fp16_full | 48 | -0.5175 | 0.00 | 0.10 | — | — | — |
| workshop_672 | F2_fp16_minfix | 48 | 0.9960 | 0.80 | 1.00 | — | — | — |
| workshop_672 | R1_fp32_true | 48 | 1.0000 | 1.00 | 1.00 | — | — | — |
| workshop_1120 | F1_fp16_full | 48 | — | 0.20 | 0.30 | — | — | — |
| workshop_1120 | F2_fp16_minfix | 48 | 0.9802 | 0.60 | 0.70 | — | — | — |
| workshop_1120 | R1_fp32_true | 48 | 1.0000 | 1.00 | 1.00 | — | — | — |

- print1 的 AUROC/AUPR/F1Max 在参考上本就是 1.0 饱和态，**不构成困难样本证据**；排序一致性（Spearman/top-k）才是这条线上有信息量的量。
- workshop 无图级标签，检测指标记 N/A（不编造 0）；表中的「—」表示该臂分数退化为常数，秩相关无定义（这类臂在此维度上是「排序完全崩溃」，不是「未测」）。

## 7. 容差与判定

冻结文件：`frozen/tolerance_v2.yaml`（状态：**提案，未获确认**；`decision_basis: vs_fp32_true`）。决定表：`bench/decisions.md`；逐行判定：`bench/verdict.csv`。

| 门限 | 值 |
|---|---|
| max|Δscore| | 0.05 |
| 标签翻转 | 0 |
| 掩膜面积比 | [0.75, 1.10] |
| 掩膜相对分歧（Jaccard） | 0.15 |
| 非有限输出 | 0 |


| 臂 | vs_tf32_ref 通过行 | vs_fp32_true 通过行 |
|---|---|---|
| F2_fp16_minfix | 6/6 | 6/6 |
| F1_fp16_full | 0/6 | 0/6 |
| A1_ln_sq | 0/4 | 0/4 |
| A2_cos_norm | 0/4 | 0/4 |
| A3_first_conv | 0/4 | 0/4 |
| A1A2 | 2/4 | 2/4 |
| A1A3 | 0/4 | 0/4 |
| A2A3 | 0/4 | 0/4 |
| R1_fp32_true | 6/6 | 6/6 |

### 7.1 最差案例与最薄边界（必须与「通过」同读）

- **最薄余量样本**（放行依据锚点 vs_fp32_true）：`nilong__20251013000004089737001`（workshop_1120）真 FP32 分数 0.492266，F2 分数 0.475830，Δ=-0.016436，距阈值余量 0.007734：**偏差大于余量，未翻转是因为偏差朝远离阈值方向**；同幅朝上必然翻转。（vs_tf32_ref 锚点下同一族样本的数值见 worst_cases_all.csv）
- 672 掩膜**方向性偏小**：面积比中位见 6.1，且方向一致性极高（逐行计数见 `aligned_all.csv` 的 n_area_smaller/n_area_larger）；1120 上该方向性消失（面积比≈1、大小样本数平衡）。
- Jaccard 与面积比的最薄余量见 `frozen/tolerance_v2.yaml` 的 `thinnest_margins`。

## 8. 适用范围与缺口（不得省略）

1. **A006/A008 协议笔记不在仓库**：`h:/trans` 与 `h:/LiMR-` 全库 grep 0 命中，协议检查只能沿用 v1 `contract.json`+`tolerance.yaml` 口径，标注「协议检查待补」。
2. **AeBAD-S 不可执行**：数据集与 `aebad_s_1120` checkpoint/ONNX 均缺失（`output_limr` 只有 448/768），1120 腿只能用 workshop 实拍帧做一致性；跨数据集确认后置。
3. **语料限制**：107 张全部严格灰度，R/B 通道顺序问题不可观测（v1 已实测 max|R−B|=0）；print1 无像素级 GT，Pixel AUROC/AUPRO/Mask IoU 不可算；仅 RTX 3060/sm_86/TRT 11.1.0.106。
4. **诊断链路的限制**：逐张量 dump 的输入是 Python 复刻预处理（cv2 近似 NPP）；诊断 ONNX 追加输出会切断融合，数值只用于相对偏差，不能当生产引擎绝对值/性能；端到端结论一律取真实 DLL 路径。
5. **引擎不可逐位复现**：同 ONNX/同参数两轮构建 sha256 不同（TRT tactic timing 受并发影响），所以复现检查比对行为而不是比对引擎字节；`frozen/versions.json` 已记录该限制。
6. **BF16**：证据只覆盖「该 bf16 图 + TRT 11.1.0.106 + RTX 3060」，G4 未跑，不能断言 sm_86 硬件不支持 bf16。

## 9. 复现路径

```bash
export PATH=/c/deps/TensorRT-11.1.0.106/bin:$PATH
export PYTHONPATH=H:/trans/lmr_infer_dll/run_1120/_trtpy
PY=C:/Python312/python.exe   # 系统 Python：有 onnx/onnxruntime/onnxconverter_common
$PY reports/trt_precision_boundary/tools/build_arms.py --size 672
$PY reports/trt_precision_boundary/tools/make_ablation_onnx.py --tag 672
$PY reports/trt_precision_boundary/tools/run_matrix.py --all
$PY reports/trt_precision_boundary/tools/analyze_matrix.py --all
$PY reports/trt_precision_boundary/tools/metrics_ranking.py
$PY reports/trt_precision_boundary/tools/make_verdict.py
$PY reports/trt_precision_boundary/tools/run_dumps.py --all
$PY reports/trt_precision_boundary/tools/first_divergence.py --all
$PY reports/trt_precision_boundary/tools/freeze_versions.py
$PY reports/trt_precision_boundary/tools/make_report.py
```

产物索引：`bench/`（证据主体）、`frozen/`（契约/容差/版本）、`engines/`（引擎，见 versions.json 的 sha256）、`tools/_ablation_logs/`、`tools/_diag_build_logs/README.md`、`tools/_bf16_logs/README.md`。
