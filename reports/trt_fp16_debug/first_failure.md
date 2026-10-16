# 第一个出错的中间张量（阶段 D/E 实测）

> 本文所有数值都来自**真实 TensorRT 引擎在真实 GPU 上的中间张量导出**，
> 不是从 fp32 幅值扫描推断出来的。推断部分会被明确标注为"推断"。
>
> 工具链：
> * 诊断 ONNX：`tools/make_diag_onnx.py`（只往图里**加**中间张量作为输出，不动任何节点/dtype）
> * 诊断引擎：`limr_aux_builder`（TensorRT 11.1.0.106，strongly-typed，FP16 由 ONNX dtype 决定）
> * 中间张量导出：`limr_aux_bench.exe --mode dump-tensors`
> * 13 字段表生成：`tools/analyze_diag_dump.py`（fp32 参考值取同一张图的 ORT-FP32 同名张量）
>
> 诊断引擎的**耗时不可用于性能结论**：把一个张量声明成图输出会禁止该边界上的
> 算子融合，计算路径与生产引擎不同。诊断引擎只用来取"这一层算出来的值"。

---

## 0. 结论速览

| | 672（limr_print） | 1120（limr_aebad） |
|---|---|---|
| 第一个非有限张量 | `/model/encoder/stage2.0/block/conv_3x3/Conv_output_0`（**2970 个 Inf**） | `/model/Mul_7_output_0`（**2 个 Inf**） |
| 最后一个健康张量 | `/model/encoder/stage1.1/block/conv_3x3_act/LeakyRelu_output_0`（\|max\| 24624，0 个非有限） | `/model/Sub_output_0`（\|max\| 0.1865，0 个非有限） |
| 肇事算子 | `Conv` `/model/encoder/stage2.0/block/conv_3x3/Conv`（输出 fp32 \|max\| 121347.9 = **1.853×** fp16 上限） | `Mul` `/model/Mul_7` 与 `/model/Mul_11`（fp32 \|max\| 74917.2 / 312518.7 = **1.144× / 4.771×**） |
| 首个被污染的**下游语义**张量 | `/model/Mul_3_output_0`（28 224 个全 NaN） | `/model/Sub_1_output_0` / `/model/Sub_2_output_0`（max 被顶成 **1.0**，fp32 为 0.236 / 0.347） |
| 端到端后果 | `anomaly_map` 451 584 个元素全 NaN，`pred_score` 0.0，`pred_label` 0（fp32 为 1） | 无 NaN；`anomaly_map` 峰值误差 0.7858，mask 284 298 → **467 705 px**，**IoU 0.6048** |

---

## 1. 阶段 C：四路对照（同一模型 / 同一权重 / 同一输入 / 同一 shape）

固定条件：CUDA Graph 关闭（`--noCudaGraph`）；输入为同一份 raw float32 NCHW
（`run_aux/in/engine_672.f32`、`run_aux/in/engine_1120.f32`，由 `tools/gen_aux_input.py` 生成一次）；
672 与 1120 视为两个独立模型，全程分别建引擎、分别测量。

| 路径 | 实现 | 672 anomaly_map | 1120 anomaly_map | 说明 |
|---|---|---|---|---|
| R0 fp32-ORT | `limr_print_672.onnx` | 全有限 0.0668..0.7924 | 全有限 0.1966..1.0000 | 参考基准 |
| R1 fp32-TRT | `*_default_detailed.engine` | 与 R0 一致（参考 2.1） | 与 R0 一致（参考 2.1） | 逐元素一致 |
| R2 fp16-ORT | `*.fp16_full.onnx` | 全有限，max 0.7925（**只反映转换正确性**） | 全有限，IoU **0.9848** | **不能反映 fp16 执行**，见下 |
| R3 fp16-TRT | `*.fp16_full_default.engine` | **451 584 个 NaN**，`pred_score`=0.0，`pred_label`=0，IoU **0.0** | 全有限但错误：IoU **0.6048**，峰值误差 0.7858 | 真实故障现场 |

**R2 与 R3 的分裂是本次定位的关键。** 同一个 fp16 ONNX：
* 在 ONNX Runtime（CPU）上跑，672 完全正常、1120 IoU 0.9848；
* 在真实 fp16 TensorRT 引擎上跑，672 全 NaN、1120 过分割。

原因已经查清并单独验证：**ORT-CPU 没有 fp16 内核**，它把 fp16 图按 fp32 计算、
只在 Cast 与图输出处做一次 fp16 舍入，而且优化器还会把相邻的
`Cast(fp32→fp16)`/`Cast(fp16→fp32)` 对消掉。所以 ORT 给出的"某个 fp16 张量的值"
是**"如果在这一步舍入成 fp16 会是多少"**，而不是"用 fp16 逐层算下去会得到什么"。
1120 的探针里 `/model/Mul_11` 的 fp16 值已经出现 1034 个 Inf，而下游
`Sqrt_2/Max_2/Div_2/Sub_2` 依然是有限且正确的（`Sqrt_2` max = 560 ≈ √312518，
即 ORT 用的其实是 **fp32 的** Mul_11 值），这就是"舍入式抽样"而非"传播式执行"的直接证据。

**因此：**
* **R2 干净 ⇒ fp16 ONNX 本身在结构/语义上是正确的**（没有把常量改坏、没有漏 Cast、没有断链）；
* **R3 出错 ⇒ 问题出在 fp16 的"执行"上**，即 fp16 的数值范围/精度在真实逐层执行中不够；
* 只有 R3 能作为定位依据，本文件后续全部使用 R3。

---

## 2. 672：13 字段表（TRT fp16_full 诊断引擎实测）

完整表见 `tensor_diff.csv`（含 shape/dtype/min/max/NaN/Inf/饱和计数/最大与平均绝对误差/相对误差）。
下面是判据相关的关键行，"超限"= fp32 参考值的 \|max\| ÷ 65504：

| 序 | 张量（尾部名） | OpType | dtype | shape | NaN | Inf | 非有限 | 饱和 | \|max\| | fp32\|max\| | 超限 | 最大绝对误差 | 最大相对误差 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `stage1.1/block/conv_3x3_act/LeakyRelu_output_0` | LeakyRelu | float16 | 1x448x168x168 | 0 | 0 | 0 | 0 | 24624 | 24644.99 | 0.376 | 93.98 | 0.467 |
| 2 | **`stage2.0/block/conv_3x3/Conv_output_0`** | **Conv** | float16 | 1x448x84x84 | 0 | **2970** | **2970** | 4 | 65504(有限部分) | **121347.90** | **1.853** | 378.35 | 0.672 |
| 3 | `stage2.0/block/conv_3x3_act/LeakyRelu_output_0` | LeakyRelu | float16 | 1x448x84x84 | 0 | 2970 | 2970 | 4 | 65504 | 121347.90 | 1.853 | 378.35 | 0.672 |
| 4 | `stage2.0/block/red_1x1/Conv_output_0` | Conv | float16 | 1x448x84x84 | 0 | 1330560 | 1330560 | 0 | 51392 | 94472.99 | 1.442 | 374.37 | 0.338 |
| 5 | `stage2.1/local_rep/local_rep.0/local_rep.0.0/Conv_output_0` | Conv | float16 | 1x448x84x84 | 1265981 | 346173 | 1612154 | 0 | 64320 | 125763.70 | 1.920 | 391.44 | 1.014 |
| 6 | `stage2.1/.../pre_norm_attn.0/Mul_output_0` | Mul | float16 | 1x224x4x1764 | 861952 | 426986 | 1288938 | 0 | 65472 | **538559488** | **8221.7** | 13971.18 | 7.901 |
| 7 | `stage2.1/.../pre_norm_attn.0/ReduceMean_2_output_0` | ReduceMean | float16 | 1x1x4x1764 | 3848 | 2489 | 6337 | 0 | 6452 | 25911044 | 395.56 | 501.65 | 0.130 |
| 8 | `stage2.1/global_rep/global_rep.2/Mul_output_0` | Mul | float16 | 1x224x4x1764 | 1580544 | 0 | 1580544 | 0 | — | 538440576 | 8219.9 | — | — |
| 9 | `stage4.1/global_rep/global_rep.3/Mul_output_0` | Mul | float16 | 1x448x1x441 | 197568 | 0 | 197568 | 0 | — | 81750.08 | 1.248 | — | — |
| 10 | `/model/Mul_3_output_0` | Mul | float16 | 1x168x168 | 28224 | 0 | 28224 | 0 | — | 205740.63 | 3.141 | — | — |
| 11 | `/model/Mul_7_output_0` | Mul | float16 | 1x84x84 | 7056 | 0 | 7056 | 0 | — | 658673.56 | 10.055 | — | — |
| 12 | `/model/Mul_11_output_0` | Mul | float16 | 1x42x42 | 1764 | 0 | 1764 | 0 | — | 2604988.25 | 39.768 | — | — |
| 13 | `/model/Add_2_output_0` | Add | float16 | 1x672x672 | **451584** | 0 | **451584** | 0 | — | 0.9752 | 0 | — | — |

（`\|max\|` 一栏为空白的行 = 整个张量没有任何有限值，`absmax` 无定义；
`饱和` 一栏统计等于 ±65504 的元素个数；672 的中间张量是 NCHW，
而尾部余弦链的张量是 `[1,H,W]`——`Mul_3` 是 168×168，`Add_2` 是 672×672，
这也是"异常图 = 三尺度上采样求和"的直接体现。）

说明：
1. 第 10–13 行的 `nan` 计数等于"非有限"计数，即**全 NaN**（`\|max\|` 一栏为空是因为数组里没有有限值）。
   NaN 的产生机制是 fp16 上溢之后的二次产物：`Inf` 进入后续卷积（`Inf×0`）与
   LayerNorm（`Inf−Inf`）都得到 NaN，**NaN 不是独立根因**。
2. 第 6 行 `Mul_output_0` 就是 `global_rep` 里 LayerNorm 的"平方"步（`Mul(x,x)`），
   fp32 峰值 5.3856e8，超 fp16 上限 8221.8 倍。TRT 在构建期给出的告警正是指它：
   `Running layernorm after self-attention with FP16 Reduce or Pow may cause overflow.`
3. 第 13 行是全图汇总张量：`Add_2` 451 584 个元素**全部**为 NaN，这解释了
   `anomaly_map` 全 NaN 与 `pred_label` 翻成 0。

**第一个非有限张量的判定**：清单按 ONNX 拓扑序排列，第 1 行是最后一个"健康"的，
第 2 行是第一个出现非有限的。因此：
* 最后一个健康张量 = `/model/encoder/stage1.1/block/conv_3x3_act/LeakyRelu_output_0`（0.376× 上限，余量充足）
* 第一个出错张量 = `/model/encoder/stage2.0/block/conv_3x3/Conv_output_0`
* **真正肇事的算子 = 它的生产者 `Conv`（节点名 `/model/encoder/stage2.0/block/conv_3x3/Conv`）**：
  该层自己的 fp32 输出就达到 121347.9，是 fp16 上限的 1.853 倍。
  它不是"上游把垃圾喂进来"的受害者——它的输入（第 1 行）完全健康。

### 错误传播链（672，全部由实测数值连接）

```
stage1.1 conv_3x3_act/LeakyRelu   |max|=24624          (0.376× 上限，健康)
   │  Conv（权重与输入都健康，只是输出峰值 1.853× 超限）
   ▼
stage2.0 conv_3x3/Conv            2970 Inf  ← 第一个错误
   ▼  LeakyRelu
stage2.0 conv_3x3_act/LeakyRelu   2970 Inf
   ▼  red_1x1/Conv（Inf 进卷积）
stage2.0 red_1x1/Conv             1 330 560 Inf
   ▼  local_rep.0.0/Conv（Inf×0 → NaN 出现）
stage2.1 local_rep.0.0/Conv       1 612 154 非有限（346 173 Inf + 1 265 981 NaN）
   ▼  LayerNorm 平方步
stage2.1 pre_norm_attn.0/Mul      1 288 938 非有限，fp32 峰值 5.3856e8（8221.8× 上限）
   ▼  ReduceMean_2 / Sqrt / …
stage2.1 global_rep.2/Mul         1 580 544 非有限（NaN）
   ▼
stage4.1 global_rep.3/Mul         197 568 非有限（fp32 81750 = 1.248× 上限）
   ▼  尾部三尺度余弦相似度链 1−cos
/model/Mul_3                      28 224 全 NaN（fp32 205740 = 3.141× 上限）
/model/Mul_7                       7 056 全 NaN（fp32 658674 = 10.055×）
/model/Mul_11                      1 764 全 NaN（fp32 2604988 = 39.768×）
   ▼  Resize→Add→Add_1
/model/Add_2                      451 584 全 NaN  → anomaly_map 全 NaN → pred_label 0
```

---

## 3. 1120：13 字段表（TRT fp16_full 诊断引擎实测）

完整表见 `tensor_diff.csv`。1120 的关键差异：**编码器全图干净，只有尾部余弦链溢出**。

| 序 | 张量（尾部名） | OpType | dtype | shape | NaN | Inf | 非有限 | 饱和 | \|max\| | fp32\|max\| | 超限 | 最大绝对误差 | 最大相对误差 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `/model/Mul_3_output_0` | Mul | float16 | 1x280x280 | 0 | 0 | 0 | 0 | 29744 | 29730 | 0.454 | 542.7 | 0.0339 |
| 2 | `/model/Sqrt_output_0` | Sqrt | float16 | 1x280x280 | 0 | 0 | 0 | 0 | 172.5 | 172.42 | 0.003 | 2.174 | 0.0172 |
| 3 | `/model/Max_output_0` | Max | float16 | 1x280x280 | 0 | 0 | 0 | 0 | 172.5 | 172.42 | 0.003 | 2.174 | 0.0172 |
| 4 | `/model/Div_output_0` | Div | float16 | 1x280x280 | 0 | 0 | 0 | 0 | 0.9976 | 0.9969 | 0 | 0.0164 | 0.0190 |
| 5 | **`/model/Sub_output_0`** | **Sub** | float16 | 1x280x280 | 0 | 0 | 0 | 0 | **0.1865** | 0.1845 | 0 | 0.0164 | 0.631 |
| 6 | **`/model/Mul_7_output_0`** | **Mul** | float16 | 1x140x140 | 0 | **2** | **2** | 0 | 65216 | **74917.24** | **1.144** | 671.4 | 0.0241 |
| 7 | `/model/Sqrt_1_output_0` | Sqrt | float16 | 1x140x140 | 0 | 2 | 2 | 0 | 255.38 | 273.71 | 0.004 | 1.895 | 0.0123 |
| 8 | `/model/Max_1_output_0` | Max | float16 | 1x140x140 | 0 | 2 | 2 | 0 | 255.38 | 273.71 | 0.004 | 1.895 | 0.0123 |
| 9 | `/model/Div_1_output_0` | Div | float16 | 1x140x140 | 0 | 0 | 0 | 0 | 0.9868 | 0.9860 | 0 | 0.9027 | **1.000** |
| 10 | **`/model/Sub_1_output_0`** | **Sub** | float16 | 1x140x140 | 0 | 0 | 0 | 0 | **1.0** | 0.23607 | 0 | 0.9027 | **9.274** |
| 11 | **`/model/Mul_11_output_0`** | **Mul** | float16 | 1x70x70 | 0 | **1033** | **1033** | 1 | 65504 | **312518.69** | **4.771** | 1303 | 0.0218 |
| 12 | `/model/Sqrt_2_output_0` | Sqrt | float16 | 1x70x70 | 0 | 1033 | 1033 | 0 | 255.88 | 559.03 | 0.009 | 2.722 | 0.0111 |
| 13 | `/model/Max_2_output_0` | Max | float16 | 1x70x70 | 0 | 1033 | 1033 | 0 | 255.88 | 559.03 | 0.009 | 2.722 | 0.0111 |
| 14 | `/model/Div_2_output_0` | Div | float16 | 1x70x70 | 0 | 0 | 0 | 0 | 0.9683 | 0.97142 | 0 | 0.9714 | **1.000** |
| 15 | **`/model/Sub_2_output_0`** | **Sub** | float16 | 1x70x70 | 0 | 0 | 0 | 0 | **1.0** | 0.34672 | 0 | 0.9714 | **33.99** |
| 16 | `/model/Resize_output_0` | Resize | float16 | 1x1x1120x1120 | 0 | 0 | 0 | 0 | 0.1831 | 0.17937 | 0 | 0.0138 | 0.535 |
| 17 | `/model/Resize_1_output_0` | Resize | float16 | 1x1x1120x1120 | 0 | 0 | 0 | 0 | **0.9756** | 0.22730 | 0 | 0.8785 | **9.051** |
| 18 | `/model/Resize_2_output_0` | Resize | float16 | 1x1x1120x1120 | 0 | 0 | 0 | 0 | **1.0** | 0.34609 | 0 | 0.9714 | **33.97** |
| 19 | `/model/Add_output_0` | Add | float16 | 1x1120x1120 | 0 | 0 | 0 | 0 | 0.1831 | 0.17937 | 0 | 0.0138 | 0.535 |
| 20 | `/model/Add_1_output_0` | Add | float16 | 1x1120x1120 | 0 | 0 | 0 | 0 | **1.0645** | 0.36937 | 0 | 0.8813 | **4.813** |
| 21 | **`/model/Add_2_output_0`** | **Add** | float16 | 1x1120x1120 | 0 | 0 | 0 | 0 | **2.0645** | 0.62064 | 0 | **1.683** | **13.5** |
| 22 | `stage4.1/global_rep/global_rep.3/Mul_output_0`（编码器对照） | Mul | float16 | 1x448x1x1225 | 0 | 0 | 0 | 0 | 11528 | 11560 | 0.176 | 107.9 | 0.0730 |

（1120 的尾巴张量同样是 `[1,H,W]`：`Mul_3` 280×280、`Mul_7` 140×140、`Mul_11` 70×70，
`Resize_*` 显式带 batch/channel 维、Add 之后被 Squeeze 成 `[1,1120,1120]`。
`Div_1` 的 `n_zero` = 2、`Div_2` 的 `n_zero` = 1033，正对应上游 2 / 1033 个 `Inf`——
"有限值 ÷ Inf = 0"这一步把 `Inf` 洗成了**有限的 0**，这就是 1120 全程无 NaN、
`trtexec` 全图扫描也扫不出 Inf 的原因。）

### 错误传播链（1120）

```
编码器全程健康：最大的编码器张量 stage4.1/global_rep.3/Mul 只有 0.176× 上限
   │
尾部余弦相似度链（每尺度：Mul=‖a‖²·‖b‖² → Sqrt → Max(eps) → Div=(a·b)/(‖a‖‖b‖) → Sub=1−cos）
   ▼
粗尺度 /model/Mul_3           |max| 0.454× 上限          健康，1−cos ≤ 0.1845
中尺度 /model/Mul_7           fp32 74917 = 1.144× 上限 → 2 个元素 Inf
   ▼  Sqrt_1 = Inf → Max_1 = Inf
中尺度 /model/Div_1 = ReduceSum/Sqrt_1 = 有限值/Inf = 0
   ▼
中尺度 /model/Sub_1 = 1 − 0 = 1.0000（fp32 应为 0.23607，相对误差 927%）  ← 语义被顶满
   ▼  Resize 上采样
/model/Resize_1               0.9756（fp32 0.22730）
细尺度 /model/Mul_11          fp32 312519 = 4.771× 上限 → 1033 个元素 Inf（另有 1 个饱和到 65504）
   ▼
细尺度 /model/Sub_2 = 1 − 0 = 1.0000（fp32 应为 0.34672，相对误差 3399%）  ← 语义被顶满
   ▼  Resize_2 上采样
/model/Resize_2               1.0000（fp32 0.34609）
   ▼  Add / Add_1 / Add_2
/model/Add_2                  2.0645（fp32 0.62064，绝对误差 1.683，相对误差 13.5）
   ▼  Pad→33×33 高斯→仿射归一化 (x−thr)/k+c→Clip
anomaly_map 峰值被抬高 → 阈值 0.5 以上的连通区域大面积扩张
   ▼
pred_mask 284298 px → 467705 px（IoU 0.6048）；pred_label 1 vs 1（一致，故"没有 NaN 也没报错"更容易被漏掉）
```

**判据（阶段 D 要求区分的三件事）**

| 概念 | 672 | 1120 |
|---|---|---|
| 第一个非有限张量 | `stage2.0/block/conv_3x3/Conv_output_0` | `/model/Mul_7_output_0` |
| 最早的"显著误差"张量（相对误差量级突破精度预算） | 同上（相对误差 0.672，远超 fp16 eps 4.88e-4） | `/model/Sub_1_output_0`（相对误差 9.27） |
| 真正肇事的算子 | `Conv /model/encoder/stage2.0/block/conv_3x3/Conv` | `Mul /model/Mul_7`（首创者）与 `Mul /model/Mul_11`（量级最大者） |

---

## 4. 阶段 E：融合隐藏的节点，以及为什么必须用诊断引擎

* 用 `trtexec --markUnfusedTensorsAsDebugTensors --saveAllDebugTensors=summary` 直接扫
  **生产 fp16_full 引擎**（`raw/dbg672_real/`、`raw/dbg1120_real/`）得到的是另一种证据：
  672 的 1248 个张量里有 28 个出现 `±inf`，其名字与诊断引擎的结论**完全吻合**
  （首个为 `/model/encoder/stage2.0/block/conv_3x3/Conv_output_0`）；而
  1120 的 936 个张量里 **一个 Inf 都没有**。
* 1120 之所以在 trtexec 里看不到 Inf：`Mul_7/Mul_11/Sqrt_1/Sqrt_2/Div_1/Div_2/Sub_1/Sub_2`
  被融合进了同一个 pointwise 区域，`Inf` 只存在于 kernel 内部的寄存器里，
  区域**输出**（`Sub_1/Sub_2`）已经是有限的 `1.0`。这正是任务书提醒的
  "融合会隐藏节点"：**只有把中间张量显式声明成图输出，Inf 才会现形**。
* 因此本文件的 1120 数值全部来自诊断引擎；诊断引擎与生产引擎的差异已经在
  `README.md` 的"证据边界"一节逐条列出，并且用"生产引擎端到端输出"
  （`out/output_compare_1120_trt.csv`）交叉验证过结论一致。

### 未能取到的中间张量与原因（如实说明）

1. **`If` 子图（三处 `Resize` 的 size 选择）内部**的常量/中间值没有取。
   `If` 的 then/else 分支里只有 `Constant`/`Concat`/`Cast` 等 shape 计算节点，
   不含数值通路（转换审计已逐个列出：每分支 1–2 个节点、0 个 Cast、输出 elem_type 1→10），
   把它们提升为图输出在语义上不属于"合法模块边界"，故未做。
2. **卷积的累加器/权重内部**不可见。Truncated-linear-alignment 之类的权重预备
   不在可视范围内；本报告因此只把"该层输出"作为判据。
3. **`Mul_3/Mul_7/Mul_11` 的输入（`ReduceSum_*`）在生产引擎里被融合**。
   1120 诊断引擎里它们可见且健康（fp32 参考 246.9/25.9/3630/41.4…，见探针输出），
   所以"分子乘积"是唯一可疑点，这一点已被修复实验证实。
4. 生产引擎的**逐层编号**（`Reformatted ... Tensor`、`__myln_k_arg__*`）与 ONNX 名不是一一对应，
   只有 483 个名字能自动对上（见 `unmatched_trt_tensors_672.txt`）；
   凡对不上的，本报告一律不与 ONNX 节点强行绑定。
