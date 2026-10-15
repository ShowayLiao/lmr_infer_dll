# LiMR TensorRT 精度与构建路径审计（只读）

> 审计对象：`lmr_infer_dll/`（DLL 运行时 + 实验工具链）
> 审计日期：2026-10-15
> 环境实测：TensorRT **11.1.0 build 106**、CUDA runtime **12.4**（12040）、
> NVIDIA GeForce RTX 3060 12 GB（sm_86, 28 SM）、驱动 610.88、Windows 11 26200。
> 说明：本仓库**没有** ONNX 导出入口（导出在 anomalib 侧完成），因此本次审计不含导出链路。

---

## 0. 结论摘要

| 问题 | 结论 | 证据 |
|---|---|---|
| Engine 文件名里的 `fp16` 代表什么？ | **只代表缓存命名，不代表计算精度。** 构建路径在 TRT ≥ 11 上根本不设置任何精度标志，文件名由 `precisionTag(Precision::FP16)` 拼出（`trt_engine.cpp:525`）。 | 源码 + 实测 |
| 当前网络是什么类型？ | **强制强类型（strongly typed）**。TRT 11 中 `NetworkDefinitionCreationFlag::kSTRONGLY_TYPED` 已废弃且被忽略，头文件原文：*"The network is always strongly typed: tensor data types are inferred from network input types and operator type specification."* | `NvInfer.h:11567` |
| 还能用 BuilderFlag 切 FP16 吗？ | **不能。** `BuilderFlag` 枚举里已无 `kFP16`/`kINT8`（本机头文件搜索 0 命中），只剩默认开启的 `kTF32`。trtexec 的 `--fp16` 也已被移除。 | `NvInfer.h` 枚举全文 |
| 运行时能改张量类型吗？ | **不能。** `ITensor` 只有 `getType()`，**没有** `setType()`。 | `NvInfer.h:261-265` |
| 那实际计算精度是什么？ | **张量全程 FP32，卷积/矩阵乘走 TF32 张量核，深度卷积走纯 FP32。全图没有任何 FP16/BF16/FP8。** | 见 §4 Inspector 证据 |

**一句话**：这是一个 **"FP32 存储 + TF32 计算"** 的引擎，被错误地命名成了 `fp16`。

---

## 1. 引擎加载与缓存机制（精度相关的部分）

```
lmr_create()                                    src/limr/lmr_infer_shim.cpp
  └─ TrtEngine::load(path, Precision::FP16, input_h, input_w)     trt_engine.cpp:148
       ├─ 扩展名 .engine → loadFromPlan()          trt_engine.cpp:181
       └─ 扩展名 .onnx  → getEngineCachePath() 命中则加载，否则 buildFromOnnx()
```

缓存文件名（`trt_engine.cpp:525`）：

```
<onnx-stem>.<fp16|fp32>.<H>x<W>.onnx-<FNV1a(onnx内容)>.engine
```

`fp16` 这一段来自 `precisionTag(precision)`，而 `lmr_create` 固定传 `Precision::FP16`
（`lmr_infer_shim.cpp:113`）。**它只是一个命名标签**，见下一节。

---

## 2. 构建路径实际做了什么（`buildSerializedNetwork`）

| 配置项 | 实际取值 | 位置 |
|---|---|---|
| 网络创建 | `builder->createNetworkV2(0)` | `trt_engine.cpp:241` |
| 网络类型 | 强类型（TRT 11 强制，flags=0 也无效） | — |
| **精度标志** | **TRT ≥ 11：一个都不设**；`#if NV_TENSORRT_MAJOR < 11` 内的 `kFP16`/`kINT8` 分支不参与编译 | `trt_engine.cpp:271-278` |
| TF32 | **未显式设置 → 保持默认值"允许"** | `NvInfer.h` `BuilderFlag::kTF32` 注释：*"Enabled by default"* |
| workspace | 1 GiB | `trt_engine.cpp:282` |
| OptimizationProfile | min=opt=max=(1,3,H,W)（固定形状引擎） | `trt_engine.cpp:306-358` |
| 序列化 | `builder->buildSerializedNetwork` | `trt_engine.cpp:360` |

### 2.1 源码注释里那句"FP16 被移除"是对的，但推论漏了一半

`trt_engine.cpp:264` 的注释正确指出 `BuilderFlag::kFP16` 在 TRT 11 被移除。但注释接着写的是
"精度来自 ONNX 张量类型"，而**生产 ONNX 的权重和所有张量都是 FP32**（见 §3）。
两者合起来的真实后果是：**这个引擎从来就不是 FP16 的**——不是"没设标志所以回退"，而是
在 TRT 11 的强类型模型下**根本没有可设的开关**。

### 2.2 文件名与实际的偏差是历史遗留

当年代码在 TRT 10 及更早版本上会设 `kFP16`，缓存名也跟着叫 `fp16`。
升级到 TRT 11 后构建路径不再设标志，但**缓存命名没有跟着改**，于是留下
"文件叫 fp16、实际是 FP32/TF32"的现状。

---

## 3. ONNX 图审计（回答 Q5）

生产 ONNX：`h:\trans\limr_print_672.onnx`（98.6 MB）、`limr_aebad_1120.onnx`（98.6 MB）。

| 项 | 672 | 1120 |
|---|---|---|
| 节点数 | 1241 | 1241 |
| 图输入 | `input` : **FLOAT** | 同左 |
| 图输出 | `pred_score` FLOAT、`pred_label` BOOL、`anomaly_map` FLOAT、`pred_mask` BOOL | 同左 |
| 初始化器 dtype | **258 个，全部 FLOAT** | 259 个，全部 FLOAT |
| **Cast 节点** | **16 个，全部是 `→ INT64`** | 16 个，全部 `→ INT64` |
| **精度相关 Cast** | **0 个** | **0 个** |

**Q5 答案：不存在大量不必要的 Cast。** 图里 16 个 Cast 全是为 Resize/Gather 之类的
**形状与索引计算**服务的整型转换，没有一个是 fp32↔fp16 的精度转换。

> 需要区分两类"Cast"：ONNX 图里真实的 `Cast` 节点（上面这 16 个），与 TensorRT
> 在优化期自行插入的 `Reformatting CopyNode`。后者在 672 的 profile 里占 1.8%、
> 1120 占 0.7%，是 NHWC4↔NHWC 的格式重排，与精度无关。

---

## 4. Inspector 证据：实际 dtype 与 tactic（Q1 的核心证据）

生产引擎是 `kLAYER_NAMES_ONLY` 构建的，转储只有层名。为了拿到 dtype/tactic，
从**同一份 ONNX、同一套构建参数**另建了 `kDETAILED` 分析引擎
（`ProfilingVerbosity` 只是诊断元数据，不改变算子与调度）：

```
reports/trt_precision_profiling/engines/limr_print_672_default_detailed.engine
reports/trt_precision_profiling/engines/limr_aebad_1120_default_detailed.engine
```

构造方式（复用与运行时完全相同的构建代码）：

```bat
limr_aux_builder.exe --onnx <生产.onnx> --size 672 --out-dir <实验目录> ^
    --prefix limr_print_672 --streams -1 --profiling-verbosity detailed
```

构建后校验：分析引擎的 `getNbAuxStreams()` = **2**，与生产引擎一致；
逐层耗时合计 vs 生产引擎差 **+0.44%（672）/ −0.10%（1120）**，说明它性能等价。

### 4.1 张量 dtype

`precision_audit.csv` 里所有设备张量的 `Datatype` 字段：**全部是 `Float`**。
没有 `Half`、`BFloat16`、`Int8`、`FP8` 出现。

> 全文搜索 `f16|fp16|half|bf16|fp8` 的命中都是误报：一处是 `kHALF_PIXEL`
> （Resize 的坐标变换模式），若干处出现在战术哈希串（如 `0x1d147bf16917b9bf6d0f…` 里的
> `bf16` 子串）。**没有任何一处是真正的低精度张量。**

### 4.2 实际计算精度（来自 TacticName）

xmma 战术名的编码是 `<A型><B型>_<计算型><累加型>_<输出型>`。实测取值：

| 层类别 | 实测 TacticName（节选） | 判定 |
|---|---|---|
| 普通卷积 | `sm80_xmma_fprop_implicit_gemm_indexed_wo_smem_f32f32_tf32f32_f32_nhwckrsc_nhwc_…tensor16x8x8` | **TF32 张量核** |
| 1×1 卷积（走 GEMM） | `sm86_xmma_gemm_f32f32_tf32f32_f32_tn_n_tilesize64x128x16_…tensor16x8x8` | **TF32 张量核** |
| 1×1 卷积（另一种排布） | `sm86_xmma_gemm_f32f32_tf32f32_f32_nn_n_tilesize128x128x16_…` | **TF32 张量核** |
| **深度卷积** | `sm50_xmma_convolution_trt_depthwiseFP32NHWC4_fp32nhwcx4_fp32nhwcx4_fp32kcrs` | **纯 FP32**（无 TF32 变体） |
| Myelin 融合块 | `__myl_MoveMulLtSele_0x2eb079dc0e17a1a3…` | **Unknown**（战术名只有哈希） |

层数统计：

| 计算精度 | 672 | 1120 |
|---|---:|---:|
| TF32 张量核卷积/Gemm | 82 | 69 |
| FP32（深度卷积） | 8 | 9 |
| FP32（其它战术名含 fp32） | 12 | 16 |
| Myelin 融合块（未知） | 132 | 132 |
| 无计算（NoOp/Constant/Shuffle） | 128 | 128 |
| 数据重排（Reformat 拷贝） | 32 | 18 |
| 跨辅助流同步（signal/wait） | 16 | 16 |
| 未暴露战术名（Reduce/Scale/SoftMax/Resize/反卷积） | 99 | 92 |

---

## 5. 证据强度与边界（必须如实说明）

| 结论 | 证据等级 |
|---|---|
| 所有张量是 FP32 | **确证**：Inspector 逐层 `Datatype` 字段 |
| 卷积/矩阵乘使用 TF32 张量核 | **确证**：TacticName 明确含 `tf32`，且是内核级命名 |
| 深度卷积是纯 FP32 | **确证**：TacticName 为 `depthwiseFP32` |
| 全图无 FP16/BF16/FP8 | **确证**：Inspector 全文无对应 dtype，也无含 `f16` 的战术名 |
| **Myelin 融合块内部的运算精度** | **未确证 → 标记 Unknown。** 战术名只有哈希，Inspector 不暴露其内部指令。已知的只有：它的**输入输出张量都是 FP32**，且它服务的是 LeakyReLU / Mul / Sub / Div / LayerNorm(GELU) 这类元素级算子。要判定其内部指令需要 Nsight Compute 级别的证据，本环境未做。 |
| Reduce / Scale / SoftMax 等层 | **未确证 → 标记 Unknown。** 转储没有给这些层 TacticName，只能确认其输入输出为 FP32。 |

**不做的推断**：不因为"输入输出是 FP32"就断言这些内核内部是 FP32 计算；
也不因为"引擎名叫 fp16"就断言它在用半精度。

---

## 6. 交付工具（本次新增，均为独立分析工具，不改 DLL 运行时）

| 工具 | 作用 |
|---|---|
| `run_prec/onnx_audit.py` | ONNX 只读审计：IO 类型、Cast 分析、大核卷积定位 |
| `run_prec/parse_layerinfo.py` | 把 kDETAILED 转储解析成 `precision_audit.csv`（dtype/tactic/ONNX 来源/模块归属/张量字节数） |
| `run_prec/parse_profile.py` | 把 trtexec 层耗时解析成 `layer_profile.csv` 与 `module_profile.csv`，并与 `precision_audit.csv` 关联 |
| `run_prec/make_fp16_onnx.py` | 生成 FP16 / 混合精度实验 ONNX，并**校验权重只发生精度损失**（正常值域相对误差 ≤ fp16 eps） |
| `tools/limr_aux_builder.exe --profiling-verbosity detailed` | 构建带 kDETAILED 元数据的分析引擎（复用运行时同一段构建代码） |

### 6.1 本次为审计而对源码做的唯一改动

`TrtEngine` 增加了一个**可选**的 `ProfilingVerbosity` 形参（默认 `Unset`）。
`Unset` 时完全不调用 `setProfilingVerbosity`，因此：

- DLL 的对外 C ABI 未变（仍是 `lmr_create` / `lmr_infer` / `lmr_set_mask_mode` / `lmr_destroy`）；
- 运行时推理路径、构建参数、时序均未改动；
- 只有显式传 `detailed` 的实验构建才会写入诊断元数据。
