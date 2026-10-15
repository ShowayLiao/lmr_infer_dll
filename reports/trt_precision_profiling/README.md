# LiMR TensorRT 计算精度审计与模块级性能分析 · 复现指南

本目录是**只读审计 + 独立实验路径**的交付物。全程未修改模型权重、未改动网络结构、
未改动 DLL 对外 C ABI、未覆盖任何生产引擎。

| 文件 | 内容 |
|---|---|
| [architecture_audit.md](architecture_audit.md) | ONNX → TensorRT → DLL 的精度与构建流程审计 |
| [precision_audit.csv](precision_audit.csv) | 逐层：TRT 层类型、ONNX 来源、IO dtype、**TacticName**、判定精度、证据来源 |
| [layer_profile.csv](layer_profile.csv) | 逐层耗时（含模块归属），两个引擎两个分辨率 |
| [module_profile.csv](module_profile.csv) | Teacher / Student / FPN / 后处理 的耗时与占比 |
| [bottleneck_analysis.md](bottleneck_analysis.md) | 瓶颈定位全文 + FP16 实验结论 |
| [precision_comparison.csv](precision_comparison.csv) | FP32 / FP16 / 混合精度 的速度、显存、数值一致性对照 |
| [report.html](report.html) | 中文离线分析报告（浏览器直接打开，无外部依赖） |
| `raw/` | 全部原始日志：trtexec 层信息、层剖析、构建日志 |

---

## 1. 环境

| 组件 | 实测值 |
|---|---|
| GPU | NVIDIA GeForce RTX 3060 12 GB（sm_86, 28 SM） |
| 驱动 | 610.88 |
| TensorRT | 11.1.0 build 106（`C:\deps\TensorRT-11.1.0.106`） |
| CUDA | 12.4（runtime 12040） |
| 生产引擎 | `h:\trans\limr_print_672.fp16.672x672.onnx-6d2bcc2387623278.engine`（101.5 MiB）<br>`h:\trans\limr_aebad_1120.fp16.1120x1120.onnx-b63b56eaa37c1cb6.engine`（123.7 MiB） |

Python 侧额外需要（**仅用于离线分析，不参与测量**）：

```bat
python -m pip install onnx onnxconverter-common
```

---

## 2. 审计流程（只读，可随时重跑）

```bat
REM 2.1 ONNX 图审计：IO 类型、Cast 分析、大核卷积定位
python run_prec\onnx_audit.py

REM 2.2 用与生产完全相同的构建参数另建 kDETAILED 分析引擎（不覆盖生产引擎）
build\Release\limr_aux_builder.exe --onnx h:\trans\limr_print_672.onnx --size 672 ^
    --out-dir reports\trt_precision_profiling\engines --prefix limr_print_672 ^
    --streams -1 --profiling-verbosity detailed

REM 2.3 导出逐层 dtype / TacticName / ONNX 来源
trtexec --loadEngine=reports\trt_precision_profiling\engines\limr_print_672_default_detailed.engine ^
    --dumpLayerInfo > reports\trt_precision_profiling\raw\layerinfo_672_detailed.log

REM 2.4 逐层耗时剖析（生产引擎与分析引擎各做一份，用于交叉校验）
trtexec --loadEngine=<引擎> --dumpProfile --separateProfileRun ^
    --iterations=100 --warmUp=50 --duration=0 --useCudaGraph=disable ^
    > reports\trt_precision_profiling\raw\profile_672.log

REM 2.5 解析成 CSV
python run_prec\parse_layerinfo.py
python run_prec\parse_profile.py
```

> `ProfilingVerbosity` 只在**构建期**写入引擎，事后无法补。生产引擎是
> `kLAYER_NAMES_ONLY`（只有层名），所以必须另建 kDETAILED 引擎才能看到 dtype 与 Tactic。
> 两者性能等价性已校验：逐层耗时合计相差 **+0.44%（672）/ −0.10%（1120）**。

---

## 3. FP16 实验流程

```bat
REM 3.1 生成 FP16 实验 ONNX（自动校验权重只发生精度损失）
python run_prec\make_fp16_onnx.py

REM 3.2 构建实验引擎（输出到 reports/ 下，不碰生产引擎）
build\Release\limr_aux_builder.exe --onnx reports\trt_precision_profiling\exp_onnx\limr_print_672.fp16_full.onnx ^
    --size 672 --out-dir reports\trt_precision_profiling\engines ^
    --prefix limr_print_672.fp16_full --streams -1

REM 3.3 速度 + 显存 + 数值一致性
python run_prec\run_precision_experiment.py --size 672
python run_prec\analyze_numerics.py
python run_prec\make_precision_comparison.py

REM 3.4 报告
python run_prec\make_report.py
```

---

## 4. 怎么读这些数据（三个必须注意的口径）

1. **Layer Profiling 时间 ≠ 端到端延迟。** 逐层打点会扰动调度，且引擎有 2 条辅助流时
   逐层时间可能互相重叠——TensorRT 自己在日志里就警告了
   *"the Total latency may not be accurate because some layers may have run in parallel"*。
   本目录里 672 的逐层合计 32.98 ms 反而大于无侵入端到端 30.03 ms，即为证据。
   **热点排序用剖析，端到端数字一律用无侵入 benchmark。**
2. **`getDeviceMemorySizeV2()` ≠ 实测显存占用。** 前者是 TensorRT 声明的需求，
   后者含 CUDA 上下文基线（本机约 0.4 GB），两者不可互换。
3. **`Unknown` 就是 Unknown。** 战术名只有哈希的 Myelin 融合块、以及未暴露战术名的
   Reduce/Scale/SoftMax 层，本次**没有**推断其内部运算精度。

---

## 5. 本次为审计对源码做的改动

只有一处，且是**可选形参**：

`TrtEngine` 新增 `ProfilingVerbosity` 参数（默认 `Unset`）。`Unset` 时完全不调用
`setProfilingVerbosity`，因此 DLL 的对外 C ABI、运行时推理路径、构建参数、时序均未改动；
只有显式传 `detailed` 的实验构建才会写入诊断元数据。

`tools/limr_aux_bench.cpp` 新增 `--mode dump-tensors`（导出原始输出张量供 Python 做
IoU / 阈值翻转分析），同样是纯增量功能。
