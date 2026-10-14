# lmr_infer.dll 架构审计 · TensorRT Aux Streams 实验前置

> 审计对象：`lmr_infer_dll/`（品牌名 Limr，二进制 `lmr_infer.dll`）
> 审计日期：2026-10-14
> 说明：本次审计不修改任何代码，只读取源码与本机环境。所有行号对应审计时的仓库状态。

---

## 0. 结论摘要（先看这里）

| 问题 | 结论 |
|---|---|
| A. DLL 是否只负责加载已有 Engine？ | **不是**。`lmr_create()` 走 `TrtEngine::load()`，按扩展名分流：`.engine` 反序列化，`.onnx` **会现场构建**（`buildFromOnnx`）。DLL 内已经有完整的 Builder。 |
| B. 是否需要另建 Builder 工具？ | **需要另建**。不是因为 DLL 没有 builder，而是因为 `setMaxAuxStreams` 必须落在**独立输出路径**上——运行时缓存路径由 ONNX 内容哈希决定，直接改 DLL 的构建路径会**覆盖生产引擎**。故新增 `tools/limr_aux_builder.cpp`，复用同一段构建代码。 |
| C. 现有生产引擎是否已启用 Aux Streams？ | **是，且已是 2 条**。672 与 1120 的现有生产引擎 `getNbAuxStreams()` 均返回 **2**（TensorRT 默认启发式选出来的）。**因此 A0（max=0）是“强制单流基线”，不是现状**；现状等价于 A2。这一条直接决定了实验结论的读法。 |

---

## 1. 环境与版本事实（实测）

| 项 | 值 | 来源 |
|---|---|---|
| TensorRT | **11.1.0 build 106** | `TRT_DIR=C:/deps/TensorRT-11.1.0.106`；`NV_TENSORRT_*` 宏 |
| CUDA runtime | **12.4**（`CUDART_VERSION` = 12040） | `cuda_runtime_api.h` |
| GPU | NVIDIA GeForce RTX 3060，12288 MiB，**sm_86** | `nvidia-smi` / `cudaGetDeviceProperties` |
| 驱动 | 610.88 | `nvidia-smi` |
| CMake | 3.30.5（VS2022 自带；`PATH` 里的 3.15.0 过旧，不可用） | `build/CMakeCache.txt` |
| 生成器 | Visual Studio 17 2022, x64 | 同上 |
| Nsight Systems | 2023.4.4（`C:\Program Files\NVIDIA Corporation\Nsight Systems 2023.4.4`） | 目录存在 |

### Aux Streams API 在本机头文件中的可用性（已逐条确认）

| API | 位置 | 存在 |
|---|---|---|
| `IBuilderConfig::setMaxAuxStreams(int32_t)` | `NvInfer.h:11194` | ✅ 构建期 |
| `IBuilderConfig::getMaxAuxStreams()` | `NvInfer.h:11204` | ✅ |
| `ICudaEngine::getNbAuxStreams()` | `NvInferRuntime.h:3592` | ✅ 只读，实际启用数 |
| `IExecutionContext::setAuxStreams(cudaStream_t*, int32_t)` | `NvInferRuntime.h:4739` | ✅ 可选，本 DLL **不调用** |

头文件原文的两条关键约定（决定了本实验的做法）：

1. `setMaxAuxStreams` 注释：*"The resulting engine may use fewer auxiliary streams than the maximum if the network does not contain enough parallelism or if TensorRT determines that using more auxiliary streams does not help improve the performance."*
   → **构建上限 ≠ 实际使用数**，必须实测 `getNbAuxStreams()`。
2. `setAuxStreams` 注释：*"If this API is not called before the enqueueV3() call, then TensorRT will use the auxiliary streams created by TensorRT internally."* 且 *"At the end of the enqueueV3() call, TensorRT will make sure the main stream wait on the activities on all the auxiliary streams."*
   → 本 DLL 未调用它，走的就是 TRT 自动托管路径；且**主流上的一次同步即可覆盖全部辅助流工作**。这两点分别对应约束 5.3 与 5.4。

---

## 2. DLL 对外导出接口（C ABI）

头文件 `include/limr/lmr_infer.h`，实现 `src/limr/lmr_infer_shim.cpp`。

| 函数 | 位置 | 约定 |
|---|---|---|
| `lmr_create(engine_path, input_w, input_h, model_out_w, model_out_h, threshold)` | `lmr_infer_shim.cpp:99` | `extern "C"`，`LMR_API`（`__declspec(dllexport)`），返回不透明 `LmrContext*`，失败返回 `NULL` |
| `lmr_infer(ctx, bgr, high_w, high_h, mask_out, score_out, label_out)` | `lmr_infer_shim.cpp:186` | 返回 `0` 成功，`-1/-2/-3` 失败 |
| `lmr_set_mask_mode(ctx, mode)` | `lmr_infer_shim.cpp:272` | `0`=模型自带 `pred_mask`（默认），`1`=阈值化 `anomaly_map` |
| `lmr_destroy(ctx)` | `lmr_infer_shim.cpp:276` | 释放全部 GPU 资源 |

跨边界只用 `uint8_t*` / `int` / `float` / `const char*`，不传任何 C++ 对象。**本次实验不得改动此 ABI。**

`LmrContext` 结构体定义在 `lmr_infer_shim.cpp:78`，非导出：

```
trt::TrtEngine engine;  cudaStream_t stream;
int input_w/h, model_out_w/h;  float threshold;  bool skip_normalization=true;  int mask_mode=0;
DeviceBuffer d_bgr, d_resized, d_inner, d_trt_input, d_raw_anomaly_map, d_mask;
std::vector<uint8_t> h_mask;
```

---

## 3. TensorRT Runtime / Engine 加载路径

```
lmr_create()                                    lmr_infer_shim.cpp:99
  └─ ctx->engine.load(path, FP16, input_h, input_w)      :113  →  TrtEngine::load
       ├─ 扩展名 .engine → loadFromPlan()                trt_engine.cpp:181
       │    ├─ readBinaryFile()                          整个文件读进 std::vector<char>
       │    ├─ createInferRuntime(logger_)               trt_engine.cpp:186
       │    ├─ runtime->deserializeCudaEngine(...)       trt_engine.cpp:195
       │    ├─ engine->createExecutionContext()          trt_engine.cpp:202  ★ 单实例
       │    ├─ allocateBuffers(1)                        收集 I/O 张量元数据
       │    └─ updateBindingBuffers()                    cudaMalloc + setTensorAddress
       ├─ 扩展名 .onnx  → （见第 4 节）
       └─ 其它          → throw "Unsupported model format"
```

### 生命周期

| 资源 | 创建 | 销毁 |
|---|---|---|
| `IRuntime` | `trt_engine.cpp:186` / `:373` | `unique_ptr`，`~TrtEngine` 或 `clearLoadedEngine()` |
| `ICudaEngine` | `trt_engine.cpp:194` / `:374` | 同上 |
| `IExecutionContext` | `trt_engine.cpp:202` / `:382` | 同上。**全局仅一个** |
| `cudaStream_t stream_`（TrtEngine 私有） | `trt_engine.cpp:113`（构造函数） | `trt_engine.cpp:136`（析构） |
| `cudaStream_t LmrContext::stream` | `lmr_infer_shim.cpp:113` | `lmr_infer_shim.cpp:280` |

**注意存在两条流**：`TrtEngine` 构造函数自己建了一条 `stream_`，`LmrContext` 又建了一条 `stream`。实际推理用的是后者——`lmr_infer()` 把 `ctx->stream` 显式传给 `engine.infer(..., s)`，而 `TrtEngine::infer` 只在参数为 `nullptr` 时才回退到 `stream_`（`trt_engine.cpp:641` 附近的 `executionStream = stream ? stream : stream_`）。所以 **`TrtEngine::stream_` 是一条从不被使用的空流**，属于既有代码现状，本次不改。

### 4. Engine 构建路径（审计问题 A / B 的答案）

`TrtEngine::load()`（`trt_engine.cpp:140`）对 `.onnx` 的处理：

```
enginePath = getEngineCachePath(onnx, precision, H, W)      trt_engine.cpp:135
   → 文件名 = <stem>.<fp16|fp32>.<H>x<W>.onnx-<FNV1a(onnx内容)>.engine
若缓存存在且不比 onnx 旧 → loadFromPlan(缓存)
否则 → buildFromOnnx(onnx, 缓存路径, ...)                    trt_engine.cpp:354
```

`buildFromOnnx` 内部的构建配置（**这就是本次实验必须逐项保持一致的基线**）：

| 配置项 | 取值 | 位置 |
|---|---|---|
| `createNetworkV2(flags)` | `0`（无显式 batch、无 strongly-typed 等标志） | `trt_engine.cpp:242` |
| ONNX 解析 | `nvonnxparser::createParser` + `parseFromFile(kINFO)` | `trt_engine.cpp:254` |
| 精度标志 | `#if NV_TENSORRT_MAJOR < 11` 才设 `kFP16`/`kINT8`；**TRT 11 上不设任何精度标志** | `trt_engine.cpp:271` 附近 |
| workspace | `setMemoryPoolLimit(kWORKSPACE, 1 GiB)` | `trt_engine.cpp:283` |
| OptimizationProfile | `min=opt=max=(1,3,H,W)`（对固定形状）；动态维时 min=224 / max=448 | `trt_engine.cpp:290` 附近 |
| 序列化 | `builder->buildSerializedNetwork` | `trt_engine.cpp:294` |
| 落盘 | `saveEngine()` 到缓存路径 | `trt_engine.cpp:312` |

> ⚠️ **重要事实（影响报告措辞）**：缓存文件名里的 `fp16` 只是命名（`precisionTag(Precision::FP16)`），**TensorRT 11 上并没有真的设置 `BuilderFlag::kFP16`**——该分支被版本宏挡住。TRT 11 网络是强类型，精度由 ONNX 张量类型决定。实测现有引擎的输入张量是 **fp32**。因此这些生产引擎并非“FP16 引擎”。本次实验**不做任何变更**，A0–A3 与生产保持同一精度设置，只是如实记录这一点。

### 5. 现有生产引擎实测

用 `limr_aux_builder.exe --inspect`（内部即 `deserializeCudaEngine` + `getNbAuxStreams`）：

```
limr_print_672.fp16.672x672.onnx-6d2bcc2387623278.engine
  TensorRT 11.1.0 (build 106), CUDA runtime 12040
  Engine actual aux streams: 2
  Engine device memory (upper bound): 260.128 MiB
  IN  input       [1,3,672,672]  fp32
  OUT pred_score  [1]            fp32
  OUT pred_label  [1]            bool
  OUT anomaly_map [1,672,672]    fp32
  OUT pred_mask   [1,672,672]    bool

limr_aebad_1120.fp16.1120x1120.onnx-b63b56eaa37c1cb6.engine
  Engine actual aux streams: 2
  Engine device memory (upper bound): 677.1 MiB
  IN  input       [1,3,1120,1120] fp32
  （输出同上，尺寸 1120）
```

**结论 C：生产引擎本来就在用 2 条辅助流。** 本次实验的 A0 是“人为关掉并行”的对照，不是“现状”。

---

## 6. 推理执行路径与同步逻辑

`lmr_infer()`（`lmr_infer_shim.cpp:186`）单次调用的完整时序，全部在**同一条 `ctx->stream`** 上：

| # | 操作 | 位置 | 是否在计时口径内 |
|---|---|---|---|
| 1 | `cudaMemcpyAsync` H2D：整帧 BGR（`high_w*high_h*3`） | `:196` | DLL 端到端：是；纯引擎：否 |
| 2 | `nppGetStreamContext` + `nppiResize_8u_C3R_Ctx`（LINEAR）到模型输入尺寸 | `:208` | 同上 |
| 3 | `launchLayoutConvertNorm`：BGR 交错 uint8 → CHW float，`/255`（`skip_normalization=true`） | `:229` | 同上 |
| 4 | `engine.infer(...)` → `cudaMemcpyAsync` D2D 入引擎输入 + **`context_->enqueueV3(executionStream)`** | `trt_engine.cpp:623` / `:629` | 两者都含 |
| 5 | `cudaMemcpyAsync` D2D：`anomaly_map` → `d_raw_anomaly_map` | `:237` | 两者都含 |
| 6 | mask 回读（`mask_mode==1` 先 `launchGenerateMaskFromMap` 再 D2H；否则直接 D2H `pred_mask`） | `:246` / `:251` | 两者都含 |
| 7 | `cudaMemcpyAsync` D2H：`pred_score`、`pred_label` | `:258` / `:260` | 两者都含 |
| 8 | **`cudaStreamSynchronize(s)`** | `:262` | 两者都含 |

### 同步审计结论

- 全流程**只有一处**同步：`lmr_infer` 末尾的 `cudaStreamSynchronize(s)`（`:262`）。
- `lmr_destroy` 里还有一次 best-effort 同步（`:279`），只在析构时发生。
- **没有任何 `cudaDeviceSynchronize()`**，没有 CUDA Event，没有 GPU 后处理。
- **不存在需要删除的冗余同步。** 由于 TRT 在 `enqueueV3()` 结尾会让主流等待所有辅助流（第 1 节引述的头文件约定），这一处主流同步**已经覆盖辅助流**；计时以主流末尾为准即可包含全部推理工作。
- Teacher 与 Student 在本次方案中**不存在由本 DLL 控制的并发区间**——它们都在同一个 `enqueueV3()` 内部，由 TensorRT 自行调度。因此不存在“人为插入全设备同步挡住并发”的风险。

---

## 7. 动态输入尺寸与 Optimization Profile

- 判定：`input_spatial_dynamic_ = (nbDims==4 && (d[2]==-1 || d[3]==-1))`（`trt_engine.cpp:215` / `:392` 附近）。
- **部署的实际引擎都是固定形状**（672 与 1120 均为具体维度），走 `updateBindingBuffers()` 分支，不调用 `setInputShape()`。
- `include/engine/InputShape.h` 里 `minSupportedSpatialSize()=224` / `maxSupportedSpatialSize()=448` 与 `isSupportedDynamicSpatialShape()` 只约束**动态**引擎，对固定的 672/1120 引擎不生效。这是既有设计，本次不改。
- `lmr_create` 会把调用方给的 `input_w/h`、`model_out_w/h` 与引擎实际形状**逐项校验**，不一致直接返回 `NULL`（`lmr_infer_shim.cpp:139` 起）。因此换引擎必须同时改尺寸，否则静默失败——这条对 A0–A3 实验同样适用（四组尺寸一致，不受影响）。

---

## 8. DLL 多线程处理

- DLL **没有任何互斥/锁/线程局部状态**。`LmrContext` 内的 `trt::TrtEngine`、CUDA stream、各 device buffer 都是单实例且可变的。
- 因此**当前 DLL 不是线程安全的**：同一 `LmrContext` 被多线程并发调用会共享同一 `IExecutionContext` 与同一 stream，属于未定义行为。
- 本次 Aux Streams 实验明确按**单请求、batch=1**进行，**不改变**这一既有约束，也不把“多请求并发吞吐”和“单请求内部并行”混为一谈。
- `TrtEngine::infer` 内有 `if (batchSize != 1) throw` 保护（`trt_engine.cpp:617` 附近）。

---

## 9. 构建配置

`CMakeLists.txt`：

- C++17，MSVC 下 `/utf-8`（**源码 UTF-8**，与 HKYDVisionClient 的 GBK/MFC 无关）。
- `TRT_DIR` 默认 `C:/deps/TensorRT-11.1.0.106`；链接 `nvinfer_11 nvonnxparser_11 cudart nppc nppig`。
- `lmr_infer` = SHARED，源文件 4 个：`lmr_infer_shim.cpp`、`trt_engine.cpp`、`preprocess.cu`、`postprocess_mask.cu`。
- `test_limr_dll` = 冒烟测试（224×224 引擎）。
- 本次**新增**两个 EXE 目标：`limr_aux_builder`、`limr_aux_bench`（详见 `implementation.md`）。`lmr_infer` 目标的源码与导出符号**一字未动**。

---

## 10. 本次修改方案

**原则：运行时职责不变，构建期新增一个开关，对外 ABI 一字不改。**

1. `include/engine/TrtEngine.h` / `src/engine/trt_engine.cpp`
   - 把原 `buildFromOnnx()` 里的“构建”一半抽成静态 `buildSerializedNetwork(...)`，**构建参数一字未改**，仅新增 `maxAuxStreams` 入参（`>=0` 时调 `config->setMaxAuxStreams`；`<0` 时完全不碰该字段）。
   - 新增 `buildEngineFile(...)`：离线构建到**指定路径**（生产缓存路径由 ONNX 哈希决定，不可复用，否则会覆盖生产引擎）。
   - 新增 `getNbAuxStreams()`，并在 `loadFromPlan` / `buildFromOnnx` 成功后打印引擎运行时事实（路径、TRT/CUDA 版本、**实际**辅助流数、TRT 声明显存、各 I/O 张量形状与类型）。
   - `TrtEngine` 是 DLL 内部 C++ 类，**不是**导出符号，改动不影响 C ABI。
2. `src/limr/lmr_infer_shim.cpp`
   - `lmr_create` 中新增日志：CUDA 设备信息、流初始化结果、以及“辅助流交由 TensorRT 托管”的说明。
   - **不改动** 任何推理时序、同步点、缓冲分配或返回语义。
3. `tools/limr_aux_builder.cpp` + `tools/limr_aux_bench.cpp` + `tools/gen_aux_input.py`（新增，不改既有文件）
4. `CMakeLists.txt`：新增两个 EXE 目标。

**明确不做**：
- 不调用 `IExecutionContext::setAuxStreams()` 手动管理辅助流（约束 5.3；TRT 自动托管已足够，手动管理会引入生命周期与事件依赖风险）。
- 不引入第二个 Engine、不拆 Teacher/Student、不引入 Python 运行时。
- 不覆盖任何现有生产引擎（输出目录独立）。
- 不启用 CUDA Graph（第一轮），留到 A0–A3 普通执行基线完成之后单独评估。
