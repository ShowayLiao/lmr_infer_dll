# 实施说明 · TensorRT Aux Streams 对照实验

> 对应审计：[architecture_audit.md](architecture_audit.md)
> 核心约束：**单 ONNX、单 Engine、DLL 对外 C ABI 一字不改、运行时不引入手动流调度。**

---

## 1. 修改清单

| 文件 | 类型 | 说明 |
|---|---|---|
| `include/engine/TrtEngine.h` | 改 | 新增 `buildEngineFile()`、`getNbAuxStreams()`、`BuildStats`；`buildFromOnnx()` 增加 `maxAuxStreams` 形参 |
| `src/engine/trt_engine.cpp` | 改 | 抽出静态 `buildSerializedNetwork()`；接入 `setMaxAuxStreams`；新增引擎运行时事实日志 |
| `src/limr/lmr_infer_shim.cpp` | 改 | `lmr_create` 增加设备/流初始化日志；**推理时序未动** |
| `CMakeLists.txt` | 改 | 新增两个 EXE 目标（`limr_infer` 目标本身未动） |
| `tools/limr_aux_builder.cpp` | 新增 | A0–A3(+P) 引擎离线构建器 + 引擎探针 |
| `tools/limr_aux_bench.cpp` | 新增 | C++ 延迟测量 + 数值一致性比对 |
| `tools/gen_aux_input.py` | 新增 | 生成对照组共用的测试输入（不参与测量） |
| `run_aux/bench_all.py` | 新增 | 编排测量 |
| `run_aux/capture_nsys.py` | 新增 | Nsight Systems 采集 + kernel 重叠量化 |
| `run_aux/make_report.py` | 新增 | 生成离线 HTML 报告 |

**DLL 导出符号（`lmr_create` / `lmr_infer` / `lmr_set_mask_mode` / `lmr_destroy`）的参数、返回语义、调用约定全部未变**，`lmr_infer.h` 未修改。

---

## 2. 关键实现

### 2.1 构建逻辑复用（为什么 A0–A3 之间不可能漂移）

原 `TrtEngine::buildFromOnnx()` 内含「解析 ONNX → 配置 → 序列化」与「落盘 → 反序列化 → 建上下文 → 分缓冲」两半。本次把前一半抽成静态函数：

```cpp
static std::unique_ptr<nvinfer1::IHostMemory>
buildSerializedNetwork(onnxPath, precision, h, w, maxAuxStreams, Logger&);
```

- `buildFromOnnx()` 现在就是「调它 + 落盘 + 建上下文」，**构建参数一字未改**。
- `buildEngineFile()`（新增）是「调它 + 落到指定路径 + 反序列化探针」，**不建执行上下文、不占绑定缓冲**。
- 两个入口共用同一个 `buildSerializedNetwork`，因此 A0–A3 与 P 组的 **Profile / workspace / 精度标志 / 网络 flags 全部来自同一段代码**，只差 `setMaxAuxStreams`。这是「不得对某一组单独调整」在代码层面的保证，而不是靠人工对照。

### 2.2 Aux Streams 的唯一开关

```cpp
// trt_engine.cpp · buildSerializedNetwork()
if (maxAuxStreams >= 0) {
    if (!config->setMaxAuxStreams(maxAuxStreams)) {
        throw std::runtime_error("Failed to set maxAuxStreams=" + std::to_string(maxAuxStreams));
    }
}
```

- `maxAuxStreams < 0` → **完全不碰该字段**，TensorRT 用自带启发式。这是现有生产引擎的构建方式，对应报告里的 **P 组**。
- `0` → 强制单流（A0）。`1/2/3` → 对应 A1/A2/A3。
- 设置失败**直接抛异常并中止构建**，不会静默退化成另一个配置。

> ⚠️ `setMaxAuxStreams` 是**构建期** API。序列化进 `.engine` 之后运行时改不了——`ICudaEngine` 只提供只读的 `getNbAuxStreams()`。所以「把开关塞进 DLL 运行路径」在技术上不可能，本实验由离线构建器负责。

### 2.3 运行时如何记录「实际」辅助流数量

`loadFromPlan()` / `buildFromOnnx()` 成功后统一调用新增的 `logEngineRuntimeFacts()`，打印：

```
[INFO] Engine path: ...
[INFO] TensorRT 11.1.0 (build 106), CUDA runtime 12040
[INFO] Engine actual aux streams: 2 (getNbAuxStreams)
[INFO] Engine device memory (upper bound): 260.128 MiB
[INFO]   IN  input [1,3,672,672] fp32
[INFO]   OUT pred_score [1] fp32 ...
```

**构建上限与实际启用数是两条独立记录**，报告里分别成列。

### 2.4 辅助流由谁来管：TensorRT 自动托管

DLL **不调用** `IExecutionContext::setAuxStreams()`。

依据（本机头文件 `NvInferRuntime.h:4729` 原文）：*"If this API is not called before the enqueueV3() call, then TensorRT will use the auxiliary streams created by TensorRT internally."*

选择理由（对应约束 5.3）：
- 自动托管不需要 DLL 持有流句柄，**没有生命周期/释放顺序风险**；
- 手动管理要求流数量与 `getNbAuxStreams()` 匹配、flags 合适、事件依赖正确、卸载前释放——对本实验而言是纯粹的风险增量，没有收益增量；
- 实验目标是「单引擎内 TRT 原生调度能否重叠 Teacher/Student」，自动托管正是该能力的默认形态。

### 2.5 同步逻辑：未做任何改动，且已论证足够

审计确认全流程只有一处同步：`lmr_infer()` 末尾的 `cudaStreamSynchronize(s)`（`lmr_infer_shim.cpp:262`）。**本次未增删任何同步点。**

为什么这一处就够（不需要额外等待辅助流）：

> `NvInferRuntime.h:4718` — *"At the end of the enqueueV3() call, TensorRT will make sure the main stream wait on the activities on all the auxiliary streams."*

TensorRT 在 `enqueueV3()` 内部已经在主流上插入了「等待全部辅助流完成」的事件依赖，因此后续在主流上的任何同步（包括本 DLL 的那一处）**必然覆盖辅助流产出**。同理，基准工具以主流为对象记录 CUDA Event，其 elapsed time 也天然包含全部辅助流工作。

**这也意味着不存在「为了并发而删除同步」的诱惑**：唯一那处同步是正确性所需，且它不阻塞任何跨流并发——并发发生在 `enqueueV3()` 内部。

### 2.6 多线程：维持原状

DLL 仍然没有锁，`LmrContext` 仍不可多线程共享。本实验按**单请求、batch=1** 进行，**没有**为了实验改变该约束。这一点在报告中作为遗留风险单列。

---

## 3. 新增内部 API

```cpp
// include/engine/TrtEngine.h（DLL 内部 C++ 类，非导出符号）

struct BuildStats {
    int requested_max_aux_streams = -1;  // -1 = 未设置，用 TRT 默认启发式
    int actual_aux_streams = -1;         // 构建后 engine->getNbAuxStreams()
    size_t engine_bytes = 0;
    double build_seconds = 0.0;
};

bool buildEngineFile(onnxPath, outputEnginePath, precision,
                     height, width, maxAuxStreams = -1, BuildStats* stats = nullptr);

int getNbAuxStreams() const;   // 未加载引擎时返回 -1
```

---

## 4. 工具与用法

### 4.1 构建 A0–A3（+P）

```bat
build\Release\limr_aux_builder.exe ^
    --onnx h:\trans\limr_print_672.onnx --size 672 ^
    --out-dir run_aux\engines_672 --prefix limr_print_672 ^
    --streams -1,0,1,2,3
```

产出 `<prefix>_default.engine`（P）与 `<prefix>_aux{0,1,2,3}.engine`，以及同名 `.json` 元数据（ONNX SHA256、TRT/CUDA 版本、GPU、构建上限、**实际辅助流数**、构建耗时、引擎字节数）。

**输入目录与生产引擎完全分离，绝不覆盖现有 `.engine`。**

探针模式（只读，可对生产引擎使用）：

```bat
build\Release\limr_aux_builder.exe --inspect h:\trans\limr_print_672.fp16.672x672.onnx-6d2bcc2387623278.engine
```

### 4.2 测量

```bat
build\Release\limr_aux_bench.exe --mode engine --engine <e.engine> --id A1 ^
    --input-bytes run_aux\in\engine_672.f32 --size 672 ^
    --iters 300 --warmup 100 --rounds 3 --csv run_aux\out\benchmark.csv

build\Release\limr_aux_bench.exe --mode dll --engine <e.engine> --id A1 ^
    --image run_aux\in\frame_full.bgr --image-size 3024x3024 --size 672 ^
    --iters 300 --warmup 100 --rounds 3 --csv run_aux\out\benchmark.csv

build\Release\limr_aux_bench.exe --mode compare --ref <a0.engine> ^
    --engines <a0>,<a1>,<a2>,<a3> --input-bytes run_aux\in\engine_672.f32 ^
    --size 672 --repeats 5 --csv run_aux\out\correctness.csv
```

`--mode dll` 链接的是 `lmr_infer.lib`，调用的是**真实导出接口** `lmr_create`/`lmr_infer`/`lmr_destroy`——不依赖 Python 完成 DLL 测量。

### 4.3 一键

```bat
python run_aux\bench_all.py --size 672 --prefix limr_print_672 --streams -1,0,1,2,3
python run_aux\capture_nsys.py --size 672 --prefix limr_print_672 --groups A0,A1,A2,A3
python run_aux\make_report.py
```

---

## 5. 明确未做

| 未做项 | 原因 |
|---|---|
| 调用 `IExecutionContext::setAuxStreams()` 手动管理辅助流 | 约束 5.3；自动托管已足够，手动管理只增风险 |
| 第二个 Engine / Teacher 专属 Context / 手动特征融合 | 约束 10 明令禁止，且作者已确认无收益 |
| 引入 Python 完成生产推理或 DLL 测量 | 约束「不依赖 Python 完成最终 DLL 性能验证」 |
| 修改 FP16 / Profile / workspace / 网络 flags | 会污染实验，无法归因 |
| 覆盖现有生产 `.engine` | 约束 10 |
| 启用 CUDA Graph | 第一轮先建立 Aux Streams 普通执行基线，避免两个变量混淆 |
| 新增对外 DLL API | 约束「不新增不必要的对外 DLL API」；`getNbAuxStreams` 走日志输出而非新导出符号 |
| 修改异常图生成 / 业务输出格式 | 约束 9 |
