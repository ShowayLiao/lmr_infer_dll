# TensorRT Aux Streams 对照实验 · 复现指南（Windows）

本目录是 **LiMR 单引擎 TensorRT 辅助 CUDA 流（Within-Inference Multi-Streaming）对照实验** 的交付物。
实验不改模型、不拆网络、不改 DLL 对外 ABI，只改变 **Engine 构建期的 `IBuilderConfig::setMaxAuxStreams`**。

| 文件 | 内容 |
|---|---|
| [architecture_audit.md](architecture_audit.md) | 现有 DLL 的 Engine 构建/推理/同步路径审计 |
| [implementation.md](implementation.md) | 代码修改内容、关键 API、Aux Streams 使用方式 |
| [report.html](report.html) | 中文离线性能报告（用浏览器直接打开，无外部依赖） |
| [benchmark.csv](benchmark.csv) | 全部正式性能数据 |
| [correctness.csv](correctness.csv) | 各引擎输出数值一致性 |
| `../../run_aux/` | 驱动脚本与原始日志 |

---

## 1. 前置环境

本实验在以下环境实测完成：

| 组件 | 版本 |
|---|---|
| Windows | 11 Pro 10.0.26200 |
| GPU | NVIDIA GeForce RTX 3060 12 GB（sm_86） |
| 驱动 | 610.88 |
| CUDA | 12.4（`CUDART_VERSION` 12040） |
| TensorRT | 11.1.0.106，安装于 `C:\deps\TensorRT-11.1.0.106` |
| Visual Studio | 2022 Community（用其自带 CMake 3.30.5，**不要用 `PATH` 里的 3.15.0**） |
| Python | 3.12（仅用于输入准备与报告生成；**测量全部在 C++ 侧**） |
| Nsight Systems | 2023.4.4（可选，用于 kernel 重叠证据） |

运行时 DLL 搜索路径：

```bat
set TRT_BIN=C:\deps\TensorRT-11.1.0.106\bin
set CUDA_BIN=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin
set PATH=%TRT_BIN%;%CUDA_BIN%;%PATH%
```

---

## 2. 构建

```bat
cd <repo>
set CMAKE="C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"

%CMAKE% -S . -B build -G "Visual Studio 17 2022" -A x64 -DTRT_DIR=C:/deps/TensorRT-11.1.0.106
%CMAKE% --build build --config Release --target lmr_infer limr_aux_builder limr_aux_bench
```

产物（`build\Release\`）：

- `lmr_infer.dll` / `lmr_infer.lib` — **生产 DLL，对外 ABI 未变**
- `limr_aux_builder.exe` — A0–A3 引擎离线构建器
- `limr_aux_bench.exe` — 延迟测量 + 数值比对

> `lmr_aux_bench.exe` 通过导入库调用真实 DLL 导出接口；它同时直连 TensorRT 做「纯引擎」计时与原始张量比对。

---

## 3. 准备输入

对照组共用同一份测试输入，只生成一次：

```bat
python tools\gen_aux_input.py --image breakdown_view.png --size 672 ^
    --out-engine-input run_aux\in\engine_672.f32 ^
    --out-frame run_aux\in\frame_full.bgr --frame-size 3024x3024

python tools\gen_aux_input.py --image breakdown_view.png --size 1120 ^
    --out-engine-input run_aux\in\engine_1120.f32 --frame-size 3024x3024
```

- `engine_<size>.f32`：引擎侧输入（float32 NCHW，(1,3,H,W)），通道顺序与数值口径与 DLL 内部
  `layoutConvertNormKernel(skip_normalization=true)` 一致。
- `frame_full.bgr`：全分辨率裸 BGR 帧，供 DLL 端到端模式使用。

---

## 4. 构建 A0–A3 对照引擎

```bat
build\Release\limr_aux_builder.exe --onnx h:\trans\limr_print_672.onnx --size 672 ^
    --out-dir run_aux\engines_672 --prefix limr_print_672 --streams -1,0,1,2,3
```

| 组 | `setMaxAuxStreams` |
|---|---|
| A0 | `0`（强制单流基线） |
| A1 | `1` |
| A2 | `2` |
| A3 | `3` |
| P  | 不设置（TensorRT 默认启发式，即现有生产引擎的构建方式） |

**输出写在 `run_aux\engines_*`，不会覆盖任何现有生产 `.engine`。**

> ⚠️ A0 的构建耗时明显长于其它组（本机实测数分钟到十几分钟）：强制单流后 TensorRT 的
> tactic 搜索空间更大。属正常现象，不是卡死——可用 `nvidia-smi` 观察 GPU 利用率确认。

探针模式（只读，可对生产引擎使用）：

```bat
build\Release\limr_aux_builder.exe --inspect h:\trans\limr_print_672.fp16.672x672.onnx-6d2bcc2387623278.engine
```

---

## 5. 测量

一键（推荐）：

```bat
python run_aux\bench_all.py --size 672 --prefix limr_print_672 --streams -1,0,1,2,3
python run_aux\bench_all.py --size 1120 --prefix limr_aebad_1120 --streams -1,0,1
```

或手动逐条：

```bat
REM 纯引擎前向（CUDA Events，不含 H2D/D2H/预处理）
build\Release\limr_aux_bench.exe --mode engine --engine <e.engine> --id A1 ^
    --input-bytes run_aux\in\engine_672.f32 --size 672 ^
    --iters 300 --warmup 100 --rounds 3 --csv run_aux\out\benchmark.csv

REM DLL 端到端（走真实导出接口 lmr_create/lmr_infer/lmr_destroy）
build\Release\limr_aux_bench.exe --mode dll --engine <e.engine> --id A1 ^
    --image run_aux\in\frame_full.bgr --image-size 3024x3024 --size 672 ^
    --iters 300 --warmup 100 --rounds 3 --csv run_aux\out\benchmark.csv

REM 数值一致性（各引擎 vs A0，逐张量 + 重复推理稳定性）
build\Release\limr_aux_bench.exe --mode compare --ref <a0.engine> ^
    --engines <a0>,<a1>,<a2>,<a3> --input-bytes run_aux\in\engine_672.f32 ^
    --size 672 --repeats 5 --csv run_aux\out\correctness.csv
```

统一条件（由工具强制，不可对单组调整）：batch=1、同一 GPU、同一输入、同尺寸、
同数据类型、同预处理、同测量区间、同调用方式；先热身 100 次再计时 300 次 × 3 轮。

---

## 6. Kernel 重叠证据（可选）

```bat
python run_aux\capture_nsys.py --size 672 --prefix limr_print_672 --groups A0,A1,A2,A3
```

产出 `run_aux\out\nsys\`：

- `aux_672_A*.nsys-rep` — 可用 Nsight Systems GUI 打开的时间线
- `*_cuda_gpu_trace.csv` — 逐 kernel 的 (stream, start, duration)
- `*_overlap.txt` — 量化结论

重叠量化口径：`重叠节省时间 = Σ(kernel 时长) − 所有 kernel 时间区间的并集长度`。
**该值显著大于 0 才能说明真的有多流 kernel 并发**；接近 0 则说明即便
`getNbAuxStreams() > 0` 也没有产生实际并发收益。

---

## 7. 生成报告

```bat
python run_aux\make_report.py     REM -> reports\tensorrt_aux_streams\report.html
```

报告为纯离线 HTML（内联 CSS/SVG，无 CDN），直接双击打开即可。

---

## 8. 常见问题

| 现象 | 原因 / 处理 |
|---|---|
| `Cannot open shared object file` / 加载 DLL 失败 | TensorRT 的 `bin` 与 CUDA 的 `bin` 不在 `PATH` |
| `lmr_create` 返回 `NULL` | 引擎形状与传入的 `input_w/h`、`model_out_w/h` 不一致，或引擎缺少 `anomaly_map`/`pred_score`/`pred_label`/`pred_mask` 四路输出。DLL 会按项校验后拒绝，不静默降级 |
| 找不到 `nvinfer_11.dll` | TensorRT 的运行时 DLL 在 `bin\` 而不是 `lib\` |
| `cmake` 报找不到 CUDA / C++17 | `PATH` 里的 CMake 3.15 过旧，改用 VS2022 自带的那份 |
| A0 构建特别慢 | 单流强制导致 tactic 搜索空间变大，属正常 |
| `nsys profile` 报权限不足 | 需要管理员权限运行，或开启驱动性能计数器权限 |
| `nsys stats` 提示 `does not contain GPU trace data` | nsys 2023.4.4 采集这条网络时会报 `Wrong event order has been detected`，整条轨迹被丢弃。加 `--cuda-flush-interval=500` 可稳定避开；`capture_nsys.py` 已内置该参数 |
| Nsight 轨迹里出现几十条只有 1 个 kernel 的流 | 驱动/运行时的一次性小流。判断“有几条流在真正工作”请用报告中的**有效 stream 数**（kernel 数 ≥ 总数 1% 的流），不要用流的总数 |
| A0 的构建特别慢 | 强制单流后 TensorRT 的 tactic 搜索空间变大，属正常现象；本机实测约 100 s（672）/ 170 s（1120），与其它组同量级 |
