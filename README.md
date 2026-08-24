<div align="center">
  <h1>🔬 Limr — Anomalib 通用异常检测推理库 (lmr_infer.dll)</h1>
  <p><b>基于 TensorRT 11 / CUDA 12 的轻量推理 DLL：兼容 Anomalib 生态，输入一张图 → 缺陷 mask + 分数 + OK/NG 标签</b></p>
  <p>
    <img src="https://img.shields.io/badge/Language-C/C++-blue.svg?style=flat-square" alt="C/C++">
    <img src="https://img.shields.io/badge/TensorRT-11.1-76b900.svg?style=flat-square" alt="TensorRT">
    <img src="https://img.shields.io/badge/CUDA-12.4-green.svg?style=flat-square" alt="CUDA">
    <img src="https://img.shields.io/badge/Anomalib-Compatible-orange.svg?style=flat-square" alt="Anomalib">
    <img src="https://img.shields.io/badge/OpenCV-0%20dependency-red.svg?style=flat-square" alt="No OpenCV">
    <img src="https://img.shields.io/badge/Platform-Windows-0078d7.svg?style=flat-square" alt="Windows">
    <img src="https://img.shields.io/badge/Interface-C%20ABI-lightgrey.svg?style=flat-square" alt="C ABI">
  </p>
</div>

---

## 📖 它是什么

`lmr_infer.dll`（品牌名 **Limr**）把 **Anomalib 生态兼容**的异常检测模型的**推理全流程**封装成一个对外只暴露 **C 接口** 的 DLL。它**不局限于 LiMR**——只要模型按 Anomalib 约定输出 `anomaly_map` / `pred_score` / `pred_label` / `pred_mask` 四类张量（LiMR、PatchCore、PaDiM、EfficientAD 等均适用），即可无缝接入：

```
连续 BGR 图  →  NPP resize → NCHW /255 → TensorRT 引擎 → anomaly_map + pred_score + pred_label + pred_mask
```

- 输入一张任意尺寸的 BGR 图（DLL 内部自动 resize 到模型输入）。
- 输出一个**二值缺陷 mask**（0/1，模型分辨率）+ **整体异常分数** + **OK/NG 标签**。
- 面向外部复用：**只需一个 DLL + 一个头文件**，不暴露任何 C++ 对象，零 OpenCV 依赖，TRT/CUDA 链接全部收进 DLL 内部。

---

## 🧩 提供的接口（纯 C ABI）

| 函数 | 说明 |
| :--- | :--- |
| `lmr_create(...)` | 加载引擎、分配 GPU 缓冲，返回上下文句柄（不透明 `LmrContext*`） |
| `lmr_infer(...)` | 对一帧 BGR 图推理，写 mask / score / label |
| `lmr_set_mask_mode(...)` | 选择缺陷 mask 来源：`0`=模型自带 `pred_mask`（固定阈值）；`1`=阈值化 `anomaly_map`（可调） |
| `lmr_destroy(...)` | 释放上下文与全部 GPU 资源 |

```c
// include/limr/lmr_infer.h

LmrContext* lmr_create(const char* engine_path,
                       int input_w, int input_h,   // 模型输入尺寸（须与 .engine 一致）
                       int model_out_w, int model_out_h,   // 模型输出尺寸（通常 = 输入）
                       float threshold);            // 仅在 mask_mode=1 时用于阈值化 anomaly_map

int lmr_infer(LmrContext* ctx,
              const uint8_t* bgr, int high_w, int high_h,   // 连续 BGR（3 通道交错）
              uint8_t* mask_out,                             // 至少 model_out_w*model_out_h 字节，写 0/1
              float* score_out, int* label_out);             // 整体分数 + OK/NG；返回 0 成功

void lmr_set_mask_mode(LmrContext* ctx, int mode);  // 0=pred_mask(默认)  1=anomaly_map阈值
void lmr_destroy(LmrContext* ctx);
```

> **跨边界类型**：接口只使用 `uint8_t*` / `int` / `float` / `const char*`，**不跨边界传任何 C++ 对象**（`cv::Mat`、`std::`）——这是它能被 C、C++、Python 无缝调用的关键。

---

## 📌 缺陷 mask 的两种阈值策略

| 模式 | `lmr_set_mask_mode` | 阈值来源 | 适用 |
| :--- | :---: | :--- | :--- |
| 模型自身 mask | `0`（默认） | **模型内部**，烘焙在 `pred_mask` | 免调参，最省心，适合产线直接使用 |
| 阈值化 异常图 | `1` | **你手动调** `--threshold` | 需要收紧/放宽缺陷区域时精调 |

经验值（`breakdown_view` 金属件）：`threshold=0.5`→缺陷占比 ~15%（偏大），`0.7`→~3%（正好圈住孔洞），`0.8`→~2%（偏紧）。

---

## 👨‍💻 用 C++ 调用

```cpp
// example.cpp
#include "limr/lmr_infer.h"
#include <opencv2/opencv.hpp>   // 仅供读取图片；DLL 本身与 OpenCV 无关
#include <vector>
#include <cstdio>

int main(int argc, char** argv) {
    if (argc < 3) { printf("usage: example <engine.engine> <image>\n"); return 1; }
    const int W = 224, H = 224;                      // 与 .engine 一致

    LmrContext* ctx = lmr_create(argv[1], W, H, W, H, 0.5f);
    if (!ctx) { printf("lmr_create failed\n"); return 1; }
    lmr_set_mask_mode(ctx, 0);                       // 0=模型 pred_mask；1=可调阈值

    cv::Mat img = cv::imread(argv[2]);               // BGR
    std::vector<uint8_t> mask((size_t)W * H);
    float score = 0; int label = 0;
    int rc = lmr_infer(ctx, img.data, img.cols, img.rows, mask.data(), &score, &label);
    lmr_destroy(ctx);

    if (rc != 0) { printf("lmr_infer failed: %d\n", rc); return 1; }
    printf("score=%f label=%d\n", score, label);
    // 用 mask 做连通域/可视化……
    return 0;
}
```

编译（链接导入库即可，无需配置 TRT/CUDA 路径）：

```bash
cl /std:c++17 example.cpp /I "path\to\include" lmr_infer.lib
```

---

## 🐍 用 Python 调用（ctypes，零额外依赖）

> 仓库已含一个开箱即用的完整示例 **[infer.py](./infer.py)**，支持 `--threshold` / `--mask-mode`，直接：
> ```bash
> python infer.py -e model.engine -i input.png -o output.png --mask-mode threshold --threshold 0.7
> ```

最小调用示例：

```python
import ctypes, numpy as np, cv2

lib = ctypes.CDLL("build/Release/lmr_infer.dll")
lib.lmr_create.restype = ctypes.c_void_p
lib.lmr_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
                           ctypes.c_int, ctypes.c_int, ctypes.c_float]
lib.lmr_infer.restype = ctypes.c_int
lib.lmr_infer.argtypes = [ctypes.c_void_p,
                          ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
                          ctypes.POINTER(ctypes.c_uint8),
                          ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int)]
lib.lmr_set_mask_mode.restype = None
lib.lmr_set_mask_mode.argtypes = [ctypes.c_void_p, ctypes.c_int]
lib.lmr_destroy.argtypes = [ctypes.c_void_p]

ctx = lib.lmr_create(b"model.engine", 224, 224, 224, 224, 0.5)
if not ctx: raise SystemExit("lmr_create failed")
lib.lmr_set_mask_mode(ctx, 0)            # 0=模型 pred_mask；1=手动阈值

img = cv2.imread("input.png")            # BGR
bgr = np.ascontiguousarray(img, np.uint8)
mask = np.zeros(224*224, np.uint8)
score = ctypes.c_float(); label = ctypes.c_int()

rc = lib.lmr_infer(ctx, bgr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                   img.shape[1], img.shape[0],
                   mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                   ctypes.byref(score), ctypes.byref(label))
lib.lmr_destroy(ctx)
print(f"rc={rc} score={score.value:.4f} label={label.value}")
```

> ⚠️ 若报 `cannot open shared object file`，说明 TensorRT/CUDA 运行库不在 PATH。见下方「运行时依赖」。

---

## 🛠️ 构建

```bash
# 1. 安装 CUDA 12 + TensorRT 11.1（与 DLL 构建版本一致）+ NVIDIA GPU 驱动
# 2. 配置（用 VS2022 自带 CMake ≥3.21，勿用系统旧版 3.15）
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DTRT_DIR=<TensorRT根目录>
# 3. 编译
cmake --build build --config Release --target lmr_infer
# 4. 产物
#    build/Release/lmr_infer.dll + lmr_infer.lib（导入库）
```

一键测试（冒烟）：
```bash
run_test.bat                          # 用默认引擎；或
run_test.bat <path\to\model.engine>
```

---

## 🔄 模型转换（onnx → .engine）

`.engine` 与 CUDA/TensorRT 版本强绑定，**必须在目标机器上转换**：

```bash
python convert_onnx_to_engine.py --onnx model.onnx --out model.engine --w 224 --h 224 --fp16
```

生成后：`lmr_create("model.engine", 224, 224, 224, 224, 0.5)` 中的尺寸要与引擎一致。

---

## 🚀 运行时依赖

`lmr_infer.dll` 运行需加载以下 DLL（放在 exe 同目录或加入系统 PATH）：

```
nvinfer_11.dll         nvonnxparser_11.dll
cudart64_12.dll        nppc64_12.dll        nppig64_12.dll
```

- `nvinfer_11.dll` / `nvonnxparser_11.dll` 在 TensorRT 的 **`bin/`**（不是 `lib/`）。
- 运行前把 `<TensorRT根目录>\bin` 与 `CUDA\bin` 加入 `PATH`（`infer.py` 的 `add_runtime_dll_dirs()` 已自动处理，C++ 需自行设置）。

---

## 🏭 接入 HKYDVisionClient（示例）

HKYD 侧已通过 `cudadll.props` 链接导入库、延迟加载 `lmr_infer.dll`，桥接层把 `CIppiImage` 的 R/G/B 合并成 BGR → `lmr_infer` → 回采 mask → 上采样 → OR 进缺陷图。详见 `docs/superpowers/specs/2026-08-21-limr-trt-operator-design.md`。

---

## 📜 说明

- 品牌名 **Limr**；二进制/接口名为 `lmr_infer.dll`（命名沿革自 LiMR，但能力是通用的）。
- 本库为华科英德（HUST HKYD）团队内部复用 + 对外分发，推导核心来自 `LiMR_cpp`（Anomalib 生态），经独立编译封装为可复用 DLL。
- **兼容 Anomalib 生态**：只要模型的 ONNX 输入为 NCHW BGR、输出含 `anomaly_map`（fp32 热力图）与 `pred_score` / `pred_label` / `pred_mask`（bool 分割）四类张量，即可直接使用——LiMR、PatchCore、PaDiM、EfficientAD 等均适用。
- 开发调试记录：异常定位（双重归一化 → `skip_normalization=true`）、阈值策略（pred_mask / 可调阈值）详见 git 提交历史。
