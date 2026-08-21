# lmr_infer.dll —— LiMR 异常检测推理 DLL

## 用途
输入一张连续 BGR 图，经 LiMR TensorRT 模型推理，返回二值异常 mask + 整体分数 + OK/NG 标签。对外只暴露纯 C 接口（`include/limr/lmr_infer.h`），供工业检测客户端及外部团队复用。

## 接口
- `lmr_create(engine_path, input_w, input_h, model_out_w, model_out_h, threshold) -> LmrContext*`
- `lmr_infer(ctx, bgr, high_w, high_h, mask_out, score_out, label_out) -> int`
- `lmr_destroy(ctx)`

## 构建
1. 安装 CUDA 12 + TensorRT 11.1（与 DLL 构建版本一致）+ NVIDIA GPU 驱动。
2. 配置：`cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DTRT_DIR=<TensorRT根目录>`
   - `-G "Visual Studio 17 2022"` 需要 CMake ≥ 3.21；请使用 VS2022 自带的 CMake，勿用系统旧版（如 3.15）。
3. 编译：`cmake --build build --config Release --target lmr_infer`
4. 产物：`build/Release/lmr_infer.dll` + `lmr_infer.lib`（导入库）。

## 模型转换
`.engine` 与 CUDA/TensorRT 版本强绑定。在目标机器上运行：
`python convert_onnx_to_engine.py --onnx model.onnx --out model.engine --w 224 --h 224 --fp16`
生成的 `.engine` 绑定本机版本，勿跨不同版本混用。

## 运行时依赖
`nvinfer_11.dll`、`nvonnxparser_11.dll`、`cudart64_12.dll`、`nppc64_12.dll`、`nppig64_12.dll`。

注意：`nvinfer_11.dll`、`nvonnxparser_11.dll` 位于 TensorRT 的 `bin/`（而非 `lib/`），
运行前需把 `<TensorRT根目录>\bin` 加入 `PATH`（同时确保 CUDA 的 `bin` 也在 `PATH` 中）。
