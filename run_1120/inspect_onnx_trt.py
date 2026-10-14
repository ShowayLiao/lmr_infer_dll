#!/usr/bin/env python3
"""inspect_onnx_trt.py - 用 TensorRT 的 ONNX parser 离线解析模型，打印网络 I/O 形状。

为什么：lmr_create() 会校验
  (1) 输入张量必须为 [1,3,input_h,input_w]
  (2) anomaly_map 的 H/W 必须等于传入的 model_out_h/model_out_w
不符则直接返回 NULL。建 1120x1120 引擎耗时数分钟，先解析确认形状再建，避免白跑。

用法：
    python inspect_onnx_trt.py <model.onnx>
"""
import os
import sys

TRT_BIN = r"C:\deps\TensorRT-11.1.0.106\bin"
CUDA_BIN = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin"
HERE = os.path.dirname(os.path.abspath(__file__))

sys.path.insert(0, os.path.join(HERE, "_trtpy"))
# tensorrt 的 __init__ 自己按 PATH 搜 nvinfer_11.dll，仅 add_dll_directory 不够，
# 必须把 TRT/CUDA 的 bin 加进本进程的 PATH。
for d in (TRT_BIN, CUDA_BIN):
    if os.path.isdir(d):
        os.add_dll_directory(d)
        os.environ["PATH"] = d + ";" + os.environ.get("PATH", "")

import tensorrt as trt  # noqa: E402


def dims_str(d):
    return "[" + ",".join(str(x) for x in d) + "]"


def main():
    if len(sys.argv) != 2:
        print("usage: inspect_onnx_trt.py <model.onnx>", file=sys.stderr)
        return 2

    print("tensorrt", trt.__version__)
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network()
    parser = trt.OnnxParser(network, logger)
    with open(sys.argv[1], "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print("ONNX parse error:", parser.get_error(i), file=sys.stderr)
            return 1

    print(f"network inputs={network.num_inputs} outputs={network.num_outputs}")
    for i in range(network.num_inputs):
        t = network.get_input(i)
        print(f"  IN  {t.name:<14} {dims_str(t.shape):<28} {t.dtype}")
    for i in range(network.num_outputs):
        t = network.get_output(i)
        print(f"  OUT {t.name:<14} {dims_str(t.shape):<28} {t.dtype}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
