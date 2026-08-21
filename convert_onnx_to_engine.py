"""onnx -> TensorRT .engine 转换脚本（随发布包分发）。

用法：python convert_onnx_to_engine.py --onnx model.onnx --out model.engine --w 224 --h 224 --fp16

要求：机器装有与 lmr_infer.dll 相同版本的 TensorRT（pip install tensorrt）与 NVIDIA 驱动。
生成的 .engine 绑定本机 CUDA/TensorRT 版本，切勿跨不同版本混用。
"""
import argparse
import tensorrt as trt


def main():
    ap = argparse.ArgumentParser(description="Convert ONNX to TensorRT engine")
    ap.add_argument("--onnx", required=True, help="input .onnx path")
    ap.add_argument("--out", required=True, help="output .engine path")
    ap.add_argument("--w", type=int, default=224, help="input width")
    ap.add_argument("--h", type=int, default=224, help="input height")
    ap.add_argument("--fp16", action="store_true", help="enable FP16")
    a = ap.parse_args()

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network()
    parser = trt.OnnxParser(network, logger)
    with open(a.onnx, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print("ONNX parse error:", parser.get_error(i))
            raise RuntimeError("ONNX parse failed")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    if a.fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    engine = builder.build_serialized_network(network, config)
    if engine is None:
        raise RuntimeError("engine build failed")
    with open(a.out, "wb") as f:
        f.write(engine)
    print("engine saved:", a.out)


if __name__ == "__main__":
    main()
