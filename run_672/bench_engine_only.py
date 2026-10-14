#!/usr/bin/env python3
"""bench_engine_only.py - 直接用 TensorRT 跑 limr_print_672 的 .engine，量出「纯引擎前向」耗时。

用途：给 bench_latency.py 的数字做拆分对照。lmr_infer() 一次调用包含
    H2D 拷贝 + NPP resize + uint8->float 排布转换 + TRT 前向 + 三路回拷 + 同步
本脚本只保留「TRT 前向 + 同步」，两者的差值即其余环节的开销。

与 run_1120/bench_engine_only.py 的差异仅两处：MODEL_WH=672；TRT Python 绑定复用
run_1120/_trtpy。

不依赖 pycuda：设备内存用 ctypes 直接调 cudart64_12.dll。

用法：
    python bench_engine_only.py -e <cached.engine> [--iters 100] [--warmup 20]
"""
import argparse
import ctypes
import glob
import json
import os
import statistics
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "run_1120"))
sys.path.insert(0, os.path.join(_HERE, "..", "run_1120", "_trtpy"))  # 独立安装的 TRT Python 绑定
from lmr_setup import CUDA_BIN, add_runtime_dll_dirs  # noqa: E402

add_runtime_dll_dirs()

import tensorrt as trt  # noqa: E402

MODEL_WH = 672


class CudaRt:
    """cudart64_12.dll 的最小封装。"""

    def __init__(self):
        self.dll = ctypes.CDLL(os.path.join(CUDA_BIN, "cudart64_12.dll"))
        self.dll.cudaMalloc.restype = ctypes.c_int
        self.dll.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self.dll.cudaFree.argtypes = [ctypes.c_void_p]
        self.dll.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self.dll.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
        self.dll.cudaMemcpyAsync.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                             ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]

    def malloc(self, nbytes):
        p = ctypes.c_void_p()
        rc = self.dll.cudaMalloc(ctypes.byref(p), nbytes)
        if rc != 0:
            raise RuntimeError(f"cudaMalloc({nbytes}) 失败 rc={rc}")
        return p

    def stream(self):
        s = ctypes.c_void_p()
        if self.dll.cudaStreamCreate(ctypes.byref(s)) != 0:
            raise RuntimeError("cudaStreamCreate 失败")
        return s


def bench(ctx, stream, do_infer, iters, warmup):
    for _ in range(warmup):
        do_infer()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        do_infer()
        ts.append((time.perf_counter() - t0) * 1000.0)
    s = sorted(ts)
    return {
        "mean": statistics.mean(ts), "median": statistics.median(ts),
        "min": s[0], "max": s[-1],
        "p95": s[min(len(s) - 1, int(round(0.95 * (len(s) - 1))))],
        "std": statistics.pstdev(ts),
    }


def main():
    here = _HERE
    ap = argparse.ArgumentParser()
    ap.add_argument("-e", "--engine",
                    default=r"h:\trans\limr_print_672.fp16.672x672.onnx-*.engine")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--outdir", default="out_print672")
    a = ap.parse_args()

    matches = glob.glob(a.engine)
    if not matches:
        print(f"FAIL: 找不到引擎 {a.engine}", file=sys.stderr)
        return 1
    engine_path = matches[0]

    logger = trt.Logger(trt.Logger.ERROR)
    with open(engine_path, "rb") as f:
        engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())
    if engine is None:
        print("FAIL: 引擎反序列化失败", file=sys.stderr)
        return 1
    ctx = engine.create_execution_context()

    rt = CudaRt()
    stream = rt.stream()

    bufs = {}
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        shape = tuple(engine.get_tensor_shape(name))
        if any(d < 0 for d in shape):
            ctx.set_input_shape(name, tuple(1 if d < 0 else d for d in shape))
            shape = tuple(ctx.get_tensor_shape(name))
        nbytes = int(np.prod(shape)) * np.dtype(trt.nptype(engine.get_tensor_dtype(name))).itemsize
        bufs[name] = (rt.malloc(nbytes), shape, nbytes)
        ctx.set_tensor_address(name, int(bufs[name][0].value))
        mode = "IN " if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT else "OUT"
        print(f"  {mode} {name:<14} {shape}  {nbytes / 1048576:.2f} MB")

    in_name = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)
               if engine.get_tensor_mode(engine.get_tensor_name(i)) == trt.TensorIOMode.INPUT][0]
    host_in = np.zeros(bufs[in_name][1], dtype=np.float32)
    p_in = host_in.ctypes.data_as(ctypes.c_void_p)

    def push_input():
        # 等价于 lmr_infer 里的 H2D 拷入，但不含 resize/排布转换
        rt.dll.cudaMemcpyAsync(bufs[in_name][0], p_in, bufs[in_name][2], 1, stream)  # 1 = H2D

    stream_int = int(stream.value)

    def run():
        push_input()
        ctx.execute_async_v3(stream_int)
        rt.dll.cudaStreamSynchronize(stream)

    def run_gpu_only():
        # 只量 GPU 端：入队后立刻同步——不含 H2D 拷入
        ctx.execute_async_v3(stream_int)
        rt.dll.cudaStreamSynchronize(stream)

    st_full = bench(ctx, stream, run, a.iters, a.warmup)
    st_gpu = bench(ctx, stream, run_gpu_only, a.iters, a.warmup)

    print(f"\n引擎: {os.path.basename(engine_path)}   迭代={a.iters} 热身={a.warmup}")
    print(f"{'口径':<28} {'mean ms':>9} {'p50 ms':>8} {'min ms':>8} {'p95 ms':>8} {'std':>7}")
    print("-" * 72)
    print(f"{'引擎前向+H2D拷入+同步':<28} {st_full['mean']:>9.2f} {st_full['median']:>8.2f} "
          f"{st_full['min']:>8.2f} {st_full['p95']:>8.2f} {st_full['std']:>7.2f}")
    print(f"{'纯引擎前向(不含H2D)+同步':<28} {st_gpu['mean']:>9.2f} {st_gpu['median']:>8.2f} "
          f"{st_gpu['min']:>8.2f} {st_gpu['p95']:>8.2f} {st_gpu['std']:>7.2f}")

    outdir = os.path.abspath(os.path.join(here, a.outdir))
    os.makedirs(outdir, exist_ok=True)
    json_path = os.path.join(outdir, "latency_engine_only.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"engine": engine_path, "iters": a.iters, "warmup": a.warmup,
                   "engine_forward_with_h2d_ms": round(st_full["mean"], 3),
                   "engine_forward_only_ms": round(st_gpu["mean"], 3)}, f,
                  ensure_ascii=False, indent=2)
    print(f"JSON -> {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
