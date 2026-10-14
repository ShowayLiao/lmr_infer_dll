#!/usr/bin/env python3
"""build_engine.py - 让 lmr_infer.dll 加载 limr_aebad_1120.onnx（首次会自动建 FP16 引擎并缓存）。

lmr_create() 按扩展名分流：传 .onnx 时用 nvonnxparser 解析 + 建 FP16 引擎，随后把引擎
缓存到 ONNX 同目录，文件名为
    <stem>.fp16.<H>x<W>.onnx-<FNV1a(onnx内容)>.engine
下次调用命中缓存则秒开。这里只负责触发首次构建，并顺手跑一次推理确认端到端可用。

用法：
    python build_engine.py [--onnx <path>] [--size 1120]
"""
import argparse
import ctypes
import glob
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lmr_setup import DEFAULT_DLL, load_lib  # noqa: E402


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default=r"h:\trans\limr_aebad_1120.onnx")
    ap.add_argument("--size", type=int, default=1120, help="模型输入/输出的边长")
    ap.add_argument("--dll", default=DEFAULT_DLL)
    a = ap.parse_args()

    w = h = a.size
    pattern = os.path.join(os.path.dirname(a.onnx), os.path.splitext(os.path.basename(a.onnx))[0] + "*.engine")
    before = glob.glob(pattern)

    lib = load_lib(a.dll)
    print(f"dll        : {os.path.abspath(a.dll)}")
    print(f"onnx       : {a.onnx}  ({os.path.getsize(a.onnx) / 1048576:.1f} MB)")
    print(f"model size : {w}x{h}")
    print(f"engine缓存 : {'已存在 ' + str(before) if before else '无 → 本次将新建（耗时较长）'}")
    print(f"mask_mode  : 0 (模型自带 pred_mask)", flush=True)

    t0 = time.perf_counter()
    ctx = lib.lmr_create(a.onnx.encode(), w, h, w, h, 0.5)
    create_s = time.perf_counter() - t0
    if not ctx:
        print(f"FAIL: lmr_create 返回 NULL（耗时 {create_s:.1f}s）", file=sys.stderr)
        return 1
    print(f"lmr_create : OK, 耗时 {create_s:.1f}s", flush=True)

    after = glob.glob(pattern)
    new = [p for p in after if p not in before]
    for p in new:
        print(f"新建引擎   : {p}  ({os.path.getsize(p) / 1048576:.1f} MB)")

    lib.lmr_set_mask_mode(ctx, 0)

    # 端到端冒烟：1120x1120 灰度哑图
    dummy = np.full((h, w, 3), 128, dtype=np.uint8)
    mask = np.zeros(w * h, dtype=np.uint8)
    score = ctypes.c_float()
    label = ctypes.c_int()
    t0 = time.perf_counter()
    rc = lib.lmr_infer(ctx, dummy.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), w, h,
                       mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                       ctypes.byref(score), ctypes.byref(label))
    infer_ms = (time.perf_counter() - t0) * 1000.0
    print(f"冒烟推理   : rc={rc} score={score.value:.6f} label={label.value} "
          f"mask非零={int((mask != 0).sum())}/{mask.size}  耗时 {infer_ms:.1f} ms")

    lib.lmr_destroy(ctx)
    if rc != 0:
        print(f"FAIL: lmr_infer rc={rc}", file=sys.stderr)
        return 1
    print("PASS: create -> infer -> destroy 全通")
    return 0


if __name__ == "__main__":
    sys.exit(main())
