#!/usr/bin/env python3
"""bench_latency.py - 测 lmr_infer.dll 跑 limr_print_672 的单次推理延迟。

与 run_1120/bench_latency.py 的差异仅两处：模型输入边长为 672；用例表按「源图分辨率」
分档（模型输入固定 672x672，源图越大，H2D 拷贝与 NPP 缩放越重）。

测什么：一次完整 lmr_infer() 调用 = H2D 拷贝 → NPP resize 到 672x672 → NCHW/255
→ TRT 前向 → mask/score/label 回拷 → cudaStreamSynchronize（接口内部同步，故
perf_counter 包住整段即真实端到端延迟）。

计时口径（避免把宿主开销算进去）：
  * ctypes 指针转换、mask 缓冲区分配全部挪到计时循环外，只计 DLL 调用本身；
  * 先热身，不计入统计；
  * 额外用 lmr_infer(NULL,...) 空跑测出「纯 Python↔C 调用开销」下限，供扣减参考。

用法：
    python bench_latency.py [--iters 100] [--warmup 20]
"""
import argparse
import ctypes
import json
import os
import statistics
import sys
import time

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
# 复用 run_1120 的加载器（它是通用的，DEFAULT_DLL 会解析到 lmr_infer/build/Release）
sys.path.insert(0, os.path.join(_HERE, "..", "run_1120"))
from lmr_setup import DEFAULT_DLL, load_lib  # noqa: E402

MODEL_WH = 672  # limr_print_672 的输入与输出边长


def bench(lib, ctx, frame, iters, warmup):
    """返回 (每轮毫秒列表, rc)。frame 为连续 BGR uint8 数组。"""
    h, w = frame.shape[:2]
    bgr = np.ascontiguousarray(frame, dtype=np.uint8)
    mask = np.zeros(MODEL_WH * MODEL_WH, dtype=np.uint8)
    score = ctypes.c_float()
    label = ctypes.c_int()
    p_bgr = bgr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    p_mask = mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    p_score = ctypes.byref(score)
    p_label = ctypes.byref(label)

    rc = 0
    for _ in range(warmup):
        rc = lib.lmr_infer(ctx, p_bgr, w, h, p_mask, p_score, p_label)
        if rc != 0:
            return None, rc

    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        rc = lib.lmr_infer(ctx, p_bgr, w, h, p_mask, p_score, p_label)
        ts.append((time.perf_counter() - t0) * 1000.0)
        if rc != 0:
            return None, rc
    return ts, 0


def stats(ts):
    s = sorted(ts)
    n = len(s)
    return {
        "n": n,
        "mean": statistics.mean(ts),
        "median": statistics.median(ts),
        "min": s[0],
        "max": s[-1],
        "p95": s[min(n - 1, int(round(0.95 * (n - 1))))],
        "std": statistics.pstdev(ts),
    }


def main():
    here = _HERE
    ap = argparse.ArgumentParser()
    ap.add_argument("-e", "--engine", default=r"h:\trans\limr_print_672.onnx")
    ap.add_argument("-i", "--image", default=os.path.join(here, "..", "breakdown_view.png"))
    ap.add_argument("--image2", default=os.path.join(here, "..", "blade_frame.png"),
                    help="第二张源图（较小分辨率，用来看 H2D/缩放的档位差异）")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--outdir", default="out_print672")
    ap.add_argument("--dll", default=DEFAULT_DLL)
    a = ap.parse_args()

    outdir = os.path.abspath(os.path.join(here, a.outdir))
    os.makedirs(outdir, exist_ok=True)

    lib = load_lib(a.dll)
    t0 = time.perf_counter()
    ctx = lib.lmr_create(a.engine.encode(), MODEL_WH, MODEL_WH, MODEL_WH, MODEL_WH, 0.5)
    create_ms = (time.perf_counter() - t0) * 1000.0
    if not ctx:
        print("FAIL: lmr_create 返回 NULL", file=sys.stderr)
        return 1
    lib.lmr_set_mask_mode(ctx, 0)  # 默认路径：模型自带 pred_mask
    print(f"引擎加载/构建(一次性): {create_ms:.1f} ms   掩码模式=0(pred_mask)   "
          f"迭代={a.iters} 热身={a.warmup}\n")

    big = cv2.imread(a.image)      # 期望 3024x3024
    small = cv2.imread(a.image2)   # 期望 1280x720
    if big is None:
        print(f"FAIL: 读不到 {a.image}", file=sys.stderr)
        lib.lmr_destroy(ctx)
        return 1

    dummy_672 = np.full((MODEL_WH, MODEL_WH, 3), 128, dtype=np.uint8)
    big_672 = cv2.resize(big, (MODEL_WH, MODEL_WH), interpolation=cv2.INTER_AREA)

    # 调用开销下限：ctx=NULL，函数在第一行就返回 -1，完全不碰 CUDA
    mask = np.zeros(MODEL_WH * MODEL_WH, dtype=np.uint8)
    score = ctypes.c_float()
    label = ctypes.c_int()
    p_mask = mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    p_bgr = dummy_672.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    ov = []
    for _ in range(a.iters):
        t0 = time.perf_counter()
        lib.lmr_infer(None, p_bgr, MODEL_WH, MODEL_WH, p_mask,
                      ctypes.byref(score), ctypes.byref(label))
        ov.append((time.perf_counter() - t0) * 1000.0)
    ov_st = stats(ov)

    print(f"{'用例':<20} {'mean ms':>9} {'p50 ms':>8} {'min ms':>8} {'p95 ms':>8} "
          f"{'max ms':>8} {'std':>7}  说明")
    print("-" * 110)

    cases = [
        ("虚拟图 672x672", dummy_672,
         "纯色灰度 128（虚拟图，模型原生输入尺寸，无缩放）"),
        ("真实图 672x672", big_672,
         "breakdown_view 缩放到 672，H2D 1.29MB，无缩放"),
    ]
    if small is not None:
        cases.append(("真实图 1280x720", small, "blade_frame 原始尺寸，H2D 2.64MB + 缩放"))
    if big is not None:
        fh, fw = big.shape[:2]
        cases.append((f"真实图 {fw}x{fh}", big,
                      f"breakdown_view 原始尺寸，H2D {fw * fh * 3 / 1048576:.1f}MB + 缩放更重"))

    result = {
        "engine": a.engine,
        "model_input": f"{MODEL_WH}x{MODEL_WH}",
        "mask_mode": 0,
        "iters": a.iters,
        "warmup": a.warmup,
        "create_ms": round(create_ms, 1),
        "call_overhead_floor_ms": round(ov_st["mean"], 3),
        "cases": {},
    }

    for name, frame, note in cases:
        fh, fw = frame.shape[:2]
        ts, rc = bench(lib, ctx, frame, a.iters, a.warmup)
        if ts is None:
            print(f"{name:<20} FAIL rc={rc}")
            lib.lmr_destroy(ctx)
            return 1
        st = stats(ts)
        print(f"{name:<20} {st['mean']:>9.2f} {st['median']:>8.2f} {st['min']:>8.2f} "
              f"{st['p95']:>8.2f} {st['max']:>8.2f} {st['std']:>7.2f}  {fw}x{fh} {note}")
        result["cases"][name] = {
            "input_size": f"{fw}x{fh}",
            "input_bytes_mb": round(fw * fh * 3 / 1048576, 2),
            "mean_ms": round(st["mean"], 3),
            "median_ms": round(st["median"], 3),
            "min_ms": round(st["min"], 3),
            "p95_ms": round(st["p95"], 3),
            "max_ms": round(st["max"], 3),
            "std_ms": round(st["std"], 3),
            "note": note,
        }

    print("-" * 110)
    print(f"纯调用开销下限(ctx=NULL，完全不碰 CUDA): mean {ov_st['mean']:.3f} ms / "
          f"p50 {ov_st['median']:.3f} ms — 上面各行的真实推理耗时约为该行减去此值")

    lib.lmr_destroy(ctx)

    json_path = os.path.join(outdir, "latency_print672.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"JSON -> {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
