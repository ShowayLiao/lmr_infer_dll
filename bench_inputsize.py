#!/usr/bin/env python3
"""bench_inputsize.py - measure lmr_infer cost as a function of INPUT image size.

Why: the smoke test (test/test_limr_dll.cpp) feeds 224x224, which is already the
model input size -- so it exercises none of the per-call work that scales with the
source frame. lmr_infer does two such steps (see src/limr/lmr_infer_shim.cpp):
  - cudaMemcpyAsync H2D of high_w*high_h*3 bytes
  - nppiResize_8u_C3R from (high_w,high_h) down to the model input
Everything else (TRT inference, mask/score readback) is constant.

This script loads ONE context and feeds the SAME picture at several sizes, so the
only variable is the pixel count.

Usage:
    python bench_inputsize.py -e <engine.engine> -i <fullres.bmp> [--iters 20]
"""
import argparse
import ctypes
import os
import statistics
import sys
import time

import cv2
import numpy as np

DLL_DIR = r"D:\exe"  # lmr_infer.dll + TensorRT/CUDA runtime DLLs live here


def load_lib(dll_path):
    try:
        os.add_dll_directory(DLL_DIR)
    except OSError:
        pass
    lib = ctypes.CDLL(dll_path)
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
    lib.lmr_destroy.restype = None
    lib.lmr_destroy.argtypes = [ctypes.c_void_p]
    return lib


def bench(lib, ctx, frame, iters, warmup=3):
    h, w = frame.shape[:2]
    bgr = np.ascontiguousarray(frame, dtype=np.uint8)
    mask = np.zeros(224 * 224, dtype=np.uint8)
    score = ctypes.c_float()
    label = ctypes.c_int()
    p = bgr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    mp = mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

    for _ in range(warmup):
        lib.lmr_infer(ctx, p, w, h, mp, ctypes.byref(score), ctypes.byref(label))

    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        rc = lib.lmr_infer(ctx, p, w, h, mp, ctypes.byref(score), ctypes.byref(label))
        ts.append((time.perf_counter() - t0) * 1000.0)
        if rc != 0:
            return None, rc
    return ts, 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-e", "--engine", required=True)
    ap.add_argument("-i", "--image", required=True, help="full-resolution BGR frame")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--dll", default=os.path.join(DLL_DIR, "lmr_infer.dll"))
    a = ap.parse_args()

    lib = load_lib(a.dll)

    t0 = time.perf_counter()
    ctx = lib.lmr_create(a.engine.encode(), 224, 224, 224, 224, 0.5)
    create_ms = (time.perf_counter() - t0) * 1000.0
    if not ctx:
        print("FAIL: lmr_create returned NULL", file=sys.stderr)
        return 1
    lib.lmr_set_mask_mode(ctx, 0)
    print(f"lmr_create (engine load, ONE time): {create_ms:.1f} ms\n")

    full = cv2.imread(a.image)
    if full is None:
        print(f"FAIL: cannot read {a.image}", file=sys.stderr)
        return 1
    fh, fw = full.shape[:2]
    print(f"source frame: {fw}x{fh}  ({fw * fh / 1e6:.2f} MP, BGR {fw * fh * 3 / 1048576:.1f} MB)\n")

    # same picture, several sizes -- only the pixel count changes
    sizes = [(224, 224), (1280, 720), (fw, fh)]
    print(f"{'size':>13} {'MP':>7} {'BGR MB':>8} {'mean ms':>9} {'min ms':>8} {'max ms':>8}")
    print("-" * 60)
    base = None
    for (w, h) in sizes:
        if w > fw or h > fh:
            continue
        frame = full if (w == fw and h == fh) else cv2.resize(full, (w, h), interpolation=cv2.INTER_AREA)
        ts, rc = bench(lib, ctx, frame, a.iters)
        if ts is None:
            print(f"{w}x{h:>7}  rc={rc}")
            continue
        mp = w * h / 1e6
        print(f"{w}x{h:>7} {mp:>7.2f} {w * h * 3 / 1048576:>8.1f} "
              f"{statistics.mean(ts):>9.2f} {min(ts):>8.2f} {max(ts):>8.2f}")
        if (w, h) == (224, 224):
            base = statistics.mean(ts)

    if base:
        print(f"\n224x224 baseline = {base:.2f} ms; the production row shows the real cost.")
        print("The delta is H2D copy + NPP resize, both proportional to input pixels.")
    lib.lmr_destroy(ctx)
    return 0


if __name__ == "__main__":
    sys.exit(main())
