#!/usr/bin/env python3
"""probe_create_sizes.py - 复现 client 的 lmr_create 调用，验证「只换 engine 路径」是否可行。

client（LiMRBridge.cpp::LiMR_Init）做的事就是把 params.cfg 里的四个尺寸原样传给
lmr_create()；lmr_infer_shim.cpp 会拿这些尺寸和引擎的真实张量形状对表，对不上直接返回 NULL。
本脚本用同一份 DLL、同一份引擎，分别按 224 与 1120 两组尺寸调用，把结论打出来。

用法：
    python probe_create_sizes.py [--engine <path>] [--dll <path>]
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lmr_setup import DEFAULT_DLL, load_lib  # noqa: E402

ENGINE = r"h:\trans\limr_aebad_1120.fp16.1120x1120.onnx-b63b56eaa37c1cb6.engine"


def probe(lib, engine, in_w, in_h, out_w, out_h, thr=80.0):
    t0 = time.perf_counter()
    ctx = lib.lmr_create(engine.encode(), in_w, in_h, out_w, out_h, thr)
    dt = time.perf_counter() - t0
    return ctx, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default=ENGINE)
    ap.add_argument("--dll", default=DEFAULT_DLL)
    a = ap.parse_args()

    print(f"dll    : {os.path.abspath(a.dll)}")
    print(f"engine : {a.engine}  ({os.path.getsize(a.engine) / 1048576:.1f} MB)")
    lib = load_lib(a.dll)

    # 1) 苏烟.cfg 现状：只改了 engine 路径，尺寸仍是 224
    ctx, dt = probe(lib, a.engine, 224, 224, 224, 224)
    print(f"[cfg 现状  in=224x224 out=224x224] lmr_create -> "
          f"{'OK' if ctx else 'NULL'}  ({dt:.2f}s)")
    if ctx:
        lib.lmr_destroy(ctx)

    # 2) 把四个尺寸都改成 1120
    ctx, dt = probe(lib, a.engine, 1120, 1120, 1120, 1120)
    print(f"[改成 1120 in=1120x1120 out=1120x1120] lmr_create -> "
          f"{'OK' if ctx else 'NULL'}  ({dt:.2f}s)")
    if ctx:
        lib.lmr_destroy(ctx)

    # 3) 只改输入、输出仍 224（半改）
    ctx, dt = probe(lib, a.engine, 1120, 1120, 224, 224)
    print(f"[半改    in=1120x1120 out=224x224] lmr_create -> "
          f"{'OK' if ctx else 'NULL'}  ({dt:.2f}s)")
    if ctx:
        lib.lmr_destroy(ctx)
    return 0


if __name__ == "__main__":
    sys.exit(main())
