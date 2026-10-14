#!/usr/bin/env python3
"""infer_one.py - 用 lmr_infer.dll 对单张图片做推理，并保存可视化结果。

DLL 内部完成「原图 → NPP resize 到 1120x1120 → NCHW/255 → TRT 引擎」，对外只回
mask(0/1)、score、label，因此这里保存的是 mask 上采样回原图尺寸后的叠加图。

与 infer.py 的差异：额外落一份 JSON 结果（score/label/缺陷像素占比/耗时），
并支持一次跑两种 mask 来源以便对比。图片本身不动，输出全部写到 --outdir。

用法：
    python infer_one.py -i breakdown_view.png -o out_aebad1120
"""
import argparse
import ctypes
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lmr_setup import DEFAULT_DLL, load_lib  # noqa: E402

MODEL_WH = 1120  # limr_aebad_1120 的输入与输出边长


def infer(lib, ctx, img):
    """对一张 BGR 图推理，返回 (rc, mask(0/1, HxW), score, label, 毫秒)。"""
    h, w = img.shape[:2]
    bgr = np.ascontiguousarray(img, dtype=np.uint8)
    mask = np.zeros(MODEL_WH * MODEL_WH, dtype=np.uint8)
    score = ctypes.c_float()
    label = ctypes.c_int()
    t0 = time.perf_counter()
    rc = lib.lmr_infer(ctx, bgr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), w, h,
                       mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                       ctypes.byref(score), ctypes.byref(label))
    ms = (time.perf_counter() - t0) * 1000.0
    return rc, mask.reshape(MODEL_WH, MODEL_WH), score.value, label.value, ms


def save_outputs(img, mask01, outdir, tag):
    """把 0/1 mask 上采样回原图尺寸，保存叠加图与二值 mask 图。"""
    h, w = img.shape[:2]
    mask_big = cv2.resize((mask01 * 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR)
    _, mask_bin = cv2.threshold(mask_big, 128, 255, cv2.THRESH_BINARY)

    overlay = img.copy()
    overlay[mask_bin > 0] = (0, 0, 255)  # 红
    blended = cv2.addWeighted(img, 0.55, overlay, 0.45, 0)

    overlay_path = os.path.join(outdir, f"breakdown_view_{tag}_overlay.png")
    mask_path = os.path.join(outdir, f"breakdown_view_{tag}_mask.png")
    cv2.imwrite(overlay_path, blended)
    cv2.imwrite(mask_path, mask_bin)
    return overlay_path, mask_path, mask_bin


def main():
    ap = argparse.ArgumentParser(description="单图推理并保存结果")
    ap.add_argument("-i", "--image", default=r"h:\trans\lmr_infer_dll\breakdown_view.png")
    ap.add_argument("-e", "--engine", default=r"h:\trans\limr_aebad_1120.onnx",
                    help=".onnx 或 .engine 路径")
    ap.add_argument("-o", "--outdir", default="out_aebad1120")
    ap.add_argument("--threshold", type=float, default=0.7,
                    help="mask_mode=1 时阈值化 anomaly_map 用的阈值（README 对 breakdown_view 的推荐值）")
    ap.add_argument("--dll", default=DEFAULT_DLL)
    a = ap.parse_args()

    outdir = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), a.outdir))
    os.makedirs(outdir, exist_ok=True)

    lib = load_lib(a.dll)
    t0 = time.perf_counter()
    ctx = lib.lmr_create(a.engine.encode(), MODEL_WH, MODEL_WH, MODEL_WH, MODEL_WH, a.threshold)
    create_ms = (time.perf_counter() - t0) * 1000.0
    if not ctx:
        print("FAIL: lmr_create 返回 NULL", file=sys.stderr)
        return 1

    img = cv2.imread(a.image)  # BGR
    if img is None:
        print(f"FAIL: 读不到图片 {a.image}", file=sys.stderr)
        lib.lmr_destroy(ctx)
        return 1
    h, w = img.shape[:2]
    print(f"图片   : {os.path.abspath(a.image)}  {w}x{h}")
    print(f"引擎   : {a.engine}  (加载/构建 {create_ms:.1f} ms)")

    report = {
        "model": os.path.basename(a.engine),
        "model_input": f"{MODEL_WH}x{MODEL_WH}",
        "image": os.path.abspath(a.image),
        "image_size": f"{w}x{h}",
        "create_ms": round(create_ms, 1),
        "results": {},
    }

    # 两种 mask 来源都跑一遍：0=模型自带 pred_mask（默认），1=阈值化 anomaly_map
    for tag, mode in (("predmask", 0), ("thr", 1)):
        lib.lmr_set_mask_mode(ctx, mode)
        rc, mask01, score, label, ms = infer(lib, ctx, img)
        if rc != 0:
            print(f"FAIL: lmr_infer rc={rc} (mode={mode})", file=sys.stderr)
            lib.lmr_destroy(ctx)
            return 1
        overlay_path, mask_path, mask_bin = save_outputs(img, mask01, outdir, tag)
        defect_px = int((mask_bin > 0).sum())
        ratio = defect_px / float(w * h)
        print(f"[{'pred_mask' if mode == 0 else f'阈值 {a.threshold}'}] "
              f"score={score:.6f} label={label} 缺陷像素={defect_px} ({ratio * 100:.3f}%) "
              f"耗时={ms:.1f} ms")
        print(f"           叠加图 -> {overlay_path}")
        print(f"           mask   -> {mask_path}")
        report["results"][tag] = {
            "mask_mode": mode,
            "threshold": None if mode == 0 else a.threshold,
            "score": round(float(score), 6),
            "label": int(label),
            "mask_nonzero_at_model_res": int((mask01 != 0).sum()),
            "defect_pixels_fullres": defect_px,
            "defect_ratio_fullres": round(ratio, 6),
            "infer_ms": round(ms, 2),
            "overlay": overlay_path,
            "mask": mask_path,
        }

    lib.lmr_destroy(ctx)

    json_path = os.path.join(outdir, "breakdown_view_result.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"JSON   -> {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
