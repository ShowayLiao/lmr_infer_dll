#!/usr/bin/env python3
"""infer.py - call lmr_infer.dll via ctypes: image in -> inference -> anomaly overlay out.

Usage:
    python infer.py -e <engine.engine> -i <image.bmp> [-o out.png] [--threshold 0.5] [--model 224 224]

The DLL does the resize internally (full-res BGR -> model input via NPP), so you can
pass any-size image. Output overlay highlights detected defect pixels in red.
"""
import argparse
import ctypes
import os
import sys

import cv2
import numpy as np


def add_runtime_dll_dirs():
    """Make TensorRT/CUDA/NPP runtime DLLs findable when loading lmr_infer.dll.

    Uses os.add_dll_directory (Python 3.8+) so we don't mutate the global PATH.
    Adjust these paths to your machine's real locations, or set them on the system PATH.
    """
    candidates = [
        r"C:\deps\TensorRT-11.1.0.106\bin",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin",
    ]
    for d in candidates:
        if os.path.isdir(d):
            try:
                os.add_dll_directory(d)
            except OSError:
                pass


def load_lib(dll_path, scratch_dir=None):
    if scratch_dir:
        try:
            os.add_dll_directory(scratch_dir)
        except OSError:
            pass
    lib = ctypes.CDLL(dll_path)
    lib.lmr_create.restype = ctypes.c_void_p
    lib.lmr_create.argtypes = [
        ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_float,
    ]
    lib.lmr_infer.restype = ctypes.c_int
    lib.lmr_infer.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int),
    ]
    lib.lmr_set_mask_mode.restype = None
    lib.lmr_set_mask_mode.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.lmr_destroy.restype = None
    lib.lmr_destroy.argtypes = [ctypes.c_void_p]
    return lib


def main():
    ap = argparse.ArgumentParser(description="Run lmr_infer.dll on a single image.")
    ap.add_argument("-e", "--engine", required=True, help="path to .engine")
    ap.add_argument("-i", "--image", required=True, help="input image (any size)")
    ap.add_argument("-o", "--out", default="anomaly_out.png", help="output overlay image")
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="anomaly_map threshold (only used with --mask-mode threshold)")
    ap.add_argument("--mask-mode", choices=["model", "threshold"], default="model",
                    help="model = use the model's own pred_mask (fixed threshold); "
                         "threshold = threshold anomaly_map with --threshold (adjustable)")
    ap.add_argument("--model", type=int, nargs=2, default=[224, 224],
                    metavar=("W", "H"), help="model input/output W H (must match engine)")
    ap.add_argument("--dll", default="build/Release/lmr_infer.dll", help="path to lmr_infer.dll")
    a = ap.parse_args()

    add_runtime_dll_dirs()

    mw, mh = a.model
    lib = load_lib(a.dll, os.path.dirname(os.path.abspath(a.dll)))

    ctx = lib.lmr_create(a.engine.encode(), mw, mh, mw, mh, a.threshold)
    if not ctx:
        print("FAIL: lmr_create returned NULL (engine load failed?)", file=sys.stderr)
        return 1
    lib.lmr_set_mask_mode(ctx, 1 if a.mask_mode == "threshold" else 0)

    img = cv2.imread(a.image)  # BGR
    if img is None:
        print(f"FAIL: cannot read image: {a.image}", file=sys.stderr)
        lib.lmr_destroy(ctx)
        return 1
    h, w = img.shape[:2]

    bgr = np.ascontiguousarray(img, dtype=np.uint8)
    mask = np.zeros(mw * mh, dtype=np.uint8)
    score = ctypes.c_float()
    label = ctypes.c_int()

    rc = lib.lmr_infer(
        ctx,
        bgr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), w, h,
        mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.byref(score), ctypes.byref(label),
    )
    lib.lmr_destroy(ctx)

    if rc != 0:
        print(f"FAIL: lmr_infer rc={rc}", file=sys.stderr)
        return 1

    print(f"score={score.value:.4f} label={label.value}")

    # mask is 0/1 at model resolution -> scale to 0/255, upscale to source, threshold
    mask_img = (mask.reshape(mh, mw) * 255).astype(np.uint8)
    mask_big = cv2.resize(mask_img, (w, h), interpolation=cv2.INTER_LINEAR)
    _, mask_bin = cv2.threshold(mask_big, 128, 255, cv2.THRESH_BINARY)

    overlay = img.copy()
    overlay[mask_bin > 0] = (0, 0, 255)  # red
    blended = cv2.addWeighted(img, 0.55, overlay, 0.45, 0)
    cv2.imwrite(a.out, blended)
    print(f"saved overlay: {a.out}")

    # also save the raw anomaly mask for inspection
    mask_path = os.path.splitext(a.out)[0] + "_mask.png"
    cv2.imwrite(mask_path, mask_bin)
    print(f"saved mask: {mask_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
