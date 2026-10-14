#!/usr/bin/env python3
"""gen_aux_input.py - 为 Aux Streams 对照实验准备「同一份」测试输入。

这个脚本只做输入准备，不参与任何测量：计时与数值比对全部在 C++ 侧
（tools/limr_aux_bench.cpp）完成。

输出两份文件，全部对照组共用：

  1. --out-engine-input   引擎侧输入：float32 NCHW (1,3,H,W)。
                          通道顺序与 lmr_infer.dll 喂给引擎的完全一致：
                          源图是 BGR 交错，layoutConvertNormKernel 按
                          dst[0]=B, dst[1]=G, dst[2]=R 落成 CHW，数值为 pixel/255
                          （lmr_create 里 skip_normalization=true）。
                          于是这里 = resize(帧, HxW) → BGR 拆通道 → /255。

  2. --out-frame          全分辨率裸 BGR 帧，供 DLL 端到端模式使用（--image）。
                          用裸文件而不是 BMP：几十 MB 的帧省掉行填充与上下翻转。

用法：
    python gen_aux_input.py --image breakdown_view.png --size 672 \
        --out-engine-input aux_run/in/engine_672.f32 \
        --out-frame aux_run/in/frame_3024x3024.bgr --frame-size 3024x3024
"""
import argparse
import hashlib
import os
import sys

import cv2
import numpy as np


def synthetic_frame(w: int, h: int) -> np.ndarray:
    """与 limr_aux_bench.cpp 的 makeSyntheticImage 等价的确定性测试图。

    没有外部图片时用它，保证实验在任何机器上都能复现出同一份输入。
    """
    gx = np.linspace(0, 255, w, dtype=np.uint8)
    gy = np.linspace(0, 255, h, dtype=np.uint8)
    gx2 = np.tile(gx, (h, 1))
    gy2 = np.tile(gy[:, None], (1, w))
    frame = np.empty((h, w, 3), np.uint8)
    frame[..., 0] = gx2
    frame[..., 1] = gy2
    frame[..., 2] = (gx2.astype(np.uint16) + gy2.astype(np.uint16)) // 2

    radius = max(4, w // 32)
    for k in range(12):
        cx = (w // 13) * (k + 1)
        cy = (h // 13) * ((k * 5) % 12 + 1)
        cv2.circle(frame, (cx, cy), radius, (20, 20, 250), -1)  # BGR：红
    return np.ascontiguousarray(frame)


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=None,
                    help="源图（cv2 可读）；不给则用与 C++ 侧一致的合成图")
    ap.add_argument("--size", type=int, required=True, help="模型输入边长（正方形）")
    ap.add_argument("--out-engine-input", required=True, help="输出 float32 NCHW 文件")
    ap.add_argument("--out-frame", default=None, help="输出全分辨率裸 BGR 帧")
    ap.add_argument("--frame-size", default=None, help="裸帧尺寸 WxH（默认取源图尺寸）")
    a = ap.parse_args()

    if a.image:
        frame = cv2.imread(a.image, cv2.IMREAD_COLOR)
        if frame is None:
            print(f"FAIL: 读不到 {a.image}", file=sys.stderr)
            return 1
        source = os.path.abspath(a.image)
    else:
        frame = synthetic_frame(a.size * 4, a.size * 4)
        source = "(程序化合成)"

    if a.frame_size:
        fw, fh = (int(v) for v in a.frame_size.lower().split("x"))
        frame = cv2.resize(frame, (fw, fh), interpolation=cv2.INTER_LINEAR)

    h, w = frame.shape[:2]
    resized = cv2.resize(frame, (a.size, a.size), interpolation=cv2.INTER_LINEAR)

    # BGR 交错 -> CHW，数值 /255，与 layoutConvertNormKernel(skip_normalization=true) 一致
    chw = resized.astype(np.float32).transpose(2, 0, 1) / 255.0
    chw = np.ascontiguousarray(chw[np.newaxis, ...])

    os.makedirs(os.path.dirname(os.path.abspath(a.out_engine_input)), exist_ok=True)
    chw.tofile(a.out_engine_input)

    print(f"源图       : {source}  ({w}x{h})")
    print(f"resize 到  : {a.size}x{a.size} (INTER_LINEAR)，/255，BGR->CHW")
    print(f"引擎输入   : {a.out_engine_input}  shape={tuple(chw.shape)} dtype=float32 "
          f"({os.path.getsize(a.out_engine_input)} 字节)")
    print(f"           min={chw.min():.6f} max={chw.max():.6f} mean={chw.mean():.6f}")

    if a.out_frame:
        os.makedirs(os.path.dirname(os.path.abspath(a.out_frame)), exist_ok=True)
        np.ascontiguousarray(frame, np.uint8).tofile(a.out_frame)
        print(f"裸 BGR 帧  : {a.out_frame}  {w}x{h} ({os.path.getsize(a.out_frame)} 字节)")

    print(f"引擎输入 SHA256: {sha256_of(a.out_engine_input)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
