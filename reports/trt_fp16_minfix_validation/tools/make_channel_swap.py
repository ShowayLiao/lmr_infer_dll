#!/usr/bin/env python3
"""make_channel_swap.py - 生成 R/B 对调的裸 BGR 输入，用来量化通道顺序差异的影响。

背景（见 frozen/contract.json 的 flagged_observation_channel_order）：
客户端传入 BGR 帧，layoutConvertNormKernel 逐字节搬运，而图内 Normalize 的
mean[0]=0.485 对应训练侧的 R 通道 —— 即部署链路上 R/B 相对训练约定是对调的。

这个脚本**不改生产代码**，只是造一份「把 R/B 换回来」的输入，用同一组引擎跑一遍，
把差异量化成一个可引用的数字：如果分数/掩膜几乎不动，说明该差异在本数据上无关紧要；
如果明显移动，那它就是一个独立于 fp16 的问题，需要单独决策。

输出的是一个**七列**清单：`id,raw_bgr,w,h,split,gt_label,raw_bgr_alt`。
batch-dll 的第 0 组（ref）读 raw_bgr，其余组读 raw_bgr_alt —— 于是
`--ref <引擎> --engines <同一个引擎>` 一次运行就能给出「同引擎换输入」的
分数差、掩膜不一致像素数、label 是否翻转。

用法：
    python make_channel_swap.py --manifest frozen/dataset_manifest_print1.csv \
        --filter test --limit 20 --out-dir cache/rbswap_print1 \
        --out-manifest frozen/_rbswap_print1.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:
        pass

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--out-manifest", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--filter", default=None, help="按 split 列的子串过滤（如 test/）")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    with open(args.manifest, encoding="utf-8") as f:
        header = f.readline().strip()
        for line in f:
            if line.strip():
                rows.append(line.rstrip("\n").split(","))
    if args.filter:
        rows = [r for r in rows if args.filter in r[4] or args.filter in r[0]]
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        raise SystemExit("过滤后没有样本")

    out_lines = []
    for cells in rows:
        sid, path, w, h, split, label = cells[0], cells[1], int(cells[2]), int(cells[3]), cells[4], cells[5]
        img = np.fromfile(path, dtype=np.uint8)
        if img.size != w * h * 3:
            raise SystemExit(f"裸 BGR 尺寸与清单不符: {path}（{img.size} vs {w*h*3}）")
        img = img.reshape(h, w, 3)[:, :, ::-1]  # 逐像素 R<->B
        new_path = out_dir / f"{sid}_rbswap.bgr"
        np.ascontiguousarray(img).tofile(str(new_path))
        alt = str(new_path).replace(chr(92), "/")
        out_lines.append(f"{sid},{path},{w},{h},{split},{label},{alt}")

    Path(args.out_manifest).write_text("id,raw_bgr,w,h,split,gt_label,raw_bgr_alt\n"
                                       + "\n".join(out_lines) + "\n", encoding="utf-8")
    print(f"已生成 {len(out_lines)} 张 R/B 对调输入 -> {args.out_manifest}（七列：ref 读原图，其余组读对调图）")


if __name__ == "__main__":
    main()
