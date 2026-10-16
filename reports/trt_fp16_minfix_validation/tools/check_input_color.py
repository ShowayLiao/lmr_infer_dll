#!/usr/bin/env python3
"""check_input_color.py - 量化输入语料的彩色含量，用来判断通道顺序问题是否可观测。

起因：contract.json 里记了一条「部署链路把 BGR 逐字节送进引擎，而图内 Normalize 的
mean[0]=0.485 对应训练侧 R 通道」的观察。为了量化它的影响，我用 make_channel_swap.py
造了 R/B 对调的输入跑同引擎对照 —— 结果每一项差异都恰好是 0。恰好为 0 的结果必须先
怀疑实验本身没生效，检查后发现原因是：**这些图本身就是严格灰度（R≡G≡B）**，
R/B 对调得到的文件与原文件逐字节相同，所以该对照在本语料上不可观测。

这个脚本把上述判断固化成可复算的产物：逐分组给出 max|R-B| 与「含彩色内容的张数」。
只有 max|R-B| > 0 的语料才能用来验证通道顺序；全是 0 就说明该问题在当前数据上不存在。

用法：
    python check_input_color.py --manifest frozen/dataset_manifest_print1.csv \
        --manifest frozen/dataset_manifest_workshop.csv --out bench/input_color_content.csv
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
import pandas as pd


def group_stats(df: pd.DataFrame) -> dict:
    max_rb = 0
    n_color = 0
    for _, r in df.iterrows():
        a = np.fromfile(r["raw_bgr"], dtype=np.uint8)
        if a.size != int(r["w"]) * int(r["h"]) * 3:
            continue
        a = a.reshape(-1, 3).astype(np.int16)
        d = int(np.abs(a[:, 0] - a[:, 2]).max())  # 裸 BGR：通道 0=B，通道 2=R
        max_rb = max(max_rb, d)
        n_color += int(d > 0)
    return {"n": len(df), "n_with_color": n_color, "max_abs_R_minus_B": max_rb}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", action="append", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = []
    for m in args.manifest:
        d = pd.read_csv(m)
        rows.append({"manifest": Path(m).name, "group": "(全部)", **group_stats(d)})
        if d["split"].nunique() > 1:
            for g, sub in d.groupby("split"):
                rows.append({"manifest": Path(m).name, "group": g, **group_stats(sub)})

    res = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out, index=False)
    print(res.to_string(index=False))
    print(f"\n已写出 {out}")
    print("判读：max_abs_R_minus_B == 0 表示该组是严格灰度，通道顺序问题在该组上不可观测。")


if __name__ == "__main__":
    main()
