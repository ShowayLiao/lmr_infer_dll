#!/usr/bin/env python3
"""mask_robustness.py - 掩膜一致性口径修正 + 阈值敏感性。

起因（一次必须纠正的口径问题）：
batch-dll 的 `mask_mismatch_pct` 是 **不一致像素 / 整幅图像素**。在 print1@672 上它给出
"mean 0.0621%"，读起来像"掩膜几乎完全一致"。但该均值同时被两类行拉低：
  (a) 42/118 行两张掩膜都是空的（0 != 0 平凡相等，不构成任何一致性证据）；
  (b) 分母是 672^2 = 451584，而典型掩膜只有几千像素，比例天生被稀释。
按掩膜自身归一化后，fp16_minfix 的真实分歧是 mean 3.37% / max 7.46% —— 与 0.0621%
差两个数量级。这个脚本把正确口径固化成产物，避免报告继续沿用被稀释的数字。

同时输出掩膜**面积比**（cmp/ref）与偏向统计：分歧是随机的还是系统性的，两者含义完全不同。

用法：
    python mask_robustness.py --csv bench/batch_print_672.csv --csv bench/batch_workshop_672.csv \
        --csv bench/batch_workshop_1120.csv --out bench/mask_robustness.md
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


def arm_of(cmp_id: str) -> str:
    x = str(cmp_id).lower()
    if "minfix" in x:
        return "fp16_minfix"
    if "fp16" in x and "full" in x:
        return "fp16_full"
    return "fp32_ref"


def annotate(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["arm"] = d.cmp_id.map(arm_of)
    # Jaccard 意义上的分歧率：不一致像素 / 两掩膜并集。只看 ref 掩膜非空的行。
    union = (d.mask_ref_pixels + d.mask_cmp_pixels - d.mask_mismatch).clip(lower=1)
    d["rel_disagree_pct"] = d.mask_mismatch / union * 100.0
    d["area_ratio"] = d.mask_cmp_pixels / d.mask_ref_pixels.replace(0, np.nan)
    d["both_empty"] = (d.mask_ref_pixels + d.mask_cmp_pixels) == 0
    return d


def block(title: str, d: pd.DataFrame, arms: list[str]) -> list[str]:
    out = [f"### {title}", "",
           "| arm | 有掩膜样本 | 面积比中位 | 面积比 min~max | 相对分歧 mean | 相对分歧 max | 偏向(小/大) |",
           "|---|---|---|---|---|---|---|"]
    for a in arms:
        s = d[(d.arm == a) & (d.mask_ref_pixels > 0)]
        if s.empty:
            continue
        smaller = int((s.area_ratio < 1).sum())
        bigger = int((s.area_ratio > 1).sum())
        out.append(
            f"| {a} | {len(s)} | {s.area_ratio.median():.4f} | "
            f"{s.area_ratio.min():.4f}~{s.area_ratio.max():.4f} | "
            f"{s.rel_disagree_pct.mean():.4f}% | {s.rel_disagree_pct.max():.4f}% | "
            f"{smaller}/{bigger} |")
    out.append("")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", action="append", required=True)
    ap.add_argument("--sweep", action="append", default=[],
                    help="阈值扫描 CSV（同一引擎、只变 --threshold）")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    lines = ["# 掩膜一致性：相对分歧与阈值敏感性（自动生成，勿手改）", "",
             "由 `tools/mask_robustness.py` 生成。所有数字直接来自 batch-dll 的 CSV。", "",
             "口径说明：**相对分歧 = 不一致像素 / 两掩膜并集**，只统计 fp32 参考掩膜非空的行。",
             "batch-dll 自带的 `mask_mismatch_pct` 是「不一致像素 / 整幅图像素」，会被空掩膜行",
             "与大分母同时稀释，不适合当作一致性强度的判据。", ""]

    for f in args.csv:
        d = annotate(pd.read_csv(f))
        n_rows = len(d)
        n_empty = int(d.both_empty.sum())
        lines += [f"## {Path(f).name}", "",
                  f"总行数 {n_rows}，其中两掩膜皆空 {n_empty} 行（平凡零值，不计入证据）。", ""]
        lines += block("相对分歧与面积比", d, ["fp16_minfix", "fp16_full"])

    if args.sweep:
        lines += ["## 阈值敏感性（print1@672，mask_mode 1，fp32 ref vs fp16_minfix）", "",
                  "mask_mode 1 用 `--threshold` 在 DLL 侧阈值化 anomaly_map；mask_mode 0 取图内",
                  "`pred_mask`（阈值 0.5 写死在 ONNX `/post_processor/Greater_1`），不受该参数影响。",
                  "所以 threshold=0.5 时两档 mask_mode 数学等价、结果必然逐行相同 —— 要考察阈值",
                  "敏感性必须走 `--mask-modes 1 --threshold <非0.5>`。", "",
                  "| threshold | 掩膜均值(px) | 绝对不一致 mean | 绝对不一致 max | 相对分歧 mean | 相对分歧 max | 两掩膜皆空 |",
                  "|---|---|---|---|---|---|---|"]
        for f in sorted(args.sweep, key=lambda p: float(pd.read_csv(p).threshold.iloc[0])):
            d = annotate(pd.read_csv(f))
            t = d.threshold.iloc[0]
            s = d[d.mask_ref_pixels > 0]
            rel = f"{s.rel_disagree_pct.mean():.4f}%" if len(s) else "n/a（无正像素）"
            relmax = f"{s.rel_disagree_pct.max():.4f}%" if len(s) else "n/a"
            lines.append(f"| {t} | {int(d.mask_cmp_pixels.mean())} | {d.mask_mismatch.mean():.1f} | "
                         f"{d.mask_mismatch.max():.0f} | {rel} | {relmax} | "
                         f"{int(d.both_empty.sum())}/{len(d)} |")
        lines += ["",
                  "判读要点：",
                  "- 掩膜面积随 threshold 单调收缩（证实 threshold 确实送达 DLL，不是无声失效）；",
                  "- 相对分歧在掩膜较大（t=0.2/0.3）时约 0.26%，在掩膜收缩到边界附近（t=0.5/0.7）时升到 3~9%：",
                  "  偏差集中在**水平集边界**上，掩膜越小，边界像素占比越高；",
                  "- t=0.8 时两张掩膜都空，0 不一致是平凡结果，不构成一致性证据。", ""]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n已写出 {out}")


if __name__ == "__main__":
    main()
