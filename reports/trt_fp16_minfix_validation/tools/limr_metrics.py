#!/usr/bin/env python3
"""limr_metrics.py - 从 batch-dll 的逐样本 CSV 算图像级指标。

指标口径与训练/评测侧（anomalib）保持一致：

  AUROC   : Image AUROC
  AUPR    : Image AUPR（= average precision）
  F1Max   : 在全部阈值上取最大 Image F1
  PB5     : PB@FPR=5%，即 Presorted Bad —— 固定假阳率 5% 时达到的召回
            （anomalib 的 PBn(fpr=0.05) 语义，见 src/anomalib/metrics/pg_pb.py）

另附一组「生产阈值」口径：label 直接取引擎输出的 pred_label（阈值 0.5 由模型
自身决定），用来回答「换引擎会不会改变产线上的判定」。

关键补充量：**容差内的样本数**。fp16 与 fp32 的分数差有上界 D，则只有
|score_fp32 - 0.5| <= D 的样本才可能翻转。报告里给出 D 与落在该带内的样本，
它比单个 AUROC 数字更能说明上线风险。

用法：
    python limr_metrics.py --csv bench/batch_print_672.csv --split test \
        --out bench/metrics_print_672.csv --md bench/metrics_print_672.md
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
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def image_metrics(y: np.ndarray, s: np.ndarray) -> dict:
    """图像级指标；只有一个类别时返回 NaN 而不是抛异常。"""
    out = {"n": len(y), "n_normal": int((y == 0).sum()), "n_anomalous": int((y == 1).sum())}
    if out["n_normal"] == 0 or out["n_anomalous"] == 0:
        out.update({"auroc": np.nan, "aupr": np.nan, "f1max": np.nan, "thr_f1max": np.nan, "pb5": np.nan})
        return out

    out["auroc"] = float(roc_auc_score(y, s))
    out["aupr"] = float(average_precision_score(y, s))

    prec, rec, thr = precision_recall_curve(y, s)
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.where((prec + rec) > 0, 2 * prec * rec / (prec + rec), 0.0)
    k = int(np.nanargmax(f1[:-1])) if len(f1) > 1 else 0
    out["f1max"] = float(f1[k])
    out["thr_f1max"] = float(thr[k]) if len(thr) > k else np.nan

    # PB5 严格按 anomalib src/anomalib/metrics/pg_pb.py 的 PBn 语义：
    #   thr = quantile(neg_scores, 1 - fpr)；pb = mean(pos_scores > thr)（严格大于）
    # 注意这不是 ROC 曲线插值 —— 正常样本只有 5~20 张时两者结果不同。
    neg = s[y == 0]
    pos = s[y == 1]
    thr = float(np.quantile(neg, 1 - 0.05))
    out["pb5"] = float((pos > thr).sum() / pos.size)
    out["pb5_threshold"] = thr
    return out


def md_table(df: pd.DataFrame) -> str:
    """手写 GFM 表格：环境里没有 tabulate，不为写报告装依赖。"""
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            cells.append(f"{v:.4f}" if isinstance(v, (float, np.floating)) else str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def cross_check_torchmetrics(y: np.ndarray, s: np.ndarray) -> dict:
    """用 torchmetrics 复算一遍 —— anomalib 的指标就是它的封装。

    只有这条对得上，才说明本脚本的 sklearn 口径与训练/评测侧报出的数字同源。
    """
    try:
        import torch
        import torchmetrics
    except Exception as e:  # pragma: no cover
        return {"error": str(e)}
    t = torch.tensor(s, dtype=torch.float32)
    lab = torch.tensor(y, dtype=torch.long)
    res = {}
    try:
        res["auroc"] = float(torchmetrics.AUROC(task="binary")(t, lab))
        res["aupr"] = float(torchmetrics.AveragePrecision(task="binary")(t, lab))
    except Exception as e:
        res["error"] = str(e)
        return res
    # F1Max 不能用 torchmetrics 的默认 F1（默认阈值 0.5，是另一个量）。
    # 这里在候选阈值上扫一遍 BinaryF1Score，取最大值，与 sklearn 口径对齐。
    try:
        f1 = torchmetrics.classification.BinaryF1Score()
        candidates = np.unique(np.concatenate([np.unique(s), [np.inf]]))
        best = 0.0
        for thr in candidates:
            v = float(f1((t >= thr).long(), lab))
            best = max(best, v)
        res["f1max"] = best
    except Exception as e:
        res["f1max"] = f"error: {e}"
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--split", default="test", choices=["test", "train", "all"],
                    help="评测用样本范围：test（与 test_print_672.bat 一致）/ train / all")
    ap.add_argument("--out", required=True)
    ap.add_argument("--md", default=None)
    args = ap.parse_args()

    d = pd.read_csv(args.csv)
    if args.split != "all":
        d = d[d.split == args.split]
    if d.empty:
        raise SystemExit(f"筛选后没有样本: split={args.split}")

    y = d.groupby("id").gt_label.first().rename("y")
    rows = []
    for (cmp_id, mask_mode), g in d.groupby(["cmp_id", "mask_mode"]):
        s = g.set_index("id").score_cmp
        m = g.set_index("id").score_ref
        met = image_metrics(y.reindex(s.index).to_numpy(), s.to_numpy())
        # 参考（fp32）自身也要算一遍：fp16 的指标退化必须相对它读，而不是相对 0.5
        met_ref = image_metrics(y.reindex(m.index).to_numpy(), m.to_numpy())
        score_diff = (g.score_cmp - g.score_ref).abs()
        thr = 0.5
        near = (g.score_ref - thr).abs() <= max(score_diff.max(), 1e-9)
        rows.append({
            "split_scope": args.split,
            "cmp_id": cmp_id,
            "mask_mode": mask_mode,
            "ref_id": g.ref_id.iloc[0],
            "n": met["n"], "n_normal": met["n_normal"], "n_anomalous": met["n_anomalous"],
            "auroc_fp32": met_ref["auroc"], "auroc_cmp": met["auroc"],
            "aupr_fp32": met_ref["aupr"], "aupr_cmp": met["aupr"],
            "f1max_fp32": met_ref["f1max"], "f1max_cmp": met["f1max"],
            "pb5_fp32": met_ref["pb5"], "pb5_cmp": met["pb5"],
            "auroc_delta": met["auroc"] - met_ref["auroc"],
            "aupr_delta": met["aupr"] - met_ref["aupr"],
            "f1max_delta": met["f1max"] - met_ref["f1max"],
            "pb5_delta": met["pb5"] - met_ref["pb5"],
            "score_diff_mean": score_diff.mean(), "score_diff_max": score_diff.max(),
            "mask_mismatch_pct_mean": g.mask_mismatch_pct.mean(),
            "mask_mismatch_pct_max": g.mask_mismatch_pct.max(),
            "label_flips": int((g.label_equal == 0).sum()),
            "label_flips_on_normal": int(((g.label_equal == 0) & (g.gt_label == 0)).sum()),
            "near_threshold_samples": int(near.sum()),
            "near_threshold_ids": ";".join(g.loc[near, "id"].tolist()),
        })

    res = pd.DataFrame(rows).sort_values(["cmp_id", "mask_mode"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out, index=False)
    print(res.round(6).to_string(index=False))

    if args.md:
        lines = [f"# 图像级指标（{args.split} split）", "",
                 "`auroc/aupr/f1max/pb5` 的 `_fp32` 列是参考引擎自己的指标；",
                 "换引擎的真实代价要读 `*_delta` 与 `label_flips`，而不是把 fp16 的数字与 0.5 比。", ""]
        base = res[res.mask_mode == 0].copy()
        lines.append(md_table(base[["cmp_id", "n_normal", "n_anomalous",
                                    "auroc_fp32", "auroc_cmp", "aupr_fp32", "aupr_cmp",
                                    "f1max_fp32", "f1max_cmp", "pb5_fp32", "pb5_cmp",
                                    "label_flips", "near_threshold_samples"]]))
        lines.append("")
        lines.append("口径复核（sklearn vs torchmetrics，用 fp32 参考引擎的分数）：")
        y_all = y.to_numpy()
        ref_rows = d[d.mask_mode == 0].groupby("id").score_ref.first().reindex(y.index)
        s_first = ref_rows.to_numpy()
        met = image_metrics(y_all, s_first)
        tm = cross_check_torchmetrics(y_all, s_first)
        lines.append(f"- 本脚本 sklearn: auroc={met['auroc']:.6f} aupr={met['aupr']:.6f} f1max={met['f1max']:.6f}")
        lines.append(f"- torchmetrics   : auroc={tm.get('auroc')} aupr={tm.get('aupr')} f1max={tm.get('f1max')}")
        Path(args.md).write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\n已写出 {args.md}")
        print("\n".join(lines[-4:]))


if __name__ == "__main__":
    main()
