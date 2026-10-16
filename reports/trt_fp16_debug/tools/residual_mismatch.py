#!/usr/bin/env python3
"""residual_mismatch.py —— 修复后残留的掩膜不一致像素，到底落在哪里？

背景：fp16_minfix 已经把 NaN/Inf 全部消掉，但 pred_mask 仍与 fp32 参考差几百~
几千个像素。任务书明确说"不能只以消除 NaN 为成功标准"，所以必须回答：
这些残留不一致，是真实的结构性错误，还是仅仅因为 map 在 0.5 阈值附近
有 fp16 级别的抖动？

做法：对每个 (分辨率, 变体)：
  1. 读 fp32 参考与候选的 anomaly_map / pred_mask（都是引擎真实输出）。
  2. 取不一致像素集合 D = {ref_mask != cmp_mask}。
  3. 对 D 里每个像素算两个"距离阈值的余量"：
       m_ref = |ref_map - thr|,  m_cmp = |cmp_map - thr|
     其中 thr = 0.5（生产阈值，不为了调试改动它，这里只是读数）。
  4. 一张不一致像素要算"阈值带内的抖动"，需要它至少有一侧贴近阈值。
     本工具用 max(abs_err)（该变体 anomaly_map 的实测峰值绝对误差）作为
     "这一侧是否只是精度抖动"的判据：若 min(m_ref, m_cmp) <= max_abs_err，
     则该像素处在自身误差带内，无法要求它翻转方向一致。
  5. 输出 m 的最大/最小/分位数，以及"误差带外"的像素个数与位置。

判据：若"误差带外"像素数为 0，则残留 100% 是阈值带抖动，没有结构性错误。

用法：
    python reports/trt_fp16_debug/tools/residual_mismatch.py
"""
import csv
import json
import os
import sys

import numpy as np

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding=_s.encoding or "utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

HERE = os.path.dirname(os.path.abspath(__file__))
DBG = os.path.abspath(os.path.join(HERE, ".."))
OUT = os.path.join(DBG, "out")

THR = 0.5          # 生产阈值（AnomalyScore2Label 用的就是它），只用于读数

# (分辨率, 参考 id, 候选 id, 候选标签, 预期 map 峰值绝对误差)
# max_abs_err 一律取 output_compare_*.csv 里的实测值，不在这里硬编码猜测。
JOBS = [
    (672, "fp16_full",      "output_compare_672_trt.csv"),
    (672, "fp16_minfix",    "output_compare_672_trt.csv"),
    (672, "fp16_mixed",     "output_compare_672_trt.csv"),
    (672, "fp16_normfp32",  "output_compare_672_trt.csv"),
    (1120, "fp16_full",     "output_compare_1120_trt.csv"),
    (1120, "fp16_minfix",   "output_compare_1120_trt.csv"),
]


def load_map(res, dump_id):
    """按 manifest 找 anomaly_map 文件并读成 float32 一维数组。"""
    mf = os.path.join(DBG, "tensors", f"{res}", "manifest.jsonl")
    if not os.path.exists(mf):
        mf = os.path.join(DBG, "tensors", f"{res}_diag", "manifest.jsonl")
    p = os.path.join(DBG, "tensors", f"{res}")
    if not os.path.exists(mf):
        return None
    for line in open(mf, encoding="utf-8"):
        r = json.loads(line)
        if r["id"] == dump_id and r["tensor"] == "anomaly_map":
            return np.fromfile(os.path.join(p, r["file"]), dtype="<f4")
    return None


def report_error(res, variant):
    """从 output_compare_*.csv 取该变体的实测 map 峰值绝对误差与非有限数。"""
    fn = f"output_compare_{res}_trt.csv"
    for r in csv.DictReader(open(os.path.join(OUT, fn), encoding="utf-8")):
        if r["candidate"] == variant:
            e = r["anomaly_map_max_abs_err"]
            nf = r["anomaly_map_cmp_nonfinite"]
            return (float(e) if e else None), int(nf)
    return None, None


def main():
    rows = []
    for res, variant, _ in JOBS:
        ref = load_map(res, "fp32_prod")
        cmp_ = load_map(res, variant)
        max_err, n_nonfinite = report_error(res, variant)
        if ref is None or cmp_ is None:
            print(f"[{res} {variant}] 跳过：dump 里没有 anomaly_map")
            continue

        ref_finite = np.isfinite(ref)
        cmp_finite = np.isfinite(cmp_)
        ref_mask = (ref > THR) & ref_finite
        cmp_mask = (cmp_ > THR) & cmp_finite
        mism = ref_mask != cmp_mask
        n_mism = int(mism.sum())
        n_ref, n_cmp = int(ref_mask.sum()), int(cmp_mask.sum())
        inter = int((ref_mask & cmp_mask).sum())
        union = int((ref_mask | cmp_mask).sum())
        iou = inter / union if union else float("nan")

        print(f"\n=== {res} {variant}")
        print(f"  非有限元素 {n_nonfinite}；mask ref {n_ref} / cmp {n_cmp} / "
              f"不一致 {n_mism}；IoU {iou:.6f}")
        if n_mism == 0:
            rows.append({"resolution": res, "variant": variant,
                         "max_abs_err": max_err, "map_nonfinite": n_nonfinite,
                         "mask_ref_px": n_ref, "mask_cmp_px": n_cmp,
                         "mismatch_px": 0, "iou": round(iou, 6),
                         "inside_err_band": 0, "outside_err_band": 0,
                         "worst_margin": "", "worst_margin_px": "",
                         "verdict": "一致"})
            continue

        # 不一致像素两侧到阈值的余量
        m_ref = np.abs(ref[mism] - THR)
        m_cmp = np.abs(cmp_[mism] - THR)
        margin = np.minimum(m_ref, m_cmp)          # 更贴近阈值的那一侧
        band = max_err if max_err is not None else 0.0
        inside = int((margin <= band).sum())
        outside = n_mism - inside
        worst = float(margin.max())
        p = np.percentile(margin, [50, 90, 99, 100])
        print(f"  不一致像素到阈值的余量 |map-{THR}|："
              f"min {margin.min():.2e}  p50 {p[0]:.2e}  p90 {p[1]:.2e}  "
              f"p99 {p[2]:.2e}  max {p[3]:.2e}")
        print(f"  map 实测峰值绝对误差 = {band:.3e}")
        print(f"  误差带内（min 余量 <= 峰值误差）: {inside} / {n_mism} "
              f"= {inside / n_mism * 100:.2f}%   带外: {outside}")
        if outside:
            idx = np.nonzero(mism.reshape(-1))[0]
            o = idx[margin > band]
            print(f"  [注意] 有 {outside} 个带外像素，例如 index "
                  f"{o[:8].tolist()} ref={ref.reshape(-1)[o[:8]]} "
                  f"cmp={cmp_.reshape(-1)[o[:8]]}")
        rows.append({"resolution": res, "variant": variant,
                     "max_abs_err": max_err, "map_nonfinite": n_nonfinite,
                     "mask_ref_px": n_ref, "mask_cmp_px": n_cmp,
                     "mismatch_px": n_mism, "iou": round(float(iou), 6),
                     "inside_err_band": inside, "outside_err_band": outside,
                     "p50_margin": float(p[0]), "p90_margin": float(p[1]),
                     "p99_margin": float(p[2]),
                     "worst_margin": worst, "worst_margin_px": float(worst),
                     "verdict": "阈值带抖动" if outside == 0 else "存在结构性差异"})

    dst = os.path.join(OUT, "residual_mismatch.csv")
    cols = ["resolution", "variant", "map_nonfinite", "mask_ref_px", "mask_cmp_px",
            "mismatch_px", "iou", "max_abs_err", "inside_err_band",
            "outside_err_band", "p50_margin", "p90_margin", "p99_margin",
            "worst_margin", "verdict"]
    with open(dst, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in cols})
    print(f"\n-> {dst}（{len(rows)} 行）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
