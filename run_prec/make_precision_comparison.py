#!/usr/bin/env python3
"""make_precision_comparison.py - 把速度/显存与数值一致性合并成 precision_comparison.csv。

两个来源：
  out/precision_benchmark.csv          —— 速度与显存（无侵入测量）
  precision_comparison_numerics.csv    —— 数值一致性（来自导出的原始张量）

合并后每行一个 (分辨率, 变体)，同时给出相对 FP32 基线的加速比与数值偏差。

用法：
    python run_prec/make_precision_comparison.py
"""
import csv
import os
import statistics
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPORT = os.path.join(ROOT, "reports", "trt_precision_profiling")
OUT = os.path.join(REPORT, "out")

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding=_s.encoding or "utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    bench = read_csv(os.path.join(OUT, "precision_benchmark.csv"))
    num = read_csv(os.path.join(REPORT, "precision_comparison_numerics.csv"))
    if not bench:
        print("FAIL: 没有 precision_benchmark.csv", file=sys.stderr)
        return 1

    # 速度/显存聚合
    agg = defaultdict(list)
    for r in bench:
        agg[(r["resolution"], r["id"], r["mode"])].append(r)

    speed = {}
    for (res, vid, mode), items in agg.items():
        p50 = statistics.mean(float(i["p50_ms"]) for i in items)
        p95 = max(float(i["p95_ms"]) for i in items)
        speed[(res, vid, mode)] = {
            "p50_ms": round(p50, 3),
            "p95_ms": round(p95, 3),
            "mean_ms": round(statistics.mean(float(i["mean_ms"]) for i in items), 3),
            "engine_device_mem_mib": float(items[0]["engine_device_mem_mib"]),
            "actual_aux": items[0]["actual_aux"],
        }

    engines = sorted({(r["resolution"], r["id"]) for r in bench})
    num_by = {(r["resolution"], r["candidate"]): r for r in num}

    rows = []
    for res, vid in engines:
        base = speed.get((res, "fp32_prod", "engine_gpu"))
        cur = speed.get((res, vid, "engine_gpu"))
        dllb = speed.get((res, "fp32_prod", "dll_e2e"))
        dlc = speed.get((res, vid, "dll_e2e"))
        row = {
            "resolution": res,
            "variant": vid,
            "actual_aux": cur["actual_aux"] if cur else "-",
            "engine_p50_ms": cur["p50_ms"] if cur else "-",
            "engine_p95_ms": cur["p95_ms"] if cur else "-",
            "engine_speedup_vs_fp32": (round(base["p50_ms"] / cur["p50_ms"], 4)
                                       if base and cur else "-"),
            "dll_p50_ms": dlc["p50_ms"] if dlc else "-",
            "dll_speedup_vs_fp32": (round(dllb["p50_ms"] / dlc["p50_ms"], 4)
                                    if dllb and dlc else "-"),
            "engine_device_mem_mib": cur["engine_device_mem_mib"] if cur else "-",
        }
        n = num_by.get((res, vid), {})
        for k in ("anomaly_map_max_abs_err", "anomaly_map_mean_abs_err",
                  "anomaly_map_max_rel_err", "pred_score_ref", "pred_score_cmp",
                  "pred_score_abs_diff", "pred_label_agree",
                  "pred_mask_mismatch_pixels", "pred_mask_total_pixels",
                  "pred_mask_iou", "flip_anomaly_mean",
                  "anomaly_map_ref_nonfinite", "anomaly_map_cmp_nonfinite"):
            row[k] = n.get(k, "-")
        rows.append(row)

    path = os.path.join(REPORT, "precision_comparison.csv")
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"-> {path}  ({len(rows)} 行)\n")

    for r in rows:
        print(f"  {r['resolution']:>5} {r['variant']:<12} "
              f"引擎 {str(r['engine_p50_ms']):>8} ms ({str(r['engine_speedup_vs_fp32']):>6}×)  "
              f"DLL {str(r['dll_p50_ms']):>8} ms ({str(r['dll_speedup_vs_fp32']):>6}×)  "
              f"显存 {str(r['engine_device_mem_mib']):>8} MiB  "
              f"IoU {str(r['pred_mask_iou']):>7}  "
              f"maxAbs {str(r['anomaly_map_max_abs_err']):>10}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
