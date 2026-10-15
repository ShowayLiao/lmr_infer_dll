#!/usr/bin/env python3
"""analyze_numerics.py - 从导出的原始输出张量算精度对照指标，产出 precision_comparison.csv。

输入：tools/limr_aux_bench.exe --mode dump-tensors 导出的
      reports/trt_precision_profiling/tensors/<resolution>/manifest.jsonl 与 *.bin

为什么要在 Python 里另做一遍：单值统计量（最大绝对误差）说明不了部署是否等价。
真正决定"能不能上线"的是——缺陷掩膜变了多少（IoU）、翻转的像素是不是都挤在
阈值边界上、异常分数的排序有没有变。这些都必须对完整张量做运算。

用法：
    python run_prec/analyze_numerics.py
"""
import collections
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPORT = os.path.join(ROOT, "reports", "trt_precision_profiling")
TENSORS = os.path.join(REPORT, "tensors")

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding=_s.encoding or "utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass


def load_dir(res):
    """返回 {engine_id: {tensor_name: ndarray}}。"""
    d = os.path.join(TENSORS, str(res))
    manifest = os.path.join(d, "manifest.jsonl")
    if not os.path.exists(manifest):
        return {}
    out = collections.defaultdict(dict)
    with open(manifest, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                # 早期版本的 manifest 没转义 Windows 路径里的反斜杠。这些行里
                # 反斜杠只出现在 engine 路径字段，统一换成 / 即可无损通过解析。
                e = json.loads(line.replace("\\", "/"))
            dt = {"float32": np.float32, "bool8": np.uint8}.get(e["dtype"])
            if dt is None:
                continue
            arr = np.fromfile(os.path.join(d, e["file"]), dtype=dt)
            out[e["id"]][e["tensor"]] = arr
    return out


def iou(a, b):
    inter = int(np.count_nonzero((a > 0) & (b > 0)))
    union = int(np.count_nonzero((a > 0) | (b > 0)))
    return (inter / union if union else 1.0), inter, union


def main():
    rows = []
    for res in sorted(os.listdir(TENSORS), key=lambda x: int(x) if x.isdigit() else 0) \
            if os.path.isdir(TENSORS) else []:
        data = load_dir(res)
        if not data:
            continue
        # 参考一律取 FP32 基线（跑实验时用的逻辑名是 fp32_prod）
        ref_id = next((k for k in data if k == "fp32_prod"), None) \
            or next((k for k in data if "fp32" in k.lower() and "fp16" not in k.lower()), None) \
            or next((k for k in data if "_default_detailed" in k), None)
        if ref_id is None:
            print(f"{res}: 找不到 FP32 参考引擎", file=sys.stderr)
            continue
        ref = data[ref_id]
        print(f"\n===== {res}  参考 = {ref_id} =====")

        for eid, tens in sorted(data.items()):
            if eid == ref_id:
                continue
            rec = {"resolution": res, "reference": ref_id, "candidate": eid}

            am_r, am_c = ref.get("anomaly_map"), tens.get("anomaly_map")
            if am_r is not None and am_c is not None:
                d = np.abs(am_r.astype(np.float64) - am_c.astype(np.float64))
                rec["anomaly_map_max_abs_err"] = float(d.max())
                rec["anomaly_map_mean_abs_err"] = float(d.mean())
                denom = np.maximum(np.abs(am_r.astype(np.float64)), 1e-6)
                rec["anomaly_map_max_rel_err"] = float((d / denom).max())
                rec["anomaly_map_range"] = f"{float(am_r.min()):.4f}..{float(am_r.max()):.4f}"

            if "pred_score" in ref and "pred_score" in tens:
                sr = float(ref["pred_score"][0])
                sc = float(tens["pred_score"][0])
                rec["pred_score_ref"] = sr
                rec["pred_score_cmp"] = sc
                rec["pred_score_abs_diff"] = abs(sr - sc)
                rec["pred_score_rel_diff"] = abs(sr - sc) / max(abs(sr), 1e-6)

            if "pred_label" in ref and "pred_label" in tens:
                lr, lc = int(ref["pred_label"][0]), int(tens["pred_label"][0])
                rec["pred_label_ref"] = lr
                rec["pred_label_cmp"] = lc
                rec["pred_label_agree"] = int(lr == lc)

            if "pred_mask" in ref and "pred_mask" in tens:
                mr, mc = ref["pred_mask"], tens["pred_mask"]
                rec["pred_mask_ref_pixels"] = int(np.count_nonzero(mr))
                rec["pred_mask_cmp_pixels"] = int(np.count_nonzero(mc))
                rec["pred_mask_total_pixels"] = int(mr.size)
                rec["pred_mask_mismatch_pixels"] = int(np.count_nonzero(mr != mc))
                v, inter, union = iou(mr, mc)
                rec["pred_mask_iou"] = round(v, 6)
                rec["pred_mask_intersection"] = inter
                rec["pred_mask_union"] = union

                # 翻转像素的异常值分布：如果它们都紧贴阈值，说明只是边界抖动；
                # 如果分散在内部，说明是实质性的判定变化。
                if am_r is not None:
                    diff = (mr != mc)
                    if np.any(diff) and am_r.size == mr.size:
                        vals = am_r[diff].astype(np.float64)
                        rec["flip_anomaly_min"] = float(vals.min())
                        rec["flip_anomaly_max"] = float(vals.max())
                        rec["flip_anomaly_mean"] = float(vals.mean())

            for name in ("anomaly_map", "pred_score", "pred_mask"):
                for tag, arr in (("ref", ref.get(name)), ("cmp", tens.get(name))):
                    if arr is None:
                        continue
                    if arr.dtype == np.float32:
                        nf = int(np.count_nonzero(~np.isfinite(arr)))
                        rec[f"{name}_{tag}_nonfinite"] = nf

            rows.append(rec)
            print(f"  {eid}: maxAbs={rec.get('anomaly_map_max_abs_err', float('nan')):.6f} "
                  f"IoU={rec.get('pred_mask_iou', float('nan')):.6f} "
                  f"翻转={rec.get('pred_mask_mismatch_pixels', 0)} px "
                  f"scoreΔ={rec.get('pred_score_abs_diff', float('nan')):.6f}")

    if not rows:
        print("FAIL: 没有可比对的数据，先跑 --mode dump-tensors", file=sys.stderr)
        return 1

    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    path = os.path.join(REPORT, "precision_comparison_numerics.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"\n-> {path}  ({len(rows)} 行)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
