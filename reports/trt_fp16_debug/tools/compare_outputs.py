#!/usr/bin/env python3
"""compare_outputs.py - 四个输出张量的端到端对照（FP32 / FP16 / 定点解）。

指标口径与 reports/trt_precision_profiling/precision_comparison_numerics.csv 对齐，
这样 ORT 的结果可以和已有 TRT 引擎的 dump 直接并排看：

    anomaly_map   max/mean/max_rel 绝对与相对误差、非有限数、值域
    pred_score    绝对值与相对差
    pred_label    是否一致
    pred_mask     ref/cmp 像素数、不匹配像素、IoU

用法：
    python reports/trt_fp16_debug/tools/compare_outputs.py --size 672 \
        --ref h:/trans/limr_print_672.onnx \
        --cand fp16_full=reports/trt_precision_profiling/exp_onnx/limr_print_672.fp16_full.onnx \
        --cand fp16_minfix=reports/trt_fp16_debug/exp_onnx/limr_print_672.fp16_minfix.onnx \
        --csv reports/trt_fp16_debug/out/output_compare_672.csv
"""
import argparse
import csv
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding=_s.encoding or "utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(ROOT, "reports", "trt_fp16_debug", "out")
INPUTS = {"672": "engine_672.f32", "1120": "engine_1120.f32"}
SIZES = {"672": 672, "1120": 1120}


def run(onnx_path, x):
    m = onnx.load(onnx_path)
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.log_severity_level = 3
    s = ort.InferenceSession(m.SerializeToString(), so,
                             providers=["CPUExecutionProvider"])
    names = [o.name for o in s.get_outputs()]
    vals = s.run(None, {s.get_inputs()[0].name: x})
    return {n: v for n, v in zip(names, vals)}


def evalf(ref, cmp, prefix, row):
    """把一份输出对照写进 row（键名与既有的 numerics CSV 对齐）。"""
    a = np.asarray(ref["anomaly_map"]).astype(np.float64)
    b = np.asarray(cmp["anomaly_map"]).astype(np.float64)
    fa, fb = np.isfinite(a), np.isfinite(b)
    row[f"{prefix}anomaly_map_ref_nonfinite"] = int((~fa).sum())
    row[f"{prefix}anomaly_map_cmp_nonfinite"] = int((~fb).sum())
    both = fa & fb
    if both.any():
        err = np.abs(a[both] - b[both])
        scale = np.maximum(np.abs(a[both]), 1e-6)
        row[f"{prefix}anomaly_map_max_abs_err"] = float(err.max())
        row[f"{prefix}anomaly_map_mean_abs_err"] = float(err.mean())
        row[f"{prefix}anomaly_map_max_rel_err"] = float((err / scale).max())
    else:
        row[f"{prefix}anomaly_map_max_abs_err"] = None
        row[f"{prefix}anomaly_map_mean_abs_err"] = None
        row[f"{prefix}anomaly_map_max_rel_err"] = None
    row[f"{prefix}anomaly_map_ref_range"] = (f"{a[fa].min():.4f}..{a[fa].max():.4f}"
                                             if fa.any() else "all-nonfinite")
    row[f"{prefix}anomaly_map_cmp_range"] = (f"{b[fb].min():.4f}..{b[fb].max():.4f}"
                                             if fb.any() else "all-nonfinite")
    row[f"{prefix}anomaly_map_cmp_mean"] = float(b[fb].mean()) if fb.any() else None

    sa = float(np.asarray(ref["pred_score"]).astype(np.float64).ravel()[0])
    sb = float(np.asarray(cmp["pred_score"]).astype(np.float64).ravel()[0])
    row[f"{prefix}pred_score_ref"], row[f"{prefix}pred_score_cmp"] = sa, sb
    row[f"{prefix}pred_score_abs_diff"] = abs(sa - sb)
    row[f"{prefix}pred_score_rel_diff"] = abs(sa - sb) / abs(sa) if sa else None

    la = np.asarray(ref["pred_label"]).astype(bool).ravel()[0]
    lb = np.asarray(cmp["pred_label"]).astype(bool).ravel()[0]
    row[f"{prefix}pred_label_ref"], row[f"{prefix}pred_label_cmp"] = int(la), int(lb)
    row[f"{prefix}pred_label_agree"] = int(la == lb)

    ma = np.asarray(ref["pred_mask"]).astype(bool).ravel()
    mb = np.asarray(cmp["pred_mask"]).astype(bool).ravel()
    inter = int((ma & mb).sum())
    union = int((ma | mb).sum())
    row[f"{prefix}pred_mask_ref_pixels"] = int(ma.sum())
    row[f"{prefix}pred_mask_cmp_pixels"] = int(mb.sum())
    row[f"{prefix}pred_mask_total_pixels"] = int(ma.size)
    row[f"{prefix}pred_mask_mismatch_pixels"] = int((ma ^ mb).sum())
    row[f"{prefix}pred_mask_intersection"] = inter
    row[f"{prefix}pred_mask_union"] = union
    row[f"{prefix}pred_mask_iou"] = (inter / union) if union else None
    return row


def load_dumps(d):
    """读 limr_aux_bench.exe --mode dump-tensors 的输出目录：{id: {tensor: ndarray}}。"""
    import collections
    import json
    out = collections.defaultdict(dict)
    man = os.path.join(d, "manifest.jsonl")
    if not os.path.exists(man):
        raise SystemExit(f"缺 manifest: {man}")
    with open(man, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                e = json.loads(line.replace("\\", "/"))
            dt = {"float32": np.float32, "bool8": np.uint8,
                  "float16": np.float16}.get(e["dtype"])
            if dt is None:
                continue
            out[e["id"]][e["tensor"]] = np.fromfile(
                os.path.join(d, e["file"]), dtype=dt)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", required=True, choices=sorted(SIZES))
    ap.add_argument("--dumps", default=None,
                    help="改为对照 --mode dump-tensors 的输出目录（TRT 引擎侧）")
    ap.add_argument("--ref-id", default="fp32_prod")
    ap.add_argument("--ref", default=None)
    # --dumps 模式下候选来自 manifest，不需要 --cand
    ap.add_argument("--cand", action="append", default=[],
                    help="名字=路径，可重复（--dumps 模式下不用给）")
    ap.add_argument("--csv", required=True)
    a = ap.parse_args()
    tag = a.size

    if a.dumps:
        data = load_dumps(a.dumps)
        if a.ref_id not in data:
            raise SystemExit(f"参考 id {a.ref_id} 不在 dump 里: {sorted(data)}")
        ref = data[a.ref_id]
        rows = []
        for eid in sorted(data):
            if eid == a.ref_id:
                continue
            row = {"resolution": tag, "reference": a.ref_id, "candidate": eid,
                   "onnx": "TRT engine dump"}
            evalf(ref, data[eid], "", row)
            rows.append(row)
            print(f"  [{eid}] map {row['anomaly_map_cmp_range']} "
                  f"(ref {row['anomaly_map_ref_range']})  "
                  f"非有限={row['anomaly_map_cmp_nonfinite']}  "
                  f"maxerr={row['anomaly_map_max_abs_err']}  "
                  f"score {row['pred_score_cmp']} (ref {row['pred_score_ref']})  "
                  f"mask {row['pred_mask_cmp_pixels']}/{row['pred_mask_ref_pixels']}  "
                  f"IoU={row['pred_mask_iou']}")
    else:
        if not a.ref:
            raise SystemExit("需要 --ref 或 --dumps")
        if not a.cand:
            raise SystemExit("--ref 模式必须给至少一个 --cand")
        x = np.fromfile(os.path.join(ROOT, "run_aux", "in", INPUTS[tag]),
                        dtype=np.float32).reshape(1, 3, SIZES[tag], SIZES[tag])
        print(f"[{tag}] 参考 {a.ref}")
        ref = run(a.ref, x)
        rows = []
        for spec in a.cand:
            name, _, path = spec.partition("=")
            row = {"resolution": tag, "reference": "ort_fp32", "candidate": name,
                   "onnx": path}
            try:
                cmp = run(path, x)
            except Exception as e:                                  # noqa: BLE001
                print(f"  [{name}] 运行失败: {type(e).__name__}: {e}",
                      file=sys.stderr)
                row["error"] = f"{type(e).__name__}: {e}"
                rows.append(row)
                continue
            evalf(ref, cmp, "", row)
            rows.append(row)
            print(f"  [{name}] map {row['anomaly_map_cmp_range']} "
                  f"(ref {row['anomaly_map_ref_range']})  "
                  f"非有限={row['anomaly_map_cmp_nonfinite']}  "
                  f"maxerr={row['anomaly_map_max_abs_err']}  "
                  f"score {row['pred_score_cmp']} (ref {row['pred_score_ref']})  "
                  f"mask {row['pred_mask_cmp_pixels']}/{row['pred_mask_ref_pixels']}  "
                  f"IoU={row['pred_mask_iou']}")

    keys = ["resolution", "reference", "candidate", "onnx", "error",
            "anomaly_map_ref_nonfinite", "anomaly_map_cmp_nonfinite",
            "anomaly_map_max_abs_err", "anomaly_map_mean_abs_err",
            "anomaly_map_max_rel_err", "anomaly_map_ref_range",
            "anomaly_map_cmp_range", "anomaly_map_cmp_mean",
            "pred_score_ref", "pred_score_cmp", "pred_score_abs_diff",
            "pred_score_rel_diff", "pred_label_ref", "pred_label_cmp",
            "pred_label_agree", "pred_mask_ref_pixels", "pred_mask_cmp_pixels",
            "pred_mask_total_pixels", "pred_mask_mismatch_pixels",
            "pred_mask_intersection", "pred_mask_union", "pred_mask_iou"]
    with open(a.csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})
    print(f"-> {a.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
