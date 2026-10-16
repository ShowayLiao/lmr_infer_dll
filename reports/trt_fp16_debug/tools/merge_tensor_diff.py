#!/usr/bin/env python3
"""merge_tensor_diff.py - 把几份来源不同的张量对照表并成一份 tensor_diff.csv。

为什么要并：本任务里"中间张量"的证据有两个来源，字段口径不同，但都必须在同一张
表里可查（否则报告里引用的行号对不上）：

  A. diag_dump（主证据）
     `analyze_diag_dump.py` 的输出，来自**诊断引擎** `--mode dump-tensors` 的真实
     fp16 中间值，参考值是同图 ORT-FP32 的同名张量。字段最全，13 字段齐。

  B. trtexec_wholegraph（旁证）
     早期用 `trtexec --markUnfusedTensorsAsDebugTensors --saveAllDebugTensors=summary`
     扫**生产引擎**得到的全图统计（672 有 1248 行、1120 有 936 行，
     去重后落在 reports/trt_fp16_debug/tensor_diff.csv 的 169 行里）。
     它覆盖的层多，但没有逐元素误差，NaN 与 Inf 也不分列，因此只作旁证。

统一后的列（source=diag_dump 的行填满；source=trtexec_wholegraph 的行只有统计量）：

    model / engine_variant / source / order / tensor / fp32_ref_tensor / module /
    producer_node / op_type / dtype / dtype_fp32_ref / shape / min / max / absmax /
    nan / inf / nonfinite / sat_pos / sat_neg / n_zero / fp32_absmax /
    max_abs_err / mean_abs_err / max_rel_err / over_limit_x /
    ort16_dtype / ort16_absmax / ort16_nonfinite / note

用法：
    python reports/trt_fp16_debug/tools/merge_tensor_diff.py
"""
import csv
import os
import sys

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding=_s.encoding or "utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

HERE = os.path.dirname(os.path.abspath(__file__))
DBG = os.path.abspath(os.path.join(HERE, ".."))
ROOT = os.path.abspath(os.path.join(DBG, "..", ".."))
OUT = os.path.join(DBG, "out")

COLUMNS = ["model", "engine_variant", "source", "order", "tensor", "fp32_ref_tensor",
           "module", "producer_node", "op_type", "dtype", "dtype_fp32_ref", "shape",
           "min", "max", "absmax", "nan", "inf", "nonfinite", "sat_pos", "sat_neg",
           "n_zero", "fp32_absmax", "max_abs_err", "mean_abs_err", "max_rel_err",
           "over_limit_x", "ort16_dtype", "ort16_absmax", "ort16_nonfinite", "note"]

# (模型, 变体, 文件名) —— 顺序 = 报告里的引用顺序
DIAG = [
    ("672", "fp16_full", "tensor_diff_672_fp16full.csv"),
    ("672", "fp16_minfix", "tensor_diff_672_minfix.csv"),
    ("1120", "fp16_full", "tensor_diff_1120_fp16full.csv"),
    ("1120", "fp16_minfix", "tensor_diff_1120_minfix.csv"),
]


def num(v):
    """把 '' 与 'inf'/'-inf'/'nan' 之外的字符串转成 float。"""
    if v is None:
        return None
    s = str(v).strip()
    if s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return s                       # 'inf' / '-inf' / 'nan' 原样保留


def main():
    rows = []
    for model, variant, fn in DIAG:
        p = os.path.join(OUT, fn)
        with open(p, encoding="utf-8") as f:
            for i, r in enumerate(csv.DictReader(f), 1):
                rows.append({
                    "model": model, "engine_variant": variant, "source": "diag_dump",
                    "order": i, "tensor": r["tensor"],
                    "fp32_ref_tensor": r["fp32_ref_tensor"],
                    "module": r["module"], "producer_node": r["producer_node"],
                    "op_type": r["op_type"], "dtype": r["dtype"],
                    "dtype_fp32_ref": "float32", "shape": r["shape"],
                    "min": r["min"], "max": r["max"], "absmax": r["absmax"],
                    "nan": r["nan"], "inf": r["inf"], "nonfinite": r["nonfinite"],
                    "sat_pos": r["sat_pos"], "sat_neg": r["sat_neg"],
                    "n_zero": r["n_zero"], "fp32_absmax": r["fp32_absmax"],
                    "max_abs_err": r["max_abs_err"],
                    "mean_abs_err": r["mean_abs_err"],
                    "max_rel_err": r["max_rel_err"],
                    "over_limit_x": r["over_limit_x"],
                    "ort16_dtype": "", "ort16_absmax": "", "ort16_nonfinite": "",
                    "note": "TRT 诊断引擎实测 fp16 中间值；参考 = 同图 ORT-FP32",
                })
        print(f"  [diag_dump] {model} {variant}: {len(rows)} 行累计")

    # trtexec 全图旁证（只覆盖 672，且是生产 fp16_full 引擎）
    legacy = os.path.join(DBG, "tensor_diff.csv")
    if os.path.exists(legacy):
        n = 0
        with open(legacy, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                mn, mx = num(r.get("trt_min")), num(r.get("trt_max"))
                vals = [v for v in (mn, mx) if isinstance(v, float)]
                absmax = max(abs(v) for v in vals) if vals else ""
                rows.append({
                    "model": "672", "engine_variant": "fp16_full",
                    "source": "trtexec_wholegraph",
                    "order": r.get("order", ""), "tensor": r["tensor"],
                    "fp32_ref_tensor": r["tensor"], "module": r["module"],
                    "producer_node": "", "op_type": r["op_type"],
                    "dtype": r["trt_dtype"], "dtype_fp32_ref": "float32",
                    "shape": r["shape"], "min": r["trt_min"], "max": r["trt_max"],
                    "absmax": absmax, "nan": "", "inf": "",
                    "nonfinite": r["trt_nonfinite"], "sat_pos": "", "sat_neg": "",
                    "n_zero": "",
                    "fp32_absmax": r["ort32_absmax"],
                    "max_abs_err": "", "mean_abs_err": "", "max_rel_err": "",
                    "over_limit_x": r["fp32_over_fp16_ratio"],
                    "ort16_dtype": r["ort16_dtype"],
                    "ort16_absmax": r["ort16_absmax"],
                    "ort16_nonfinite": r["ort16_nonfinite"],
                    "note": ("生产 fp16_full 引擎（未改图）经 trtexec "
                             "--markUnfusedTensorsAsDebugTensors 的全图统计；"
                             "NaN/Inf 不分列，无逐元素误差"),
                })
                n += 1
        print(f"  [trtexec] 旁证 {n} 行")

    dst = os.path.join(DBG, "tensor_diff.csv")
    # 目标路径原本放着 trtexec 那份 169 行表：先留一份副本再合并覆盖，
    # 免得"合并"变成"把历史证据删掉"。
    if os.path.exists(dst):
        import shutil
        bak = os.path.join(DBG, "out", "tensor_diff_legacy_trtexec.csv")
        shutil.copyfile(dst, bak)
        print(f"  历史表已备份 -> {bak}")
    with open(dst, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"\n  -> {dst}  （{len(rows)} 行，{len(COLUMNS)} 列）")
    bad = [r for r in rows if r["source"] == "diag_dump" and str(r["nonfinite"]) not in ("0", "")]
    print(f"  diag_dump 里非有限的行 {len(bad)} 个")
    return 0


if __name__ == "__main__":
    sys.exit(main())
