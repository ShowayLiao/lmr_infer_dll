#!/usr/bin/env python3
"""analyze_gaussian_kernel.py - 分析 /model/Conv 那个 33x33 大核卷积的数学性质。

它是层剖析里全场最大的单层（672 占 8.8%、1120 占 9.1%）。本脚本回答一个问题：
这个 dense 33x33 卷积是不是可以用两个一维卷积代替（即是否可分离）。

结论会写进 kernel_analysis.json 供报告引用，保证报告里的数字都能复现。

用法：
    python run_prec/analyze_gaussian_kernel.py
"""
import json
import os
import sys

import numpy as np
import onnx
from onnx import numpy_helper

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPORT = os.path.join(ROOT, "reports", "trt_precision_profiling")

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding=_s.encoding or "utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

MODELS = {"672": r"h:\trans\limr_print_672.onnx",
          "1120": r"h:\trans\limr_aebad_1120.onnx"}
TARGET = "/model/Conv"


def get_weight(model):
    consts = {}
    for n in model.graph.node:
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value":
                    consts[n.output[0]] = numpy_helper.to_array(a.t)
    for n in model.graph.node:
        if n.name != TARGET:
            continue
        src = n.input[1]
        for i in model.graph.initializer:
            if i.name == src:
                return numpy_helper.to_array(i), n
        if src in consts:
            return consts[src], n
    return None, None


def main():
    out = {}
    for res, path in MODELS.items():
        if not os.path.exists(path):
            continue
        model = onnx.load(path)
        w, node = get_weight(model)
        if w is None:
            print(f"{res}: 找不到 {TARGET}", file=sys.stderr)
            continue
        attrs = {a.name: list(a.ints) for a in node.attribute if a.ints}
        w2 = np.squeeze(w).astype(np.float64)
        u, s, vt = np.linalg.svd(w2)
        rank = int((s > s[0] * 1e-6).sum())
        k = u[:, 0] * np.sqrt(s[0])
        recon = float(np.abs(w2 - np.outer(k, vt[0, :] * np.sqrt(s[0]))).max())

        # 一维核是否高斯：高斯核满足 ln k(d) = -d^2/(2σ²) + C，
        # 对 ln k 取**二阶差分**得到常数 -1/σ²（与 d 无关，这正是高斯的判据）。
        prof = np.abs(k)
        with np.errstate(divide="ignore"):
            lnk = np.log(prof[prof > 0])
        dd = np.diff(lnk, 2)
        med = float(np.median(dd)) if dd.size else 0.0
        sigma2 = (-1.0 / med) if med < 0 else None
        # 二阶差分的离散程度：越小越像单一高斯
        sigma2_spread = float(np.std(dd)) if dd.size else None

        rec = {
            "resolution": res,
            "layer": TARGET,
            "shape": list(w.shape),
            "kernel_shape": attrs.get("kernel_shape", []),
            "groups": attrs.get("group", [1])[0] if "group" in attrs else 1,
            "pads": attrs.get("pads", []),
            "strides": attrs.get("strides", []),
            "weight_count": int(w.size),
            "weight_min": float(w2.min()),
            "weight_max": float(w2.max()),
            "weight_sum": float(w2.sum()),
            "singular_values_top5": [float(x) for x in s[:5]],
            "rank": rank,
            "symmetric_max_abs_diff": float(np.abs(w2 - w2.T).max()),
            "separable_recon_error": recon,
            "one_d_kernel_sigma": (float(np.sqrt(sigma2)) if sigma2 else None),
            "one_d_kernel_gaussian_fit_spread": sigma2_spread,
            "macs_dense": int(w.size),
            "macs_separable": int(2 * (w.shape[2] if len(w.shape) > 2 else n)),
            "max_nonzero_per_row": int(np.count_nonzero(np.abs(k) > 1e-12)) or None,
        }
        rec["arithmetic_reduction"] = (rec["macs_dense"] / rec["macs_separable"]
                                       if rec["macs_separable"] else None)
        out[res] = rec

        print(f"{res}: 形状 {rec['shape']} 核 {rec['kernel_shape']} "
              f"秩={rank} 对称差={rec['symmetric_max_abs_diff']:.2e} "
              f"可分离重构误差={recon:.2e} "
              f"σ≈{(rec['one_d_kernel_sigma'] or float('nan')):.2f} "
              f"算术量 {rec['macs_dense']} -> {rec['macs_separable']} "
              f"({rec['arithmetic_reduction']:.1f}x)")

    path = os.path.join(REPORT, "kernel_analysis.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"-> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
