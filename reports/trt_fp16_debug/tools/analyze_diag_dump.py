#!/usr/bin/env python3
"""analyze_diag_dump.py - 阶段 D/E：把诊断引擎导出的**真实中间张量**排成 13 字段表。

为什么必须有这个工具：
    "哪个中间张量第一个坏掉"这种结论，只能由**执行时的真实数值**给出来。
    拿 fp32 幅值扫描去推断"应该是这里溢出"是间接证据，任务书明确不认。
    本工具用 limr_aux_bench --mode dump-tensors 导出的 TRT 中间张量做正面测量，
    并以 ORT-FP32 跑同一张图的同名张量作为参考值，逐元素算误差。

参考值的选择与它的边界：
    * 672/1120 上都已实测 "ORT-FP32 == TRT-FP32"（端到端输出逐元素一致），
      所以用 ORT-FP32 的中间值当参考是站得住的；
    * 但这是**另一套执行引擎**，逐元素误差里含 ORT 与 TRT 的 fp32 实现差异，
      量级 ~1e-6 相对误差，判"是否溢出"完全够用，判"1e-8 级差异"不够。

13 个字段（任务书要求）：张量名、模块、生产节点、OpType、dtype、shape、
min/max、max|.|、NaN 数、Inf 数、最大误差、平均误差、相对误差。

用法：
    python reports/trt_fp16_debug/tools/analyze_diag_dump.py --size 672 \
        --dumps reports/trt_fp16_debug/tensors/672_diag \
        --id fp16_full_diag \
        --fp32-onnx h:/trans/limr_print_672.onnx \
        --fp32-input run_aux/in/engine_672.f32 \
        --order reports/trt_fp16_debug/out/diag_672.txt \
        --csv reports/trt_fp16_debug/out/tensor_diff_672_fp16full.csv
"""
import argparse
import csv
import json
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
FP16_MAX = 65504.0
NP_DT = {"float32": np.float32, "float16": np.float16, "bool8": np.uint8}
SKIP = {"anomaly_map", "pred_score", "pred_label", "pred_mask"}


def module_of(name):
    """按路径给出模块标签（与 out/nodes_672.txt 的口径一致）。"""
    if name.startswith("/pre_processor"):
        return "pre_processor"
    if name.startswith("/post_processor"):
        return "post_processor"
    if "/teacher" in name:
        return "teacher"
    if "/encoder/" in name:
        return "encoder"
    if "/decoder/" in name:
        return "decoder"
    if name.startswith("/model/"):
        return "model(顶层/后处理段)"
    return "其他"


def load_dump(d, eid):
    out = {}
    man = os.path.join(d, "manifest.jsonl")
    with open(man, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            e = json.loads(line)
            if e["id"] != eid:
                continue
            dt = NP_DT.get(e["dtype"])
            if dt is None:
                continue
            a = np.fromfile(os.path.join(d, e["file"]), dtype=dt)
            out[e["tensor"]] = {"arr": a, "shape": e["shape"],
                                "dtype": e["dtype"], "bytes": e["bytes"]}
    return out


def ref_names(model):
    """fp32 图里的张量名 -> elem_type；没有 value_info 就跑 shape inference。"""
    m = model
    d = {}
    for coll in (m.graph.input, m.graph.output, m.graph.value_info):
        for v in coll:
            d[v.name] = v.type.tensor_type.elem_type
    return d


def run_fp32(onnx_path, names, x):
    m = onnx.load(onnx_path)
    d = ref_names(m)
    need = [n for n in names if n not in d]
    if need:
        try:
            m = onnx.shape_inference.infer_shapes(m)
            d = ref_names(m)
        except Exception as e:                                      # noqa: BLE001
            print(f"  [warn] shape inference 失败: {e}", file=sys.stderr)
    have = {o.name for o in m.graph.output}
    for nm in names:
        if nm in have:
            continue
        if nm not in d:
            continue
        m.graph.output.append(onnx.helper.make_tensor_value_info(nm, d[nm], None))
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.log_severity_level = 3
    s = ort.InferenceSession(m.SerializeToString(), so,
                             providers=["CPUExecutionProvider"])
    outs = [o.name for o in s.get_outputs()]
    vals = s.run(outs, {s.get_inputs()[0].name: x})
    return {n: np.asarray(v) for n, v in zip(outs, vals)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--dumps", required=True)
    ap.add_argument("--id", required=True)
    ap.add_argument("--fp32-onnx", required=True)
    ap.add_argument("--fp32-input", required=True)
    ap.add_argument("--order", required=True, help="拓扑序列出的张量清单")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--extra-order", default=None,
                    help="补在清单末尾的张量（如另一个引擎才有的名字）")
    a = ap.parse_args()

    order = []
    for path in [a.order] + ([a.extra_order] if a.extra_order else []):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.split("#")[0].strip()
                if line:
                    order.append(line.split()[0])

    dump = load_dump(a.dumps, a.id)
    prod = {}
    m32 = onnx.load(a.fp32_onnx)
    for n in m32.graph.node:
        for o in n.output:
            if o:
                prod[o] = n

    # TRT 名 -> fp32 参考名（最小修复把提升过的层改名为 *_output_cast_0）
    def to_fp32(nm):
        if nm.endswith("_output_cast_0"):
            return nm[:-len("_output_cast_0")] + "_output_0"
        return nm

    x = np.fromfile(a.fp32_input, dtype=np.float32).reshape(1, 3, a.size, a.size)
    ref = run_fp32(a.fp32_onnx, [to_fp32(nm) for nm in order], x)

    rows = []
    for nm in order:
        e = dump.get(nm)
        if e is None:
            continue
        y = e["arr"].astype(np.float64)
        fin = np.isfinite(y)
        rnm = to_fp32(nm)
        rv = ref.get(rnm)
        xf = (rv.astype(np.float64).reshape(-1) if rv is not None else None)
        yy = y.reshape(-1)
        both = None
        if xf is not None and xf.size == yy.size:
            both = np.isfinite(xf) & fin
        err_max = err_mean = err_rel = None
        if both is not None and both.any():
            dd = np.abs(xf[both] - yy[both])
            err_max = float(dd.max())
            err_mean = float(dd.mean())
            # 相对误差只在"有量级"的元素上取：拿 |ref| 小于张量峰值的千分之一
            # 的元素做分母，得到的相对误差恒为天文数字，没有信息量。
            sc = np.abs(xf[both])
            thr = 1e-3 * sc.max() if sc.size else 0.0
            big = sc > thr
            err_rel = (float((dd[big] / sc[big]).max()) if big.any()
                       else float((dd / np.maximum(sc, 1e-12)).max()))
        n = prod.get(rnm)
        rows.append({
            "tensor": nm,
            "fp32_ref_tensor": rnm,
            "module": module_of(nm),
            "producer_node": (n.name if n is not None else ""),
            "op_type": (n.op_type if n is not None else ""),
            "dtype": e["dtype"],
            "shape": e["shape"],
            "min": (float(y[fin].min()) if fin.any() else None),
            "max": (float(y[fin].max()) if fin.any() else None),
            "absmax": (float(np.abs(y[fin]).max()) if fin.any() else None),
            "nan": int(np.isnan(y).sum()),
            "inf": int(np.isinf(y).sum()),
            "nonfinite": int((~fin).sum()),
            "sat_pos": int((y == FP16_MAX).sum()),
            "sat_neg": int((y == -FP16_MAX).sum()),
            "n_zero": int((y == 0).sum()),
            "fp32_absmax": (float(np.abs(xf[np.isfinite(xf)]).max())
                            if xf is not None and np.isfinite(xf).any() else None),
            "max_abs_err": err_max, "mean_abs_err": err_mean,
            "max_rel_err": err_rel,
            "over_limit_x": (round(float(np.abs(xf[np.isfinite(xf)]).max() / FP16_MAX), 3)
                             if xf is not None and np.isfinite(xf).any() else None),
        })

    print(f"\n===== {a.id} 中间张量（按拓扑序，TRT 实测）=====")
    hdr = (f"  {'张量':<56s} {'op':<10s} {'dtype':<8s} {'非有限':>7s} {'inf':>7s} "
           f"{'饱和':>7s} {'|max|':>11s} {'fp32|max|':>11s} {'超限':>6s} "
           f"{'最大误差':>11s} {'相对误差':>10s}")
    print(hdr)
    for r in rows:
        print(f"  {r['tensor'][:56]:<56s} {r['op_type']:<10s} {r['dtype']:<8s} "
              f"{r['nonfinite']:>7d} {r['inf']:>7d} {r['sat_pos']:>7d} "
              f"{(r['absmax'] if r['absmax'] is not None else float('nan')):>11.5g} "
              f"{(r['fp32_absmax'] if r['fp32_absmax'] is not None else float('nan')):>11.5g} "
              f"{(r['over_limit_x'] if r['over_limit_x'] is not None else float('nan')):>6.3f} "
              f"{(r['max_abs_err'] if r['max_abs_err'] is not None else float('nan')):>11.4g} "
              f"{(r['max_rel_err'] if r['max_rel_err'] is not None else float('nan')):>10.4g}")

    bad = [r for r in rows if r["nonfinite"] > 0]
    print(f"\n  非有限张量 {len(bad)}/{len(rows)} 个")
    if bad:
        print(f"  第一个非有限（本清单内）：{bad[0]['tensor']}")
        print(f"      生产者 {bad[0]['op_type']} {bad[0]['producer_node']}")
        print(f"      fp32 参考 |max| = {bad[0]['fp32_absmax']}（fp16 上限 65504）")
        prev = [r for r in rows[:rows.index(bad[0])] if r["nonfinite"] == 0]
        if prev:
            p = prev[-1]
            print(f"  最后一个健康的：{p['tensor']}  |max|={p['absmax']} "
                  f"fp32 |max|={p['fp32_absmax']}")
    lim = [r for r in rows if r["over_limit_x"] and r["over_limit_x"] > 1]
    print(f"  fp32 参考幅值超过 fp16 上限的张量 {len(lim)} 个: "
          f"{[r['tensor'].split('/')[-2] + '/' + r['tensor'].split('/')[-1] for r in lim]}")

    with open(a.csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n  -> {a.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
