#!/usr/bin/env python3
"""fp16_probe.py - 对指定张量同时跑 ORT-FP32 / ORT-FP16，给出饱和证据。

专门用来判断"某个张量在 fp16 里是不是撞上了量程上界"，而**不是**只看
"有没有 NaN"：

    fp16 溢出到 inf 只是其中一种后果；更隐蔽的一种是
    Sqrt/Max/Div 链里的**分母**饱和成 inf，于是 Div 变成 0、Sub(1-x) 变成 1，
    异常图被整体推到 1 —— 全程没有 NaN，但结果已经完全失真。
    所以统计里必须同时给出 sat(+) / sat(-)（等于 ±65504 的元素数）与 inf 数。

张量 dtype 一律按图里的原样取（**不插 Cast**）：只要在 fp16 张量后面挂一个
Cast→FLOAT，ORT 就会把上游算子改回 fp32 执行，fp16 的饱和与 inf 会被完全掩盖。

用法：
    python reports/trt_fp16_debug/tools/fp16_probe.py --tag 1120 --from-file out/probe_1120_tail.txt
    python reports/trt_fp16_debug/tools/fp16_probe.py --tag 672 --tensors /model/Mul_11_output_0
"""
import argparse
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
OUT = os.path.join(ROOT, "reports", "trt_fp16_debug", "out")
FP16_MAX = 65504.0

MODELS = {"672": r"h:\trans\limr_print_672.onnx",
          "1120": r"h:\trans\limr_aebad_1120.onnx"}
FP16 = {"672": os.path.join(ROOT, "reports", "trt_precision_profiling", "exp_onnx",
                            "limr_print_672.fp16_full.onnx"),
        "1120": os.path.join(ROOT, "reports", "trt_precision_profiling", "exp_onnx",
                             "limr_aebad_1120.fp16_full.onnx")}
INPUTS = {"672": "engine_672.f32", "1120": "engine_1120.f32"}
SIZES = {"672": 672, "1120": 1120}


def tensor_types(model):
    """name -> onnx elem_type，优先取图中已声明的类型。"""
    tm = {}
    for coll in (model.graph.input, model.graph.output, model.graph.value_info):
        for v in coll:
            tm[v.name] = v.type.tensor_type.elem_type
    return tm


def producer_ops(model):
    m = {}
    for n in model.graph.node:
        for o in n.output:
            m[o] = n.op_type
    return m


def ensure_types(model, need):
    """补全模型声明的类型。

    原始 PyTorch 导出的 fp32 图**没有** value_info，只有权重和输出有类型，
    于是"先取 dtype 再挂输出"的做法会把所有中间张量当成"两个图里都没有"而
    全部跳过（实测 1120 探针 0 行）。这里用 shape inference 把中间张量的
    真实 elem_type 补出来，补不出来才放弃。
    """
    t = tensor_types(model)
    if all(n in t for n in need):
        return model, t
    try:
        m2 = onnx.shape_inference.infer_shapes(model)
    except Exception as e:                                          # noqa: BLE001
        print(f"  [warn] shape inference 失败，按图中已有类型走: {e}",
              file=sys.stderr)
        return model, t
    t2 = tensor_types(m2)
    if sum(n in t2 for n in need) >= sum(n in t for n in need):
        return m2, t2
    return model, t


def session(model, pairs):
    """pairs: [(name, elem_type)]；按图里原 dtype 声明为输出，不插 Cast。"""
    m = onnx.load_from_string(model.SerializeToString())
    have = {o.name for o in m.graph.output}
    for nm, et in pairs:
        if nm in have:
            continue
        m.graph.output.append(onnx.helper.make_tensor_value_info(nm, et, None))
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.log_severity_level = 3
    return ort.InferenceSession(m.SerializeToString(), so,
                                providers=["CPUExecutionProvider"])


def stats(a):
    a64 = np.asarray(a).astype(np.float64)
    fin = np.isfinite(a64)
    d = {"dtype": str(np.asarray(a).dtype), "n": int(a64.size),
         "inf": int(np.isinf(a64).sum()), "nan": int(np.isnan(a64).sum()),
         "nonfinite": int((~fin).sum())}
    if fin.any():
        v = a64[fin]
        d.update(min=float(v.min()), max=float(v.max()),
                 mean=float(v.mean()), absmax=float(np.abs(v).max()))
    else:
        d.update(min=None, max=None, mean=None, absmax=None)
    # 饱和计数：等于 ±fp16 最大有限值 / 等于 0 / 等于 1
    d["sat_pos"] = int((a64 == FP16_MAX).sum())
    d["sat_neg"] = int((a64 == -FP16_MAX).sum())
    d["n_zero"] = int((a64 == 0).sum())
    d["n_one"] = int((a64 == 1).sum())
    # fp16 的 ulp（用于说明"1.0 附近的可用精度"）：fp16 在 1 附近的间隔是 2^-10
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, choices=sorted(MODELS))
    ap.add_argument("--tensors", nargs="*", default=[])
    ap.add_argument("--from-file", default=None)
    ap.add_argument("--fp16-onnx", default=None)
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()
    tag = a.tag
    names = list(a.tensors)
    if a.from_file:
        with open(a.from_file, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    names.append(line.split()[0])
    if not names:
        raise SystemExit("没有指定张量")

    x = np.fromfile(os.path.join(ROOT, "run_aux", "in", INPUTS[tag]),
                    dtype=np.float32).reshape(1, 3, SIZES[tag], SIZES[tag])
    f32p, f16p = MODELS[tag], a.fp16_onnx or FP16[tag]

    m32, m16 = onnx.load(f32p), onnx.load(f16p)
    m32, t32 = ensure_types(m32, names)
    m16, t16 = ensure_types(m16, names)
    ops = producer_ops(m32)

    p32, p16, skipped = [], [], []
    for nm in names:
        e32, e16 = t32.get(nm), t16.get(nm)
        if e32 is None and e16 is None:
            skipped.append(nm)
            continue
        if e32 is not None:
            p32.append((nm, e32))
        if e16 is not None:
            p16.append((nm, e16))
    if skipped:
        print(f"  [warn] 两个图里都没有 / 类型未知，跳过 {len(skipped)} 个: {skipped[:5]}",
              file=sys.stderr)

    s32 = session(m32, p32)
    s16 = session(m16, p16)
    n32 = [o.name for o in s32.get_outputs()]
    n16 = [o.name for o in s16.get_outputs()]
    o32 = dict(zip(n32, s32.run(n32, {s32.get_inputs()[0].name: x})))
    o16 = dict(zip(n16, s16.run(n16, {s16.get_inputs()[0].name: x})))

    print(f"\n===== {tag} FP32 vs FP16 逐张量 =====")
    hdr = (f"  {'张量':<46s} {'op':<10s} {'dtype16':<8s} {'非有限':>7s} "
           f"{'inf':>7s} {'饱和+':>7s} {'为0':>7s} {'为1':>6s} "
           f"{'fp32 max':>12s} {'fp16 max':>12s} {'fp16 mean':>10s}")
    print(hdr)
    rows = []
    for nm in names:
        if nm not in o32 or nm not in o16:
            continue
        d32, d16 = stats(o32[nm]), stats(o16[nm])
        rows.append({"tensor": nm, "op": ops.get(nm, ""), "fp32": d32, "fp16": d16})
        print(f"  {nm[:46]:<46s} {ops.get(nm, ''):<10s} {d16['dtype']:<8s} "
              f"{d16['nonfinite']:>7d} {d16['inf']:>7d} {d16['sat_pos']:>7d} "
              f"{d16['n_zero']:>7d} {d16['n_one']:>6d} "
              f"{(d32['max'] if d32['max'] is not None else float('nan')):>12.5g} "
              f"{(d16['max'] if d16['max'] is not None else float('nan')):>12.5g} "
              f"{(d16['mean'] if d16['mean'] is not None else float('nan')):>10.4g}")

    jp = a.json_out or os.path.join(OUT, f"probe_{tag}.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump({"tag": tag, "fp32": f32p, "fp16": f16p, "rows": rows},
                  f, ensure_ascii=False, indent=2)
    print(f"\n  -> {jp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
