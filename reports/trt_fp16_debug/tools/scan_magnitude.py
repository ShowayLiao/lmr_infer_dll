#!/usr/bin/env python3
"""scan_magnitude.py - 用 ONNX Runtime(FP32) 扫描全网的激活幅值分布。

目的：回答"FP16 量程 65504 在哪一段被突破、突破了多少倍"。
TensorRT 的 debug 汇总只覆盖未被融合的张量（本模型 1248 个里仅 169 个能对回
ONNX 名字），不足以给出完整幅值画像；ORT 可以对**任意**中间张量取值。

分块推理（--chunk）而不是一次挂上所有输出：全网 600+ 个中间张量，
一次性常驻会吃掉数 GB 内存。

输出 out/magnitude_scan.csv：order/tensor/module/stage/op/absmax/nonfinite/超限倍数。

用法：
    python reports/trt_fp16_debug/tools/scan_magnitude.py \
        --onnx h:/trans/limr_print_672.onnx --input run_aux/in/engine_672.f32 \
        --size 672 --tag 672 --f16onnx <fp16 图>
"""
import argparse
import csv
import os
import re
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
SCAN_OPS = {"Conv", "LeakyRelu", "Relu", "Mul", "Add", "Sub", "Div",
            "ReduceMean", "Sqrt", "Softmax", "ReduceSum", "Sigmoid", "Erf",
            "Resize", "Concat", "Reshape", "Transpose", "InstanceNormalization",
            "BatchNormalization", "LayerNormalization", "Clip", "Max", "Min",
            "Slice", "Pad", "Split", "Gather"}


def stage_of(name):
    if not name:
        return "?"
    m = re.match(r"/model/encoder/(stem|stage\d+)", name)
    if m:
        return "encoder/" + m.group(1)
    m = re.match(r"/model/(teacher|decoder)(?:/([^/]+))?", name)
    if m:
        return m.group(1) + ("/" + m.group(2).split(".")[0] if m.group(2) else "")
    if name.startswith("/pre_processor"):
        return "pre_processor"
    if name.startswith("/post_processor"):
        return "post_processor"
    if name.startswith("/model/"):
        return "model_tail"
    return "other"


def module_of(name):
    if name.startswith("/post_processor"):
        return "post_processor"
    for m in ("encoder", "teacher", "decoder"):
        if name.startswith(f"/model/{m}/") or f"/{m}." in name:
            return m
    if name.startswith("/pre_processor"):
        return "pre_processor"
    if name.startswith("/model/"):
        return "model_tail"
    return "other"


FLOAT_TYPES = {onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16,
               onnx.TensorProto.DOUBLE, onnx.TensorProto.BFLOAT16}


def infer_type_map(model):
    """用 ONNX 形状推断拿到 name -> elem_type。

    不能靠"算子名猜类型"：Gather/Reshape/Slice 这些既可能跑浮点特征也可能跑
    int64 索引，猜错就会被 ORT 以类型不符拒绝加载。
    """
    try:
        inf = onnx.shape_inference.infer_shapes(model, strict_mode=False, data_prop=False)
    except Exception as e:                                           # noqa: BLE001
        print(f"  [warn] shape inference: {e}", file=sys.stderr)
        inf = model
    tm = {}
    for coll in (inf.graph.input, inf.graph.output, inf.graph.value_info):
        for v in coll:
            tm[v.name] = v.type.tensor_type.elem_type
    return tm


def collect(model, ops, prefix_filter, tmap):
    seen, sel = set(), []
    for n in model.graph.node:
        if n.op_type not in ops:
            continue
        for o in n.output:
            if o in seen or o.startswith(("pred_", "anomaly_map")):
                continue
            if prefix_filter and not o.startswith(prefix_filter):
                continue
            et = tmap.get(o)
            if et not in FLOAT_TYPES:
                continue            # 类型未知或非浮点：不扫，避免猜错
            seen.add(o)
            sel.append((o, n.op_type, n.name))
    return sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--f16onnx", default=None, help="同时扫 FP16 图")
    ap.add_argument("--input", required=True)
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--chunk", type=int, default=60)
    ap.add_argument("--prefix", default=None)
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()

    x = np.fromfile(a.input, dtype=np.float32).reshape(1, 3, a.size, a.size)
    base = onnx.load(a.onnx)
    sel = collect(base, SCAN_OPS, a.prefix, infer_type_map(base))
    print(f"选中 {len(sel)} 个浮点张量，chunk={a.chunk}")

    def make_session(path, pairs):
        m = onnx.load(path)
        tmap = infer_type_map(m)
        added = []
        for nm in pairs:
            et = tmap.get(nm)
            if et not in FLOAT_TYPES:
                continue
            m.graph.output.append(onnx.helper.make_tensor_value_info(nm, et, None))
            added.append(nm)
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        so.log_severity_level = 3
        s = ort.InferenceSession(m.SerializeToString(), so,
                                 providers=["CPUExecutionProvider"])
        return s, added

    def scan(path, tag):
        res, skipped = {}, 0
        names = [o for o, _, _ in sel]
        for i in range(0, len(names), a.chunk):
            part = names[i:i + a.chunk]
            s, added = make_session(path, part)
            skipped += len(part) - len(added)
            if added:
                outs = s.run(added, {s.get_inputs()[0].name: x})
                for nm, v in zip(added, outs):
                    v64 = v.astype(np.float64)
                    fin = np.isfinite(v64)
                    res[nm] = {
                        "dtype": str(v.dtype), "n": int(v64.size),
                        "nonfinite": int((~fin).sum()),
                        "absmax_finite": (float(np.abs(v64[fin]).max()) if fin.any() else None),
                        "min_finite": (float(v64[fin].min()) if fin.any() else None),
                        "max_finite": (float(v64[fin].max()) if fin.any() else None),
                    }
                del outs
            del s
            print(f"  [{tag}] {i + len(part)}/{len(names)}", flush=True)
        if skipped:
            print(f"  [{tag}] 因类型未知/非浮点跳过 {skipped}", file=sys.stderr)
        return res

    r32 = scan(a.onnx, "fp32")
    r16 = scan(a.f16onnx, "fp16") if a.f16onnx else {}

    rows = []
    for k, (nm, op, nodename) in enumerate(sel):
        s32 = r32.get(nm, {})
        s16 = r16.get(nm, {})
        am = s32.get("absmax_finite")
        rows.append({
            "order": k, "tensor": nm, "module": module_of(nm), "stage": stage_of(nm),
            "op_type": op, "producer": nodename,
            "fp32_absmax": am, "fp32_min": s32.get("min_finite"),
            "fp32_max": s32.get("max_finite"), "fp32_nonfinite": s32.get("nonfinite"),
            "fp32_over_limit_x": (round(am / FP16_MAX, 3) if am else None),
            "fp32_exceeds_fp16": int(bool(am and am > FP16_MAX)),
            "fp16_dtype": s16.get("dtype"), "fp16_absmax": s16.get("absmax_finite"),
            "fp16_nonfinite": s16.get("nonfinite"),
        })

    csvp = a.csv or os.path.join(OUT, f"magnitude_scan_{a.tag}.csv")
    with open(csvp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"-> {csvp}  ({len(rows)} 行)")

    over = [r for r in rows if r["fp32_exceeds_fp16"]]
    print(f"\n===== {a.tag} 幅值画像 =====")
    print(f"扫描 {len(rows)} 个张量，FP32 |max|>65504 的 {len(over)} 个 "
          f"({100.0 * len(over) / max(1, len(rows)):.1f}%)")
    print("\n  按 stage 统计（该 stage 的最大幅值 / 是否超限）:")
    st = {}
    for r in rows:
        s = r["stage"]
        if r["fp32_absmax"] is None:
            continue
        st.setdefault(s, [0.0, 0, 0])
        st[s][0] = max(st[s][0], r["fp32_absmax"])
        st[s][1] += r["fp32_exceeds_fp16"]
        st[s][2] += 1
        if r["fp16_nonfinite"]:
            st[s][0] = st[s][0]
    for s in sorted(st, key=lambda k: -st[k][0]):
        mx, no, tot = st[s]
        print(f"    {s:<22s} FP32|max|={mx:>12.5g}  ({mx / FP16_MAX:>8.3f}x limit)  "
              f"超限张量 {no:>3d}/{tot}")
    if r16:
        print("\n  fp16 侧首次非有限的张量:")
        for r in rows:
            if r["fp16_nonfinite"]:
                print(f"    ord{r['order']:>4d} {r['tensor']}  dtype={r['fp16_dtype']} "
                      f"非有限={r['fp16_nonfinite']}/{r['fp32_nonfinite']} "
                      f"fp16|max|={r['fp16_absmax']}")
                break
    return 0


if __name__ == "__main__":
    sys.exit(main())
