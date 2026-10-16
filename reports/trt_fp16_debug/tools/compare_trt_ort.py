#!/usr/bin/env python3
"""compare_trt_ort.py - TensorRT 逐层 debug 汇总 × ONNX Runtime 逐层真值 对照。

产出 tensor_diff.csv：同一份输入、同一批张量名，TRT 的 min/max/avg 与
ORT 的 fp32 / fp16 真值并列，用于回答"第一个错在哪、错成什么样"。

为什么要 ORT 做真值而不是 TRT 自己跑 fp32：
    TRT 的 fp32 引擎与 fp16 引擎的**算子融合方式不同**，同名张量未必一一对应；
    而 ORT 能对**同一张 ONNX 的同一张量**给出 fp32 与 fp16 两套数，
    这样"溢出"就只能来自 dtype 本身，而不是融合差异。

统计口径（重要）：
  * TRT debug 汇总的 min/max 带异常值过滤，且当样本全被过滤时保留哨兵值
    ±3.40282e38（= FLT_MAX）。脚本把它识别为"无有效样本"而不是真值。
  * TRT 的 avg 在有 NaN/Inf 时不可用；脚本不把 avg 当判据。
  * ORT 侧一律给非有限计数与有限值域，判据以 ORT 为准。

用法：
    python reports/trt_fp16_debug/tools/compare_trt_ort.py \
        --trt-summary reports/trt_fp16_debug/raw/dbg672_real/tensor_summary.json \
        --onnx h:/trans/limr_print_672.onnx \
        --fp16-onnx reports/trt_precision_profiling/exp_onnx/limr_print_672.fp16_full.onnx \
        --input run_aux/in/engine_672.f32 --size 672 --tag 672 \
        --csv reports/trt_fp16_debug/tensor_diff.csv
"""
import argparse
import csv
import json
import math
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
SENTINEL = 3.40282e38


def module_of(name):
    if name.startswith("/post_processor/"):
        return "post_processor"
    for m in ("encoder", "teacher", "decoder"):
        if name.startswith(f"/model/{m}/") or f"/{m}." in name:
            return m
    if name.startswith("/precision_audit/"):
        return "precision_audit"
    if name.startswith("/model/"):
        return "model_tail"
    if name.startswith("/pre_processor/"):
        return "pre_processor"
    return "other"


def op_of(model):
    m = {}
    for n in model.graph.node:
        for o in n.output:
            m[o] = n.op_type
    return m


def trt_stats(e):
    st = e.get("statistics") or {}
    out = {"min": None, "max": None, "avg": None, "sentinel": False}
    mn, mx, av = st.get("min"), st.get("max"), st.get("avg")
    try:
        mn, mx = float(mn), float(mx)
    except (TypeError, ValueError):
        return out
    if abs(mn) >= SENTINEL * 0.99 and abs(mx) >= SENTINEL * 0.99:
        out["sentinel"] = True          # 全部样本被过滤 == 全非有限
        return out
    out["min"], out["max"] = mn, mx
    try:
        out["avg"] = float(av)
    except (TypeError, ValueError):
        out["avg"] = None
    return out


TRT_DT2ONNX = {"FLOAT": onnx.TensorProto.FLOAT,
               "HALF": onnx.TensorProto.FLOAT16,
               "INT32": onnx.TensorProto.INT32,
               "INT64": onnx.TensorProto.INT64,
               "BOOL": onnx.TensorProto.BOOL,
               "INT8": onnx.TensorProto.INT8,
               "UINT8": onnx.TensorProto.UINT8}


def add_outputs(model, pairs, half_as_float=False):
    """把中间张量加成 graph output，dtype 直接用 TRT 汇总里报的类型。

    **不要在这里插入 Cast**：实测（见 out/dtype_probe.txt）只要在 fp16 张量后面挂一个
    Cast→FLOAT，ORT 就会把上游整个 Conv 改回 fp32 执行，于是 fp16 溢出被掩盖，
    报出 121378 这种 fp16 根本存不下的值。必须让张量保持原 dtype 才能看见饱和与 Inf。
    """
    produced = set()
    for n in model.graph.node:
        produced.update(n.output)
    existing = {o.name for o in model.graph.output}
    added, missing, badty = [], [], []
    for nm, ttype in pairs:
        if nm in existing:
            continue
        if nm not in produced:
            missing.append(nm)
            continue
        t = "FLOAT" if (half_as_float and ttype == "HALF") else ttype
        et = TRT_DT2ONNX.get(t)
        if et is None:
            badty.append((nm, ttype))
            continue
        model.graph.output.append(onnx.helper.make_tensor_value_info(nm, et, None))
        added.append(nm)
    if missing:
        print(f"  [warn] 图中不存在，已跳过 {len(missing)} 个", file=sys.stderr)
    if badty:
        print(f"  [warn] 未知 dtype 跳过 {len(badty)} 个: {badty[:5]}", file=sys.stderr)
    return model, added


def run_ort(onnx_path, pairs, x, tag, half_as_float=False):
    model = onnx.load(onnx_path)
    model, added = add_outputs(model, pairs, half_as_float)
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.log_severity_level = 3
    sess = ort.InferenceSession(model.SerializeToString(), so,
                                providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    outs = sess.run(None, {in_name: x})
    got = {o.name: v for o, v in zip(sess.get_outputs(), outs)}
    print(f"  [{tag}] 请求 {len(pairs)} 个，成功加为输出 {len(added)} 个")
    return got


def q(a):
    """把一个张量压成统计量。

    同时回报 dtype：若 ORT-fp16 侧报出来的 dtype 不是 float16，说明 ORT 内部把该算子
    提升到了 fp32，该行就不能用来判断 fp16 溢出。
    """
    a64 = a.astype(np.float64)
    fin = np.isfinite(a64)
    r = {"n": int(a64.size), "dtype": str(a.dtype), "nonfinite": int((~fin).sum()),
         "absmax": (float(np.abs(a64[fin]).max()) if fin.any() else None),
         "max": (float(a64[fin].max()) if fin.any() else None),
         "min": (float(a64[fin].min()) if fin.any() else None)}
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trt-summary", required=True)
    ap.add_argument("--onnx", required=True, help="FP32 原图（ORT 参考）")
    ap.add_argument("--fp16-onnx", required=True, help="FP16 图（ORT fp16）")
    ap.add_argument("--input", required=True)
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 个（调试用）")
    a = ap.parse_args()

    raw = np.fromfile(a.input, dtype=np.float32)
    x = raw.reshape(1, 3, a.size, a.size)
    ref = onnx.load(a.onnx)
    opmap = op_of(ref)
    produced = set(opmap)

    d = json.load(open(a.trt_summary, encoding="utf-8"))
    tensors = d["tensors"]

    # 只保留"TRT 张量名 == ONNX 张量名"的那些，其余（Reformatted/Myelin 内部名）
    # 无法与 ONNX 对应，单列一份清单但不做数值对照。
    rows, unmatched, seen = [], [], set()
    for i, e in enumerate(tensors):
        nm = e["name"]
        if nm not in produced:
            unmatched.append(nm)
        elif nm in seen:
            continue          # 同一 ONNX 张量在 debug 清单里可能出现多次，只留首次
        else:
            seen.add(nm)
            rows.append((i, e))
    if a.limit:
        rows = rows[:a.limit]
    names = [e["name"] for _, e in rows]
    pairs = [(e["name"], e.get("type", "")) for _, e in rows]
    print(f"TRT 张量 {len(tensors)}，可与 ONNX 对应 {len(rows)}，无法对应 {len(unmatched)}")

    o32 = run_ort(a.onnx, pairs, x, "ORT-fp32", half_as_float=True)
    o16 = run_ort(a.fp16_onnx, pairs, x, "ORT-fp16", half_as_float=False)

    out = []
    for i, e in rows:
        nm = e["name"]
        ts = trt_stats(e)
        s32 = q(o32[nm]) if nm in o32 else {}
        s16 = q(o16[nm]) if nm in o16 else {}
        # TRT 是否非有限：min/max 出现 inf/nan，或统计落入哨兵值
        trt_bad = ts["sentinel"] or (
            ts["max"] is not None and (not math.isfinite(ts["max"]) or
                                       not math.isfinite(ts["min"])))
        rec = {
            "order": i, "tensor": nm, "module": module_of(nm),
            "op_type": opmap.get(nm, ""),
            "shape": "x".join(str(s) for s in (e.get("shape") or [])),
            "trt_dtype": e.get("type", ""),
            "trt_min": ts["min"], "trt_max": ts["max"],
            "trt_all_nonfinite": int(ts["sentinel"]),
            "trt_nonfinite": int(trt_bad),
            "ort32_min": s32.get("min"), "ort32_max": s32.get("max"),
            "ort32_absmax": s32.get("absmax"), "ort32_nonfinite": s32.get("nonfinite"),
            "ort16_dtype": s16.get("dtype"),
            "ort16_min": s16.get("min"), "ort16_max": s16.get("max"),
            "ort16_absmax": s16.get("absmax"), "ort16_nonfinite": s16.get("nonfinite"),
            "fp32_exceeds_fp16_max": int((s32.get("absmax") or 0) > FP16_MAX),
            "fp32_over_fp16_ratio": (round((s32.get("absmax") or 0) / FP16_MAX, 4)
                                     if s32.get("absmax") else None),
            "trt_vs_ort32_max_ratio": (
                round(ts["max"] / s32["max"], 4)
                if (ts["max"] is not None and s32.get("max") not in (None, 0)
                    and math.isfinite(ts["max"])) else None),
        }
        out.append(rec)

    os.makedirs(os.path.dirname(os.path.abspath(a.csv)), exist_ok=True)
    with open(a.csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    print(f"-> {a.csv} （{len(out)} 行）")

    # ---- 结论性摘要 ----
    def first(pred, label):
        for r in out:
            if pred(r):
                print(f"  第一个{label}: order={r['order']} {r['tensor']}")
                print(f"      module={r['module']} op={r['op_type']} shape={r['shape']}")
                print(f"      TRT  min={r['trt_min']} max={r['trt_max']}  "
                      f"全非有限={r['trt_all_nonfinite']}")
                print(f"      ORT32 absmax={r['ort32_absmax']} "
                      f"非有限={r['ort32_nonfinite']}")
                print(f"      ORT16 absmax={r['ort16_absmax']} "
                      f"非有限={r['ort16_nonfinite']}")
                return r
        print(f"  没有{label}")
        return None

    print("\n===== 结论摘要 =====")
    first(lambda r: r["ort32_nonfinite"] and r["ort32_nonfinite"] > 0,
          "ORT-fp32 就非有限的张量（FP32 本身就炸）")
    first(lambda r: r["fp32_exceeds_fp16_max"], "超出 fp16 量程的 FP32 张量")
    first(lambda r: r["trt_nonfinite"], "TRT 非有限张量")
    first(lambda r: (r["ort16_nonfinite"] or 0) > 0, "ORT-fp16 非有限张量")
    over = [r for r in out if r["fp32_exceeds_fp16_max"]]
    print(f"\n  FP32 |max| 超过 65504 的张量共 {len(over)} 个，按模块统计：")
    mod = {}
    for r in over:
        mod[r["module"]] = mod.get(r["module"], 0) + 1
    print(f"    {mod}")
    print(f"  这些张量的 order 范围: "
          f"{min(r['order'] for r in over)} .. {max(r['order'] for r in over)}")
    with open(os.path.join(os.path.dirname(a.csv), f"unmatched_trt_tensors_{a.tag}.txt"),
              "w", encoding="utf-8") as f:
        f.write("\n".join(unmatched))
    return 0


if __name__ == "__main__":
    sys.exit(main())
