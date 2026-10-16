#!/usr/bin/env python3
"""ort_run.py - 用 ONNX Runtime 跑同一份输入，导出并统计任意张量（Phase C/D）。

为什么需要它：
    TensorRT 的 Debug Tensor 转储在本机 trtexec 上没成功（见 raw/dbg672/run.log），
    而且 TRT 有算子融合，中间张量本来就可能不存在。ONNX Runtime 没有这个问题——
    只要把张量加成 graph output，就能拿到**任意**中间值，且不改变任何计算。

用途一（Phase C）：判定 FP16 ONNX 图**本身**是否已经数值失效。
    若 ORT-FP16 也全 NaN → 问题在 ONNX 转换/FP16 算术本身；
    若 ORT-FP16 正常而 TRT-FP16 NaN → 问题在 TensorRT 执行路径。

用途二（Phase D）：把模块边界张量加成输出，二分定位第一个 NaN。

张量统计一律输出：shape/dtype/有限值 min-max/max|.|/NaN 数/Inf 数。
若同时给 --ref-npz，还会算出与参考的 max/mean 绝对误差与相对误差。

用法：
    python reports/trt_fp16_debug/tools/ort_run.py \
        --onnx reports/trt_precision_profiling/exp_onnx/limr_print_672.fp16_full.onnx \
        --input run_aux/in/engine_672.f32 --size 672 \
        --tag fp16_full --npz out/ort_672_fp16_full.npz

    # 追加中间张量（每行一个名字，# 开头为注释）
    python .../ort_run.py ... --extra-outputs out/watch_672.txt
"""
import argparse
import json
import os
import sys
import time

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

NP_DT = {"tensor(float)": np.float32, "tensor(float16)": np.float16,
         "tensor(double)": np.float64, "tensor(int64)": np.int64,
         "tensor(int32)": np.int32, "tensor(bool)": np.bool_,
         "tensor(uint8)": np.uint8, "tensor(int8)": np.int8}


def load_extra(path):
    if not path:
        return []
    names = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                names.append(line.split()[0])
    return names


def add_outputs(model, names):
    """把已存在的中间张量登记为 graph output（不改任何计算）。

    返回 (改后的 model, 实际加上的名字列表)。找不到的名字会被跳过并记录，
    不静默忽略——静默忽略会让人误以为"该张量没出现 NaN"。
    """
    graph = model.graph
    known = set()
    for coll in (graph.input, graph.output, graph.value_info):
        for v in coll:
            known.add(v.name)
    produced = set()
    for n in graph.node:
        produced.update(n.output)
    existing = {o.name for o in graph.output}
    added, missing = [], []
    for nm in names:
        if nm in existing:
            continue
        if nm not in produced:
            missing.append(nm)
            continue
        graph.output.append(onnx.helper.make_tensor_value_info(nm, onnx.TensorProto.UNDEFINED, None))
        added.append(nm)
    # UNDEFINED 类型会让 ORT 拒绝加载；用 shape inference 补上类型
    if added:
        try:
            model = onnx.shape_inference.infer_shapes(model, strict_mode=False,
                                                      data_prop=False)
        except Exception as e:                                       # noqa: BLE001
            print(f"  [warn] shape inference: {e}", file=sys.stderr)
        # 仍为 UNDEFINED 的，用生产者推一个保守类型（float16 图内部多为 f16）
        vt = {}
        for n in model.graph.node:
            for o in n.output:
                vt[o] = n.op_type
        for v in model.graph.output:
            if v.type.tensor_type.elem_type == onnx.TensorProto.UNDEFINED:
                v.type.tensor_type.elem_type = onnx.TensorProto.FLOAT16
        if missing:
            print(f"  [warn] 这些名字在图中不存在，已跳过: {missing[:20]}",
                  file=sys.stderr)
    return model, added, missing


def stats(arr, ref=None):
    a = arr.astype(np.float64) if arr.dtype != np.bool_ else arr.astype(np.float64)
    fin = np.isfinite(a)
    d = {"dtype": str(arr.dtype), "shape": list(arr.shape), "n": int(a.size),
         "nan": int(np.isnan(a).sum()), "inf": int(np.isinf(a).sum()),
         "nonfinite": int((~fin).sum())}
    if fin.any():
        v = a[fin]
        d.update(min=float(v.min()), max=float(v.max()),
                 absmax=float(np.abs(v).max()), mean=float(v.mean()),
                 std=float(v.std()))
    else:
        d.update(min=None, max=None, absmax=None, mean=None, std=None)
    if ref is not None and ref.shape == arr.shape:
        r = ref.astype(np.float64)
        both = np.isfinite(a) & np.isfinite(r)
        if both.any():
            err = np.abs(a[both] - r[both])
            scale = np.maximum(np.abs(r[both]), 1e-6)
            d["max_abs_err"] = float(err.max())
            d["mean_abs_err"] = float(err.mean())
            d["max_rel_err"] = float((err / scale).max())
            d["ref_nonfinite"] = int((~np.isfinite(r)).sum())
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--extra-outputs", default=None)
    ap.add_argument("--npz", default=None, help="把全部输出存成 npz")
    ap.add_argument("--ref-npz", default=None, help="与参考 npz 逐张量比对")
    ap.add_argument("--tmp-onnx", default=None, help="改过的图存哪（默认不落盘）")
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    raw = np.fromfile(a.input, dtype=np.float32)
    expect = 1 * 3 * a.size * a.size
    if raw.size != expect:
        raise SystemExit(f"输入大小不符: {raw.size} != {expect}")
    x = raw.reshape(1, 3, a.size, a.size)

    extra = load_extra(a.extra_outputs)
    model = onnx.load(a.onnx)
    in_name = model.graph.input[0].name
    added = []
    if extra:
        model, added, _ = add_outputs(model, extra)
        print(f"  追加输出 {len(added)} 个")
    if a.tmp_onnx:
        onnx.save(model, a.tmp_onnx)

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.log_severity_level = 3
    t0 = time.time()
    sess = ort.InferenceSession(model.SerializeToString(), so,
                                providers=["CPUExecutionProvider"])
    print(f"  会话建立 {time.time() - t0:.1f}s  输出 {[o.name for o in sess.get_outputs()]}")
    t0 = time.time()
    outs = sess.run(None, {in_name: x})
    dt = time.time() - t0
    names = [o.name for o in sess.get_outputs()]
    print(f"  推理 {dt:.1f}s ({a.tag})")

    ref = np.load(a.ref_npz) if a.ref_npz and os.path.exists(a.ref_npz) else None
    res = {}
    print(f"\n  {'张量':<64s} {'dtype':<8s} {'shape':<18s} {'非有限':>8s} "
          f"{'min':>12s} {'max':>12s} {'max|.|':>12s} {'maxerr':>10s}")
    for nm, val in zip(names, outs):
        r = ref[nm] if (ref is not None and nm in ref.files) else None
        d = stats(val, r)
        res[nm] = d
        shp = "x".join(str(s) for s in d["shape"])
        short = nm if len(nm) <= 62 else "…" + nm[-61:]
        print(f"  {short:<64s} {d['dtype']:<8s} {shp:<18s} {d['nonfinite']:>8d} "
              f"{(d['min'] if d['min'] is not None else float('nan')):>12.4g} "
              f"{(d['max'] if d['max'] is not None else float('nan')):>12.4g} "
              f"{(d['absmax'] if d['absmax'] is not None else float('nan')):>12.4g} "
              f"{d.get('max_abs_err', float('nan')):>10.3g}")

    if a.npz:
        os.makedirs(os.path.dirname(os.path.abspath(a.npz)), exist_ok=True)
        np.savez_compressed(a.npz, **{nm: v for nm, v in zip(names, outs)})
        print(f"  -> {a.npz}")

    jp = a.json_out or os.path.join(OUT, f"ort_{a.tag}.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump({"tag": a.tag, "onnx": a.onnx, "size": a.size,
                   "input": a.input, "seconds": dt, "tensors": res},
                  f, ensure_ascii=False, indent=2)
    print(f"  -> {jp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
