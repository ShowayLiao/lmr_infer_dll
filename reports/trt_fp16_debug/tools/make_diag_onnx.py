#!/usr/bin/env python3
"""make_diag_onnx.py - 把中间张量声明成图输出，得到"诊断 ONNX"。

为什么要这么干：
    生产 ONNX / 生产 Engine **不许改**（任务约束），而 TensorRT 的
    markDebug + IDebugListener 需要"构建期"就带调试张量标记，现有
    limr_aux_builder 没有这条路径。任务书明确允许的替代方案是：
    另存一份诊断 ONNX，在合法位置补中间输出。这样得到的引擎能直接
    用 limr_aux_bench --mode dump-tensors 导出**真实 fp16 中间值**。

必须诚实交代的副作用（写进报告，不藏）：
    1. 把一个张量声明成图输出，会**禁止**该边界上的算子融合。
       所以诊断引擎的数值只代表"这一层算出来的值"，它的**耗时不能**
       拿来和优化过的引擎比。
    2. 融合边界变了以后，TRT 对个别层做 fp32 提升的启发式判断也可能变。
       因此诊断引擎的结论要配合"生产 fp16_full 引擎端到端输出"一起看，
       两者一致才敢下结论。
    3. 只加输出，不删不改任何节点，也不动任何 dtype。

用法：
    python reports/trt_fp16_debug/tools/make_diag_onnx.py \
        --onnx reports/trt_precision_profiling/exp_onnx/limr_print_672.fp16_full.onnx \
        --tensors reports/trt_fp16_debug/out/diag_672.txt \
        --out reports/trt_fp16_debug/exp_onnx/limr_print_672.fp16_full.diag.onnx
"""
import argparse
import os
import sys

import onnx

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding=_s.encoding or "utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass


def types_of(model):
    """name -> elem_type"""
    d = {}
    for coll in (model.graph.input, model.graph.output, model.graph.value_info):
        for v in coll:
            d[v.name] = v.type.tensor_type.elem_type
    return d


def resolve_shapes(path, names, tmap, x):
    """用一次 ORT 前向把待导出张量的真实形状问出来。

    为什么必须问：ONNX 的 shape inference 在 Resize / If 这些动态分支上会留下
    unk__xxx 符号维，TensorRT 反序列化后会以"该张量仍是动态形状"直接拒绝。
    ORT 能跑就能给出具体维度，比手工推 shape 可靠。
    """
    import numpy as np
    import onnxruntime as ort

    m = onnx.load(path)
    have = {o.name for o in m.graph.output}
    for nm in names:
        if nm in have:
            continue
        m.graph.output.append(
            onnx.helper.make_tensor_value_info(nm, tmap.get(nm, 1), None))
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.log_severity_level = 3
    s = ort.InferenceSession(m.SerializeToString(), so,
                             providers=["CPUExecutionProvider"])
    outs = [o.name for o in s.get_outputs()]
    vals = s.run(outs, {s.get_inputs()[0].name: x})
    return {n: list(np.asarray(v).shape) for n, v in zip(outs, vals)}


def dims_of(model):
    """name -> [int|str|None]；图输出必须带 shape，否则 checker 直接报
    "Field 'shape' of 'type' is required but missing"。
    """
    d = {}
    for coll in (model.graph.input, model.graph.output, model.graph.value_info):
        for v in coll:
            tt = v.type.tensor_type
            if not tt.HasField("shape"):
                continue
            out = []
            for dd in tt.shape.dim:
                out.append(dd.dim_value if dd.HasField("dim_value")
                           else (dd.dim_param or None))
            d[v.name] = out
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--tensors", required=True, help="每行一个张量名，# 开头为注释")
    ap.add_argument("--out", required=True)
    ap.add_argument("--input", default=None,
                    help="原始 float32 NCHW 输入；给了就用 ORT 把形状问实")
    ap.add_argument("--size", type=int, default=0)
    a = ap.parse_args()

    if os.path.abspath(a.out) == os.path.abspath(a.onnx):
        raise SystemExit("拒绝原地覆盖：--out 不能等于 --onnx")

    names = []
    with open(a.tensors, encoding="utf-8") as f:
        for line in f:
            line = line.split("#")[0].strip()
            if line:
                names.append(line.split()[0])
    if not names:
        raise SystemExit("没有指定张量")

    model = onnx.load(a.onnx)
    tmap, dmap = types_of(model), dims_of(model)
    miss = [n for n in names if n not in tmap or n not in dmap]
    if miss:
        # 原始 fp32 图没有 value_info，靠 shape inference 补类型与形状
        print(f"  [info] {len(miss)} 个张量在图中未声明类型/形状，尝试 shape inference")
        try:
            model = onnx.shape_inference.infer_shapes(model)
        except Exception as e:                                      # noqa: BLE001
            print(f"  [warn] shape inference 失败: {e}", file=sys.stderr)
        tmap, dmap = types_of(model), dims_of(model)

    producers = {}
    for n in model.graph.node:
        for o in n.output:
            producers[o] = f"{n.op_type} {n.name}"

    # 形状：先看图上声明的，缺的/带符号维的用 ORT 一次前向问实
    need = [n for n in names
            if not dmap.get(n) or any(not isinstance(d, int) for d in dmap[n])]
    if need:
        if not (a.input and a.size):
            raise SystemExit(
                f"{len(need)} 个张量没有具体形状（{need[:3]} ...），"
                f"必须给 --input 与 --size 让 ORT 问一次；否则 TensorRT 会因为"
                f"动态形状拒绝反序列化")
        import numpy as np
        print(f"  [info] {len(need)} 个张量形状未知/含符号维，跑一次 ORT 问实")
        x = np.fromfile(a.input, dtype=np.float32).reshape(1, 3, a.size, a.size)
        probed = resolve_shapes(a.onnx, names, tmap, x)
        for nm in names:
            if nm in probed:
                dmap[nm] = probed[nm]
        print("  [info] 问到的形状:")
        for nm in need:
            print(f"        {nm}  {dmap.get(nm)}")

    have = {o.name for o in model.graph.output}
    added, bad = [], []
    for nm in names:
        if nm not in tmap and nm not in producers:
            bad.append(nm)
            continue
        if nm in have:
            print(f"  [skip] 已是图输出: {nm}")
            continue
        et = tmap.get(nm)
        if et is None:
            bad.append(nm)
            continue
        model.graph.output.append(
            onnx.helper.make_tensor_value_info(nm, et, dmap.get(nm)))
        added.append((nm, et, producers.get(nm, "?"), dmap.get(nm)))
        have.add(nm)

    print(f"\n  新增图输出 {len(added)} 个（elem_type: FLOAT=1, FLOAT16=10）:")
    for nm, et, pr, dm in added:
        print(f"    et={et:<2d} shape={dm}  {nm}")
        print(f"           生产者: {pr}")
    if bad:
        print(f"\n  [warn] 图中找不到、已跳过 {len(bad)} 个: {bad}",
              file=sys.stderr)

    onnx.checker.check_model(model)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    onnx.save(model, a.out)
    sz = os.path.getsize(a.out) / 1024 / 1024
    print(f"\n  onnx.checker: OK")
    print(f"  -> {a.out}  ({sz:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
