#!/usr/bin/env python3
"""onnx_audit.py - 对生产 ONNX 做只读审计：Cast 节点、IO 类型、算子构成、可疑大核卷积。

回答两个具体问题：

  Q5「现有 Engine 是否存在大量不必要的 Cast？」
     ONNX 里本来就有的 Cast 节点，和 TensorRT 在优化期自己插入的 Reformat 是两回事。
     这里只统计**图里实际存在的** Cast，并区分「fp32<->fp16 转换」与「形状/索引转换」
     （后者是 Gather/Resize 之类的索引计算，不是精度转换）。

  「/model/Conv 到底是什么？」
     它在 profile 里是全场最大的单层（672 上 8.65%）。从 ONNX 属性读出它的
     kernel 形状、输入输出通道，判断它是什么算子。

用法：
    python run_prec/onnx_audit.py
"""
import collections
import os
import sys

import onnx
from onnx import TensorProto, numpy_helper

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "reports", "trt_precision_profiling")

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding=_s.encoding or "utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

MODELS = {
    "672": r"h:\trans\limr_print_672.onnx",
    "1120": r"h:\trans\limr_aebad_1120.onnx",
}


def tensor_dtype_counts(model):
    c = collections.Counter()
    for init in model.graph.initializer:
        c[TensorProto.DataType.Name(init.data_type)] += 1
    return c


def io_types(model):
    def t(v):
        return TensorProto.DataType.Name(v.type.tensor_type.elem_type)
    return [(i.name, t(i)) for i in model.graph.input], [(o.name, t(o)) for o in model.graph.output]


def cast_analysis(model):
    """统计 Cast 节点的 from/to 组合，并把精度转换与索引转换分开。"""
    combos = collections.Counter()
    precision_casts, index_casts = [], []
    fp = {TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.DOUBLE, TensorProto.BFLOAT16}
    for node in model.graph.node:
        if node.op_type != "Cast":
            continue
        to = TensorProto.DataType.Name(
            next((a.i for a in node.attribute if a.name == "to"), 0))
        src = "unknown"
        for vi in list(model.graph.value_info) + list(model.graph.input):
            if vi.name == node.input[0]:
                src = TensorProto.DataType.Name(vi.type.tensor_type.elem_type)
                break
        combos[(src, to)] += 1
        entry = (node.name or "(未命名)", src, to)
        if "FLOAT" in to or "FLOAT" in src:
            precision_casts.append(entry)
        else:
            index_casts.append(entry)
    return combos, precision_casts, index_casts


def find_big_convs(model):
    """找出所有 Conv，按「单通道大核」这类低算术强度的可疑形态排序。"""
    inits = {i.name: i for i in model.graph.initializer}
    out = []
    for node in model.graph.node:
        if node.op_type not in ("Conv", "ConvTranspose"):
            continue
        if len(node.input) < 2 or node.input[1] not in inits:
            continue
        w = numpy_helper.to_array(inits[node.input[1]])
        kernels = [int(x) for x in
                   next((a.ints for a in node.attribute if a.name == "kernel_shape"), [])]
        if not kernels:
            kernels = list(w.shape[2:])
        out_c = w.shape[0]
        in_c_per_group = w.shape[1]
        groups = next((a.i for a in node.attribute if a.name == "group"), 1)
        flops = (int(w.size) * 2)
        out.append({
            "name": node.name or "(未命名)",
            "op": node.op_type,
            "kernel": "x".join(str(k) for k in kernels),
            "in_ch_per_group": in_c_per_group,
            "out_ch": out_c,
            "groups": groups,
            "weights": int(w.size),
            "macs_per_output": int(w.size) // max(out_c, 1),
        })
    out.sort(key=lambda r: -r["weights"])
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    for res, path in MODELS.items():
        if not os.path.exists(path):
            print(f"跳过 {res}: 找不到 {path}", file=sys.stderr)
            continue
        print(f"\n{'='*78}\n{res}: {path}  ({os.path.getsize(path)/1048576:.1f} MB)\n{'='*78}")
        model = onnx.load(path)

        ins, outs = io_types(model)
        print(f"图输入 : {ins}")
        print(f"图输出 : {outs}")
        print(f"初始权重 dtype 分布: {dict(tensor_dtype_counts(model))}")
        print(f"节点总数: {len(model.graph.node)}")

        combos, prec, idx = cast_analysis(model)
        print(f"\n--- Cast 节点（图内实际存在的）: 共 {sum(combos.values())} 个 ---")
        for (a, b), n in combos.most_common():
            print(f"   {n:>4} 个   {a} -> {b}")
        print(f"   其中精度相关（涉及 FLOAT）: {len(prec)} 个，索引/形状相关: {len(idx)} 个")

        ops = collections.Counter(n.op_type for n in model.graph.node)
        print(f"\n--- 算子 Top 15 ---")
        for k, v in ops.most_common(15):
            print(f"   {v:>4}  {k}")

        print(f"\n--- 权重最大的 10 个卷积 ---")
        for c in find_big_convs(model)[:10]:
            print(f"   {c['op']:<14} k={c['kernel']:<6} in/g={c['in_ch_per_group']:<4} "
                  f"out={c['out_ch']:<5} g={c['groups']:<4} w={c['weights']:>9}  {c['name'][:46]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
