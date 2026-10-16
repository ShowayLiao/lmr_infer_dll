#!/usr/bin/env python3
"""graph_audit.py - FP32 与 FP16 ONNX 的**结构**对照审计（Phase B）。

只做只读分析，不写任何 ONNX。回答三个问题：

1. fp16_full 相对原始 FP32 到底改了什么（节点增删、Cast 落点、dtype 流向）？
2. 图的模块边界在哪（teacher / student(encoder) / decoder / post_processor）？
   这些边界张量的名字，是后面做逐层数值对照的抓手。
3. 有没有"看起来就不该在 FP16 里跑"的子图（大 reduction、Sqrt/Div、
   If 子图、阈值比较）？

用法：
    python reports/trt_fp16_debug/tools/graph_audit.py            # 全部分辨率
    python reports/trt_fp16_debug/tools/graph_audit.py --res 672
"""
import argparse
import collections
import json
import os
import re
import sys

import onnx

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding=_s.encoding or "utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))     # lmr_infer_dll
REPORT = os.path.join(ROOT, "reports", "trt_precision_profiling")
OUT = os.path.join(ROOT, "reports", "trt_fp16_debug", "out")

MODELS = {"672": r"h:\trans\limr_print_672.onnx",
          "1120": r"h:\trans\limr_aebad_1120.onnx"}
DT = {v: k for k, v in onnx.TensorProto.DataType.items()}


def dtype_name(t):
    return DT.get(t, f"?{t}")


def walk_nodes(graph, prefix=""):
    """展开顶层图 + 所有子图属性（If/Loop/Scan 的 body）。"""
    for n in graph.node:
        yield prefix, n
        for a in n.attribute:
            if a.type == onnx.AttributeProto.GRAPH:
                yield from walk_nodes(a.g, prefix + f"/{n.name}[{a.name}]")
            elif a.type == onnx.AttributeProto.GRAPHS:
                for i, g in enumerate(a.graphs):
                    yield from walk_nodes(g, prefix + f"/{n.name}[{a.name}#{i}]")


def module_of(name):
    if not name:
        return "(无节点名)"
    if name.startswith("/post_processor/"):
        return "post_processor"
    for m in ("encoder", "teacher", "decoder"):
        if name.startswith(f"/model/{m}/") or f"/{m}." in name:
            return m
    if name.startswith("/precision_audit/"):
        return "precision_audit(边界Cast)"
    if name.startswith("/model/"):
        return "model(顶层/后处理段)"
    return "其他:" + name.split("/")[1] if "/" in name else "其他"


def const_map(graph):
    c = {}
    for n in graph.node:
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value":
                    c[n.output[0]] = a.t
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=None)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    summary = {}
    for res, path in MODELS.items():
        if a.res and a.res != res:
            continue
        if not os.path.exists(path):
            print(f"跳过 {res}: 缺 {path}", file=sys.stderr)
            continue
        print(f"\n================ {res} ================")
        fp32 = onnx.load(path)
        fp16_path = os.path.join(REPORT, "exp_onnx",
                                 f"{os.path.splitext(os.path.basename(path))[0]}.fp16_full.onnx")
        fp16 = onnx.load(fp16_path) if os.path.exists(fp16_path) else None

        rec = {"res": res, "fp32": path, "fp16": fp16_path}

        # --- 1. 图输入/输出 ---
        def io(g):
            return ([f"{v.name}:{dtype_name(v.type.tensor_type.elem_type)}"
                     f"{[d.dim_value for d in v.type.tensor_type.shape.dim]}"
                     for v in g.input],
                    [f"{v.name}:{dtype_name(v.type.tensor_type.elem_type)}"
                     f"{[d.dim_value for d in v.type.tensor_type.shape.dim]}"
                     for v in g.output])
        ri, ro = io(fp32.graph)
        print(f"  FP32 输入 {ri}")
        print(f"  FP32 输出 {ro}")
        if fp16:
            fi, fo = io(fp16.graph)
            print(f"  FP16 输入 {fi}")
            print(f"  FP16 输出 {fo}")
            rec["fp32_io"] = {"in": ri, "out": ro}
            rec["fp16_io"] = {"in": fi, "out": fo}

        # --- 2. 节点统计（含子图）---
        def stats(model, tag):
            ops = collections.Counter()
            mods = collections.Counter()
            casts = []
            for prefix, n in walk_nodes(model.graph):
                ops[n.op_type] += 1
                mods[module_of(n.name)] += 1
                if n.op_type == "Cast":
                    to = next((int(at.i) for at in n.attribute if at.name == "to"), None)
                    casts.append((prefix + "/" + n.name, dtype_name(to) if to else "?"))
                if n.op_type in ("If", "Loop", "Scan"):
                    for at in n.attribute:
                        if at.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS):
                            subs = ([at.g] if at.type == onnx.AttributeProto.GRAPH
                                    else list(at.graphs))
                            for g in subs:
                                so = collections.Counter(x.op_type for x in g.node)
                                print(f"    [子图] {n.name}.{at.name}: {dict(so)}")
            print(f"  [{tag}] 节点总数 {sum(ops.values())}  模块分布 {dict(mods)}")
            print(f"  [{tag}] 算子 top20: {ops.most_common(20)}")
            print(f"  [{tag}] Cast {len(casts)} 个")
            return ops, mods, casts

        o32, m32, c32 = stats(fp32, "FP32")
        rec["fp32_ops"] = dict(o32)
        rec["fp32_modules"] = dict(m32)
        if fp16:
            o16, m16, c16 = stats(fp16, "FP16")
            rec["fp16_ops"] = dict(o16)
            rec["fp16_modules"] = dict(m16)

            # --- 3. 逐节点对照：结构是否一一对应 ---
            n32 = [(p, n.name, n.op_type) for p, n in walk_nodes(fp32.graph)]
            n16 = [(p, n.name, n.op_type) for p, n in walk_nodes(fp16.graph)]
            s32 = collections.Counter(n32)
            s16 = collections.Counter(n16)
            only32 = list((s32 - s16).elements())
            only16 = list((s16 - s32).elements())
            print(f"  仅 FP32 有 {len(only32)} 个: {only32[:12]}")
            print(f"  仅 FP16 有 {len(only16)} 个: {only16[:12]}")
            rec["only_fp32"] = [list(x) for x in only32[:50]]
            rec["only_fp16"] = [list(x) for x in only16[:50]]

            # --- 4. 哪些子图在 FP16 里被"卡"成 FP32（有 Cast 在内部）---
            print("  FP16 新增/边界 Cast 落点:")
            for name, to in c16:
                if "precision_audit" in name:
                    print(f"      {name} -> {to}")

        # --- 5. LayerNorm / 数值敏感子图盘点 ---
        pat = re.compile(r"(norm|softmax|attention|attn|qkv|sqrt|pow|reciprocal)", re.I)
        hits = [(p, n.name, n.op_type) for p, n in walk_nodes(fp32.graph)
                if pat.search(n.name or "")]
        print(f"  名称含 norm/attn/sqrt/pow 的节点 {len(hits)} 个")
        for p, nm, op in hits[:25]:
            print(f"      {op:16s} {nm}")
        rec["sensitive_nodes"] = [list(x) for x in hits]

        # --- 6. 大 reduction 的轴（FP16 精度杀手候选）---
        red = []
        for p, n in walk_nodes(fp32.graph):
            if n.op_type in ("ReduceMean", "ReduceSum", "ReduceMax", "ReduceMin"):
                axes = next((list(at.ints) for at in n.attribute if at.name == "axes"), None)
                kp = next((int(at.i) for at in n.attribute if at.name == "keepdims"), None)
                red.append({"name": p + "/" + n.name, "op": n.op_type,
                            "axes": axes, "keepdims": kp})
        print(f"  Reduce* 节点 {len(red)} 个（前 15）")
        for r in red[:15]:
            print(f"      {r['op']:12s} axes={r['axes']} keepdims={r['keepdims']}  {r['name']}")
        rec["reduces"] = red

        summary[res] = rec
        # 逐模块节点清单，供后面挑选边界张量
        with open(os.path.join(OUT, f"nodes_{res}.txt"), "w", encoding="utf-8") as f:
            for p, n in walk_nodes(fp32.graph):
                f.write(f"{p}\t{module_of(n.name)}\t{n.op_type}\t{n.name}\t"
                        f"{','.join(n.input)}\t{','.join(n.output)}\n")
        print(f"  -> 节点清单 out/nodes_{res}.txt")

    with open(os.path.join(OUT, "graph_audit.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n-> {os.path.join(OUT, 'graph_audit.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
