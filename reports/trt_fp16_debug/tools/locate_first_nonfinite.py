#!/usr/bin/env python3
"""locate_first_nonfinite.py - 在**任意一张 ONNX 图**上按拓扑序找第一个非有限张量。

为什么需要它：
    "看下采样边界"只能看到 Cast 那一层，看不到 inf 是**在哪儿被造出来的**。
    一旦某条边界溢出成 inf，inf 会顺着 fp16 干路一路流下去（还会被 LeakyRelu
    等算子留在原地），于是下游每个张量都"非有限"，但那都是继承来的，
    不是源头。判"源头"的唯一可靠办法是按**拓扑序**扫，
    第一个非有限的张量就在源头那一层。

判据（三者都要看，缺一不可）：
    1. 该张量自己非有限；
    2. 它的生产者的**所有输入**都有限  -> inf 是在这个节点里被造出来的（源头）；
       若某个输入也非有限 -> 只是继承，继续往上游看。
    3. 生产者的 op_type 与输入 fp32 参考幅值（从幅值扫描 CSV 取），
       用来区分"溢出到量程外"与"精度问题"。

顺带把 dtype 报出来：dtype 不是 fp16 就说明该张量其实跑在 fp32 保留区里。

用法：
    python reports/trt_fp16_debug/tools/locate_first_nonfinite.py \
        --onnx reports/trt_fp16_debug/out/minfix_672_it3.onnx \
        --size 672 --input run_aux/in/engine_672.f32 --tag minfix672it3 \
        --scan reports/trt_fp16_debug/out/magnitude_scan_672.csv --chunk 24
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
OUT = os.path.join(ROOT, "reports", "trt_fp16_debug", "out")
FP16_MAX = 65504.0
FLOAT_TYPES = {onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16,
               onnx.TensorProto.DOUBLE, onnx.TensorProto.BFLOAT16}

# 只看形状、不读数值的算子：它们上面的 inf/NaN 不会污染任何计算结果。
# 必须把它们排除，否则"第一个非有限张量"会被这些死支路占掉，真正有害的那个
# 就被掩盖了（实测在 minfix 图上第一条非有限张量正是这类死支路）。
VALUE_IGNORING_OPS = {"Shape", "Size"}


def consumers(graph):
    c = {}
    for n in graph.node:
        for i in n.input:
            if i:
                c.setdefault(i, []).append(n)
    return c


def is_harmful(name, cns):
    """该张量的非有限值会不会真的被"读数值"的算子消费掉。"""
    return any(n.op_type not in VALUE_IGNORING_OPS for n in cns.get(name, []))


def declared_types(model):
    d = {}
    for coll in (model.graph.input, model.graph.output, model.graph.value_info):
        for v in coll:
            d[v.name] = v.type.tensor_type.elem_type
    return d


def topo_ok(graph):
    """图是否拓扑有序且无悬空输入。

    只删加 Cast 的等价改写很容易把生产者删掉/把顺序搞乱，ORT 会以
    "input X is not output of any previous node" 之类的错误在最后才炸。
    每次改写前用这个 O(n) 检查把关，比事后猜便宜得多。
    """
    defined = {v.name for v in graph.input} | {i.name for i in graph.initializer}
    for n in graph.node:
        for i in n.input:
            if i and i not in defined:
                return False, f"node {n.name}({n.op_type}) 的输入 {i} 无人生产"
        for o in n.output:
            if o:
                defined.add(o)
    for o in graph.output:
        if o.name not in defined:
            return False, f"图输出 {o.name} 无人生产"
    return True, ""


def first_harmful(model, x, chunk=24, verbose=True, tag=""):
    """按拓扑序找第一个"有害"（会被读数值的算子消费）的非有限张量。

    返回 (k, tensor, producing_node, all_inputs_finite, got) 或 (None,)*5。
    all_inputs_finite=True 表示 inf 是在这个节点里被造出来的（就是源头）。
    """
    seq = topo_float_tensors(model)
    declared = declared_types(model)
    cns = consumers(model.graph)
    for i in range(0, len(seq), chunk):
        part = seq[i:i + chunk]
        pairs = [(t, declared[t]) for _, t, _ in part]
        got, _ = probe(model, x, pairs, tag)
        bad = [(k, t, n) for k, t, n in part if t in got
               and stats(got[t])["nonfinite"] > 0]
        harm = [(k, t, n) for k, t, n in bad if is_harmful(t, cns)]
        if verbose:
            print(f"  [{tag}] 拓扑扫描 {i + len(part)}/{len(seq)} "
                  f"非有限 {len(bad)} 有害 {len(harm)}", flush=True)
        if harm:
            k0, t0, n0 = harm[0]
            ins = [(nm, declared[nm]) for nm in n0.input
                   if nm and nm in declared
                   and declared[nm] in FLOAT_TYPES]
            got2, _ = probe(model, x, ins, tag)
            fin = all(stats(got2[nm])["nonfinite"] == 0 for nm, _ in ins if nm in got2)
            return k0, t0, n0, fin, got2
    return None, None, None, None, None


def topo_float_tensors(model):
    """按节点拓扑序给出浮点中间张量 [(order, tensor, producer_node_index)]。

    直接依赖 model.graph.node 的顺序：ONNX 导出与转换器都保证它是拓扑序
    （转换器结尾还会显式 sort_topology）。这样就不必自己写 Kahn。
    """
    declared = {}
    for coll in (model.graph.input, model.graph.output, model.graph.value_info):
        for v in coll:
            declared[v.name] = v.type.tensor_type.elem_type
    inputs = {i.name for i in model.graph.input}
    inits = {i.name for i in model.graph.initializer}
    seq, seen = [], set()
    for k, n in enumerate(model.graph.node):
        for o in n.output:
            if not o or o in seen or o in inputs or o in inits:
                continue
            seen.add(o)
            et = declared.get(o)
            if et in FLOAT_TYPES:          # 类型没声明出来的一律跳过，不猜
                seq.append((k, o, n))
    return seq


def load_mag(path):
    mag = {}
    if not path or not os.path.exists(path):
        return mag
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            v = r.get("fp32_absmax")
            if v:
                try:
                    mag[r["tensor"]] = float(v)
                except ValueError:
                    pass
    return mag


def mk_session(model):
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.log_severity_level = 3
    return ort.InferenceSession(model.SerializeToString(), so,
                                providers=["CPUExecutionProvider"])


def add_out(model, nm, et):
    model.graph.output.append(onnx.helper.make_tensor_value_info(nm, et, None))


def probe(model, x, pairs, tag):
    """pairs: [(name, elem_type)] -> {name: array}；不插任何 Cast。"""
    m = onnx.load_from_string(model.SerializeToString())
    have = {o.name for o in m.graph.output}
    for nm, et in pairs:
        if nm not in have:
            add_out(m, nm, et)
    s = mk_session(m)
    names = [o.name for o in s.get_outputs()]
    return dict(zip(names, s.run(names, {s.get_inputs()[0].name: x}))), s


def stats(a):
    a64 = np.asarray(a).astype(np.float64)
    fin = np.isfinite(a64)
    return {"dtype": str(np.asarray(a).dtype), "n": int(a64.size),
            "inf": int(np.isinf(a64).sum()), "nan": int(np.isnan(a64).sum()),
            "nonfinite": int((~fin).sum()),
            "absmax_finite": (float(np.abs(a64[fin]).max()) if fin.any() else None),
            "sat_pos": int((a64 == FP16_MAX).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--scan", default=None)
    ap.add_argument("--chunk", type=int, default=24)
    ap.add_argument("--max-tensors", type=int, default=0, help="只扫前 N 个（调试）")
    a = ap.parse_args()

    mag = load_mag(a.scan)
    model = onnx.load(a.onnx)
    seq = topo_float_tensors(model)
    if a.max_tensors:
        seq = seq[:a.max_tensors]
    print(f"[{a.tag}] 图 {a.onnx}")
    print(f"[{a.tag}] 拓扑序浮点中间张量 {len(seq)} 个，chunk={a.chunk}")
    x = np.fromfile(a.input, dtype=np.float32).reshape(1, 3, a.size, a.size)

    declared = {}
    for coll in (model.graph.input, model.graph.output, model.graph.value_info):
        for v in coll:
            declared[v.name] = v.type.tensor_type.elem_type
    cns = consumers(model.graph)

    first, dead = None, []
    for i in range(0, len(seq), a.chunk):
        part = seq[i:i + a.chunk]
        pairs = [(t, declared[t]) for _, t, _ in part]
        got, _ = probe(model, x, pairs, a.tag)
        bad = [(k, t, n) for k, t, n in part if t in got
               and stats(got[t])["nonfinite"] > 0]
        harm = [(k, t, n) for k, t, n in bad if is_harmful(t, cns)]
        dead += [t for _, t, _ in bad if not is_harmful(t, cns)]
        print(f"  [{a.tag}] {i + len(part)}/{len(seq)} 非有限 {len(bad)} "
              f"(其中有害 {len(harm)}，死支路 {len(bad) - len(harm)})", flush=True)
        if harm:
            first = harm
            break
    if not first:
        print(f"\n[{a.tag}] ** 全图无任何有害的非有限张量 **")
        if dead:
            print(f"      存在 {len(dead)} 个只喂给 Shape/Size 的死支路张量: "
                  f"{dead[:6]}")
            jp = os.path.join(OUT, f"first_nonfinite_{a.tag}.json")
            with open(jp, "w", encoding="utf-8") as f:
                json.dump({"tag": a.tag, "onnx": a.onnx,
                           "harmful": None, "dead_branch_nonfinite": dead},
                          f, ensure_ascii=False, indent=2)
            print(f"      -> {jp}")
        return 0

    k0, t0, n0 = first[0]
    print(f"\n[{a.tag}] 拓扑序第一个**有害**非有限张量: node#{k0}  {t0}")
    print(f"      生产者: {n0.op_type}  {n0.name}")
    print(f"      输入: {list(n0.input)}")
    print(f"      读数值的消费者: "
          f"{[c.name for c in cns.get(t0, []) if c.op_type not in VALUE_IGNORING_OPS][:4]}")

    # 把该节点的输入与自己放一起，一次跑出来判"造 inf 还是继承 inf"
    ins = [(nm, declared[nm]) for nm in n0.input
           if nm and nm in declared and declared[nm] in FLOAT_TYPES]
    pairs = ins + [(t0, declared[t0])]
    got, _ = probe(model, x, pairs, a.tag)
    print(f"\n      {'张量':<58s} {'dtype':<8s} {'非有限':>9s} {'inf':>9s} "
          f"{'nan':>8s} {'饱和+':>8s} {'|max|有限':>12s} {'fp32参考':>12s}")
    report = []
    for nm in [p[0] for p in pairs]:
        st = stats(got[nm])
        ref = mag.get(nm)
        report.append({"tensor": nm, "op": "", **st, "fp32_absmax_ref": ref})
        print(f"      {nm[:58]:<58s} {st['dtype']:<8s} {st['nonfinite']:>9d} "
              f"{st['inf']:>9d} {st['nan']:>8d} {st['sat_pos']:>8d} "
              f"{(st['absmax_finite'] if st['absmax_finite'] is not None else float('nan')):>12.5g} "
              f"{(ref if ref is not None else float('nan')):>12.5g}")
    verdict = ("输入全有限 -> inf 就是在这个节点里被造出来的（源头）"
               if all(report[i]["nonfinite"] == 0 for i in range(len(ins)))
               else "有输入已非有限 -> 继承，源头在上游")
    print(f"\n      判定: {verdict}")

    jp = os.path.join(OUT, f"first_nonfinite_{a.tag}.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump({"tag": a.tag, "onnx": a.onnx, "node_index": k0,
                   "first_nonfinite_tensor": t0,
                   "producer_op": n0.op_type, "producer_node": n0.name,
                   "verdict": verdict, "rows": report,
                   "all_bad_in_first_chunk": [t for _, t, _ in first]},
                  f, ensure_ascii=False, indent=2)
    print(f"      -> {jp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
