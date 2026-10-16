#!/usr/bin/env python3
"""audit_conversion.py - 阶段 B：FP16 ONNX 转换正确性审计。

回答的问题：
    1. 转换到底做了什么？节点结构变了没有？只是 dtype 变了，还是被"改数"了？
    2. 有没有非零被改成 0、有限被改成 Inf、常量被钳制（min_positive_val /
       max_finite_val）、LayerNorm eps 掉进次正规区间被冲成 0？
    3. Cast 插在哪里？`If` 子图内部转换了吗？
    4. 转换结果可加载吗（onnx.checker + shape inference）？

做法：
    用**与生成 fp16_full 完全相同的参数**重跑一次转换（run_prec/make_fp16_onnx.py
    的 convert()），先比对 SHA256 证明"审计的就是现场那份产物"，再逐项对比 fp32/fp16
    两张图。所有"异常常量"都按值列出来，不写"若干处"这种含糊话。

用法：
    python reports/trt_fp16_debug/tools/audit_conversion.py --tag 672
"""
import argparse
import collections
import hashlib
import io
import json
import os
import sys
import warnings

import numpy as np
import onnx

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding=_s.encoding or "utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(ROOT, "reports", "trt_fp16_debug", "out")
sys.path.insert(0, os.path.join(ROOT, "run_prec"))
import make_fp16_onnx as mf                                        # noqa: E402

MODELS = {"672": r"h:\trans\limr_print_672.onnx",
          "1120": r"h:\trans\limr_aebad_1120.onnx"}
FP16FULL = {"672": os.path.join(ROOT, "reports", "trt_precision_profiling",
                                "exp_onnx", "limr_print_672.fp16_full.onnx"),
            "1120": os.path.join(ROOT, "reports", "trt_precision_profiling",
                                 "exp_onnx", "limr_aebad_1120.fp16_full.onnx")}
FP16_MAX = 65504.0
MIN_POS = 6e-8
# 库写进 fp16 张量的实际值：np.float16(6e-8) == 5.960464477539063e-08
MP16 = float(np.float16(MIN_POS))


def sha(b):
    return hashlib.sha256(b).hexdigest()


def init_map(model):
    return {i.name: i for i in model.graph.initializer}


def np_of(t):
    dt = onnx.helper.tensor_dtype_to_np_dtype(t.data_type)
    return onnx.numpy_helper.to_array(t).astype(dt)


def const_map(model):
    """Constant 节点的张量属性：name -> ndarray（只看浮点）。"""
    d = {}
    for n in model.graph.node:
        if n.op_type != "Constant":
            continue
        for a in n.attribute:
            if a.name == "value" and a.t.data_type in (
                    onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16):
                d[n.output[0]] = onnx.numpy_helper.to_array(a.t)
    return d


def audit_constants(f32, f16):
    """Constant 节点里的张量也要比。

    只查 initializer 会漏掉最要命的一类：本模型的异常图高斯核、LayerNorm eps、
    余弦链的 Max 下限都是 **Constant 节点**而不是 initializer。实测高斯核最小
    抽头 1.1e-9 就被 min_positive_val 替换成了 6e-8（不是舍入，是改数）。
    """
    a, b = const_map(f32), const_map(f16)
    rows, clamped, to_zero, to_inf = [], [], [], []
    for nm in sorted(set(a) & set(b)):
        x = a[nm].astype(np.float64)
        y = b[nm].astype(np.float64)
        if x.shape != y.shape:
            rows.append({"name": nm, "issue": f"形状变了 {x.shape}->{y.shape}"})
            continue
        exact = np.array_equal(x.astype(np.float16).astype(np.float64)
                               if x.dtype == np.float32 else x, y)
        z = (x != 0) & (y == 0)
        inf = np.isfinite(x) & ~np.isfinite(y)
        cl = (((np.abs(y) == MP16) & (np.abs(x) < MIN_POS) & (x != 0))
              | ((np.abs(y) == FP16_MAX) & (np.abs(x) > FP16_MAX)))
        if z.any():
            to_zero.append({"name": nm, "n": int(z.sum()),
                            "worst_fp32": float(x[z][np.argmax(np.abs(x[z]))])})
        if inf.any():
            to_inf.append({"name": nm, "n": int(inf.sum()),
                           "max_fp32": float(np.abs(x[inf]).max())})
        if cl.any():
            idx = int(np.argmax(np.abs(x[cl])))
            xs = np.abs(x[cl])
            clamped.append({"name": nm, "n": int(cl.sum()),
                            "example_fp32": float(x[cl][idx]),
                            "became": float(y[cl][idx]),
                            "min_abs_fp32": float(xs.min()),
                            "max_abs_fp32": float(xs.max()),
                            "max_factor": float(abs(y[cl][idx] / x[cl][idx]))
                            if x[cl][idx] != 0 else None})
        nz = (x != 0)
        rows.append({
            "name": nm, "size": int(x.size),
            "exact_fp16_roundtrip": bool(exact),
            "min_abs_nonzero_fp32": (float(np.abs(x[nz]).min()) if nz.any() else None),
            "min_abs_nonzero_fp16": (float(np.abs(y[y != 0]).min())
                                     if (y != 0).any() else None),
            "max_abs_fp32": float(np.abs(x).max()) if x.size else None,
            "n_subnormal_fp16": int(((np.abs(y) > 0) & (np.abs(y) < 6.104e-5)).sum()),
            "changed_elems": int((x != y).sum()),
        })
    return {"n_common": len(set(a) & set(b)),
            "only_fp32": sorted(set(a) - set(b)),
            "only_fp16": sorted(set(b) - set(a)),
            "clamped": clamped, "nonzero_to_zero": to_zero,
            "finite_to_inf": to_inf, "rows": rows}


def subgraph_nodes(graph):
    """递归收集所有子图（If/Loop）里的节点。"""
    out = []
    for n in graph.node:
        for a in n.attribute:
            if a.type == onnx.AttributeProto.GRAPH:
                out.append((n, a.g))
                out += [(x, g) for x, g in subgraph_nodes(a.g)]
    return out


def audit_weights(f32, f16, tag):
    """逐初始化器比对 fp32/fp16，给出"异常常量"清单。"""
    a, b = init_map(f32), init_map(f16)
    only32 = sorted(set(a) - set(b))
    only16 = sorted(set(b) - set(a))
    rows, clamped, to_zero, to_inf, nonexact = [], [], [], [], 0
    n_elems = 0
    for nm in sorted(set(a) & set(b)):
        if a[nm].data_type != onnx.TensorProto.FLOAT:
            continue
        if b[nm].data_type != onnx.TensorProto.FLOAT16:
            continue
        x = np_of(a[nm]).astype(np.float64)
        y = np_of(b[nm]).astype(np.float64)
        if x.shape != y.shape:
            rows.append({"name": nm, "issue": f"形状变了 {x.shape}->{y.shape}"})
            continue
        n_elems += x.size
        fin_x = np.isfinite(x)
        z = (x != 0) & (y == 0)
        inf = fin_x & ~np.isfinite(y)
        # 钳制判据：库把越界值**替换**成 ±min_positive_val / ±max_finite_val。
        # 注意比较对象必须是 fp16 里实际存下的那个值：库写进去的 6e-8 经
        # astype(float16) 之后是 5.960464477539063e-08，拿 6e-8 做 == 永远不成立
        # （实测这会让"被钳制的权重"漏报成 0 处）。
        cl = (np.abs(y) == MP16) & (np.abs(x) < MIN_POS) & (x != 0)
        cl |= (np.abs(y) == FP16_MAX) & (np.abs(x) > FP16_MAX)
        if z.any():
            to_zero.append({"name": nm, "n": int(z.sum()),
                            "worst_fp32": float(x[z][np.argmax(np.abs(x[z]))])})
        if inf.any():
            to_inf.append({"name": nm, "n": int(inf.sum()),
                           "max_fp32": float(np.abs(x[inf]).max())})
        if cl.any():
            idx = np.argmax(np.abs(x[cl]))
            clamped.append({"name": nm, "n": int(cl.sum()),
                            "example_fp32": float(x[cl][idx]),
                            "became": float(y[cl][idx])})
        # 往返误差（排除次正规区间，见 run_prec/make_fp16_onnx.py 的判据）
        sub = (np.abs(x) > 0) & (np.abs(x) < 6.104e-5)      # fp16 正规数下界
        ok = fin_x & ~sub
        if ok.any():
            d = np.abs(y[ok] - x[ok])
            rel = d / np.maximum(np.abs(x[ok]), 1e-30)
            nonexact += int((d > 0).sum())
            rows.append({"name": nm, "n": int(ok.sum()),
                         "max_abs": float(d.max()),
                         "max_rel": float(rel.max()),
                         "n_subnormal_region": int(sub.sum())})
    return {"init_only_fp32": only32, "init_only_fp16": only16,
            "n_init": len(set(a) & set(b)), "n_elems_checked": n_elems,
            "clamped": clamped, "nonzero_to_zero": to_zero,
            "finite_to_inf": to_inf, "nonexact_elems": nonexact,
            "per_init": rows}


def audit_structure(f32, f16):
    def hist(m):
        return collections.Counter(n.op_type for n in m.graph.node)
    h32, h16 = hist(f32), hist(f16)
    ops = sorted(set(h32) | set(h16))
    delta = [{"op": o, "fp32": h32.get(o, 0), "fp16": h16.get(o, 0),
              "delta": h16.get(o, 0) - h32.get(o, 0)}
             for o in ops if h16.get(o, 0) != h32.get(o, 0)]

    def outs(m):
        s = set()
        for n in m.graph.node:
            for o in n.output:
                if o:
                    s.add(o)
        return s
    o32, o16 = outs(f32), outs(f16)
    renamed = sorted(x for x in o16 - o32 if "_cast_" in x)
    sub32 = subgraph_nodes(f32.graph)
    sub16 = subgraph_nodes(f16.graph)
    # If 子图必须逐个看：子图内部是 fp32 而外部是 fp16 时，TensorRT 会直接报
    # "GREATER must have same input types" 这类非法图；只看顶层节点数看不出问题。
    ifdet = []
    for m, tag in ((f32, "fp32"), (f16, "fp16")):
        for n in m.graph.node:
            if n.op_type != "If":
                continue
            br = []
            for a in n.attribute:
                if a.type == onnx.AttributeProto.GRAPH:
                    types = collections.Counter(
                        v.type.tensor_type.elem_type for v in a.g.output)
                    br.append({"branch": a.name,
                               "nodes": len(a.g.node),
                               "casts": sum(1 for x in a.g.node
                                            if x.op_type == "Cast"),
                               "out_elem_types": dict(types)})
            ifdet.append({"side": tag, "if": n.name, "branches": br})
    return {"nodes_fp32": len(f32.graph.node), "nodes_fp16": len(f16.graph.node),
            "op_delta": delta,
            "n_cast_fp32": h32.get("Cast", 0), "n_cast_fp16": h16.get("Cast", 0),
            "renamed_cast_outputs": len(renamed),
            "renamed_examples": renamed[:10],
            "subgraphs": {
                "fp32": sorted(collections.Counter(
                    n.op_type for n, _ in sub32).items()),
                "fp16": sorted(collections.Counter(
                    n.op_type for n, _ in sub16).items()),
            },
            "if_nodes_fp16": sorted(n.name for n in f16.graph.node
                                    if n.op_type == "If"),
            "if_subgraphs": ifdet}


def find_eps_and_scales(model, tag):
    """把 LayerNorm eps、注意力 scale 这类"小常量"找出来——它们在 fp16 里最危险。"""
    found = []
    for n in model.graph.node:
        if n.op_type not in ("Constant", "Add", "Mul", "Div"):
            continue
        for a in n.attribute:
            if a.name != "value" or a.t.data_type not in (
                    onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16):
                continue
            v = onnx.numpy_helper.to_array(a.t).astype(np.float64).ravel()
            if v.size == 0:
                continue
            tiny = (np.abs(v) < 6.104e-5) & (v != 0)       # 次正规 / 会被冲掉
            if tiny.any() or v.size == 1:
                found.append({"node": n.name, "op": n.op_type, "size": int(v.size),
                              "min_abs_nonzero": (float(np.abs(v[v != 0]).min())
                                                  if (v != 0).any() else None),
                              "max_abs": float(np.abs(v).max()),
                              "n_below_normal_min": int(tiny.sum())})
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, choices=sorted(MODELS))
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    tag = a.tag

    print(f"[{tag}] 读入 {MODELS[tag]}")
    m32 = onnx.load(MODELS[tag])
    # 复现 fp16_full 的**完整**流水线：convert() + fix_io_types() + 元数据。
    # 只跑 convert() 是不够的——实测那样图结构与 fp32 完全一样、SHA 也对不上，
    # 因为 fp16_full 的对外契约（fp32 输入 / fp32 输出）是靠 fix_io_types 补的 Cast。
    io_in = list(m32.graph.input)
    io_out = [v for v in m32.graph.output
              if v.type.tensor_type.elem_type == onnx.TensorProto.FLOAT]
    buf = io.StringIO()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        with_stdout = sys.stdout
        sys.stdout = buf
        try:
            conv = mf.convert(m32, op_block_list=[], node_block_list=[])
            io_added = mf.fix_io_types(conv, io_in, io_out)
            conv.producer_name = "limr-precision-audit"
            conv.doc_string = (f"{m32.doc_string} | variant=fp16_full "
                               f"(fp16 experiment, weights preserved)")
        finally:
            sys.stdout = with_stdout
    msgs = [str(x.message) for x in w]
    clamped_warn = [m_ for m_ in msgs if "will be truncated to" in m_]
    print(f"[{tag}] 转换完成：节点 {len(conv.graph.node)}，"
          f"converter 警告 {len(msgs)} 条（其中钳制 {len(clamped_warn)} 条）")

    raw = conv.SerializeToString()
    sha_conv = sha(raw)
    saved = open(FP16FULL[tag], "rb").read()
    sha_saved = sha(saved)
    same = sha_conv == sha_saved
    print(f"[{tag}] SHA256 复现: {'一致' if same else '不一致'}")
    print(f"         重跑 {sha_conv}")
    print(f"         现场 {sha_saved}")
    m16 = onnx.load_from_string(raw)

    ok = {"checker": None, "shape_infer": None}
    try:
        onnx.checker.check_model(m16)
        ok["checker"] = "OK"
    except Exception as e:                                          # noqa: BLE001
        ok["checker"] = f"{type(e).__name__}: {e}"
    try:
        si = onnx.shape_inference.infer_shapes(m16)
        ok["shape_infer"] = f"OK（{len(si.graph.value_info)} 个 value_info）"
    except Exception as e:                                          # noqa: BLE001
        ok["shape_infer"] = f"{type(e).__name__}: {e}"
    print(f"[{tag}] onnx.checker: {ok['checker']}")
    print(f"[{tag}] shape inference: {ok['shape_infer']}")

    w = audit_weights(m32, m16, tag)
    kc = audit_constants(m32, m16)
    s = audit_structure(m32, m16)
    print(f"\n[{tag}] ==== IO 边界 Cast（fix_io_types）====")
    for nm, what in io_added:
        print(f"    {nm}: {what}")
    print(f"\n[{tag}] ==== 结构 ====")
    print(f"  节点数 fp32 {s['nodes_fp32']} -> fp16 {s['nodes_fp16']}")
    print(f"  Cast：fp32 {s['n_cast_fp32']} -> fp16 {s['n_cast_fp16']}"
          f"（新增 {s['n_cast_fp16'] - s['n_cast_fp32']} 个转换点）")
    print(f"  op_type 变化：")
    for d in s["op_delta"]:
        print(f"    {d['op']:16s} {d['fp32']:5d} -> {d['fp16']:5d}  ({d['delta']:+d})")
    print(f"  子图（If/Loop 内部）节点：fp32 {s['subgraphs']['fp32']}")
    print(f"                            fp16 {s['subgraphs']['fp16']}")
    print(f"  If 子图逐个（输出 elem_type：1=float 10=float16）：")
    for d in s["if_subgraphs"]:
        for br in d["branches"]:
            print(f"    [{d['side']}] {d['if']:28s} {br['branch']:24s} "
                  f"节点 {br['nodes']:3d} Cast {br['casts']:2d} "
                  f"输出类型 {br['out_elem_types']}")

    print(f"\n[{tag}] ==== 权重/常量 ====")
    print(f"  比对初始化器 {w['n_init']} 个，元素 {w['n_elems_checked']} 个")
    print(f"  被钳制（min_positive_val / max_finite_val 替换）: {len(w['clamped'])} 处")
    for c in w["clamped"][:20]:
        print(f"    {c['name']}: {c['n']} 个元素，例 {c['example_fp32']:.6e} -> {c['became']:.6e}")
    print(f"  非零 -> 0 : {len(w['nonzero_to_zero'])} 处")
    for c in w["nonzero_to_zero"][:20]:
        print(f"    {c['name']}: {c['n']} 个，最大原值 {c['worst_fp32']:.6e}")
    print(f"  有限 -> Inf: {len(w['finite_to_inf'])} 处")
    for c in w["finite_to_inf"][:20]:
        print(f"    {c['name']}: {c['n']} 个，最大原值 {c['max_fp32']:.6e}")
    worst = sorted(w["per_init"], key=lambda r: r.get("max_rel", 0), reverse=True)[:8]
    print(f"  往返相对误差最大的 8 个初始化器：")
    for r in worst:
        print(f"    {r['name'][:60]:60s} n={r['n']} max_rel={r['max_rel']:.3e} "
              f"max_abs={r['max_abs']:.3e}")
    print(f"  非精确表示元素总数（排除次正规区间）: {w['nonexact_elems']}")

    print(f"\n[{tag}] ==== Constant 节点张量（initializer 以外最容易被改数的一类）====")
    print(f"  两边共有的 Constant {kc['n_common']} 个；只在 fp32 里 {len(kc['only_fp32'])} 个；"
          f"只在 fp16 里 {len(kc['only_fp16'])} 个")
    if kc["only_fp32"]:
        print(f"  [注意] fp32 有、fp16 没有的常量: {kc['only_fp32'][:10]}")
    if kc["only_fp16"]:
        print(f"  [注意] fp16 新增的常量: {kc['only_fp16'][:10]}")
    print(f"  被替换（非舍入）的常量: {len(kc['clamped'])} 处")
    for c in kc["clamped"]:
        print(f"    {c['name']}: {c['n']} 个元素 {c['example_fp32']:.6e} -> "
              f"{c['became']:.6e}（放大 "
              f"{(c['max_factor'] if c['max_factor'] is not None else float('nan')):.1f} 倍）")
    print(f"  非零 -> 0 : {len(kc['nonzero_to_zero'])} 处  "
          f"有限 -> Inf: {len(kc['finite_to_inf'])} 处")
    for c in kc["nonzero_to_zero"]:
        print(f"    [零] {c['name']}: {c['n']} 个，最大原值 {c['worst_fp32']:.6e}")
    for c in kc["finite_to_inf"]:
        print(f"    [Inf] {c['name']}: {c['n']} 个，最大原值 {c['max_fp32']:.6e}")
    changed = [r for r in kc["rows"] if r.get("changed_elems")]
    changed.sort(key=lambda r: r["changed_elems"], reverse=True)
    print(f"  有元素发生变化的常量 {len(changed)} 个，变化最多的 8 个：")
    for r in changed[:8]:
        print(f"    {r['name'][:52]:52s} size={r['size']:5d} 变化={r['changed_elems']:5d} "
              f"min|非零| {r['min_abs_nonzero_fp32']} -> {r['min_abs_nonzero_fp16']}")

    cp = find_eps_and_scales(m16, tag)
    tiny = [c for c in cp if c["n_below_normal_min"] > 0]
    print(f"\n[{tag}] ==== 小常量（LayerNorm eps / 阈值 / scale）====")
    print(f"  标量常量 {sum(1 for c in cp if c['size'] == 1)} 个；"
          f"含 fp16 次正规区间内元素的常量 {len(tiny)} 个")
    for c in sorted(tiny, key=lambda x: x["min_abs_nonzero"] or 9)[:12]:
        print(f"    {c['op']:8s} {c['node'][:52]:52s} size={c['size']:6d} "
              f"最小非零 {c['min_abs_nonzero']:.3e} 最大 {c['max_abs']:.3e} "
              f"次正规 {c['n_below_normal_min']}")

    jp = a.json or os.path.join(OUT, f"conversion_audit_{tag}.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump({"tag": tag, "onnx_fp32": MODELS[tag],
                   "fp16_full": FP16FULL[tag],
                   "sha_reproduced": sha_conv, "sha_saved": sha_saved,
                   "sha_match": same,
                   "convert_warnings": len(msgs),
                   "clamp_warnings": len(clamped_warn),
                   "clamp_warning_examples": clamped_warn[:20],
                   "checker": ok, "structure": s, "weights": w,
                   "io_boundary_casts": io_added,
                   "constants": kc,
                   "constant_scan": cp}, f, ensure_ascii=False, indent=2)
    print(f"\n  -> {jp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
