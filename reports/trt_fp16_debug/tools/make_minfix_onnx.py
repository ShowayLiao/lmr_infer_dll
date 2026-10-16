#!/usr/bin/env python3
"""make_minfix_onnx.py - 定点最小 FP32 保留区（Phase F）。

不修改生产 ONNX、不修改 run_prec/make_fp16_onnx.py（只 import 复用其已被验证过的
convert/fix_io_types/verify_weights），输出写到本轮实验自己的目录。

策略（每一步都要有数值证据，不做先验假设）：

  1. 种子：从 ORT-FP32 全网幅值扫描中取出 |x| > 65504 的张量集合 U。
     这是一份**实测**清单，不是"猜哪个算子危险"。
  2. 闭包：把 U 中每个张量的**生产者**与**所有消费者**都放进 FP32 保留集 P。
     - 生产者在 fp16 里算 -> 它自己就产出 inf，必须回 fp32；
     - 消费者在 fp16 里算 -> 转换器会自动插一条 fp32->fp16 的 Cast，
       把已经大于 65504 的 fp32 值重新变回 inf，所以消费者也必须回 fp32。
  3. 实测校正：生成图后，把图里**实际出现的每一条 fp32->fp16 Cast 的源张量**
     挂成 ORT 输出，跑 ORT-FP16 读出它的真值：
       - 若有 |x| > 65504（或非有限）-> 该 Cast 的消费者进 P，回到第 3 步；
       - 若全部 <= 65504 -> 收敛。
     这一步不看我对转换器行为的假设，只看生成图里真实存在的下采样点。
  4. 终检：watch 集合（所有实测 |fp32| > 20000 的张量）+ 四个模型输出必须全有限。

用法：
    python reports/trt_fp16_debug/tools/make_minfix_onnx.py --tag 672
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
EXP_ONNX = os.path.join(ROOT, "reports", "trt_fp16_debug", "exp_onnx")

# 复用生产脚本里已经跑通过的转换与 IO 修补逻辑（只读 import，不改它）
sys.path.insert(0, os.path.join(ROOT, "run_prec"))
sys.path.insert(0, HERE)
import make_fp16_onnx as mf                                             # noqa: E402
import locate_first_nonfinite as lfn                                    # noqa: E402

FP16_MAX = 65504.0
MODELS = {"672": r"h:\trans\limr_print_672.onnx",
          "1120": r"h:\trans\limr_aebad_1120.onnx"}
INPUTS = {"672": "engine_672.f32", "1120": "engine_1120.f32"}
SIZES = {"672": 672, "1120": 1120}

# 不可能承载"超量程浮点值"的节点：Constant 的输出是张量属性（转换器另有处理路径），
# Shape 输出是 int64。把它们的名字塞进 node_block_list 只会引出非法图。
SKIP_OPS = {"Constant", "Shape"}
# 只读形状、不读数值的算子：它们的输入是不是 inf 完全不影响结果。
VALUE_IGNORING_OPS = {"Shape", "Size"}


def node_maps(graph):
    prod, cons = {}, {}
    for n in graph.node:
        for o in n.output:
            prod[o] = n
        for i in n.input:
            if i:
                cons.setdefault(i, []).append(n)
    return prod, cons


def load_mag(path):
    mag = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            v = r.get("fp32_absmax")
            if v:
                try:
                    mag[r["tensor"]] = float(v)
                except ValueError:
                    pass
    return mag


def seed_promote(U, prod, cons):
    P = set()
    for t in U:
        n = prod.get(t)
        if n is not None and n.op_type not in SKIP_OPS:
            P.add(n.name)
        for c in cons.get(t, []):
            if c.op_type not in SKIP_OPS and c.op_type not in VALUE_IGNORING_OPS:
                P.add(c.name)
    return {p for p in P if p}


def value_dtype_map(model):
    dt = {}
    for coll in (model.graph.input, model.graph.output, model.graph.value_info):
        for v in coll:
            dt[v.name] = v.type.tensor_type.elem_type
    return dt


def _to_dtype(node):
    return next((int(a.i) for a in node.attribute if a.name == "to"), None)


def simplify_roundtrips(model, log=None):
    """删掉转换器在"两个 fp32 保留节点之间"多插的 fp32->fp16->fp32 往返。

    为什么必须做：onnexconverter_common 对每个被 block 的节点都是
    "输入各补一条 fp16->fp32，输出补一条 fp32->fp16"，它自己的
    remove_unnecessary_cast_node 只清掉很窄的一类组合。于是当一条边的**两端都是
    保留节点**时，图上会留下：

        fp32 --Cast--> fp16(溢出成 inf) --Cast--> fp32

    实测就是这么坏的：`/model/encoder/stage2.0/block/red_1x1/Conv_output_0`
    的 fp32 真值是 94495（> 65504），却在这条**多余的**往返里被打成 inf，
    再原样喂给下游 fp32 卷积 —— 这就是 minfix 图上第一个**有害**非有限张量。

    本函数只做等价改写：
      * 目标只读形状（Shape/Size）-> 把它的输入改读 fp32 那一张，删掉下采样 Cast；
      * 目标是 fp16->fp32 的 Cast（即回到保留区）-> 把后者的消费者直接接到 fp32 上，
        下采样 Cast 与那条恒等的上采样 Cast 一起删掉。
    两者都不改变任何数值语义（删往返只会让数值**更准**）。
    """
    g = model.graph
    removed = 0
    out_names = {o.name for o in g.output}

    def rewire(consumers, old, new):
        n = 0
        for u in consumers:
            for i in range(len(u.input)):
                if u.input[i] == old:
                    u.input[i] = new
                    n += 1
        return n

    # 每轮只做一处等价改写，然后重算消费关系。改写方向很容易搞反
    # （上采样 Cast 的消费者 ≠ 上采样 Cast 自己），一轮一改 + 重算最不容易错。
    for _ in range(64):
        dt = value_dtype_map(model)
        cons = {}
        for n in g.node:
            for i in n.input:
                if i:
                    cons.setdefault(i, []).append(n)
        acted = False
        for c16 in list(g.node):
            if c16.op_type != "Cast" or _to_dtype(c16) != onnx.TensorProto.FLOAT16:
                continue
            src, dst = c16.input[0], c16.output[0]
            if dt.get(src) != onnx.TensorProto.FLOAT:   # 源不是 fp32，不是下采样
                continue
            if dst in out_names:
                continue
            users = cons.get(dst, [])
            if not users:
                continue
            shape_users = [u for u in users if u.op_type in VALUE_IGNORING_OPS]
            upcasts = [u for u in users
                       if u.op_type == "Cast" and
                       _to_dtype(u) == onnx.TensorProto.FLOAT]
            others = [u for u in users
                      if u not in shape_users and u not in upcasts]
            if others:
                # 真有算子要读这张 fp16 的值：这是**真**下采样，留给外面的判据
                continue
            # 只喂形状 / 只喂"马上又 Cast 回 fp32"的恒等往返：整条删掉
            rewire(shape_users, dst, src)
            for u in upcasts:
                rewire(cons.get(u.output[0], []), u.output[0], src)
            dead = {c16.name} | {u.name for u in upcasts}
            old_nodes = list(g.node)
            keep = [n for n in g.node if n.name not in dead]
            del g.node[:]
            g.node.extend(keep)
            ok, why = lfn.topo_ok(g)
            if not ok:                      # 等价改写反而弄坏了图：撤销
                del g.node[:]
                g.node.extend(old_nodes)
                if log is not None:
                    log.append({"rejected": why})
                continue
            removed += 1
            acted = True
            break
        if not acted:
            break
    if log is not None:
        log.append({"roundtrips_removed": removed})
    return model


def downcasts(model):
    """图里真实存在的 fp32 -> fp16 Cast。

    转换器（onnxconverter_common.float16.insert_cast16_after_node）的写法是：
    把被 block 的节点输出改名成 `<节点名>_output_cast_<i>`（声明为 FLOAT），
    再补一条 Cast 把它写回原来的张量名（**声明为 FLOAT16**）。

    所以：
      src = `<节点名>_output_cast_<i>`，是被保留区的 fp32 真值，用来判量程；
      dst = 原来的张量名，是图上其它节点实际消费的 fp16 张量。
    判"要不要把消费者也拉回 fp32"必须用 **dst**（张量名）去找消费者——
    用 src.rsplit 得到的是**节点名**，拿它去查消费表会查空，闭包就会原地打转。
    """
    out = []
    for n in model.graph.node:
        if n.op_type != "Cast":
            continue
        to = next((int(a.i) for a in n.attribute if a.name == "to"), None)
        if to != onnx.TensorProto.FLOAT16:
            continue
        src = n.input[0]
        if "_output_cast_" not in src:
            continue
        out.append({"cast": n.name, "src": src, "dst": n.output[0],
                    "producer_node": src.rsplit("_output_cast_", 1)[0]})
    return out


def add_outputs(model, names, dtype_map=None):
    """把已存在的中间张量登记成图输出（不改计算）。返回 (model, 实际加上去的)。

    dtype 必须按**图里声明的类型**给：把一张 fp16 张量声明成 FLOAT，ORT 会直接
    拒绝加载（"Type (tensor(float)) of output arg X does not match expected type
    (tensor(float16))"）；反过来更糟——插一条 Cast 就会把上游算子改回 fp32 跑，
    把 fp16 的溢出与饱和全部掩盖掉。
    """
    have = {o.name for o in model.graph.output}
    produced = set()
    for n in model.graph.node:
        produced.update(n.output)
    dm = dtype_map or {}
    added, missing = [], []
    for nm in names:
        if nm in have:
            continue
        if nm not in produced:
            missing.append(nm)
            continue
        model.graph.output.append(onnx.helper.make_tensor_value_info(
            nm, dm.get(nm, onnx.TensorProto.FLOAT), None))
        added.append(nm)
    return model, added, missing


def run_fp16(model, x, names, tag):
    model, added, missing = add_outputs(model, names, lfn.declared_types(model))
    so = ort.SessionOptions()
    # 关掉图优化：否则 ORT 会自己做常量折叠/算子融合，插进来的 Cast 可能被改写，
    # 那就不是在测"我生成的那张图"了。
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.log_severity_level = 3
    sess = ort.InferenceSession(model.SerializeToString(), so,
                               providers=["CPUExecutionProvider"])
    out = sess.run(None, {sess.get_inputs()[0].name: x})
    return {nm: v for nm, v in zip([o.name for o in sess.get_outputs()], out)}, missing


def q(a):
    a64 = np.asarray(a).astype(np.float64)
    fin = np.isfinite(a64)
    return {"n": int(a64.size), "dtype": str(np.asarray(a).dtype),
            "nonfinite": int((~fin).sum()),
            "absmax": (float(np.abs(a64[fin]).max()) if fin.any() else None)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, choices=sorted(MODELS))
    ap.add_argument("--scan", default=None, help="幅值扫描 CSV（默认 out/magnitude_scan_<tag>.csv）")
    ap.add_argument("--watch-floor", type=float, default=20000.0,
                    help="终检 watch 门限：实测 |fp32| 超过它的张量都要在 fp16 图里保持有限")
    ap.add_argument("--max-iter", type=int, default=12)
    a = ap.parse_args()
    tag = a.tag
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(EXP_ONNX, exist_ok=True)

    scan = a.scan or os.path.join(OUT, f"magnitude_scan_{tag}.csv")
    mag = load_mag(scan)
    print(f"[{tag}] 幅值扫描 {len(mag)} 个张量  <- {scan}")

    base = onnx.load(MODELS[tag])
    prod, cons = node_maps(base.graph)
    U = sorted((t for t, v in mag.items() if v > FP16_MAX), key=lambda t: -mag[t])
    print(f"[{tag}] 种子：实测 |fp32| > 65504 的张量 {len(U)} 个")
    for t in U[:6]:
        print(f"      {mag[t]:>12.5g}  {t}")
    if len(U) > 6:
        print(f"      ...（其余 {len(U) - 6} 个见 out/minfix_{tag}_log.json）")

    watch = sorted((t for t, v in mag.items() if v > a.watch_floor), key=lambda t: -mag[t])
    print(f"[{tag}] watch：实测 |fp32| > {a.watch_floor:.0f} 的张量 {len(watch)} 个")

    P = seed_promote(U, prod, cons)
    x = np.fromfile(os.path.join(ROOT, "run_aux", "in", INPUTS[tag]),
                    dtype=np.float32).reshape(1, 3, SIZES[tag], SIZES[tag])
    io_in = list(base.graph.input)
    io_out = [v for v in base.graph.output
              if v.type.tensor_type.elem_type == onnx.TensorProto.FLOAT]

    trace, model, conv = [], None, None
    for it in range(a.max_iter):
        print(f"\n[{tag}] ---- 迭代 {it}: FP32 保留节点 {len(P)} 个 ----")
        mod = base
        try:
            conv = mf.convert(mod, op_block_list=[], node_block_list=sorted(P))
            simp = []
            simplify_roundtrips(conv, simp)
            added = mf.fix_io_types(conv, io_in, io_out)
            simplify_roundtrips(conv, simp)
        except Exception as e:                                      # noqa: BLE001
            raise SystemExit(f"转换失败: {type(e).__name__}: {e}")
        onnx.save(conv, os.path.join(OUT, f"minfix_{tag}_it{it}.onnx"))
        dc = downcasts(conv)
        ok, why = lfn.topo_ok(conv.graph)
        print(f"      图内 fp32->fp16 下采样点 {len(dc)} 个；"
              f"删掉等价往返 {sum(x.get('roundtrips_removed', 0) for x in simp)} 处；"
              f"拓扑/悬空检查 {'通过' if ok else '** 失败: ' + why + ' **'}")

        # 判据不是"某条边界看着危险"，而是**按拓扑序实测**：
        # 第一个会被读数值的算子消费掉的非有限张量在哪、它的输入是否都有限。
        k0, t0, n0, ins_fin, got2 = lfn.first_harmful(conv, x, chunk=24, tag=tag)
        rec = {"iter": it, "n_promoted": len(P), "promoted": sorted(P),
               "n_downcast": len(dc), "first_harmful": t0,
               "producer_op": (n0.op_type if n0 is not None else None),
               "producer_node": (n0.name if n0 is not None else None),
               "inputs_all_finite": ins_fin,
               "roundtrips_removed": sum(x.get("roundtrips_removed", 0) for x in simp)}
        trace.append(rec)
        if t0 is None:
            print("      全图无任何有害非有限张量 -> 收敛")
            break

        print(f"      ** 第一个有害非有限张量: {t0}")
        print(f"         生产者 {n0.op_type} {n0.name}；输入全有限={ins_fin}")
        if n0.op_type == "Cast":
            # 真正的下采样点：把它的消费者拉回 fp32
            targets = [c for c in cons.get(t0, [])
                       if c.op_type not in SKIP_OPS
                       and c.op_type not in VALUE_IGNORING_OPS]
            print(f"         下采样 Cast -> 消费者回 FP32: "
                  f"{[c.name for c in targets][:4]}")
            for c in targets:
                P.add(c.name)
            if not targets:
                raise SystemExit(f"下采样 Cast 无可用消费者，无法收敛: {t0}")
        elif n0.name not in P:
            # 该节点自己还在 fp16 里算，数值溢出 -> 把它拉回 fp32
            print("         该节点未在 FP32 保留集内 -> 拉回 FP32")
            P.add(n0.name)
        else:
            # 生产者已在 fp32 里却仍非有限：只能来自非有限输入，往上游拉
            up = [prod[i].name for i in n0.input
                  if i in prod and prod[i].op_type not in SKIP_OPS]
            print(f"         生产者已在 FP32 内 -> 上游拉回 FP32: {up[:4]}")
            if not up:
                raise SystemExit(f"无法继续上溯: {t0}")
            P.update(up)
    else:
        raise SystemExit(f"迭代 {a.max_iter} 次未收敛")

    dst = os.path.join(EXP_ONNX, f"{os.path.splitext(os.path.basename(MODELS[tag]))[0]}.fp16_minfix.onnx")
    conv.producer_name = "limr-precision-audit"
    conv.doc_string = (base.doc_string +
                       " | variant=fp16_minfix (定点 FP32 保留区, weights preserved)")
    onnx.save(conv, dst)
    mf.summarize(conv, "fp16_minfix")
    mf.verify_weights(base, conv, "fp16_minfix")
    try:
        onnx.checker.check_model(conv)
        print("      onnx.checker: OK")
    except Exception as e:                                          # noqa: BLE001
        print(f"      onnx.checker 警告: {e}", file=sys.stderr)
    print(f"    -> {dst}  ({os.path.getsize(dst)/1048576:.1f} MB)")

    # ---- 终检：watch 集合 + 四个输出必须全有限 ----
    outs = [o.name for o in conv.graph.output]
    chk = sorted(set(watch) | set(outs))
    got, missing = run_fp16(conv, x, chk, tag)
    rows, nbad = [], 0
    for nm in chk:
        if nm not in got:
            continue
        st = q(got[nm])
        st["tensor"] = nm
        st["fp32_absmax_ref"] = mag.get(nm)
        rows.append(st)
        if st["nonfinite"]:
            nbad += 1
    print(f"\n[{tag}] 终检：{len(rows)} 个张量（watch+输出），非有限 {nbad} 个")
    for r in rows:
        if r["nonfinite"] or (r["tensor"] in outs):
            print(f"      {r['tensor'][:60]:<60s} dtype={r['dtype']:<8s} "
                  f"|max|={r['absmax']} 非有限={r['nonfinite']} "
                  f"(fp32 参考 {r['fp32_absmax_ref']})")
    if nbad:
        print(f"      ** 仍有 {nbad} 个张量非有限，定点解不成立 **", file=sys.stderr)

    log = {"tag": tag, "scan": scan, "exp_onnx": dst,
           "over_limit_fp32_tensors": [{"tensor": t, "absmax": mag[t]} for t in U],
           "watch_floor": a.watch_floor, "watch": watch,
           "iterations": trace, "final_promoted": sorted(P),
           "final_promoted_count": len(P),
           "final_check_nonfinite": nbad,
           "final_check": rows}
    with open(os.path.join(OUT, f"minfix_{tag}_log.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)
    print(f"    -> {os.path.join(OUT, f'minfix_{tag}_log.json')}")
    return 0 if nbad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
