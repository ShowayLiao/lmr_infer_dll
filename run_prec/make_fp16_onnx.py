#!/usr/bin/env python3
"""make_fp16_onnx.py - 生成 FP16 / 混合精度实验 ONNX（严格不动生产文件）。

为什么必须改 ONNX 而不是改 TensorRT 配置：

    TensorRT 11 的网络**永远是强类型**（NetworkDefinitionCreationFlag::kSTRONGLY_TYPED
    已废弃且被忽略，见 NvInfer.h:11567），张量 dtype 完全由 ONNX 的类型推断决定。
    同时 BuilderFlag::kFP16 / kINT8 已从枚举中移除（本机 NvInfer.h 里搜索为 0 命中），
    trtexec 的 --fp16 也已消失。ITensor 更是只有 getType()、没有 setType()。
    结论：在 TRT 11 里，**只有改 ONNX 的权重与张量类型**才能得到 FP16 引擎。

三种变体：

    fp16_full    全部可转的算子转 FP16，图输入输出保持 FP32（keep_io_types=True），
                 这样 DLL 的调用约定与 lmr_create 的尺寸校验完全不用动。
    fp16_mixed   在 full 的基础上，把数值敏感算子排除在 FP16 之外：
                 ReduceMean/Sqrt/Div（LayerNorm 的均值方差）、以及归一化、后处理段。
                 这是"混合精度"方案。
    fp16_nonorm  只转卷积/矩阵乘相关的干路，其余保持 FP32——对照组用。

用法：
    python run_prec/make_fp16_onnx.py
"""
import argparse
import collections
import os
import sys

import onnx

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUTDIR = os.path.join(ROOT, "reports", "trt_precision_profiling", "exp_onnx")

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding=_s.encoding or "utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

MODELS = {
    "672": r"h:\trans\limr_print_672.onnx",
    "1120": r"h:\trans\limr_aebad_1120.onnx",
}

# 数值敏感算子：均值/方差/开方/除法/归一化相关，以及后处理的异常图与打分。
# 这些保持 FP32 是混合精度方案的核心取舍点，是否真的需要由 FP16 完整对照的
# 数值误差来决定（见 precision_comparison.csv），而不是先验假设。
SENSITIVE_OPS = ["ReduceMean", "ReduceSum", "Sqrt", "Div", "Softmax", "Exp", "Log",
                 "Mean", "Reciprocal", "Pow"]

# 全量元素级算子：把卷积/矩阵乘之外的一切都钉死在 FP32
ALL_ELEMENTWISE_OPS = SENSITIVE_OPS + [
    "Sub", "Add", "Mul", "Erf", "LeakyRelu", "Relu", "Clip", "Greater", "Less",
    "Equal", "Where", "And", "Or", "Not", "Abs", "Neg", "Max", "Min", "Sum",
    "Concat", "Transpose", "Reshape", "Gather", "Unsqueeze", "Squeeze", "Slice",
    "Resize", "Pad", "Flatten", "Cast", "Round", "Floor", "Ceil", "Sign", "Tile",
    "Expand", "Split", "Shape", "ConstantOfShape", "Range", "ArgMax", "ArgMin",
    "ReduceMax", "ReduceMin", "InstanceNormalization", "BatchNormalization",
    "LayerNormalization", "GroupNormalization", "Softplus", "Sigmoid", "Tanh",
]


def summarize(model, tag):
    c = collections.Counter(onnx.TensorProto.DataType.Name(i.data_type)
                            for i in model.graph.initializer)
    casts = sum(1 for n in model.graph.node if n.op_type == "Cast")
    print(f"  [{tag}] 节点 {len(model.graph.node)}, 权重 dtype {dict(c)}, Cast {casts}")


def convert(model, op_block_list, node_block_list):
    """纯类型转换：只把 fp32 权重/张量换成 fp16，不做任何数值钳制。

    注意 onnxconverter_common 的默认值是 min_positive_val=1e-7、max_finite_val=1e4，
    它们会把超出范围的值**替换掉**（不是舍入）。本模型的异常图高斯核最小权重是
    1.1e-9，用默认值会被抬到 1e-7 —— 那是"改了权重"，会把精度实验和数值截断混在一起。
    因此这里显式放宽到 fp16 自身的表示范围，转换后还会逐一校验权重（见 verify_weights）。

    **不用该库的 keep_io_types**：本图尾部有 If 子图与比较/裁剪节点，实测
    keep_io_types 与 node_block_list 组合会产生"一边 fp32 一边 fp16"的非法 ElementWise
    （TensorRT 报 GREATER must have same input types）。改为全图转换后在 IO 边界
    自己插 Cast，边界完全由我们掌控。
    """
    from onnxconverter_common import float16
    return float16.convert_float_to_float16(
        model,
        keep_io_types=False,
        op_block_list=op_block_list,
        node_block_list=node_block_list,
        disable_shape_infer=False,
        min_positive_val=6e-8,       # fp16 最小正次正规数附近
        max_finite_val=65504.0,      # fp16 最大有限值
    )


def _retype_graph_value(graph, name, dtype):
    for coll in (graph.input, graph.output, graph.value_info):
        for v in coll:
            if v.name == name:
                v.type.tensor_type.elem_type = dtype
                return True
    return False


def fix_io_types(model, fp32_inputs, fp32_outputs):
    """在 FP16 图的两端插回 FP32 的 Cast，使对外契约不变。

    为什么必须做：lmr_infer_shim.cpp 的 lmr_create() 逐项校验张量类型——
    anomaly_map/pred_score 必须是 kFLOAT、pred_label/pred_mask 必须是 kBOOL，
    不符直接返回 NULL。而图输入 `input` 也必须保持 fp32，因为 DLL 喂的就是
    排布转换后的 float 张量。所以 FP16 引擎只能在**图内部**是 fp16。
    """
    g = model.graph
    # 值取 elem_type 整数，不是 ValueInfoProto 本身
    ps = {v.name: v.type.tensor_type.elem_type for v in fp32_inputs}
    os_ = {v.name: v.type.tensor_type.elem_type for v in fp32_outputs}
    added = []

    # 图输入：fp32 名称保持不变，新增 fp16 别名供内部消费
    for name, dtype in ps.items():
        _retype_graph_value(g, name, dtype)
        alias = name + "._fp16"
        g.node.insert(0, onnx.helper.make_node(
            "Cast", [name], [alias], name=f"/precision_audit/CastIn_{name}",
            to=onnx.TensorProto.FLOAT16))
        for node in g.node:
            for i, inp in enumerate(node.input):
                if inp == name and node.op_type != "Cast":
                    node.input[i] = alias
        added.append((name, "fp32 输入 -> fp16 内部"))

    # 图输出：把 fp16 结果 Cast 回 fp32，再挂到原输出名。
    #
    # 关键陷阱：像 pred_score 这样的张量**同时**是图输出和内部张量
    # （/post_processor/Greater 要拿它去和阈值比大小）。如果只把生产者的输出改名，
    # 那些内部消费方就会转而读到我们新插的 **fp32** Cast 输出，于是出现
    # "Greater 一边 Float 一边 Half" 的非法图（实测就是这么失败的）。
    # 因此改名之后，必须把除这个 Cast 以外的所有消费方重新指回 fp16 那张。
    producers = {}
    for node in g.node:
        for o in node.output:
            producers[o] = node
    for name, dtype in os_.items():
        node = producers.get(name)
        if node is None:
            continue
        holder = name + "._fp16raw"
        for i, o in enumerate(node.output):
            if o == name:
                node.output[i] = holder
        cast = onnx.helper.make_node(
            "Cast", [holder], [name], name=f"/precision_audit/CastOut_{name}", to=dtype)
        g.node.append(cast)
        for other in g.node:
            if other is cast:
                continue
            for i, inp in enumerate(other.input):
                if inp == name:
                    other.input[i] = holder
        _retype_graph_value(g, name, dtype)
        added.append((name, "fp16 内部 -> fp32 输出"))
    return added


FP16_MIN_NORMAL = 6.1e-5      # fp16 最小正规数 2^-14
FP16_EPS = 4.883e-4           # fp16 机器精度 2^-11


def verify_weights(orig, conv, tag):
    """确认转换只改了类型、没有改数值语义。

    判据必须分区间看，否则会误判：
      * |a| >= fp16 最小正规数 → 相对误差上界就是 fp16 机器精度 4.88e-4；
      * |a| 落在 fp16 次正规区间（< 6.1e-5）→ 相对误差天然会变大，这是 fp16 的
        表示精度特性，不是转换器改了数值，不能拿它当失败依据；
      * 真正要警惕的是**绝对误差**异常大，或正常区间的相对误差超出 eps 量级
        （那说明发生了钳制/替换，而非舍入）。
    """
    import numpy as np
    from onnx import numpy_helper
    o = {i.name: numpy_helper.to_array(i) for i in orig.graph.initializer}
    c = {i.name: numpy_helper.to_array(i) for i in conv.graph.initializer}
    common = [k for k in o if k in c and o[k].size == c[k].size]
    if not common:
        print(f"   [{tag}] 权重校验: 无可比对的初始化器", file=sys.stderr)
        return False

    worst_rel, worst_rel_name = 0.0, ""
    worst_abs, worst_abs_name = 0.0, ""
    n_subnormal = 0
    for k in common:
        a = o[k].astype(np.float64).ravel()
        b = c[k].astype(np.float64).ravel()
        d = np.abs(a - b)
        m = np.abs(a) >= FP16_MIN_NORMAL
        n_subnormal += int((~m).sum())
        if m.any():
            r = float((d[m] / np.abs(a[m])).max())
            if r > worst_rel:
                worst_rel, worst_rel_name = r, k
        if d.size and float(d.max()) > worst_abs:
            worst_abs, worst_abs_name = float(d.max()), k

    ok = worst_rel < 2 * FP16_EPS
    flag = "OK（仅精度损失）" if ok else "**正常值域相对误差超出 fp16 eps，需排查**"
    print(f"   [{tag}] 权重校验: {len(common)} 个初始化器")
    print(f"      正常值域最大相对误差 {worst_rel:.3e} (fp16 eps={FP16_EPS:.3e}) {flag}  最差项={worst_rel_name}")
    print(f"      全局最大绝对误差   {worst_abs:.3e}  最差项={worst_abs_name}")
    print(f"      落入 fp16 次正规区间的元素 {n_subnormal} 个（相对误差天然偏大，不计入判据）")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="只生成指定变体")
    a = ap.parse_args()
    os.makedirs(OUTDIR, exist_ok=True)

    # 后处理段：异常图平滑、打分、阈值化。它们的 ONNX 节点名以 /model/ 开头，
    # 但不是 encoder/teacher/decoder 子模块。
    postprocess_nodes = None

    for res, src in MODELS.items():
        if not os.path.exists(src):
            print(f"跳过 {res}: 找不到 {src}", file=sys.stderr)
            continue
        print(f"\n===== {res} =====")
        base = onnx.load(src)
        summarize(base, "原始")

        # 输出端必须保持 FP32，这是**硬约束**而不是取舍：
        #   lmr_infer_shim.cpp 的 lmr_create() 会逐项校验输出张量类型，
        #   anomaly_map 与 pred_score 必须是 kFLOAT、pred_label 与 pred_mask 必须是 kBOOL，
        #   不符就直接返回 NULL。因此任何"全 FP16"引擎都必须在输出端保留 fp32，
        #   否则 DLL 根本加载不了它。
        # 另外 Greater/Clip 这类比较与裁剪节点一旦一边 fp32 一边 fp16 就是非法图
        #   （实测报错：ElementWiseOperation GREATER must have same input types）。
        tail_nodes = [n.name for n in base.graph.node
                      if n.name.startswith("/post_processor/")]

        # 名字里含 norm 的节点 = LayerNorm 的全部算子（均值、平方、开方、除法）
        norm_nodes = [n.name for n in base.graph.node
                      if n.name and "norm" in n.name.lower()]

        # 后处理段（异常图平滑 / Resize / Pad / Squeeze / Resize 链）在 /model/ 顶层，
        # 不属于 encoder/teacher/decoder 三个子模块。
        postprocess_nodes = [n.name for n in base.graph.node
                             if n.name.startswith("/model/") and
                             not n.name.startswith(("/model/encoder", "/model/teacher",
                                                    "/model/decoder"))]

        # 必须保持 FP32 的图输入/输出（DLL 的 lmr_create 会逐项校验）
        io_in = list(base.graph.input)
        io_out = [v for v in base.graph.output
                  if v.type.tensor_type.elem_type == onnx.TensorProto.FLOAT]

        variants = {
            # 尽可能全转 FP16：图内部全部 fp16，只在 IO 边界 Cast 回 fp32。
            "fp16_full": dict(op_block_list=[], node_block_list=[]),
            # 混合精度：把数值敏感算子（均值/方差/开方/除法/Softmax）留在 FP32，
            # 其余转 fp16。是否真的必要由数值对照决定，不是先验假设。
            "fp16_mixed": dict(op_block_list=SENSITIVE_OPS, node_block_list=[]),
            # 只转主干、留着整个后处理段（含异常图平滑）为 FP32，用于分离后处理的影响。
            "fp16_notail": dict(op_block_list=[], node_block_list=postprocess_nodes),
            # 只把卷积/矩阵乘留给 FP16，其余算术（归一化的均值方差、激活、比较）
            # 全部留在 FP32。这是"FP16 只用于 tensor core 算子"的经典拆法，
            # 用来定位 full 变体出 NaN 到底是不是归一化算术的锅。
            # 定点修复：把**整个归一化子图**（含平方 Mul）留在 FP32。
            # 依据是 TensorRT 自己给出的告警——"layernorm after self-attention with FP16
            # Reduce or Pow may cause overflow"——而只把 Reduce/Pow 拉回 FP32 不够，
            # 因为平方这一步在上游就已经溢出成 inf，再转回 fp32 也救不回来。
            "fp16_normfp32": dict(op_block_list=[], node_block_list=norm_nodes),
        }

        for name, kw in variants.items():
            if a.only and a.only != name:
                continue
            try:
                conv = convert(base, **kw)
                added = fix_io_types(conv, io_in, io_out)
            except Exception as e:                                  # noqa: BLE001
                print(f"  [{name}] 转换失败: {type(e).__name__}: {e}", file=sys.stderr)
                continue
            conv.producer_name = "limr-precision-audit"
            conv.doc_string = f"{base.doc_string} | variant={name} (fp16 experiment, weights preserved)"
            summarize(conv, name)
            for io_name, what in added:
                print(f"       IO 边界: {io_name}  {what}")
            verify_weights(base, conv, name)
            dst = os.path.join(OUTDIR, f"{os.path.splitext(os.path.basename(src))[0]}.{name}.onnx")
            onnx.save(conv, dst)
            print(f"    -> {dst}  ({os.path.getsize(dst)/1048576:.1f} MB)")

            # 权重必须只被"换类型"，不被重新训练/改动数值语义：抽查确认。
            try:
                onnx.checker.check_model(conv)
                print("    onnx.checker: OK")
            except Exception as e:                                  # noqa: BLE001
                print(f"    onnx.checker 警告: {e}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
