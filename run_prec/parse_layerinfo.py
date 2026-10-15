#!/usr/bin/env python3
"""parse_layerinfo.py - 把 kDETAILED 引擎的 --dumpLayerInfo 输出解析成 precision_audit.csv。

这是本次精度审计的核心证据来源。kDETAILED 引擎的每一层都带：

    Name: <层名>, LayerType: <TRT 层类型>, Inputs: [{... Datatype: Float ...}],
    Outputs: [{...}], ..., TacticName: <实际选中的内核>, ..., Metadata: [ONNX Layer: <源节点>]

三件关键事实都从这一行读出来：

  1. **张量 dtype**  → Inputs/Outputs 里的 Datatype 字段；
  2. **实际计算精度** → TacticName。xmma 战术名按
       <A型><B型>_<计算型><累加型>_<输出型> 编码，例如
       sm86_xmma_gemm_f32f32_tf32f32_f32_...  = 输入 f32、计算 TF32、累加 f32、输出 f32。
       深度卷积走的是 sm50_xmma_convolution_trt_depthwiseFP32NHWC4_fp32nhwcx4_...（纯 FP32）。
  3. **模块归属** → Metadata 里的 ONNX Layer 列表。Myelin 融合块的名字只有哈希，
       但它服务的是哪个 ONNX 节点写在 Metadata 里，靠这个才能把 27% 的耗时归到模块上。

用法：
    python run_prec/parse_layerinfo.py
"""
import csv
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAW = os.path.join(ROOT, "reports", "trt_precision_profiling", "raw")
OUT = os.path.join(ROOT, "reports", "trt_precision_profiling")

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding=_s.encoding or "utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

FULL_PATH = re.compile(r"/(?:pre_processor|model)/[A-Za-z0-9_./]+")


def balanced_span(text, start):
    """从 text[start] == '[' 开始，返回配对 ']' 的结束位置（含）。"""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "[":
            depth += 1
        elif text[i] == "]":
            depth -= 1
            if depth == 0:
                return i
    return -1


def extract_block(line, label):
    """取出 'Label: [ ... ]' 里方括号内的内容（支持嵌套）。"""
    m = re.search(rf"\b{label}: \[", line)
    if not m:
        return ""
    start = line.index("[", m.start())
    end = balanced_span(line, start)
    return line[start + 1:end] if end > 0 else ""


def dtypes_in(block):
    return sorted(set(re.findall(r"Datatype: (\w+)", block)))


def dims_in(block):
    return re.findall(r"Dimensions: \[([^\]]*)\]", block)


DTYPE_BYTES = {"Float": 4, "Half": 2, "Int8": 1, "Bool": 1, "Int32": 4, "BFloat16": 2}


def tensor_bytes(block):
    """该块内所有张量的字节数合计。

    只统计**设备张量**：转储里权重/常量也带 Dimensions，若一并计入会把「计算层」
    误算成「大流量层」。区分办法是设备张量一定带 Strides 或 Location: Device；
    注意 kgen（Myelin）层不写 Location 字段，只写 Strides，所以两个条件都要认。
    """
    total = 0
    for entry in re.finditer(r"\{([^{}]*)\}", block):
        e = entry.group(1)
        if "Location: Device" not in e and "Strides:" not in e:
            continue
        md = re.search(r"Dimensions: \[([^\]]*)\]", e)
        if not md:
            continue
        try:
            n = 1
            for d in md.group(1).split(","):
                d = d.strip()
                if not d:
                    continue
                v = int(d)
                if v <= 0:
                    n = 0
                    break
                n *= v
        except ValueError:
            continue
        dt = re.search(r"Datatype: (\w+)", e)
        total += n * DTYPE_BYTES.get(dt.group(1) if dt else "Float", 4)
    return total


# 没有 TacticName 的层按 TRT 层类型给一个**保守**的说法，绝不把「没写」说成「是 FP32」。
NO_TACTIC_BY_TYPE = {
    "NoOp": "无计算（格式别名，零开销）",
    "Constant": "无计算（常量）",
    "Shuffle": "无计算（形状变换，零拷贝）",
    "signal": "跨辅助流同步（事件 signal）",
    "wait": "跨辅助流同步（事件 wait）",
    "Reformat": "数据重排（显存拷贝，非计算）",
}


def tact_kind(tactic, layer_type=""):
    """从战术名判断实际计算模式。这是**内核级**证据，不是靠 dtype 猜的。"""
    if not tactic:
        if layer_type in NO_TACTIC_BY_TYPE:
            return NO_TACTIC_BY_TYPE[layer_type]
        # Reduce / Scale / SoftMax / Resize / 反卷积 等：转储里没有战术名，
        # 无法从 Inspector 判断其内核指令 → 明确标 Unknown，不用 FP32 搪塞。
        return f"Unknown（该层未暴露战术名；层类型 {layer_type}，输入输出均为 FP32）"
    t = tactic.lower()
    if t.startswith("__myl_"):
        return "Unknown（Myelin 生成内核，战术名只有哈希）"
    has_tf32 = "tf32" in t
    has_f16 = ("f16" in t) or ("fp16" in t) or ("half" in t)
    has_f32 = ("f32" in t) or ("fp32" in t)
    if has_f16:
        return "FP16 张量核"
    if has_tf32:
        return "TF32 张量核（输入输出 FP32）"
    if "depthwisefp32" in t:
        return "FP32（深度卷积，无 TF32 变体）"
    if has_f32:
        return "FP32"
    return "Unknown（战术名无法判定）"


def conv_macs(body, out_dims_first):
    """卷积/反卷积的乘加次数 = 输出元素数 × (输入通道/组) × 核面积。

    输入通道取自 Inspector 里第一个输入张量的 dims[1]；组数与核形状取自同行的
    Groups/Kernel 字段。取不到就返回 None（**不猜**），由调用方记为空。
    """
    if "Convolution" not in body:
        return None
    km = re.search(r"Kernel: \[([^\]]*)\]", body)
    gm = re.search(r"Groups: (\d+)", body)
    if not km:
        return None
    try:
        kernel = [int(x) for x in km.group(1).split(",")]
        groups = int(gm.group(1)) if gm else 1
        o = [int(x) for x in out_dims_first.split(",")]
    except (ValueError, AttributeError):
        return None
    if len(o) != 4:
        return None
    in_block = extract_block(body, "Inputs")
    first_in = re.search(r"Dimensions: \[([^\]]*)\]", in_block)
    if not first_in:
        return None
    try:
        ic = [int(x) for x in first_in.group(1).split(",")][1]
    except (ValueError, IndexError):
        return None
    per_out = (ic // max(groups, 1)) * int(np_prod(kernel))
    return int(o[0] * o[1] * o[2] * o[3]) * per_out


def np_prod(xs):
    p = 1
    for x in xs:
        p *= x
    return p


def module_of(onnx_layers, layer_name):
    """按 ONNX 源节点判模块；融合块用自己的名字兜底。"""
    refs = [x for x in onnx_layers if x]
    if not refs:
        refs = FULL_PATH.findall(layer_name)

    def one(path):
        if path.startswith("/pre_processor"):
            return ("引擎内置预处理", "预处理")
        if path.startswith("/model/teacher"):
            return ("Teacher (ResNet backbone)", "Teacher")
        if path.startswith("/model/decoder"):
            return ("Decoder (FPN)", "Decoder")
        if path.startswith("/model/encoder"):
            rest = path[len("/model/encoder/"):]
            if rest.startswith("stem"):
                return ("Student Stem", "Student")
            m = re.match(r"stage(\d)", rest)
            if m:
                return (f"Student Stage{m.group(1)}", "Student")
            return ("Student 其它", "Student")
        if path.startswith("/model/"):
            return ("后处理/异常图（/model 顶层）", "后处理")
        return ("未归类", "未归类")

    groups, primary = [], None
    for p in refs:
        g = one(p)
        if primary is None and g[1] != "未归类":
            primary = g
        if g[1] not in groups:
            groups.append(g[1])
    if len(groups) > 1:
        return ("跨模块融合（" + "+".join(groups) + "）", "跨模块融合")
    return primary or ("未归类", "未归类")


def main():
    audits = []
    for fn in sorted(os.listdir(RAW)):
        m = re.match(r"layerinfo_(\d+)_detailed\.log$", fn)
        if not m:
            continue
        res = m.group(1)
        n_tensors, n_conv_tf32, n_conv_fp32, n_myl = 0, 0, 0, 0
        with open(os.path.join(RAW, fn), encoding="utf-8", errors="replace") as f:
            for line in f:
                body = re.sub(r"^\[[^\]]*\]\s*\[[A-Za-z]\]\s?", "", line).rstrip("\n")
                if not body.startswith("Name: "):
                    continue
                mname = re.match(r"^Name: (.*?), LayerType: ([A-Za-z0-9_]+),", body)
                if not mname:
                    continue
                layer, ltype = mname.group(1), mname.group(2)
                in_block, out_block = extract_block(body, "Inputs"), extract_block(body, "Outputs")
                in_dt, out_dt = dtypes_in(in_block), dtypes_in(out_block)
                fm = re.search(r"TacticName: ([^,]+)", body)
                tactic = fm.group(1).strip() if fm else ""
                onnx_nodes = re.findall(r"ONNX Layer: ([^\]]+?)\]", body)
                mod, grp = module_of(onnx_nodes, layer)
                kind = tact_kind(tactic, ltype)
                n_tensors += len(in_dt) + len(out_dt)
                if layer.startswith("__myl_"):
                    n_myl += 1
                if "Cask" in ltype and "Convolution" in ltype:
                    if "tf32" in tactic.lower():
                        n_conv_tf32 += 1
                    elif "fp32" in tactic.lower():
                        n_conv_fp32 += 1
                audits.append({
                    "resolution": res, "layer": layer, "trt_layer_type": ltype,
                    "onnx_source_nodes": " | ".join(x.strip() for x in onnx_nodes if x.strip()),
                    "module": mod, "module_group": grp,
                    "input_dtypes": "/".join(in_dt) or "-",
                    "output_dtypes": "/".join(out_dt) or "-",
                    "input_dims": " ; ".join(dims_in(in_block)[:2]),
                    "output_dims": " ; ".join(dims_in(out_block)[:2]),
                    "input_bytes": tensor_bytes(in_block),
                    "output_bytes": tensor_bytes(out_block),
                    "conv_macs": conv_macs(body, dims_in(out_block)[0]
                                           if dims_in(out_block) else ""),
                    "tactic_name": tactic,
                    "compute_precision": kind,
                    "evidence": ("IEngineInspector kDETAILED（TacticName + Datatype）"
                                 if not tactic.startswith("__myl")
                                 else "IEngineInspector kDETAILED（仅得 ONNX 来源与 IO dtype；"
                                      "生成内核内部指令见 bottleneck_analysis.md 的 nsys 证据）"),
                })
        # 汇总不改写任何测量值，只统计分类计数
        print(f"{res}: {len(audits)} 条记录已累计；本分辨率 Conv 层 TF32={n_conv_tf32}, "
              f"FP32={n_conv_fp32}, Myelin 块={n_myl}")

    if not audits:
        print(f"FAIL: {RAW} 下没有 layerinfo_<res>_detailed.log", file=sys.stderr)
        return 1

    path = os.path.join(OUT, "precision_audit.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(audits[0].keys()))
        w.writeheader()
        w.writerows(audits)
    print(f"-> {path}  ({len(audits)} 行)")

    # 控制台摘要：按组统计计算精度构成
    import collections
    for res in sorted({a["resolution"] for a in audits}):
        c = collections.Counter(a["compute_precision"] for a in audits if a["resolution"] == res)
        print(f"\n===== {res} 计算精度构成（按层数）=====")
        for k, v in c.most_common():
            print(f"  {v:>4} 层  {k}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
