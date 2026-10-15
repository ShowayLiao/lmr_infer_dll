#!/usr/bin/env python3
"""parse_profile.py - 把 trtexec --dumpProfile 的输出解析成 layer_profile.csv / module_profile.csv。

实测口径说明（很重要，报告里必须原样保留）：

  trtexec 的 "Time(ms)" 是**整个 profiling 区间内该层的累计时间**，"Avg.(ms)" 是每轮均值。
  这些是 TensorRT 的 **Layer Profiling 时间**，用途是**定位计算热点**，不能当成端到端延迟：

    1. 逐层时间是在插入同步/打点后测得的，会扰动原始调度；
    2. 有辅助 CUDA Streams 时，各层时间可能相互重叠，简单累加会大于真实墙钟；
    3. 因此端到端延迟一律取独立的、无侵入的 benchmark，本脚本的合计值只作占比参考。

用法：
    python run_prec/parse_profile.py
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


# 一个优化后的 TensorRT Layer 可能覆盖多个 ONNX 节点，名字形如
#   "onnx::Mul_2223 + /model/encoder/stage2.1/global_rep/... + __myl_xxx"
# 因此归类时要先把路径全扫出来，而不是只看开头。
FULL_PATH = re.compile(r"/(?:pre_processor|model)/[A-Za-z0-9_./]+")


def _module_of_path(path: str):
    if path.startswith("/pre_processor"):
        return ("引擎内置预处理 (/pre_processor)", "预处理")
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
        return ("后处理/异常图 (/model 顶层)", "后处理")
    return ("未归类", "未归类")


def classify(layer: str):
    """返回 (模块, 模块组)。模块组用于把细粒度模块并成报告里的大类。"""
    name = layer.strip()
    if name.startswith("Reformatting CopyNode"):
        # 形如：Reformatting CopyNode for Input Tensor 0 to <真实层名>
        m = re.search(r"\bto\s+(.*)$", name)
        name = m.group(1) if m else name
        # 重排的归属看它服务的那个张量属于谁，但重排本身是转换开销，单独成组
        return ("数据重排/转换 (Reformat)", "数据重排/转换")

    if name.startswith("__myl_"):
        # Myelin 融合块：名字里不含 ONNX 路径，无法从名字判断内部算子属于哪个模块。
        # 需要靠 kDETAILED 引擎的逐层信息另行归因（见 attribute_myelin.py）。
        return ("Myelin 融合块 (待归因)", "Myelin 融合块")

    full = FULL_PATH.findall(name)
    if not full:
        return ("未归类", "未归类")

    groups = []
    for p in full:
        g = _module_of_path(p)[1]
        if g not in groups:
            groups.append(g)
    primary = _module_of_path(full[0])
    if len(groups) > 1:
        # 一个优化层同时覆盖了不同大模块的算子。绝不重复计时，单独成类并在报告里说明。
        return ("跨模块融合层 (" + "+".join(groups) + ")", "跨模块融合")
    return primary


PROFILE_LINE = re.compile(
    r"^\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(.*?)\s*$")


def parse_log(path: str):
    rows, in_section = [], False
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if "=== Profile" in line:
                in_section = True
                continue
            if not in_section:
                continue
            # 去掉 trtexec 的时间戳前缀：[10/15/2026-15:26:41] [I]
            body = re.sub(r"^\[[^\]]*\]\s*\[[A-Za-z]\]\s?", "", line.rstrip("\n"))
            if body.startswith("Time(ms)") or not body.strip():
                continue
            m = PROFILE_LINE.match(body)
            if not m:
                if body.strip().startswith("Total"):
                    in_section = False
                continue
            total_ms, avg_ms, median_ms, pct, layer = m.groups()
            # 表格末尾有一行同格式的 "Total" 汇总行，它不是层，混进来会让合计翻倍。
            if layer.strip() == "Total":
                in_section = False
                continue
            rows.append((layer, float(total_ms), float(avg_ms), float(median_ms), float(pct)))
    return rows


def load_module_map():
    """从 precision_audit.csv 取「层名 -> 模块」，只对 kDETAILED 引擎做的 profile 有效。

    两次构建（生产引擎 vs 分析引擎）之间，层名会变：Myelin 融合块的名字里带构建期
    序号（__myl_xxx_mylNN_0），不属于稳定标识。因此层耗时与模块归属必须取自同一个
    引擎——这里只给 detailed profile 做关联，生产引擎的 profile 只用于总体交叉校验。
    """
    path = os.path.join(OUT, "precision_audit.csv")
    m = {}
    if not os.path.exists(path):
        return m
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            m[(r["resolution"], r["layer"])] = (r["module"], r["module_group"])
    return m


def main():
    jobs = []   # (res, engine_kind, path)
    for fn in sorted(os.listdir(RAW)):
        m = re.match(r"profile_(\d+)(_detailed)?\.log$", fn)
        if not m:
            continue
        jobs.append((m.group(1), "detailed" if m.group(2) else "prod",
                     os.path.join(RAW, fn)))
    if not jobs:
        print(f"FAIL: {RAW} 下没有 profile_<res>[_detailed].log", file=sys.stderr)
        return 1

    modmap = load_module_map()
    layer_rows, module_rows = [], []
    totals = {}

    for res, kind, path in jobs:
        rows = parse_log(path)
        if not rows:
            print(f"FAIL: {path} 没解析出任何层", file=sys.stderr)
            return 1
        total_ms = sum(r[1] for r in rows)
        totals[(res, kind)] = total_ms
        print(f"{res}/{kind}: {len(rows)} 层, 逐层时间合计 {total_ms:.2f} ms "
              f"({total_ms/100:.3f} ms/次)")

        unmapped = 0
        agg = {}
        for layer, t, avg, med, pct in rows:
            if kind == "detailed" and (res, layer) in modmap:
                mod, grp = modmap[(res, layer)]
            else:
                mod, grp = classify(layer)
                if kind == "detailed":
                    unmapped += 1
            layer_rows.append({
                "resolution": res, "engine_kind": kind, "layer": layer,
                "module": mod, "module_group": grp,
                "total_ms": f"{t:.4f}", "avg_ms": f"{avg:.6f}", "median_ms": f"{med:.6f}",
                "pct_of_profile_sum": f"{t / total_ms * 100:.4f}" if total_ms else "0",
            })
            for name, k in ((grp, "module_group"), (mod, "module")):
                e = agg.setdefault((k, name), [0.0, 0])
                e[0] += t
                e[1] += 1

        if kind == "detailed" and unmapped:
            print(f"  注意: {unmapped} 层在 precision_audit.csv 里没找到，退回按名字归类")

        for (k, name), (t, n) in sorted(agg.items(), key=lambda kv: -kv[1][0]):
            module_rows.append({
                "resolution": res, "engine_kind": kind, "kind": k, "name": name,
                "layer_count": n, "total_ms": f"{t:.4f}",
                "pct_of_profile_sum": f"{t / total_ms * 100:.4f}" if total_ms else "0",
            })

    lp = os.path.join(OUT, "layer_profile.csv")
    with open(lp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["resolution", "engine_kind", "layer", "module",
                                          "module_group", "total_ms", "avg_ms", "median_ms",
                                          "pct_of_profile_sum"])
        w.writeheader()
        w.writerows(layer_rows)
    print(f"-> {lp}")

    mp = os.path.join(OUT, "module_profile.csv")
    with open(mp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["resolution", "engine_kind", "kind", "name",
                                          "layer_count", "total_ms", "pct_of_profile_sum"])
        w.writeheader()
        w.writerows(module_rows)
    print(f"-> {mp}")

    for res in sorted({j[0] for j in jobs}, key=int):
        for kind in ("detailed",):
            print(f"\n===== {res} 模块组占比（{kind} 引擎，模块归属来自 precision_audit）=====")
            for r in module_rows:
                if r["resolution"] == res and r["engine_kind"] == kind and r["kind"] == "module_group":
                    print(f"  {r['name']:<26} {r['layer_count']:>4} 层  {float(r['total_ms']):>9.2f} ms  "
                          f"{float(r['pct_of_profile_sum']):>6.2f}%")
    print("\n===== 生产引擎 vs 分析引擎：逐层时间合计交叉校验 =====")
    for res in sorted({j[0] for j in jobs}, key=int):
        p, d = totals.get((res, "prod")), totals.get((res, "detailed"))
        if p and d:
            print(f"  {res}: prod {p/100:.3f} ms/次, detailed {d/100:.3f} ms/次, "
                  f"差异 {(d/p-1)*100:+.2f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
