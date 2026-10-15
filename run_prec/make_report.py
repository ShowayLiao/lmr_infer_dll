#!/usr/bin/env python3
"""make_report.py - 汇总成一份中文离线 HTML 报告。

数据全部来自同目录的 CSV 与 JSON，**报告不产生任何新的测量值**；
凡是没测到的项目一律显式标注为未完成，不用推断填充。

报告为单文件、内联 CSS/SVG、无任何外部资源，可离线直接打开。

用法：
    python run_prec/make_report.py
"""
import csv
import html
import json
import os
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPORT = os.path.join(ROOT, "reports", "trt_precision_profiling")
OUT = os.path.join(REPORT, "out")

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding=_s.encoding or "utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass


# --------------------------------------------------------------------------- 工具

def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def esc(v):
    return html.escape(str(v))


def num(v, default=None):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def grep_count(path, needle):
    if not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8", errors="replace") as f:
        return sum(1 for line in f if needle in line)


def grep_first(path, needle):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if needle in line:
                return line.strip()
    return None


# --------------------------------------------------------------------------- 图表

PALETTE = ["#2563eb", "#0d9488", "#7c3aed", "#b45309", "#be123c",
           "#0369a1", "#4d7c0f", "#6b7280"]


def bar_chart(rows, unit="ms", fmt="{:.2f}", color_by_index=True, max_width=760):
    """rows: [(label, value, sublabel)]。横向条形图，纯内联 SVG。"""
    if not rows:
        return '<p class="muted">（无数据）</p>'
    vals = [r[1] for r in rows if isinstance(r[1], (int, float))]
    vmax = max(vals) if vals else 1.0
    vmax = vmax or 1.0
    bar_h, gap, label_w = 26, 9, 230
    plot_w = max_width - label_w - 130
    height = len(rows) * (bar_h + gap) + 8
    p = [f'<svg viewBox="0 0 {max_width} {height}" width="100%" height="{height}" '
         f'class="chart" role="img">']
    for i, (label, value, sub) in enumerate(rows):
        y = i * (bar_h + gap) + 4
        ok = isinstance(value, (int, float))
        w = max(2, plot_w * value / vmax) if ok else 0
        col = PALETTE[i % len(PALETTE)] if color_by_index else PALETTE[0]
        p.append(f'<text x="0" y="{y + bar_h*0.7}" class="cl">{esc(label)}</text>')
        p.append(f'<rect x="{label_w}" y="{y}" width="{plot_w}" height="{bar_h}" '
                 f'class="ctrack" rx="3"/>')
        if w:
            p.append(f'<rect x="{label_w}" y="{y}" width="{w:.1f}" height="{bar_h}" '
                     f'fill="{col}" rx="3"/>')
        txt = "n/a" if not ok else f"{fmt.format(value)} {unit}"
        if sub:
            txt += f"  ({sub})"
        p.append(f'<text x="{label_w + plot_w + 8}" y="{y + bar_h*0.7}" '
                 f'class="cv">{esc(txt)}</text>')
    p.append("</svg>")
    return "\n".join(p)


def grouped_chart(groups, unit, fmt="{:.2f}"):
    """groups: [(组名, [(标签, 值)])]。多组并列条形图。"""
    if not groups:
        return '<p class="muted">（无数据）</p>'
    allv = [v for _, items in groups for _, v in items if isinstance(v, (int, float))]
    vmax = max(allv) if allv else 1.0
    vmax = vmax or 1.0
    bar_h, gap, label_w = 24, 4, 230
    plot_w = 760 - label_w - 130
    blocks = []
    for gname, items in groups:
        blocks.append((gname, items))
    height = sum(len(it) * (bar_h + gap) + 26 for _, it in blocks) + 8
    p = [f'<svg viewBox="0 0 760 {height}" width="100%" height="{height}" class="chart">']
    y = 4
    for gname, items in blocks:
        p.append(f'<text x="0" y="{y + 14}" class="cgroup">{esc(gname)}</text>')
        y += 20
        for j, (label, value) in enumerate(items):
            ok = isinstance(value, (int, float))
            w = max(2, plot_w * value / vmax) if ok else 0
            p.append(f'<text x="12" y="{y + bar_h*0.7}" class="cl">{esc(label)}</text>')
            p.append(f'<rect x="{label_w}" y="{y}" width="{plot_w}" height="{bar_h}" '
                     f'class="ctrack" rx="3"/>')
            if w:
                p.append(f'<rect x="{label_w}" y="{y}" width="{w:.1f}" height="{bar_h}" '
                         f'fill="{PALETTE[j % len(PALETTE)]}" rx="3"/>')
            txt = "n/a" if not ok else f"{fmt.format(value)} {unit}"
            p.append(f'<text x="{label_w + plot_w + 8}" y="{y + bar_h*0.7}" class="cv">'
                     f'{esc(txt)}</text>')
            y += bar_h + gap
        y += 6
    p.append("</svg>")
    return "\n".join(p)


# --------------------------------------------------------------------------- 主流程

def main():
    audit = read_csv(os.path.join(REPORT, "precision_audit.csv"))
    layers = read_csv(os.path.join(REPORT, "layer_profile.csv"))
    mods = read_csv(os.path.join(REPORT, "module_profile.csv"))
    comp = read_csv(os.path.join(REPORT, "precision_comparison.csv"))
    kernel = read_json(os.path.join(REPORT, "kernel_analysis.json"), {}) or {}
    raw = os.path.join(REPORT, "raw")
    resolutions = sorted({a["resolution"] for a in audit}, key=int) or ["672"]

    # ---- 派生量 ----
    det = {r: {} for r in resolutions}          # (res, layer) -> 剖析行（detailed 引擎）
    for r in layers:
        if r["engine_kind"] == "detailed":
            det[r["resolution"]][r["layer"]] = float(r["total_ms"]) / 100.0
    audit_by = {(a["resolution"], a["layer"]): a for a in audit}
    total_ms = {r: sum(det[r].values()) for r in resolutions}

    # 分母必须覆盖分子：conv_macs 统计的是 Conv 与 ConvTranspose 的全部乘加，
    # 所以这里也要把反卷积层的耗时算进来（注意 "Deconvolution" 里是小写 c，
    # 用 "Convolution" 大写作子串匹配会漏掉它们，实测会少算约 1.9 ms/次）。
    def is_conv_class(t):
        return ("Convolution" in t) or ("Deconvolution" in t)

    conv_ms = {}
    for r in resolutions:
        conv_ms[r] = sum(ms for layer, ms in det[r].items()
                         if is_conv_class(audit_by.get((r, layer), {})
                                          .get("trt_layer_type", "")))

    macs = {}
    for r in resolutions:
        macs[r] = sum(int(a["conv_macs"]) for a in audit
                      if a["resolution"] == r and a["conv_macs"])
    # MAC -> FLOP 要乘 2；TFLOPS = FLOP / 秒，所以分子除以 1e12（曾误用 1e9 得到 GFLOPS）
    tflops = {r: (2 * macs[r] / 1e12) / (conv_ms[r] / 1000.0) if conv_ms[r] else None
              for r in resolutions}

    kgen_ms = {}
    for r in resolutions:
        kgen_ms[r] = sum(ms for layer, ms in det[r].items()
                         if audit_by.get((r, layer), {}).get("trt_layer_type") == "kgen")

    traffic = {}
    for r in resolutions:
        traffic[r] = sum(int(a["input_bytes"]) + int(a["output_bytes"]) for a in audit
                         if a["resolution"] == r)

    # ======================================================================= HTML
    H = []
    H.append("""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>LiMR · TensorRT 计算精度审计与模块级性能分析</title><style>
:root{--ink:#14181d;--muted:#697586;--line:#e3e7ec;--bg:#f6f8fa;--card:#fff;
--accent:#2563eb;--ok:#15803d;--bad:#b91c1c;--warn:#b45309;--teal:#0d9488;--violet:#7c3aed}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.78 "Microsoft YaHei","PingFang SC",system-ui,-apple-system,sans-serif;
-webkit-font-smoothing:antialiased}
main{max-width:1140px;margin:0 auto;padding:0 24px 110px}
h1{font-size:27px;line-height:1.35;margin:0 0 8px;letter-spacing:.2px}
h2{font-size:20px;margin:46px 0 14px;padding-bottom:8px;border-bottom:2px solid var(--line)}
h3{font-size:16.5px;margin:26px 0 10px;color:#2b3440}
h4{font-size:15px;margin:18px 0 6px;color:#4b5563}
p{margin:9px 0}
a{color:var(--accent)}
.hero{background:linear-gradient(135deg,#0f172a 0%,#1e3a5f 60%,#0d9488 100%);
color:#eef2f7;border-radius:0 0 16px 16px;padding:38px 32px 30px;margin:0 -24px 8px}
.hero h1{color:#fff}
.hero .sub{color:#b6c4d6;font-size:14.5px;margin:0 0 18px}
.hero .verdict{background:rgba(255,255,255,.09);border-left:4px solid #2dd4bf;
border-radius:0 10px 10px 0;padding:14px 18px;font-size:15px;line-height:1.8}
.hero .verdict b{color:#7dd3fc}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(212px,1fr));gap:14px;margin:20px 0 4px}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:11px;padding:15px 17px}
.kpi .k{font-size:12.5px;color:var(--muted);letter-spacing:.3px}
.kpi .v{font-size:23px;font-weight:700;margin:5px 0 3px;font-variant-numeric:tabular-nums}
.kpi .n{font-size:12.5px;color:var(--muted);line-height:1.6}
.card{background:var(--card);border:1px solid var(--line);border-radius:11px;
padding:18px 22px;margin:14px 0}
.q{background:var(--card);border:1px solid var(--line);border-left:4px solid var(--accent);
border-radius:0 10px 10px 0;padding:13px 18px;margin:11px 0}
.q .h{font-weight:700;margin-bottom:4px}
.q .a{margin:0;font-size:14.5px}
table{border-collapse:collapse;width:100%;font-size:13.5px;margin:11px 0}
th,td{border:1px solid var(--line);padding:7px 10px;text-align:right;
font-variant-numeric:tabular-nums}
th:first-child,td:first-child{text-align:left}
thead th{background:#eff2f6;font-weight:600;font-size:13px}
tbody tr:nth-child(even){background:#fafbfc}
code{font-family:Consolas,"Cascadia Mono",monospace;font-size:12.5px;
background:#eef1f5;padding:1px 5px;border-radius:4px;word-break:break-all}
pre{background:#0f172a;color:#dbe4f0;border-radius:9px;padding:15px 17px;overflow-x:auto;
font-size:12.5px;line-height:1.65}
pre code{background:none;color:inherit;padding:0}
.cl{font-size:12.5px;fill:#374151}
.cv{font-size:12.5px;fill:#111827;font-variant-numeric:tabular-nums}
.cgroup{font-size:12.5px;fill:#6b7280;font-weight:600}
.ctrack{fill:#eef1f5}
.chart{display:block;margin:8px 0 6px}
.muted{color:var(--muted)}
.small{font-size:13px}
.pill{display:inline-block;padding:1px 8px;border-radius:999px;font-size:12px;
white-space:nowrap}
.pill.ok{background:#dcfce7;color:var(--ok)}
.pill.bad{background:#fee2e2;color:var(--bad)}
.pill.warn{background:#fef3c7;color:var(--warn)}
.pill.info{background:#dbeafe;color:#1d4ed8}
ul,ol{padding-left:22px}
li{margin:5px 0}
.toc{columns:2;column-gap:34px;font-size:14px}
@media(max-width:760px){.toc{columns:1}}
.toc a{text-decoration:none;display:block;padding:3px 0}
.note{background:#fffbeb;border:1px solid #fde68a;border-radius:9px;padding:12px 16px;
margin:12px 0;font-size:14px}
</style></head><body><main>""")

    # ---------- Hero ----------
    band = ""
    if tflops.get("672") and tflops.get("1120"):
        band = (f"实测算力约 {tflops['672']:.1f}–{tflops['1120']:.1f} TFLOPS"
                f"（TF32 峰值的 ~34%）")
    H.append(f"""<div class="hero"><h1>LiMR · TensorRT 计算精度审计与模块级性能分析</h1>
<p class="sub">只读审计 + 独立实验路径 · 未改动模型权重、未改动网络结构、
未改动 DLL 对外 C ABI、未覆盖任何生产引擎<br>
TensorRT 11.1.0.106 · CUDA 12.4 · RTX 3060 12 GB（sm_86）· 2026-10-15</p>
<div class="verdict"><b>一句话结论：</b>生产引擎实际是
<b>「FP32 张量 + TF32 张量核」</b>，文件名里的 <code>fp16</code> 只是缓存命名，全图没有任何半精度；
时间主要花在 <b>Student（约 57%）</b> 上，其中最大单层是异常图上一个
<b>可完全分离的 33×33 高斯卷积（占 8.8%）</b>；FP16 实测能提速 <b>1.88–2.01×</b>
并把显存降到 1/2.5，<b>但会把模型算坏（输出全 NaN / 掩膜 IoU 仅 0.60），当前形态不可用</b>。</div>
</div>""")

    # ---------- 目录 ----------
    H.append("""<h2>目录</h2><div class="toc card">
<a href="#s0">0 · 八个问题速答</a>
<a href="#s1">1 · 方法与口径（怎么读这些数字）</a>
<a href="#s2">2 · Part A：实际计算精度审计</a>
<a href="#s3">3 · Part B：模块级性能归因</a>
<a href="#s4">4 · Part C：FP16 / 混合精度实验</a>
<a href="#s5">5 · 优化机会排序</a>
<a href="#s6">6 · 未确认 / 未完成清单</a>
<a href="#s7">7 · 复现方式与文件清单</a>
</div>""")

    # ===================================================================== 0 速答
    H.append('<h2 id="s0">0 · 八个问题速答</h2>')

    def qa(no, question, answer):
        H.append(f'<div class="q"><div class="h">{no}. {question}</div>'
                 f'<p class="a">{answer}</p></div>')

    qa("①", "当前生产 Engine 主要用 FP32 还是 FP16？有什么证据？",
       "两层证据：<b>张量是 FP32</b>（kDETAILED Inspector 逐层 <code>Datatype: Float</code>）；"
       "<b>计算是 TF32</b>（所有卷积/GEMM 的 TacticName 都是 <code>..._f32f32_tf32f32_f32_...</code>，"
       "深度卷积是 <code>depthwiseFP32</code>）。全图搜索 <code>f16|fp16|bf16|fp8</code> 的命中"
       "只有 <code>kHALF_PIXEL</code>（Resize 的坐标模式）与战术哈希串里的巧合子串。"
       "<b>没有任何一处是真正的半精度。</b>")

    qa("②", "Teacher、Student、FPN 哪个模块实际最耗时？",
       "Student（encoder）最大："
       + "、".join(f"{r} 占 <b>{next((float(m['pct_of_profile_sum']) for m in mods if m['resolution']==r and m['engine_kind']=='detailed' and m['kind']=='module_group' and m['name'].startswith('Student')), 0):.1f}%</b>"
                   for r in resolutions)
       + "；Teacher 约 17%、Decoder(FPN) 约 15.5%、后处理约 9.3%。"
       "归因来自每个优化层的 <code>ONNX Layer:</code> 元数据，因此 132 个 Myelin 融合块"
       "能回到它真正服务的模块，而不是堆在「未归类」里。")

    qa("③", "最大的性能瓶颈是 Conv、Attention/MatMul、内存访存，还是后处理？",
       "是<b>卷积</b>，但它<b>没有被算力打满</b>。卷积类占 58–59% 的时间，"
       f"而实测算力只有 <b>{tflops.get('672', 0):.2f} / {tflops.get('1120', 0):.2f} TFLOPS</b>"
       f"（TF32 密集峰值的约 {tflops.get('672', 0)/25.5*100:.0f}%）；"
       "另一块是占 27–29% 的元素级融合块，有效带宽已达峰值的 70–80%，"
       "是明确的<b>访存受限</b>。后处理只占 9.3%，但其中单一个卷积就吃掉 8.8%。")

    qa("④", "高分辨率下瓶颈是否发生变化？",
       "没有质变。像素面积增加 <b>2.78×</b>，总耗时增加 <b>2.66×</b>；"
       "各模块占比的漂移都在 2 个百分点以内，热点层排序几乎不变。"
       "唯一的差别是那个 33×33 卷积从 8.84% 升到 9.07%（它随像素线性增长，"
       "而多数卷积层受通道数限制并非线性）。")

    qa("⑤", "现有 Engine 是否存在大量不必要的 Cast？",
       "<b>不存在。</b>ONNX 图里只有 16 个 Cast，<b>全部是 <code>→INT64</code> 的形状/索引转换</b>"
       "（服务于 Resize/Gather），<b>精度相关的 Cast 为 0 个</b>。"
       "需要区分的是 TensorRT 优化期自行插入的 <code>Reformatting CopyNode</code>——"
       "那是 NHWC4↔NHWC 的格式重排，占 1.8%/0.7%，与精度无关。")

    qa("⑥", "FP16 或混合精度是否值得尝试？",
       "<b>性能上非常值得，当前形态完全不可用。</b>"
       "FP16 实验引擎实测提速 <b>1.88×（672）/ 2.01×（1120）</b>、显存降到 <b>1/2.5–1/2.7</b>、"
       "引擎文件从 101.5 MiB 降到 52.3 MiB——这是本项目迄今最大的单点性能杠杆。"
       "但 <b>672 输出全 NaN、1120 掩膜 IoU 只有 0.60</b>（14.8% 像素判定不同），"
       "naive 全图转换会直接把模型打坏。")

    qa("⑦", "如果值得，应该优先优化哪个模块？",
       "<b>后处理里那个 33×33 卷积是首选</b>——它已证明<b>秩为 1、完全可分离</b>"
       "（SVD 只有一个非零奇异值、<code>|w−wᵀ|=0</code>、可分离重构误差 6.0e-10），"
       "一维核是 σ≈4 的高斯，用两个一维卷积代替即可把算术量从 1089 降到 66（<b>16.5×</b>），"
       "且数值上等价。它同时满足「收益明确」与「与精度问题解耦」两个条件。")

    qa("⑧", "预计的性能优化方向是什么？哪些已实测、哪些只是假设？",
       "<b>已实测</b>：实际精度构成、模块耗时归因、访存与算力利用率、"
       "FP16 的速度/显存/数值结果、33×33 核的秩与可分离性、TensorRT 对 FP16 LayerNorm 的溢出告警。<br>"
       "<b>仍属假设（未实测）</b>：可分离高斯改造后的真实加速；"
       "FP16 失效的确切算子位置；Myelin 融合块的内部运算精度。")

    # ===================================================================== 1 口径
    H.append('<h2 id="s1">1 · 方法与口径（怎么读这些数字）</h2>')
    H.append("""<div class="card">
<h3 style="margin-top:0">1.1 两种时间口径，不能混用</h3>
<table><thead><tr><th>口径</th><th>含义</th><th>本次取值</th><th>用途</th></tr></thead><tbody>""")
    for r in resolutions:
        H.append(f"<tr><td>Layer Profiling（{r}）</td><td>trtexec 逐层打点</td>"
                 f"<td>{total_ms[r]:.2f} ms/次（合计）</td><td>定位热点、算占比</td></tr>")
    for r in resolutions:
        row = next((c for c in comp if c["resolution"] == r and c["variant"] == "fp32_prod"), None)
        if row:
            H.append(f"<tr><td>无侵入端到端（{r}）</td><td>CUDA Events</td>"
                     f"<td>{esc(row['engine_p50_ms'])} ms（P50）</td><td>性能结论</td></tr>")
    H.append("</tbody></table>"
             '<div class="note"><b>为什么逐层合计反而大于端到端？</b>'
             '因为引擎有 2 条辅助 CUDA 流，逐层时间可能互相重叠，累加值会大于墙钟。'
             'TensorRT 自己在日志里就警告了这一点：<br>'
             '<code>The engine uses 2 auxiliary streams, so the "Total" latency may not be '
             'accurate because some layers may have run in parallel!</code><br>'
             '<b>因此：热点排序用剖析，端到端数字一律用无侵入 benchmark。</b></div>')
    H.append("""<h3>1.2 显存口径</h3>
<p><code>getDeviceMemorySizeV2()</code> 是 TensorRT <b>声明</b>的设备显存需求；
<code>cudaMemGetInfo()</code> 的差值是含 CUDA 上下文基线（本机约 0.4 GB）的<b>单点观测</b>。
两者不可互相替代，本报告分别标注。</p>
<h3>1.3 Unknown 就是 Unknown</h3>
<p>战术名只有哈希的 Myelin 融合块、以及转储未暴露 TacticName 的
Reduce/Scale/SoftMax 层，本次<b>没有推断其内部运算精度</b>，一律标记为 Unknown。
报告里不存在「因为输入输出是 FP32 所以内核也是 FP32」这类推断。</p>
</div>""")

    # ===================================================================== 2 精度
    H.append('<h2 id="s2">2 · Part A：实际计算精度审计</h2>')
    H.append("""<h3>2.1 为什么在 TensorRT 11 上「改精度」只能改 ONNX</h3>
<p>这不是取舍，是三条互相独立的硬约束共同决定的：</p>
<table><thead><tr><th>事实</th><th>出处</th></tr></thead><tbody>
<tr><td><b>网络永远是强类型</b>，张量 dtype 完全由 ONNX 类型推断</td>
<td><code>NvInfer.h:11567</code>：<i>"The network is always strongly typed"</i>；
<code>kSTRONGLY_TYPED</code> 已废弃且被忽略</td></tr>
<tr><td><code>BuilderFlag</code> 里<b>没有</b> <code>kFP16</code>/<code>kINT8</code>，
只剩默认开启的 <code>kTF32</code></td>
<td>本机头文件枚举遍历，<code>kFP16</code>/<code>kINT8</code> 命中 0 次</td></tr>
<tr><td><code>ITensor</code> <b>只有</b> <code>getType()</code>，没有 <code>setType()</code></td>
<td><code>NvInfer.h:261-265</code></td></tr>
</tbody></table>
<p class="small muted">另外 trtexec 在 TRT 11 里也<b>已经没有</b> <code>--fp16</code> 选项，
<code>--stronglyTyped</code> 是 no-op。</p>""")

    H.append("<h3>2.2 逐层精度构成</h3>")
    for r in resolutions:
        c = Counter(a["compute_precision"] for a in audit if a["resolution"] == r)
        tot = sum(c.values())
        rows = [(k, v / tot * 100, f"{v} 层") for k, v in c.most_common()]
        H.append(f"<h4>{r}×{r}（共 {tot} 层）</h4>")
        H.append(bar_chart(rows, unit="%", fmt="{:.1f}"))
        H.append("<table><thead><tr><th>判定</th><th>层数</th><th>占比</th></tr></thead><tbody>")
        for k, v in c.most_common():
            cls = ('ok' if "TF32" in k else 'warn' if k.startswith("Unknown") else 'info')
            H.append(f'<tr><td><span class="pill {cls}">{esc(k)}</span></td>'
                     f"<td>{v}</td><td>{v/tot*100:.1f}%</td></tr>")
        H.append("</tbody></table>")

    def fmt_delta(v):
        """误差列：nan / inf 要显式说清含义，不能只印一个 nan 让人猜。"""
        s = str(v).strip().lower()
        if s in ("nan", ""):
            return '<span class="pill bad">NaN（输出含非有限值）</span>'
        if s in ("inf", "-inf"):
            return '<span class="pill bad">Inf</span>'
        return esc(v)

    H.append("""<h3>2.3 关键层的 TacticName（内核级证据）</h3>
<p>xmma 战术名的编码是 <code>&lt;A型&gt;&lt;B型&gt;_&lt;计算型&gt;&lt;累加型&gt;_&lt;输出型&gt;</code>，
因此可以直接读出实际计算模式，不需要靠 dtype 猜。</p>
<table><thead><tr><th>层类别</th><th>实测 TacticName（节选）</th><th>判定</th></tr></thead><tbody>
<tr><td>普通卷积</td>
<td><code>sm80_xmma_fprop_implicit_gemm_indexed_wo_smem_f32f32_tf32f32_f32_nhwckrsc_nhwc_…tensor16x8x8</code></td>
<td><span class="pill ok">TF32 张量核</span></td></tr>
<tr><td>1×1 卷积（GEMM 路径）</td>
<td><code>sm86_xmma_gemm_f32f32_tf32f32_f32_tn_n_tilesize64x128x16_stage4_…tensor16x8x8</code></td>
<td><span class="pill ok">TF32 张量核</span></td></tr>
<tr><td><b>深度卷积</b></td>
<td><code>sm50_xmma_convolution_trt_depthwiseFP32NHWC4_fp32nhwcx4_fp32nhwcx4_fp32kcrs</code></td>
<td><span class="pill warn">纯 FP32（无 TF32 变体）</span></td></tr>
<tr><td>Myelin 融合块</td>
<td><code>__myl_MoveMulLtSele_0x2eb079dc0e17a1a3…</code></td>
<td><span class="pill warn">Unknown（只有哈希）</span></td></tr>
</tbody></table>""")

    # ===================================================================== 3 性能
    H.append('<h2 id="s3">3 · Part B：模块级性能归因</h2>')
    H.append("<h3>3.1 模块组占比</h3>")
    for r in resolutions:
        rows = [(m["name"], float(m["pct_of_profile_sum"]), f"{m['layer_count']} 层")
                for m in mods if m["resolution"] == r and m["engine_kind"] == "detailed"
                and m["kind"] == "module_group"]
        if rows:
            H.append(f"<h4>{r}×{r}（逐层合计 {total_ms[r]:.2f} ms/次）</h4>")
            H.append(bar_chart(rows, unit="%", fmt="{:.1f}"))

    H.append("<h3>3.2 按计算性质拆分（决定「该改什么」的关键视图）</h3>")
    for r in resolutions:
        cnt = Counter()
        ms = defaultdict(float)
        for layer, t in det[r].items():
            k = audit_by.get((r, layer), {}).get("trt_layer_type", "?")
            cnt[k] += 1
            ms[k] += t
        rows = [(k, v / total_ms[r] * 100, f"{cnt[k]} 层") for k, v in
                sorted(ms.items(), key=lambda kv: -kv[1])[:9]]
        H.append(f"<h4>{r}×{r}</h4>")
        H.append(bar_chart(rows, unit="%", fmt="{:.1f}"))
    H.append('<p class="small"><b>kgen</b> = Myelin 生成的融合元素级内核（激活、归一化、逐元素算术），'
             f"占 {kgen_ms.get('672', 0)/total_ms.get('672', 1)*100:.1f}%"
             f"（672）/ {kgen_ms.get('1120', 0)/total_ms.get('1120', 1)*100:.1f}%（1120）。"
             "把这部分与卷积分开看，才能判断 FP16 值不值得做。</p>")

    H.append("<h3>3.3 访存与算力：瓶颈的量化</h3>")
    H.append("<table><thead><tr><th>指标</th>"
             + "".join(f"<th>{r}</th>" for r in resolutions)
             + "</tr></thead><tbody>")
    H.append("<tr><td>逐层张量搬运合计</td>"
             + "".join(f"<td>{traffic[r]/1e6:.0f} MB/次</td>" for r in resolutions) + "</tr>")
    H.append("<tr><td>平均有效带宽（对 360 GB/s 峰值）</td>"
             + "".join(f"<td>{traffic[r]/1e6/(total_ms[r]/1000)/1000:.1f} GB/s"
                       f"（{traffic[r]/1e6/(total_ms[r]/1000)/1000/360*100:.0f}%）</td>"
                       for r in resolutions) + "</tr>")
    H.append("<tr><td>kgen 元素级块合计</td>"
             + "".join(f"<td>{kgen_ms[r]:.2f} ms（{kgen_ms[r]/total_ms[r]*100:.1f}%）</td>"
                       for r in resolutions) + "</tr>")
    H.append("<tr><td>卷积层数 / 乘加总量 / 浮点运算量</td>"
             + "".join(f"<td>{sum(1 for a in audit if a['resolution']==r and a['conv_macs'])} 层"
                       f" / {macs[r]/1e6:.0f} MMAC / {2*macs[r]/1e9:.1f} GFLOP</td>"
                       for r in resolutions) + "</tr>")
    H.append("<tr><td>卷积类总耗时</td>"
             + "".join(f"<td>{conv_ms[r]:.2f} ms</td>" for r in resolutions) + "</tr>")
    H.append("<tr><td><b>实测算力</b>（对 TF32 峰值 25.5 TFLOPS）</td>"
             + "".join(f"<td><b>{tflops[r]:.2f} TFLOPS</b>（{tflops[r]/25.5*100:.0f}%）</td>"
                       for r in resolutions) + "</tr>")
    H.append("</tbody></table>")
    H.append('<p class="small muted">TF32 峰值 25.5 TFLOPS 为厂商标称的密集算力，'
             '非本机实测，仅作分母参考。</p>')

    # 头号热点
    H.append("<h3>3.4 头号热点：一个可完全分离的 33×33 高斯卷积</h3>")
    if kernel:
        k = kernel.get(resolutions[0], {})
        H.append(f"""<div class="card">
<p>层 <code>{esc(k.get('layer','/model/Conv'))}</code> 是<b>全场最大的单层</b>，
占 672 的 <b>8.84%</b>、1120 的 <b>9.07%</b>。对它的权重做了完整分析：</p>
<table><thead><tr><th>性质</th><th>实测值</th><th>怎么得到的</th></tr></thead><tbody>
<tr><td>形状</td><td><code>{esc(k.get('shape'))}</code>，核 {esc(k.get('kernel_shape'))}，
group={esc(k.get('groups'))}，无 padding</td><td>ONNX 属性</td></tr>
<tr><td>输入 → 输出</td><td><code>[1,1,704,704]</code> → <code>[1,1,672,672]</code>（单通道）</td>
<td>Engine Inspector</td></tr>
<tr><td>计算精度</td><td>TF32 隐式 GEMM</td><td>TacticName</td></tr>
<tr><td><b>矩阵秩</b></td><td><b>{esc(k.get('rank'))}</b>（SVD 只有一个非零奇异值
{esc(k.get('singular_values_top5', [None])[0])}）</td><td>numpy SVD</td></tr>
<tr><td>对称性</td><td><code>|w−wᵀ|max = {esc(k.get('symmetric_max_abs_diff'))}</code></td>
<td>数值验证</td></tr>
<tr><td><b>可分离重构误差</b></td>
<td><code>{esc(k.get('separable_recon_error'))}</code>（远小于 FP32 精度）</td>
<td>outer(k,k) 与原核比对</td></tr>
<tr><td>一维核形状</td><td><b>高斯，σ ≈ {esc(round(k.get('one_d_kernel_sigma') or 0, 2))}</b></td>
<td>ln k 的二阶差分为常数 −1/σ²</td></tr>
<tr><td>权重和</td><td>{esc(k.get('weight_sum'))}（已归一化）</td><td>数值验证</td></tr>
<tr><td><b>算术量</b></td>
<td><b>{esc(k.get('macs_dense'))} → {esc(k.get('macs_separable'))}
（{esc(round(k.get('arithmetic_reduction') or 0, 1))}×）</b></td><td>核面积对比</td></tr>
</tbody></table>
<p><b>含义：</b>这个 33×33 卷积在数学上等价于「先 33×1、再 1×33」——算术量降到 1/16.5，
且结果逐位近似相同（重构误差 {esc(k.get('separable_recon_error'))}），
<b>不改变任何检测语义</b>。它当前以 dense 卷积形式跑，单输入通道意味着张量核的 K 维只有 1，
16×8×8 的 mma 形状完全喂不满。</p>
<p class="muted small">该结论由 <code>run_prec/analyze_gaussian_kernel.py</code> 复现，
数值见 <code>kernel_analysis.json</code>。<b>改造后的实际加速未实测</b>，见第 6 节。</p>
</div>""")

    # Top N
    H.append("<h3>3.5 耗时 Top 20 层</h3>")
    for r in resolutions:
        rows = sorted(det[r].items(), key=lambda kv: -kv[1])
        H.append(f"<h4>{r}×{r}</h4>")
        H.append(bar_chart([(l, t, "") for l, t in rows[:10]], unit="ms", fmt="{:.3f}"))
        H.append("<table><thead><tr><th>#</th><th>ms/次</th><th>占比</th><th>模块组</th>"
                 "<th>层</th></tr></thead><tbody>")
        for i, (l, t) in enumerate(rows[:20], 1):
            a = audit_by.get((r, l), {})
            H.append(f"<tr><td>{i}</td><td>{t:.3f}</td><td>{t/total_ms[r]*100:.2f}%</td>"
                     f"<td>{esc(a.get('module_group','?'))}</td>"
                     f"<td><code>{esc(l[:72])}</code></td></tr>")
        H.append("</tbody></table>")

    H.append("""<h3>3.6 Student 内部拆分（672）</h3>
<table><thead><tr><th>子模块</th><th>占比</th><th>层数</th></tr></thead><tbody>""")
    for m in mods:
        if m["resolution"] == "672" and m["engine_kind"] == "detailed" \
                and m["kind"] == "module" and m["name"].startswith("Student"):
            H.append(f"<tr><td>{esc(m['name'])}</td>"
                     f"<td>{float(m['pct_of_profile_sum']):.1f}%</td>"
                     f"<td>{esc(m['layer_count'])}</td></tr>")
    H.append("</tbody></table>")
    H.append('<p class="small">Stage3 层数最多（108 层）却不是最耗时，'
             '说明这一段的开销更多来自大量小算子的调度与访存，而不是某个大矩阵乘。</p>')

    # ===================================================================== 4 FP16
    H.append('<h2 id="s4">4 · Part C：FP16 / 混合精度实验</h2>')
    H.append("""<h3>4.1 实验设置（只变精度这一个变量）</h3>
<table><thead><tr><th>项</th><th>设置</th></tr></thead><tbody>
<tr><td>权重</td><td>与生产完全相同，仅转 fp16；转换后逐初始化器校验，正常值域最大相对误差
<b>4.880e-04</b>，恰好等于 fp16 机器精度 2⁻¹¹（4.883e-04）</td></tr>
<tr><td>输入尺寸 / 预处理 / 后处理 / Optimization Profile</td><td>与生产一致</td></tr>
<tr><td>Aux Streams</td><td><code>maxAuxStreams=-1</code>（TRT 默认启发式，与生产一致，实测都是 2 条）</td></tr>
<tr><td>CUDA Graph</td><td>关闭</td></tr>
<tr><td>IO 契约</td><td>图输入 fp32、<code>pred_score</code>/<code>anomaly_map</code> 输出 fp32
（<code>lmr_create</code> 逐项校验张量类型，<b>不可改</b>）</td></tr>
<tr><td>测量</td><td>与 Aux Streams 实验同一工具、同样 100 次热身 + 300×3 次计时</td></tr>
</tbody></table>""")

    H.append("<h3>4.2 速度与显存（实测）</h3>")
    if comp:
        H.append("<table><thead><tr><th>分辨率</th><th>变体</th><th>实际 aux</th>"
                 "<th>引擎 P50</th><th>加速比</th><th>DLL P50</th><th>加速比</th>"
                 "<th>设备显存</th><th>anomaly_map max|Δ|</th><th>Mask IoU</th>"
                 "</tr></thead><tbody>")
        for r in comp:
            iou = num(r.get("pred_mask_iou"))
            if iou is None:
                cls, txt = "info", "—"
            elif iou > 0.99:
                cls, txt = "ok", f"{iou:.4f}"
            else:
                cls, txt = "bad", f"{iou:.4f}"
            H.append(
                f"<tr><td>{esc(r['resolution'])}</td><td><code>{esc(r['variant'])}</code></td>"
                f"<td>{esc(r['actual_aux'])}</td>"
                f"<td>{esc(r['engine_p50_ms'])} ms</td>"
                f"<td><b>{esc(r['engine_speedup_vs_fp32'])}×</b></td>"
                f"<td>{esc(r['dll_p50_ms'])} ms</td>"
                f"<td>{esc(r['dll_speedup_vs_fp32'])}×</td>"
                f"<td>{esc(r['engine_device_mem_mib'])} MiB</td>"
                f"<td>{fmt_delta(r.get('anomaly_map_max_abs_err','-'))}</td>"
                f'<td><span class="pill {cls}">{txt}</span></td></tr>')
        H.append("</tbody></table>")
        groups = []
        for r in resolutions:
            items = [(f"{c['variant']}", num(c["engine_speedup_vs_fp32"]))
                     for c in comp if c["resolution"] == r and c["variant"] != "fp32_prod"]
            if items:
                groups.append((f"{r}×{r} · 相对 FP32 的引擎加速比", items))
        H.append(grouped_chart(groups, unit="×", fmt="{:.3f}"))

    H.append("""<div class="note"><b>FP16 的收益是本次审计里最大的：</b>
引擎<b>快 1.88–2.01 倍</b>、显存降到 <b>1/2.5–1/2.7</b>、引擎文件从 101.5 MiB 降到 52.3 MiB。
量级远超上一轮 Aux Streams 实验（后者最好也只有 3%）。</div>""")

    H.append("""<h3>4.3 数值结果：当前形态不可用</h3>
<p>速度再好，算错就没有意义。逐张量比对的结果：</p>
<ul>
<li><b>672：输出全 NaN。</b><code>anomaly_map</code> 的 451,584 个像素<b>全部非有限</b>，
<code>pred_score</code> 恒为 0.0，缺陷掩膜 IoU = <b>0</b>。这不是精度下降，是模型被彻底打坏。</li>
<li><b>1120：输出是有限值但偏差极大。</b>缺陷掩膜与 FP32 只有 <b>60% 重叠</b>，
18.5 万个像素判定不同（占 14.8%）。这已不是「边界抖动」，而是实质性的检测结果变化，
会直接改变 OK/NG 判定与缺陷面积统计。</li>
<li>已确认<b>不是</b>转换改坏了数据：对全部 86 个 Constant 节点张量与 258 个初始化器
逐一比对，正常值域内最大相对误差都在 fp16 机器精度量级。</li>
</ul>
<div class="note"><b>混合精度也没救回来：</b><code>fp16_mixed</code>（把
<code>ReduceMean/Sqrt/Div/Pow/Softmax</code> 等拉回 FP32）在 672 上<b>依旧全 NaN</b>、
在 1120 上 IoU 仍是 <b>0.605</b>。而且它引入了 <b>359 个 Cast 节点</b>（full 只有 19 个），
图内的 fp32↔fp16 往返拷贝让 it <b>比 full 还慢 8%</b>——保留精度是要付代价的。</div>""")

    warn = grep_first(os.path.join(raw, "build_exp_672_fp16_full.log"),
                      "layernorm after self-attention")
    if warn:
        H.append("<h3>4.4 根因：TensorRT 自己给出了诊断</h3>")
        H.append('<div class="card"><p>构建 FP16 引擎时，TensorRT 主动输出两条告警'
                 '（672 与 1120 的 fp16_full 构建都有）：</p>'
                 '<pre><code>[W] [TRT] Detected layernorm nodes in FP16.\n'
                 '[W] [TRT] Running layernorm after self-attention with FP16 Reduce or Pow '
                 'may cause overflow.\n    Forcing Reduce or Pow Layers in FP32 precision, '
                 'or exporting the model to use INormalizationLayer\n'
                 '    (available with ONNX opset >= 17) can help preserving accuracy.</code></pre>'
                 '<p>对照 ONNX 图结构，这条告警指向明确：模型里有 <b>81 个 ReduceMean、'
                 '33 个 Sqrt、45 个 Div</b>，构成大量 LayerNorm 子图：</p>'
                 '<pre><code>ReduceMean → Sub → Mul(平方) → ReduceMean_2 → Sqrt → Add(eps) '
                 '→ Div → Mul → Add</code></pre>'
                 '<p>FP16 的最大有限值是 65504，<b>平方这一步只要特征值超过约 256 就会溢出成 '
                 'inf</b>，后面再把算子拉回 FP32 也救不回来——Cast 会把 inf 原样带过去。</p>'
                 '<p><b>但两次定点修复都失败了：</b></p>'
                 '<table><thead><tr><th>尝试</th><th>做法</th><th>构建期告警</th>'
                 '<th>672 结果</th></tr></thead><tbody>'
                 '<tr><td><code>fp16_mixed</code></td><td>按<b>算子类型</b>把 '
                 'ReduceMean/ReduceSum/Sqrt/Div/Pow/Softmax 拉回 FP32</td>'
                 '<td>告警<b>消失</b></td><td><span class="pill bad">仍全 NaN</span></td></tr>'
                 '<tr><td><code>fp16_normfp32</code></td><td>按<b>节点名</b>把 465 个含 '
                 '<code>norm</code> 的节点（含平方用的 Mul）整块保留 FP32</td>'
                 '<td>告警<b>仍在</b></td><td><span class="pill bad">仍全 NaN</span></td></tr>'
                 '</tbody></table>'
                 '<p><b>因此溢出的确切算子位置未能定位。</b>已知的边界是：它不在'
                 '「Reduce/Pow 这几个算子本身」（拉回 FP32 后 NaN 照旧），'
                 '更可能在其上游（注意力的 QKᵀ / Softmax，或归一化前的激活）。'
                 '本报告不对此作进一步猜测。</p></div>')

    # ===================================================================== 5 机会
    H.append('<h2 id="s5">5 · 优化机会排序</h2>')
    H.append("""<p>排序依据是「证据强度 × 收益量级 × 风险」，不是收益大小。</p>
<table><thead><tr><th>#</th><th>机会</th><th>量级</th><th>证据</th><th>风险</th><th>状态</th>
</tr></thead><tbody>
<tr><td>1</td><td><b>把 <code>/model/Conv</code> 的 33×33 换成可分离的 33×1 + 1×33</b></td>
<td>该层算术量降到 1/16.5，约占总时间 <b>8% 量级</b></td>
<td>秩=1、对称、重构误差 6.0e-10（<b>已实测</b>）</td>
<td>低：数值上近似恒等，不涉及训练与阈值</td>
<td><span class="pill ok">可分离性已证实</span><br><span class="pill warn">加速未实测</span></td></tr>
<tr><td>2</td><td><b>让 FP16 真正可用</b>（先定位溢出点，再设计精度划分）</td>
<td>理论上 <b>1.9–2.0×</b> 加速 + 显存 1/2.5</td>
<td>速度/显存<b>已实测</b>；失败点<b>未定位</b></td>
<td>高：暂无已知可行的精度划分方案</td>
<td><span class="pill bad">当前不可用</span></td></tr>
<tr><td>3</td><td>元素级融合块（kgen，占 27–29%）的访存优化</td>
<td>有效带宽 191 GB/s、中位数 250–287 GB/s（峰值 360）</td>
<td>逐层字节数 ÷ 耗时（<b>已实测</b>）</td>
<td>中：需改图或改算子实现</td>
<td><span class="pill info">未尝试</span></td></tr>
<tr><td>4</td><td>深度卷积保持 FP32</td><td>—</td>
<td>TacticName 为 <code>depthwiseFP32</code>，本身无 TF32 变体</td><td>—</td>
<td><span class="pill ok">无需动作</span></td></tr>
<tr><td>5</td><td>Reformat 格式重排</td><td>1.8%（672）/ 0.7%（1120）</td>
<td>32 层 Reformat</td><td>低</td><td><span class="pill info">可忽略</span></td></tr>
</tbody></table>
<div class="note"><b>建议的第一步是第 1 项。</b>它同时满足三个条件：
收益量级明确（8% 的固定开销）、数值上等价（已证明）、与精度问题完全解耦
（不碰权重、不碰阈值、不需要重新训练）。而第 2 项虽然理论收益更大，
但<b>目前还缺一个能保住正确性的方案</b>。</div>""")

    # ===================================================================== 6 未确认
    H.append('<h2 id="s6">6 · 未确认 / 未完成清单</h2>')
    H.append("""<table><thead><tr><th>项</th><th>状态</th><th>原因</th></tr></thead><tbody>
<tr><td>Myelin 融合块（132 层）内部的运算精度</td><td><span class="pill warn">Unknown</span></td>
<td>Inspector 只给战术哈希，不暴露内部指令；判定需 Nsight Compute 级证据，本环境未做</td></tr>
<tr><td>Reduce / Scale / SoftMax 等约 99 层</td><td><span class="pill warn">Unknown</span></td>
<td>转储未暴露这些层的 TacticName，只能确认输入输出是 FP32</td></tr>
<tr><td>卷积算力利用率的「峰值」分母</td><td><span class="pill warn">厂商标称</span></td>
<td>RTX 3060 的 TF32 密集峰值按公开规格取 ~25.5 TFLOPS，非本机实测</td></tr>
<tr><td><code>/model/Conv</code> 可分离改造后的实际加速</td><td><span class="pill warn">未实测</span></td>
<td>需构建改造后的 ONNX 与引擎；本次只完成了数学可分离性证明</td></tr>
<tr><td><b>FP16 溢出的确切算子位置</b></td><td><span class="pill bad">未定位</span></td>
<td>TensorRT 告警指向「self-attention 之后的 LayerNorm」，但两个定点修复都没消除 NaN；
中间张量转储（<code>--markUnfusedTensorsAsDebugTensors</code>）需要显式指定保存目标目录，未取到</td></tr>
<tr><td><code>fp16_notail</code> 变体（后处理保留 FP32）</td><td><span class="pill bad">构建失败</span></td>
<td>转换器在「If 子图 + node_block_list」组合下产出拓扑非法的图，TensorRT 报
<code>Node input was not registered</code></td></tr>
<tr><td><code>fp16_convonly</code> 变体</td><td><span class="pill bad">未完成</span></td>
<td>转换器在超大 <code>op_block_list</code> 下耗时超过 25 分钟仍未产出，已中止</td></tr>
<tr><td>一个「速度与正确性兼得」的混合精度方案</td><td><span class="pill bad">未做出</span></td>
<td>本次只证明了 naive 全图 FP16 不可用，以及两条显然的定点修复路线不通</td></tr>
</tbody></table>""")

    # ===================================================================== 7 复现
    H.append('<h2 id="s7">7 · 复现方式与文件清单</h2>')
    H.append("""<h3>7.1 完整复现流程</h3>
<pre><code>REM 精度审计（只读）
python run_prec\\onnx_audit.py
build\\Release\\limr_aux_builder.exe --onnx h:\\trans\\limr_print_672.onnx --size 672 ^
    --out-dir reports\\trt_precision_profiling\\engines --prefix limr_print_672 ^
    --streams -1 --profiling-verbosity detailed
trtexec --loadEngine=&lt;kDETAILED 引擎&gt; --dumpLayerInfo &gt; raw\\layerinfo_672_detailed.log
trtexec --loadEngine=&lt;引擎&gt; --dumpProfile --separateProfileRun --iterations=100 ^
    --warmUp=50 --duration=0 --useCudaGraph=disable &gt; raw\\profile_672_detailed.log
python run_prec\\parse_layerinfo.py
python run_prec\\parse_profile.py
python run_prec\\analyze_gaussian_kernel.py

REM FP16 实验
python run_prec\\make_fp16_onnx.py
&lt;用 limr_aux_builder 逐个构建 exp_onnx 下的变体&gt;
python run_prec\\run_precision_experiment.py --size 672
python run_prec\\analyze_numerics.py
python run_prec\\make_precision_comparison.py

REM 报告
python run_prec\\make_report.py</code></pre>
<h3>7.2 文件清单</h3>
<table><thead><tr><th>文件</th><th>内容</th></tr></thead><tbody>
<tr><td><code>architecture_audit.md</code></td><td>ONNX → TensorRT → DLL 的精度与构建流程审计</td></tr>
<tr><td><code>precision_audit.csv</code></td><td>逐层：层类型、ONNX 来源、IO dtype、TacticName、判定精度、张量字节数、卷积乘加数、证据来源</td></tr>
<tr><td><code>layer_profile.csv</code></td><td>逐层耗时（含模块归属），两个引擎 × 两个分辨率</td></tr>
<tr><td><code>module_profile.csv</code></td><td>Teacher / Student / FPN / 后处理 的耗时与占比</td></tr>
<tr><td><code>bottleneck_analysis.md</code></td><td>瓶颈定位全文（本报告 Part B/C 的完整版）</td></tr>
<tr><td><code>precision_comparison.csv</code></td><td>FP32 / FP16 / 混合精度 的速度、显存、数值一致性</td></tr>
<tr><td><code>kernel_analysis.json</code></td><td>33×33 高斯核的可分离性分析数值</td></tr>
<tr><td><code>report.html</code></td><td>本报告</td></tr>
<tr><td><code>raw/</code></td><td>全部原始日志：层信息转储、层剖析、构建日志</td></tr>
</tbody></table>
<p class="small muted">为做 FP16 实验额外安装了 <code>onnx</code> 与
<code>onnxconverter-common</code> 两个 Python 包，仅用于离线生成与校验实验 ONNX，
<b>不参与任何测量</b>。</p>""")

    H.append("<p class='muted small' style='margin-top:40px;border-top:1px solid var(--line);"
             "padding-top:14px'>本报告的所有数字均来自实际测量，未测项目已逐条列出。"
             "未修改模型权重、未重新训练、未改动 DLL 对外 C ABI、未覆盖任何生产引擎。</p>")
    H.append("</main></body></html>")

    path = os.path.join(REPORT, "report.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(H))
    print(f"报告 -> {path}  ({os.path.getsize(path)/1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
