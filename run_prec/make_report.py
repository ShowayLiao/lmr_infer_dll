#!/usr/bin/env python3
"""make_report.py - 汇成中文离线分析报告 reports/trt_precision_profiling/report.html。

只读 CSV 与 markdown，不产生任何测量值。报告不引用任何外部资源（无 CDN、无外链），
可离线直接打开。

用法：
    python run_prec/make_report.py
"""
import csv
import html
import os
import re
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPORT = os.path.join(ROOT, "reports", "trt_precision_profiling")
OUT = os.path.join(REPORT, "out")

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding=_s.encoding or "utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def esc(v):
    return html.escape(str(v))


def svg_bars(rows, unit="ms", fmt="{:.2f}"):
    if not rows:
        return '<p class="muted">（无数据）</p>'
    vmax = max((r[1] for r in rows if isinstance(r[1], (int, float))), default=1.0) or 1.0
    bar_h, gap, label_w, width = 26, 10, 200, 720
    plot_w = width - label_w - 110
    height = len(rows) * (bar_h + gap) + 10
    p = [f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" class="chart">']
    for i, (label, value, sub) in enumerate(rows):
        y = i * (bar_h + gap) + 5
        w = max(2, plot_w * value / vmax) if isinstance(value, (int, float)) else 0
        p.append(f'<text x="0" y="{y + bar_h*0.7}" class="chart-label">{esc(label)}</text>')
        p.append(f'<rect x="{label_w}" y="{y}" width="{plot_w}" height="{bar_h}" class="chart-track" rx="3"/>')
        if w:
            p.append(f'<rect x="{label_w}" y="{y}" width="{w:.1f}" height="{bar_h}" class="chart-bar" rx="3"/>')
        txt = "n/a" if not isinstance(value, (int, float)) else f"{fmt.format(value)} {unit}"
        if sub:
            txt += f"  ({sub})"
        p.append(f'<text x="{label_w + plot_w + 8}" y="{y + bar_h*0.7}" class="chart-value">{esc(txt)}</text>')
    p.append("</svg>")
    return "\n".join(p)


def md_section(path, upto=None):
    if not os.path.exists(path):
        return '<p class="muted">（缺少文档）</p>'
    txt = open(path, encoding="utf-8").read()
    if upto:
        i = txt.find(upto)
        if i > 0:
            txt = txt[:i]
    return md_section_text(txt)


def md_section_text(txt):
    # 极简 markdown 渲染：标题/表格/列表/加粗/代码
    out, in_table = [], False
    for line in txt.splitlines():
        s = line.rstrip()
        if s.startswith("|"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            if all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                continue
            tag = "th" if not in_table else "td"
            if not in_table:
                out.append("<table><thead><tr>")
                in_table = True
            else:
                out.append("<tr>")
            out.append("".join(f"<{tag}>{esc(c)}</{tag}>" for c in cells))
            out.append("</tr>" + ("</thead><tbody>" if len(out) and "thead" in out[-1] else ""))
            continue
        if in_table:
            out.append("</tbody></table>")
            in_table = False
        if s.startswith("#"):
            lvl = min(len(s) - len(s.lstrip("#")), 4)
            out.append(f"<h{lvl+2}>{esc(s.lstrip('# ').strip())}</h{lvl+2}>")
        elif s.startswith("- ") or s.startswith("* "):
            out.append(f"<li>{esc(s[2:])}</li>")
        elif s.strip() == "":
            out.append("")
        else:
            body = esc(s)
            body = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", body)
            body = re.sub(r"`(.+?)`", r"<code>\1</code>", body)
            out.append(f"<p>{body}</p>")
    if in_table:
        out.append("</tbody></table>")
    # 把连续的 <li> 包进 <ul>
    res, buf = [], []
    for o in out:
        if o.startswith("<li>"):
            buf.append(o)
        else:
            if buf:
                res.append("<ul>" + "".join(buf) + "</ul>")
                buf = []
            res.append(o)
    if buf:
        res.append("<ul>" + "".join(buf) + "</ul>")
    return "\n".join(res)


def main():
    bench = read_csv(os.path.join(OUT, "precision_benchmark.csv"))
    comp = read_csv(os.path.join(REPORT, "precision_comparison.csv"))
    mods = read_csv(os.path.join(REPORT, "module_profile.csv"))
    audit = read_csv(os.path.join(REPORT, "precision_audit.csv"))
    layers = read_csv(os.path.join(REPORT, "layer_profile.csv"))

    agg = defaultdict(list)
    for r in bench:
        agg[(r["resolution"], r["id"], r["mode"])].append(r)

    parts = ["""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>LiMR TensorRT 实际计算精度审计与模块级性能分析</title><style>
:root{--ink:#1a1d21;--muted:#6b7280;--line:#e5e7eb;--accent:#2563eb;--bad:#b91c1c;--ok:#15803d;--warn:#b45309}
*{box-sizing:border-box}
body{margin:0;background:#f7f8fa;color:var(--ink);font:15px/1.75 "Microsoft YaHei","PingFang SC",system-ui,sans-serif}
main{max-width:1120px;margin:0 auto;padding:32px 24px 96px}
h1{font-size:25px;margin:0 0 6px}
h2{font-size:19px;margin:38px 0 12px;padding-bottom:6px;border-bottom:2px solid var(--line)}
h3{font-size:16px;margin:22px 0 8px;color:#374151}
h4{font-size:15px;margin:16px 0 6px;color:#4b5563}
.sub{color:var(--muted);margin:0 0 22px;font-size:14px}
.card{background:#fff;border:1px solid var(--line);border-radius:10px;padding:18px 20px;margin:14px 0}
table{border-collapse:collapse;width:100%;font-size:14px;margin:10px 0}
th,td{border:1px solid var(--line);padding:7px 10px;text-align:right}
th:first-child,td:first-child{text-align:left}
thead th{background:#f3f4f6;font-weight:600}
tbody tr:nth-child(even){background:#fafbfc}
code{font-family:Consolas,"Cascadia Mono",monospace;font-size:13px;background:#f3f4f6;padding:1px 5px;border-radius:4px}
.chart-label{font-size:13px;fill:#374151}
.chart-value{font-size:13px;fill:#111827;font-variant-numeric:tabular-nums}
.chart-track{fill:#eef1f5}
.chart-bar{fill:#2563eb}
.muted{color:var(--muted)}
.pill{display:inline-block;padding:1px 8px;border-radius:999px;font-size:12px}
.pill.ok{background:#dcfce7;color:var(--ok)}
.pill.bad{background:#fee2e2;color:var(--bad)}
.pill.warn{background:#fef3c7;color:var(--warn)}
.q{background:#fff;border-left:4px solid var(--accent);border-radius:0 8px 8px 0;padding:12px 16px;margin:10px 0}
</style></head><body><main>"""]

    parts.append("<h1>LiMR · TensorRT 实际计算精度审计与模块级性能分析</h1>")
    parts.append('<p class="sub">单 ONNX · 单 Engine · 未改动模型权重与网络结构 · '
                 'TensorRT 11.1.0 / CUDA 12.4 / RTX 3060 · 2026-10-15</p>')

    # ---------- 8 问速答 ----------
    parts.append("<h2>0. 八个问题速答</h2>")
    parts.append('<div class="q"><b>1. 当前生产 Engine 主要用 FP32 还是 FP16？</b><br>'
                 '<b>FP32 张量 + TF32 张量核计算，全图没有任何 FP16。</b>'
                 '证据：kDETAILED Inspector 显示所有设备张量 <code>Datatype: Float</code>；'
                 '所有卷积/GEMM 的 TacticName 都是 <code>..._f32f32_tf32f32_f32_...</code>；'
                 '深度卷积是 <code>depthwiseFP32</code>。文件名里的 <code>fp16</code> 只是缓存命名标签。</div>')
    parts.append('<div class="q"><b>2. Teacher / Student / FPN 哪个最耗时？</b><br>'
                 '<b>Student（encoder）</b>：672 占 <b>57.9%</b>、1120 占 <b>56.4%</b>；'
                 'Teacher 16.6%/17.4%，Decoder(FPN) 15.3%/15.8%，后处理 9.2%/9.4%。</div>')
    parts.append('<div class="q"><b>3. 最大瓶颈是 Conv、Attention、访存还是后处理？</b><br>'
                 '<b>是卷积，但它没被算力打满</b>：卷积类占 58–59% 的时间，然而实测算力只有 '
                 '<b>6.3 TFLOPS</b>（约 TF32 峰值的 25%）；元素级融合块另占 27–29%，'
                 '有效带宽已达峰值的 70–80%，是明确的访存受限。</div>')
    parts.append('<div class="q"><b>4. 高分辨率下瓶颈是否变化？</b><br>'
                 '<b>没有质变</b>。面积增 2.78×，耗时增 2.66×；各模块占比漂移均 &lt; 2 个百分点。</div>')
    parts.append('<div class="q"><b>5. 是否存在大量不必要的 Cast？</b><br>'
                 '<b>不存在</b>。图里只有 16 个 Cast，<b>全部是 →INT64 的形状/索引转换</b>，'
                 '精度相关的 Cast 为 <b>0</b>。</div>')
    parts.append('<div class="q"><b>6. FP16 / 混合精度是否值得尝试？</b><br>'
                 '<b>性能上非常值得，但当前形态不可用。</b>实测 FP16 引擎提速 <b>1.88×（672）/ '
                 '2.01×（1120）</b>、显存降到 1/2.5–1/2.7，<b>但输出全为 NaN</b>，'
                 'naive 全图转换直接把模型打坏。需要按数值特性做拆分，见第 5 节。</div>')
    parts.append('<div class="q"><b>7. 优先优化哪个模块？</b><br>'
                 '按"证据强度 × 收益"排序：<b>①</b> 后处理里那个 33×33 高斯卷积'
                 '（占 8.8%/9.1%，<b>已证明秩为 1、可完全分离</b>，算术量可降到 1/16.5）；'
                 '<b>②</b> 27–29% 的元素级融合块的访存；<b>③</b> Student 的 Stage1–Stage4。</div>')
    parts.append('<div class="q"><b>8. 已实测 vs 待验证？</b><br>'
                 '<b>已实测</b>：实际精度构成、模块耗时归因、访存与算力利用率、'
                 'FP16 的速度/显存/数值结果、高斯核的秩与可分离性。<br>'
                 '<b>待验证（明确标记为假设）</b>：可分离高斯改造后的真实加速；'
                 'FP16 失效的具体算子定位；Myelin 融合块的内部运算精度。</div>')

    # ---------- 1. 精度审计 ----------
    parts.append("<h2>1. 实际计算精度审计</h2>")
    if audit:
        import collections
        for res in sorted({a["resolution"] for a in audit}, key=int):
            c = collections.Counter(a["compute_precision"] for a in audit if a["resolution"] == res)
            tot = sum(c.values())
            parts.append(f"<h3>{res} 逐层计算精度构成（共 {tot} 层）</h3>")
            parts.append("<table><thead><tr><th>判定</th><th>层数</th><th>占比</th></tr></thead><tbody>")
            for k, v in c.most_common():
                cls = ' class="pill ok"' if "TF32" in k else (
                    ' class="pill warn"' if k.startswith("Unknown") else '')
                parts.append(f"<tr><td><span{cls}>{esc(k)}</span></td><td>{v}</td>"
                             f"<td>{v/tot*100:.1f}%</td></tr>")
            parts.append("</tbody></table>")
        parts.append('<p class="muted">逐层明细（含 TacticName、ONNX 来源、输入输出 dtype、'
                     '证据来源）见 <code>precision_audit.csv</code>。Unknown 项目未被推断为任何精度。</p>')

    # ---------- 2. 模块归因 ----------
    parts.append("<h2>2. 模块级耗时归因</h2>")
    for res in sorted({m["resolution"] for m in mods}, key=int):
        rows = [(m["name"], float(m["pct_of_profile_sum"]), f"{m['layer_count']} 层")
                for m in mods if m["resolution"] == res and m["engine_kind"] == "detailed"
                and m["kind"] == "module_group"]
        if rows:
            parts.append(f"<h3>{res}×{res} 模块组占比</h3>")
            parts.append(svg_bars(rows, unit="%", fmt="{:.1f}"))

    # ---------- 3. 热点层 ----------
    parts.append("<h2>3. 耗时 Top 20 层</h2>")
    for res in sorted({l["resolution"] for l in layers}, key=int):
        rows = [l for l in layers if l["resolution"] == res and l["engine_kind"] == "detailed"]
        rows.sort(key=lambda r: -float(r["total_ms"]))
        parts.append(f"<h3>{res}×{res}</h3>")
        parts.append("<table><thead><tr><th>#</th><th>ms/次</th><th>占比</th><th>模块组</th>"
                     "<th>层</th></tr></thead><tbody>")
        for i, r in enumerate(rows[:20], 1):
            parts.append(f"<tr><td>{i}</td><td>{float(r['total_ms'])/100:.3f}</td>"
                         f"<td>{float(r['pct_of_profile_sum']):.2f}%</td>"
                         f"<td>{esc(r['module_group'])}</td>"
                         f"<td><code>{esc(r['layer'][:70])}</code></td></tr>")
        parts.append("</tbody></table>")

    # ---------- 4. 精度对照 ----------
    parts.append("<h2>4. FP16 / 混合精度对照</h2>")
    if comp:
        parts.append("<table><thead><tr><th>分辨率</th><th>变体</th><th>实际 aux</th>"
                     "<th>引擎 P50 (ms)</th><th>加速比</th><th>DLL P50 (ms)</th>"
                     "<th>加速比</th><th>设备显存 (MiB)</th>"
                     "<th>anomaly_map max|Δ|</th><th>Mask IoU</th></tr></thead><tbody>")
        for r in comp:
            iou = r.get("pred_mask_iou", "-")
            try:
                ok = float(iou) > 0.99
            except (TypeError, ValueError):
                ok = False
            cls = ' class="pill bad"' if (iou != "-" and not ok) else ' class="pill ok"'
            parts.append(
                f"<tr><td>{esc(r['resolution'])}</td><td>{esc(r['variant'])}</td>"
                f"<td>{esc(r['actual_aux'])}</td>"
                f"<td>{esc(r['engine_p50_ms'])}</td><td>{esc(r['engine_speedup_vs_fp32'])}</td>"
                f"<td>{esc(r['dll_p50_ms'])}</td><td>{esc(r['dll_speedup_vs_fp32'])}</td>"
                f"<td>{esc(r['engine_device_mem_mib'])}</td>"
                f"<td>{esc(r.get('anomaly_map_max_abs_err','-'))}</td>"
                f"<td><span{cls}>{esc(iou)}</span></td></tr>")
        parts.append("</tbody></table>")
        parts.append('<p class="muted">加速比 &gt;1 表示比 FP32 基线快。'
                     'IoU 对比的是 pred_mask（模型自带缺陷掩膜）。</p>')
    else:
        parts.append('<p class="muted">（无对照数据）</p>')

    # ---------- 5. 结论文档 ----------
    parts.append("<h2>5. 瓶颈分析全文</h2>")
    parts.append('<div class="card">' + md_section(os.path.join(REPORT, "bottleneck_analysis.md"),
                                                   upto="## 6. 未能确认的部分") + "</div>")

    parts.append("<h2>6. 未能确认 / 未实测</h2>")
    bn = os.path.join(REPORT, "bottleneck_analysis.md")
    tail = ""
    if os.path.exists(bn):
        txt = open(bn, encoding="utf-8").read()
        i = txt.find("## 6. 未能确认")
        if i >= 0:
            tail = md_section_text(txt[i:])
    parts.append('<div class="card">' + (tail or '<p class="muted">（无）</p>') + "</div>")

    parts.append("</main></body></html>")
    path = os.path.join(REPORT, "report.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    print(f"报告 -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
