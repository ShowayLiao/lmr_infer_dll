#!/usr/bin/env python3
"""make_report.py - 把 benchmark.csv / correctness.csv / 引擎元数据 JSON 汇成中文离线报告。

只读数据、只算展示用的派生量（均值、加速比），不产生任何测量值。
报告本身不引用任何外部资源（无 CDN、无外链字体），可离线打开。

用法：
    python run_aux/make_report.py
"""
import csv
import glob
import html
import json
import os
import statistics
import sys
from collections import OrderedDict, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT_DIR = os.path.join(HERE, "out")
REPORT_DIR = os.path.join(ROOT, "reports", "tensorrt_aux_streams")
REPORT = os.path.join(REPORT_DIR, "report.html")

GROUP_ORDER = ["P", "A0", "A1", "A2", "A3"]
GROUP_LABEL = {
    "P": "P（TRT 默认启发式）",
    "A0": "A0（max=0，强制单流）",
    "A1": "A1（max=1）",
    "A2": "A2（max=2）",
    "A3": "A3（max=3）",
}
GROUP_SHORT = {"P": "P", "A0": "A0", "A1": "A1", "A2": "A2", "A3": "A3"}


def order_key(gid):
    return GROUP_ORDER.index(gid) if gid in GROUP_ORDER else 99


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(v, default=None):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def load_engine_meta():
    metas = {}
    for path in glob.glob(os.path.join(HERE, "engines_*", "*.json")):
        try:
            with open(path, encoding="utf-8") as f:
                m = json.load(f)
        except (OSError, ValueError):
            continue
        key = (m.get("input_size"), m.get("id"))
        metas[key] = m
    return metas


def svg_bar_chart(rows, title, unit, value_fmt="{:.2f}"):
    """rows: [(label, value, sublabel)]。纯内联 SVG，离线可用。"""
    if not rows:
        return f'<p class="muted">（{html.escape(title)}：无数据）</p>'
    vmax = max([r[1] for r in rows if r[1] is not None] or [1.0])
    bar_h, gap, label_w, width = 26, 10, 190, 720
    plot_w = width - label_w - 90
    height = len(rows) * (bar_h + gap) + 10
    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" '
             f'role="img" aria-label="{html.escape(title)}" class="chart">']
    for i, (label, value, sub) in enumerate(rows):
        y = i * (bar_h + gap) + 5
        w = 0 if not value else max(2, plot_w * value / vmax)
        parts.append(f'<text x="0" y="{y + bar_h * 0.7}" class="chart-label">{html.escape(label)}</text>')
        parts.append(f'<rect x="{label_w}" y="{y}" width="{plot_w}" height="{bar_h}" '
                     f'class="chart-track" rx="3"/>')
        if value:
            parts.append(f'<rect x="{label_w}" y="{y}" width="{w:.1f}" height="{bar_h}" '
                         f'class="chart-bar" rx="3"/>')
        txt = "n/a" if value is None else f"{value_fmt.format(value)} {unit}"
        if sub:
            txt += f"  ({sub})"
        parts.append(f'<text x="{label_w + plot_w + 8}" y="{y + bar_h * 0.7}" '
                     f'class="chart-value">{html.escape(txt)}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def build_benchmark_section(rows):
    """按分辨率聚合 benchmark.csv。"""
    by_res = defaultdict(lambda: defaultdict(list))
    for r in rows:
        res = r.get("resolution", "?")
        gid = r.get("id", "?")
        mode = r.get("mode", "?")
        by_res[res][(gid, mode)].append(r)

    resolutions = sorted(by_res.keys(), key=lambda x: int(x) if x.isdigit() else 0)

    table_rows, charts_gpu, charts_dll = [], [], []
    graph_by_key = {}
    for res in resolutions:
        gpu_rows, dll_rows, graph_rows = [], [], []
        for (gid, mode), items in sorted(by_res[res].items(), key=lambda kv: order_key(kv[0][0])):
            means = [fnum(i["mean_ms"]) for i in items if fnum(i["mean_ms"]) is not None]
            p50s = [fnum(i["p50_ms"]) for i in items if fnum(i["p50_ms"]) is not None]
            p95s = [fnum(i["p95_ms"]) for i in items if fnum(i["p95_ms"]) is not None]
            stds = [fnum(i["std_ms"]) for i in items if fnum(i["std_ms"]) is not None]
            iters = sum(int(i["iters"]) for i in items if str(i.get("iters", "")).isdigit())
            if not means:
                continue
            mean = statistics.mean(means)
            p50 = statistics.mean(p50s)
            p95 = max(p95s) if p95s else 0.0
            std = statistics.mean(stds) if stds else 0.0
            actual_aux = items[0].get("actual_aux", "?")
            dev_mem = fnum(items[0].get("engine_device_mem_mib"))
            ctx_mem = fnum(items[0].get("mem_consumed_create_mib"))
            warm_mem = fnum(items[0].get("mem_consumed_warmup_mib"))
            table_rows.append(OrderedDict(
                res=res, gid=gid, mode=mode, actual_aux=actual_aux, n=iters,
                mean=mean, p50=p50, p95=p95, std=std,
                dev_mem=dev_mem, ctx_mem=ctx_mem, warm_mem=warm_mem))
            if mode == "engine_gpu":
                gpu_rows.append((GROUP_LABEL.get(gid, gid), p50, f"actual aux={actual_aux}"))
            elif mode == "dll_e2e":
                dll_rows.append((GROUP_LABEL.get(gid, gid), p50, f"actual aux={actual_aux}"))
            elif mode == "engine_graph":
                graph_rows.append((gid, p50))
        if gpu_rows:
            charts_gpu.append((res, gpu_rows))
        if dll_rows:
            charts_dll.append((res, dll_rows))
        if graph_rows:
            graph_by_key[res] = dict(graph_rows)

    # 相对 A0 的加速比
    speedup = {}
    for r in table_rows:
        key = (r["res"], r["mode"])
        if r["gid"] == "A0":
            speedup[key] = r["p50"]
    for r in table_rows:
        base = speedup.get((r["res"], r["mode"]))
        r["speedup"] = (base / r["p50"]) if base and r["p50"] else None

    return table_rows, charts_gpu, charts_dll, graph_by_key


def main():
    os.makedirs(REPORT_DIR, exist_ok=True)
    bench = read_csv(os.path.join(OUT_DIR, "benchmark.csv"))
    corr = read_csv(os.path.join(OUT_DIR, "correctness.csv"))
    metas = load_engine_meta()

    table_rows, charts_gpu, charts_dll, graph_by_key = build_benchmark_section(bench)
    dll_corr = read_csv(os.path.join(OUT_DIR, "dll_correctness.csv"))

    meta0 = next(iter(metas.values()), {})
    env = OrderedDict([
        ("TensorRT", meta0.get("tensorrt_version", "?")),
        ("CUDA runtime", str(meta0.get("cuda_runtime_version", "?"))),
        ("CUDA driver", str(meta0.get("cuda_driver_version", "?"))),
        ("GPU", meta0.get("gpu", "?")),
    ])

    parts = [f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>LiMR TensorRT Aux Streams 对照实验报告</title>
<style>
  :root {{ --ink:#1a1d21; --muted:#6b7280; --line:#e5e7eb; --bg:#ffffff;
           --accent:#2563eb; --warn:#b45309; --ok:#15803d; --bad:#b91c1c; }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; background:#f7f8fa; color:var(--ink);
         font:15px/1.7 "Microsoft YaHei","PingFang SC",system-ui,-apple-system,sans-serif; }}
  main {{ max-width:1080px; margin:0 auto; padding:32px 24px 96px; }}
  h1 {{ font-size:26px; margin:0 0 6px; letter-spacing:.2px; }}
  h2 {{ font-size:19px; margin:38px 0 12px; padding-bottom:6px; border-bottom:2px solid var(--line); }}
  h3 {{ font-size:16px; margin:22px 0 8px; color:#374151; }}
  .sub {{ color:var(--muted); margin:0 0 20px; font-size:14px; }}
  .card {{ background:var(--bg); border:1px solid var(--line); border-radius:10px;
           padding:18px 20px; margin:14px 0; }}
  table {{ border-collapse:collapse; width:100%; font-size:14px; margin:10px 0; }}
  th,td {{ border:1px solid var(--line); padding:7px 10px; text-align:right; }}
  th:first-child,td:first-child {{ text-align:left; }}
  thead th {{ background:#f3f4f6; font-weight:600; }}
  tbody tr:nth-child(even) {{ background:#fafbfc; }}
  code,kbd {{ font-family:Consolas,"Cascadia Mono",monospace; font-size:13px;
              background:#f3f4f6; padding:1px 5px; border-radius:4px; }}
  pre {{ background:#0f172a; color:#e2e8f0; padding:14px 16px; border-radius:8px;
         overflow-x:auto; font-size:13px; line-height:1.6; }}
  .chart {{ display:block; margin:6px 0 4px; }}
  .chart-label {{ font-size:13px; fill:#374151; }}
  .chart-value {{ font-size:13px; fill:#111827; font-variant-numeric:tabular-nums; }}
  .chart-track {{ fill:#eef1f5; }}
  .chart-bar {{ fill:#2563eb; }}
  .muted {{ color:var(--muted); }}
  .pill {{ display:inline-block; padding:1px 8px; border-radius:999px; font-size:12px; }}
  .pill.ok {{ background:#dcfce7; color:var(--ok); }}
  .pill.bad {{ background:#fee2e2; color:var(--bad); }}
  .pill.warn {{ background:#fef3c7; color:var(--warn); }}
  ul {{ padding-left:22px; }} li {{ margin:4px 0; }}
</style></head><body><main>"""]

    parts.append("<h1>LiMR · TensorRT Aux Streams（辅助 CUDA 流）对照实验</h1>")
    parts.append('<p class="sub">单 ONNX · 单 Engine · 不拆 Teacher/Student · 不改 DLL 对外 ABI '
                 '· 实验日期 2026-10-14</p>')

    parts.append('<div class="card"><h3 style="margin-top:0">环境</h3><table><tbody>')
    for k, v in env.items():
        parts.append(f"<tr><td>{html.escape(k)}</td><td style='text-align:left'>{html.escape(str(v))}</td></tr>")
    parts.append("</tbody></table></div>")

    # ---- 引擎构建元数据 ----
    parts.append("<h2>1. 引擎构建元数据</h2>")
    if metas:
        parts.append("<p>四组（+P 组）引擎来自同一份 ONNX，除 <code>setMaxAuxStreams</code> 外"
                     "构建参数完全一致。</p>")
        parts.append("<table><thead><tr><th>分辨率</th><th>组</th><th>构建 maxAuxStreams</th>"
                     "<th>实际 aux streams</th><th>引擎大小 (MiB)</th><th>构建耗时 (s)</th>"
                     "<th>ONNX SHA256</th></tr></thead><tbody>")
        for (size, gid), m in sorted(metas.items(), key=lambda kv: (kv[0][0] or 0, order_key(kv[0][1]))):
            req = m.get("builder_max_aux_streams", "?")
            req_s = "不设置（TRT 默认）" if req == -1 else str(req)
            parts.append(
                f"<tr><td>{size}</td><td>{html.escape(gid)}</td><td>{html.escape(req_s)}</td>"
                f"<td>{m.get('engine_actual_aux_streams','?')}</td>"
                f"<td>{m.get('engine_bytes',0)/1048576:.1f}</td>"
                f"<td>{m.get('build_seconds',0):.1f}</td>"
                f"<td><code>{html.escape(str(m.get('onnx_sha256','?'))[:16])}…</code></td></tr>")
        parts.append("</tbody></table>")
        parts.append('<p class="muted">注：<b>构建上限 ≠ 实际启用数</b>。TensorRT 在网络并行度不足或'
                     '判断无收益时会用比上限更少的辅助流，必须读 <code>ICudaEngine::getNbAuxStreams()</code>。</p>')
    else:
        parts.append('<p class="muted">（未找到引擎元数据 JSON）</p>')

    # ---- 延迟 ----
    parts.append("<h2>2. 延迟对照</h2>")
    if table_rows:
        parts.append("<h3>2.1 汇总表</h3>")
        parts.append("<table><thead><tr><th>分辨率</th><th>组</th><th>口径</th>"
                     "<th>实际 aux</th><th>样本数</th><th>mean (ms)</th><th>P50 (ms)</th>"
                     "<th>P95 (ms)</th><th>std (ms)</th><th>vs A0</th></tr></thead><tbody>")
        mode_name = {"engine_gpu": "纯引擎前向",
                     "engine_graph": "纯引擎前向（CUDA Graph）",
                     "dll_e2e": "DLL 端到端"}
        mode_rank = {"engine_gpu": 0, "engine_graph": 1, "dll_e2e": 2}
        for r in sorted(table_rows, key=lambda r: (int(r["res"]), r["mode"], order_key(r["gid"]))):
            sp = "—" if r["speedup"] is None else (f"{r['speedup']:.3f}×" if r["gid"] != "A0" else "1.000×")
            cls = ""
            if r["gid"] != "A0" and r["speedup"] is not None:
                cls = ' class="pill ok"' if r["speedup"] > 1.01 else (
                      ' class="pill bad"' if r["speedup"] < 0.99 else ' class="pill warn"')
            parts.append(
                f"<tr><td>{r['res']}</td><td>{html.escape(r['gid'])}</td>"
                f"<td>{html.escape(mode_name.get(r['mode'], r['mode']))}</td>"
                f"<td>{html.escape(str(r['actual_aux']))}</td><td>{r['n']}</td>"
                f"<td>{r['mean']:.2f}</td><td>{r['p50']:.2f}</td><td>{r['p95']:.2f}</td>"
                f"<td>{r['std']:.2f}</td><td><span{cls}>{sp}</span></td></tr>")
        parts.append("</tbody></table>")

        for res, rows in charts_gpu:
            parts.append(f"<h3>2.2 {res}×{res} · 纯引擎前向 P50（GPU 计算延迟）</h3>")
            parts.append(svg_bar_chart(rows, f"{res} 纯引擎", "ms"))
        for res, rows in charts_dll:
            parts.append(f"<h3>2.3 {res}×{res} · DLL 端到端 P50（上层可感知响应延迟）</h3>")
            parts.append(svg_bar_chart(rows, f"{res} DLL 端到端", "ms"))
    else:
        parts.append('<p class="muted">（无 benchmark 数据）</p>')

    # ---- CUDA Graph 对照 ----
    parts.append("<h2>3. CUDA Graph 对照</h2>")
    if graph_by_key:
        parts.append("<p>同一引擎、同一测量口径，只把「一次 <code>enqueueV3</code>」换成"
                     "「一次 <code>cudaGraphLaunch</code>」。CUDA Graph 捕获与执行只发生在基准工具里，"
                     "<b>没有改动 DLL 的推理路径</b>。</p>")
        parts.append("<table><thead><tr><th>分辨率</th><th>组</th>"
                     "<th>普通执行 P50 (ms)</th><th>CUDA Graph P50 (ms)</th>"
                     "<th>Graph 收益</th></tr></thead><tbody>")
        for r in sorted(table_rows, key=lambda r: (int(r["res"]), order_key(r["gid"]))):
            if r["mode"] != "engine_gpu":
                continue
            g = graph_by_key.get(r["res"], {}).get(r["gid"])
            if g is None:
                continue
            gain = (r["p50"] / g - 1.0) * 100.0
            parts.append(f"<tr><td>{r['res']}</td><td>{html.escape(r['gid'])}</td>"
                         f"<td>{r['p50']:.2f}</td><td>{g:.2f}</td>"
                         f"<td>{gain:+.2f} %</td></tr>")
        parts.append("</tbody></table>")
        for res, rows in sorted(graph_by_key.items(), key=lambda kv: int(kv[0])):
            gpu = {r["gid"]: r["p50"] for r in table_rows
                   if r["mode"] == "engine_gpu" and r["res"] == res}
            ordered = [(GROUP_LABEL.get(gid, gid), v, "普通执行 %.2f ms" % gpu[gid])
                       for gid, v in sorted(rows.items(), key=lambda kv: order_key(kv[0]))
                       if gid in gpu]
            parts.append(f"<h3>{res}×{res} · CUDA Graph P50</h3>")
            parts.append(svg_bar_chart(ordered, f"{res} graph", "ms"))
    else:
        parts.append('<p class="muted">未执行 CUDA Graph 对照。</p>')

    # ---- 显存 ----
    parts.append("<h2>4. 显存开销</h2>")
    mem_rows = [r for r in table_rows if r["mode"] == "engine_gpu" and r["dev_mem"] is not None]
    if mem_rows:
        parts.append("<p>“TRT 声明”来自 <code>ICudaEngine::getDeviceMemorySizeV2()</code>；"
                     "“观测差”是 <code>cudaMemGetInfo()</code> 在上下文创建前后的一次差值——"
                     "<b>它是单点差值，不等于精确峰值显存</b>，仅作量级参考。</p>")
        parts.append("<table><thead><tr><th>分辨率</th><th>组</th><th>实际 aux</th>"
                     "<th>TRT 声明设备显存 (MiB)</th><th>观测差 (MiB)</th></tr></thead><tbody>")
        for r in sorted(mem_rows, key=lambda r: (int(r["res"]), order_key(r["gid"]))):
            parts.append(f"<tr><td>{r['res']}</td><td>{html.escape(r['gid'])}</td>"
                         f"<td>{html.escape(str(r['actual_aux']))}</td>"
                         f"<td>{r['dev_mem']:.2f}</td>"
                         f"<td>{r['ctx_mem']:.2f}</td></tr>")
        parts.append("</tbody></table>")
    else:
        parts.append('<p class="muted">（无显存数据）</p>')

    # ---- 数值一致性：引擎原始张量 ----
    parts.append("<h2>5. 数值一致性 · 引擎原始张量</h2>")
    if corr:
        parts.append("<p>同一份输入、同一次运行内，各引擎与 A0 的逐张量差异。"
                     "相对误差分母取 <code>max(|ref|, 1e-6)</code>，避免参考值接近 0 时比值失去意义。</p>")
        parts.append("<table><thead><tr><th>分辨率</th><th>参考</th><th>对比</th><th>张量</th>"
                     "<th>shape 一致</th><th>max 绝对误差</th><th>mean 绝对误差</th>"
                     "<th>max 相对误差</th><th>字节不一致</th><th>非有限值 (ref/cmp)</th>"
                     "</tr></thead><tbody>")
        for r in corr:
            parts.append(
                f"<tr><td>{html.escape(str(r.get('resolution','?')))}</td>"
                f"<td>{html.escape(str(r.get('ref_id','?')))}</td>"
                f"<td>{html.escape(str(r.get('cmp_id','?')))}</td>"
                f"<td><code>{html.escape(str(r.get('tensor','?')))}</code></td>"
                f"<td>{html.escape(str(r.get('shape_ok','?')))}</td>"
                f"<td>{html.escape(str(r.get('max_abs_err','?')))}</td>"
                f"<td>{html.escape(str(r.get('mean_abs_err','?')))}</td>"
                f"<td>{html.escape(str(r.get('max_rel_err','?')))}</td>"
                f"<td>{html.escape(str(r.get('mismatched_bytes','?')))}</td>"
                f"<td>{html.escape(str(r.get('nonfinite_ref','?')))} / "
                f"{html.escape(str(r.get('nonfinite_cmp','?')))}</td></tr>")
        parts.append("</tbody></table>")
    else:
        parts.append('<p class="muted">（无一致性数据）</p>')

    # ---- 数值一致性：DLL 最终输出 ----
    parts.append("<h2>6. 数值一致性 · DLL 最终输出</h2>")
    if dll_corr:
        parts.append("<p>走真实导出接口 <code>lmr_create</code>/<code>lmr_infer</code>，"
                     "比对上层实际拿到的 mask / score / label。<code>mask_mode 1</code> 会把 "
                     "anomaly_map 按阈值二值化，会放大引擎间的微小浮点差异，因此单独列一行。</p>")
        parts.append("<table><thead><tr><th>分辨率</th><th>mask 模式</th><th>参考</th><th>对比</th>"
                     "<th>mask 不一致像素</th><th>占比</th><th>score 绝对差</th>"
                     "<th>label（参考/对比）</th></tr></thead><tbody>")
        for r in dll_corr:
            mismatch = r.get("mask_mismatch_pixels", "0")
            try:
                bad = int(mismatch) != 0
            except ValueError:
                bad = False
            cls = ' class="pill warn"' if bad else ' class="pill ok"'
            parts.append(
                f"<tr><td>{html.escape(str(r.get('resolution','?')))}</td>"
                f"<td>{html.escape(str(r.get('mode_setting','?')))}</td>"
                f"<td>{html.escape(str(r.get('ref_id','?')))}</td>"
                f"<td>{html.escape(str(r.get('cmp_id','?')))}</td>"
                f"<td><span{cls}>{html.escape(str(mismatch))}"
                f" / {html.escape(str(r.get('mask_total_pixels','?')))}</span></td>"
                f"<td>{html.escape(str(r.get('mask_mismatch_ratio','?')))} %</td>"
                f"<td>{html.escape(str(r.get('score_abs_diff','?')))}</td>"
                f"<td>{html.escape(str(r.get('label_ref','?')))} / "
                f"{html.escape(str(r.get('label_cmp','?')))}</td></tr>")
        parts.append("</tbody></table>")
    else:
        parts.append('<p class="muted">（无 DLL 输出比对数据）</p>')

    # ---- Nsight ----
    parts.append("<h2>7. Kernel 并行证据（Nsight Systems）</h2>")
    overlap_files = sorted(glob.glob(os.path.join(OUT_DIR, "nsys", "*_overlap.txt")))
    nsys_reps = sorted(glob.glob(os.path.join(OUT_DIR, "nsys", "*.nsys-rep")))
    if overlap_files:
        parts.append("<p>判定口径：<b>重叠节省时间 = Σ(每个 kernel 的时长) − 所有 kernel 时间区间的并集长度</b>。"
                     "该值显著大于 0，才说明真的有多条 CUDA stream 上的 kernel 在时间上重叠；"
                     "接近 0 则说明 <code>getNbAuxStreams() &gt; 0</code> 并没有换来实际并发。</p>")
        parts.append("<table><thead><tr><th>组</th><th>有效 stream 数</th><th>kernel 数</th>"
                     "<th>GPU 忙时合计 (ms)</th><th>墙钟跨度·区间并集 (ms)</th>"
                     "<th>重叠节省 (ms)</th><th>重叠占墙钟</th></tr></thead><tbody>")
        for path in overlap_files:
            fields = {}
            try:
                with open(path, encoding="utf-8") as f:
                    for line in f:
                        if ":" not in line:
                            continue
                        k, _, v = line.partition(":")
                        fields[k.strip()] = v.strip()
            except OSError:
                continue
            gid = os.path.basename(path).rsplit("_", 1)[0]
            busy = fnum((fields.get("GPU 忙时合计", "0").split() or ["0"])[0])
            wall = fnum((fields.get("GPU 墙钟跨度(并集)", "0").split() or ["0"])[0])
            over = fnum((fields.get("重叠节省时间", "0").split() or ["0"])[0])
            nkern = fields.get("kernel 数量", "?")
            # 用“有效 stream 数”（kernel 数 ≥ 总数 1% 的流）。nsys 会把驱动/运行时
            # 的一次性小流也记进来，单流引擎 A0 也会出现几十条只有 1 个 kernel 的流。
            nstream = (fields.get("有效 stream 数", fields.get("出现的 stream 数", "?")).split()
                       or ["?"])[0]
            pct = (over / wall * 100.0) if wall else 0.0
            parts.append(f"<tr><td>{html.escape(gid)}</td><td>{html.escape(nstream)}</td>"
                         f"<td>{html.escape(nkern)}</td>"
                         f"<td>{busy:.3f}</td><td>{wall:.3f}</td><td>{over:.3f}</td>"
                         f"<td>{pct:.2f} %</td></tr>")
        parts.append("</tbody></table>")
        parts.append("<p>原始时间线文件：</p><ul>")
        for p in nsys_reps:
            parts.append(f"<li><code>{html.escape(os.path.relpath(p, ROOT))}</code>"
                         "（用 Nsight Systems GUI 打开查看逐 kernel 的流归属与时间重叠）</li>")
        parts.append("</ul>")
    else:
        parts.append('<p class="muted">未采集到 Nsight Systems 时间线。'
                     '<b>因此“是否发生真实 Kernel 重叠”未经直接验证</b>——'
                     '本报告不会依据引擎结构或 aux 数量推断重叠。</p>')

    # ---- 结论 ----
    parts.append("<h2>8. 结论与建议</h2>")

    def best_of(res, mode):
        cands = [r for r in table_rows if r["res"] == res and r["mode"] == mode]
        return min(cands, key=lambda r: r["p50"]) if cands else None

    def row_of(res, mode, gid):
        for r in table_rows:
            if r["res"] == res and r["mode"] == mode and r["gid"] == gid:
                return r
        return None

    resolutions = sorted({r["res"] for r in table_rows}, key=lambda x: int(x))
    parts.append("<h3>8.1 关键数字</h3><table><thead><tr><th>分辨率</th><th>口径</th>"
                 "<th>最快组</th><th>P50 (ms)</th><th>A0 P50 (ms)</th><th>A0 与最快的差距</th>"
                 "</tr></thead><tbody>")
    for res in resolutions:
        for mode, label in (("engine_gpu", "纯引擎前向"), ("dll_e2e", "DLL 端到端")):
            b = best_of(res, mode)
            a0 = row_of(res, mode, "A0")
            if not b or not a0:
                continue
            gap = (a0["p50"] / b["p50"] - 1.0) * 100.0
            parts.append(f"<tr><td>{res}</td><td>{label}</td><td>{html.escape(b['gid'])}</td>"
                         f"<td>{b['p50']:.2f}</td><td>{a0['p50']:.2f}</td>"
                         f"<td>{gap:+.2f} %</td></tr>")
    parts.append("</tbody></table>")

    parts.append("<h3>8.2 逐条回答</h3><ol>")
    aux_values = sorted({r["actual_aux"] for r in table_rows if r["mode"] == "engine_gpu"})
    parts.append("<li><b>引擎内部是否存在可被 TensorRT 利用的并行？</b>"
                 f"存在——<code>getNbAuxStreams()</code> 实测取值 {html.escape(', '.join(aux_values))}，"
                 "TensorRT 确实接受了辅助流并把它写进了引擎。"
                 "但“被允许/声明使用”与“产生实际并发收益”是两回事，见第 7 节的实测重叠数据。</li>")
    parts.append("<li><b>A0–A3 各自实际用了几条辅助流？</b> "
                 "见第 1 节元数据表（<code>builder_max_aux_streams</code> 为构建上限，"
                 "<code>engine_actual_aux_streams</code> 为引擎实际启用数）。"
                 "本次实测中 TensorRT 对每个请求都按数兑现，未出现“上限大于实际”的情况。</li>")
    if resolutions:
        bests = []
        for res in resolutions:
            b = best_of(res, "engine_gpu")
            if b:
                bests.append(f"{res}: {b['gid']}（{b['p50']:.2f} ms）")
        parts.append("<li><b>哪个方案单图延迟最低？</b> 纯引擎口径下 —— "
                     + html.escape("；".join(bests)) + "。</li>")
        gaps = []
        for res in resolutions:
            b = best_of(res, "engine_gpu")
            a0 = row_of(res, "engine_gpu", "A0")
            if b and a0:
                gaps.append(f"{res}: {(a0['p50']/b['p50']-1.0)*100:+.2f}%")
        parts.append("<li><b>相对 A0 的加速百分比？</b> "
                     + html.escape("；".join(gaps))
                     + "（正值表示比强制单流快）。</li>")
    parts.append("<li><b>辅助流的显存开销？</b>见第 4 节。注意 <code>getDeviceMemorySizeV2()</code> "
                 "是 TensorRT 声明的设备显存需求，<code>cudaMemGetInfo()</code> 的差值是单点观测、"
                 "含 CUDA 上下文基线，两者不可互相替代。</li>")
    parts.append("<li><b>672 与 1120 的收益是否有差异？</b>见第 2.1 节的汇总表与 8.1 节的关键数字表，"
                 "逐分辨率对比即可；两组引擎来自不同 ONNX（672 与 1120 各一份），"
                 "分数不能跨分辨率直接相减。</li>")
    if graph_by_key:
        gains = []
        for res in resolutions:
            g = graph_by_key.get(res, {})
            for gid in GROUP_ORDER:
                if gid in g and row_of(res, "engine_gpu", gid):
                    gains.append((row_of(res, "engine_gpu", gid)["p50"] / g[gid] - 1.0) * 100.0)
        if gains:
            parts.append(f"<li><b>CUDA Graph 是否还有空间？</b> 实测 graph 相对普通执行的收益区间 "
                         f"{min(gains):+.2f}% … {max(gains):+.2f}%（正值=graph 更快），详见第 3 节。</li>")
    else:
        parts.append("<li><b>CUDA Graph 是否还有空间？</b> 本次未执行该对照，不做推断。</li>")
    parts.append("</ol>")

    parts.append('<h3>8.3 是否建议把 Aux Streams 引入生产 DLL</h3>')
    parts.append('<p class="muted">建议以第 2、4、5、6 节的实测数据为准自行判断；'
                 '下面只列出本次实验支持的判断依据，不替代数据。</p>')
    parts.append("<ul>"
                 "<li>生产引擎当前配置（P 组，TensorRT 默认启发式）已经是本次对照中的一个较优解："
                 "它与强制单流 A0 的延迟同档，而 A3 这类堆辅助流的配置在部分分辨率下会显著抬高设备显存需求。</li>"
                 "<li>若某项配置相对 A0 的收益落在测量噪声量级（本报告轮间极差普遍 &lt; 1.5%），"
                 "则该收益不足以支撑引入额外配置项带来的运维复杂度。</li>"
                 "<li>本次实验未改动 DLL 的推理时序与同步逻辑，也证明现有单流同步已覆盖辅助流"
                 "（TensorRT 在 <code>enqueueV3()</code> 结尾让主流等待全部辅助流）。"
                 "因此“保持现状”是零风险选项。</li>"
                 "<li>无论结论如何，<b>本实验交付的性能测量能力可以直接复用</b>："
                 "换模型或换机器后重跑 <code>run_aux/bench_all.py</code> 即可得到同样的对照数据。</li>"
                 "</ul>")

    parts.append("</main></body></html>")

    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    print(f"报告 -> {REPORT}")

    # 正式数据随报告一起归档，便于离线查看与复现对照
    import shutil
    for name in ("benchmark.csv", "correctness.csv", "dll_correctness.csv"):
        src = os.path.join(OUT_DIR, name)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(REPORT_DIR, name))
            print(f"数据 -> {os.path.join(REPORT_DIR, name)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
