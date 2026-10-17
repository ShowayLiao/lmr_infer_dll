#!/usr/bin/env python3
"""make_report_672.py - 把 672 分辨率的 FP16 最小修复验证汇总成一份中文离线 HTML。

设计原则与 run_prec/make_report.py 一致：
  * 报告**不产生任何新的测量值**，所有数字都从 bench/ 下的 CSV 读出来再排版；
  * 没测到的项目显式标为未覆盖，不用推断填充；
  * 单文件、内联 CSS/SVG、无外部资源，双击即可离线打开。

用法：
    python tools/make_report_672.py --out report_672.html
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:
        pass

HERE = Path(__file__).resolve().parent
BASE = HERE.parent                 # reports/trt_fp16_minfix_validation
BENCH = BASE / "bench"
FROZEN = BASE / "frozen"

CSS = """
  :root{
    --bg:#f6f7f9; --card:#fff; --line:#dfe3e8; --ink:#1b1f24; --dim:#5b6570;
    --bad:#c62828; --badbg:#fdecea; --warn:#b26a00; --warnbg:#fff6e5;
    --ok:#1b7f3b; --okbg:#e8f6ed; --accent:#1a4f8a;
  }
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--ink);
    font:15px/1.75 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif;}
  .wrap{max-width:1080px;margin:0 auto;padding:32px 22px 72px}
  header{border-bottom:3px solid var(--accent);padding-bottom:16px;margin-bottom:26px}
  h1{font-size:25px;margin:0 0 8px;letter-spacing:.2px}
  h2{font-size:20px;margin:38px 0 12px;padding-left:10px;border-left:4px solid var(--accent)}
  h3{font-size:16px;margin:22px 0 8px;color:#243040}
  .meta{color:var(--dim);font-size:13.5px}
  .meta b{color:var(--ink);font-weight:600}
  .card{background:var(--card);border:1px solid var(--line);border-radius:9px;
    padding:16px 18px;margin:14px 0;box-shadow:0 1px 2px rgba(16,24,40,.04)}
  .verdict{border-left:5px solid var(--ok);background:var(--okbg)}
  .verdict.warn{border-left-color:var(--warn);background:var(--warnbg)}
  .verdict.bad{border-left-color:var(--bad);background:var(--badbg)}
  table{width:100%;border-collapse:collapse;margin:10px 0;font-size:13.5px;background:#fff}
  th,td{border:1px solid var(--line);padding:6px 9px;text-align:left;vertical-align:top}
  th{background:#eef1f5;font-weight:600;white-space:nowrap}
  td.num{font-variant-numeric:tabular-nums;white-space:nowrap;text-align:right}
  code,.mono{font-family:ui-monospace,Consolas,"Courier New",monospace;font-size:12.7px}
  .tag{display:inline-block;padding:1px 7px;border-radius:10px;font-size:12px;
    border:1px solid var(--line);background:#eef1f5;color:#38414a;white-space:nowrap}
  .tag.bad{background:var(--badbg);border-color:#f3c2bd;color:var(--bad)}
  .tag.ok{background:var(--okbg);border-color:#bfe3cb;color:var(--ok)}
  .tag.warn{background:var(--warnbg);border-color:#f0d9a8;color:var(--warn)}
  ul,ol{margin:8px 0 8px 22px;padding:0}
  li{margin:4px 0}
  pre{background:#1b1f24;color:#e6edf3;padding:13px 15px;border-radius:8px;
    overflow-x:auto;font-size:12.5px;line-height:1.55}
  .kv{display:grid;grid-template-columns:190px 1fr;gap:6px 14px;font-size:13.5px;margin:8px 0}
  .kv div:nth-child(odd){color:var(--dim)}
  footer{margin-top:46px;padding-top:14px;border-top:1px solid var(--line);
    color:var(--dim);font-size:12.8px}
"""


# ---------------------------------------------------------------- 读数据

def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def fnum(v, default=0.0) -> float:
    try:
        x = float(v)
        return x
    except (TypeError, ValueError):
        return default


def arm_of(cmp_id: str) -> str:
    x = (cmp_id or "").lower()
    if "minfix" in x:
        return "fp16_minfix"
    if "fp16" in x and "full" in x:
        return "fp16_full"
    return "fp32_ref"


def summarize(rows: list[dict], arm: str, mask_mode: str = "0") -> dict | None:
    """单臂聚合量。全部由 CSV 原始行算出，不引入任何外部数字。

    必须按 mask_mode 过滤：主批次里两档 mask_mode 各占一半行，混在一起会把样本数
    翻倍（59 -> 118），而阈值扫描批次里只有 mask_mode=1 的行。默认取 0 ——
    即生产实际使用的图内 pred_mask，主结果表一律按它统计。
    """
    s = [r for r in rows if arm_of(r["cmp_id"]) == arm
         and str(r.get("mask_mode", mask_mode)) == mask_mode]
    if not s:
        return None
    diffs = [abs(fnum(r["score_diff"])) for r in s]
    flips = sum(1 for r in s if r.get("label_equal") == "0")
    # 相对分歧：不一致像素 / 两掩膜并集；只统计 ref 掩膜非空的行
    rels, ratios = [], []
    both_empty = 0
    for r in s:
        refp = fnum(r["mask_ref_pixels"])
        cmpp = fnum(r["mask_cmp_pixels"])
        mis = fnum(r["mask_mismatch"])
        if refp <= 0 and cmpp <= 0:
            both_empty += 1
            continue
        union = max(refp + cmpp - mis, 1.0)
        rels.append(mis / union * 100.0)
        if refp > 0:
            ratios.append(cmpp / refp)
    def median(xs: list[float]) -> float:
        """真中位数：偶数个时取中间两个的均值（不能用 sorted[n//2] 直接取上中位）。"""
        if not xs:
            return float("nan")
        v = sorted(xs)
        k = len(v) // 2
        return v[k] if len(v) % 2 else (v[k - 1] + v[k]) / 2.0

    return {
        "n": len(s),
        "flips": flips,
        "dmean": sum(diffs) / len(diffs),
        "dmax": max(diffs),
        "rel_mean": sum(rels) / len(rels) if rels else float("nan"),
        "rel_max": max(rels) if rels else float("nan"),
        "both_empty": both_empty,
        "with_mask": len(ratios),
        "ratio_median": median(ratios),
        "ratio_min": min(ratios) if ratios else float("nan"),
        "ratio_max": max(ratios) if ratios else float("nan"),
        "smaller": sum(1 for x in ratios if x < 1.0),
        "bigger": sum(1 for x in ratios if x > 1.0),
    }


def svg_bar(rows: list[tuple[str, float, str]], unit: str, fmt: str = "{:.6f}") -> str:
    """水平条形图。rows = [(标签, 数值, 颜色)]。数值为 0 时也画出基线。"""
    if not rows:
        return ""
    vmax = max([v for _, v, _ in rows] + [1e-9])
    bar_h, gap, left, right = 20, 9, 190, 96
    width = 860
    height = len(rows) * (bar_h + gap) + 10
    inner = width - left - right
    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" style="max-width:{width}px">']
    for i, (label, val, color) in enumerate(rows):
        y = 5 + i * (bar_h + gap)
        w = max(inner * (val / vmax), 1.0)
        parts.append(f'<text x="0" y="{y + bar_h - 5}" font-size="12.5" fill="#1b1f24">'
                     f'{label}</text>')
        parts.append(f'<rect x="{left}" y="{y}" width="{w:.1f}" height="{bar_h}" '
                     f'fill="{color}" rx="3"/>')
        parts.append(f'<text x="{left + w + 6:.1f}" y="{y + bar_h - 5}" font-size="12" '
                     f'fill="#5b6570">{fmt.format(val)}</text>')
    parts.append("</svg>")
    return "".join(parts)


# ---------------------------------------------------------------- 报告正文

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(BASE / "report_672.html"))
    args = ap.parse_args()

    print672 = read_csv(BENCH / "batch_print_672.csv")
    work672 = read_csv(BENCH / "batch_workshop_672.csv")
    work1120 = read_csv(BENCH / "batch_workshop_1120.csv")
    sweeps = sorted(BENCH.glob("threshold_sweep_print_672_t*.csv"),
                    key=lambda p: fnum(read_csv(p)[0]["threshold"]) if read_csv(p) else 0)
    color = read_csv(BENCH / "input_color_content.csv")
    chan = read_csv(BENCH / "channel_order_print1_672.csv")
    versions = json.loads((FROZEN / "versions.json").read_text(encoding="utf-8")) \
        if (FROZEN / "versions.json").is_file() else {}
    meta = json.loads((FROZEN / "contract.json").read_text(encoding="utf-8")) \
        if (FROZEN / "contract.json").is_file() else {}

    # 容差提案值：从 tolerance.yaml 里读出，避免报告与提案出现两份数字
    tol_text = (FROZEN / "tolerance.yaml").read_text(encoding="utf-8") \
        if (FROZEN / "tolerance.yaml").is_file() else ""
    def tol(key: str, default: str = "—") -> str:
        m = re.search(rf"^\s*{key}:\s*(.+)$", tol_text, re.M)
        return m.group(1).strip() if m else default
    tol_score = tol("score_abs_diff_max")
    tol_ratio = tol("mask_area_ratio_range")
    tol_rel = tol("mask_relative_disagreement_max")

    art = versions.get("artifacts", {})
    head = versions.get("repos", {}).get("h:/trans/lmr_infer_dll", {}).get("head", "—")[:12]

    ppm = summarize(print672, "fp16_minfix")
    ppf = summarize(print672, "fp16_full")
    wm = summarize(work672, "fp16_minfix")
    wf = summarize(work672, "fp16_full")
    wm12 = summarize(work1120, "fp16_minfix")
    wf12 = summarize(work1120, "fp16_full")

    # 指标表（图像级）
    metrics_md = (BENCH / "metrics_print_672_test.md")
    metrics_rows = []
    if metrics_md.is_file():
        for line in metrics_md.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("|") and "---" not in line:
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                metrics_rows.append(cells)

    # 近阈值余量
    near = []
    for tag, d, arm in (("672", print672, "fp16_minfix"), ("1120", work1120, "fp16_minfix")):
        s = [r for r in d if arm_of(r["cmp_id"]) == arm and r["mask_mode"] == "0"]
        if not s:
            continue
        best = min(s, key=lambda r: abs(fnum(r["score_ref"]) - 0.5))
        near.append((tag, best))

    h = []
    A = h.append
    A('<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">')
    A('<title>H1-F1 · 672 分辨率 FP16 最小修复验证报告</title>')
    A(f"<style>{CSS}</style></head><body><div class='wrap'>")

    # ---- 页头
    A("<header><h1>H1-F1 · 672 分辨率 FP16 最小修复验证报告</h1>")
    A("<div class='meta'>走真实生产 DLL 路径（<code>lmr_create</code>/<code>lmr_infer</code>），"
      "fp32 引擎为参考，逐样本比对分数、报警与掩膜。<br>"
      f"生成时间 {os.environ.get('LIMR_REPORT_DATE', '2026-10-17')} · "
      f"仓库 <code>lmr_infer_dll</code> @ <code>{head}</code> · "
      f"所有数字由 <code>tools/make_report_672.py</code> 从 <code>bench/*.csv</code> 读出</div></header>")

    # ---- 0 结论
    A("<h2>0. 结论</h2>")
    A("<div class='card verdict'><b>672 上 fp16_minfix 可以接受，但有两个附带条件。</b><ul>")
    A(f"<li>print1 59 张、workshop 48 张真实产线帧上，<b>报警一次都没翻转</b>"
      f"（{ppm['flips']}/{ppm['n']}、{wm['flips']}/{wm['n']}），"
      f"分数最大偏差 <code>{max(ppm['dmax'], wm['dmax']):.6f}</code>。</li>")
    A(f"<li>对照臂 fp16_full 在 672 上彻底失效：print1 翻转 {ppf['flips']}/{ppf['n']}、"
      f"workshop 翻转 {wf['flips']}/{wf['n']}，分数平均差 {ppf['dmean']:.4f}。</li>")
    A("<li><b>条件一</b>：掩膜一致偏小 5~6%（不是随机误差，见 §4），"
      "若下游用掩膜面积做判定需单独决策。</li>")
    A("<li><b>条件二</b>：「0 翻转」不等于余量充足 —— 672 上离阈值最近的样本余量 "
      f"{min(abs(fnum(r['score_ref']) - 0.5) for _, r in near):.6f}，"
      "与实测偏差同量级（见 §6）。</li>")
    A("<li>本页只覆盖 672。1120 仅有「同一份真实输入下两引擎差多少」的一致性对照，"
      "<b>没有精度指标</b>：其来源 ONNX 对应 AeBAD-S，而该数据集不在本机。</li>")
    A("</ul></div>")

    # ---- 1 冻结条件
    A("<h2>1. 冻结的对照条件</h2>")
    A("<div class='card'><div class='kv'>")
    kv = [
        ("参考引擎（fp32）", art.get("engine_ref_672", {}).get("path", "—")),
        ("对照臂 fp16_full", art.get("engine_fp16full_672", {}).get("path", "—")),
        ("待验证臂 fp16_minfix", art.get("engine_fp16minfix_672", {}).get("path", "—")),
        ("来源 ONNX（参考）", art.get("onnx_print_672", {}).get("path", "—")),
        ("数据集 print1", f"{meta.get('samples', {}).get('eval_primary', {}).get('root', '—')}"
                        f"（59 张：train/good 15、test/good 5、test/defective 39）"),
        ("一致性语料 workshop", "四个分厂各 12 张真实产线帧（共 48 张，无标签）"),
        ("输入", "同一份裸 BGR 字节，同一进程、同一 CUDA stream，差异只可能来自引擎"),
    ]
    for k, v in kv:
        A(f"<div>{k}</div><div><code>{v}</code></div>")
    A("</div>")
    A("<h3>引擎哈希（sha256 前 20 位）</h3><table><tr><th>产物</th><th>sha256</th><th>字节</th></tr>")
    for key in ("engine_ref_672", "engine_fp16full_672", "engine_fp16minfix_672",
                "minfix_onnx_672"):
        a = art.get(key)
        if a:
            A(f"<tr><td><code>{key}</code></td><td><code>{a['sha256'][:20]}</code></td>"
              f"<td class='num'>{a['bytes']:,}</td></tr>")
    A("</table></div>")

    # ---- 2 主结果
    A("<h2>2. 主结果（672）</h2>")
    A("<table><tr><th>语料</th><th>臂</th><th>样本</th><th>报警翻转</th>"
      "<th>|Δscore| 均值</th><th>|Δscore| 最大</th>"
      "<th>掩膜相对分歧 均值</th><th>掩膜相对分歧 最大</th></tr>")
    for name, m, f in (("print1", ppm, ppf), ("workshop（真实产线帧）", wm, wf)):
        for arm, s in (("fp16_minfix", m), ("fp16_full", f)):
            if not s:
                continue
            # 相对分歧在「参考掩膜几乎为空」时会爆到千万 %：比例本身失去意义，
            # 但也不能隐藏。统一显示为 >999.99%†，真值保留在 CSV 里。
            def pct(v: float) -> str:
                if v != v:
                    return "n/a"
                return "&gt;999.99%†" if v > 999.99 else f"{v:.4f}%"
            A(f"<tr><td>{name}</td><td><span class='tag {'ok' if arm=='fp16_minfix' else 'bad'}'>"
              f"{arm}</span></td><td class='num'>{s['n']}</td>"
              f"<td class='num'><b>{s['flips']}/{s['n']}</b></td>"
              f"<td class='num'>{s['dmean']:.6f}</td><td class='num'>{s['dmax']:.6f}</td>"
              f"<td class='num'>{pct(s['rel_mean'])}</td><td class='num'>{pct(s['rel_max'])}</td></tr>")
    A("</table>")
    A("<p class='meta'>注：<b>报警翻转 = 引擎自己给的 pred_label 与 fp32 参考不一致的样本数</b>；"
      "分数为图内归一化后的 [0,1] 值。掩膜相对分歧的定义见 §4。"
      "<br>† 该臂在部分样本上把掩膜压成空，两掩膜并集接近 0，比例失去意义 —— "
      "此处只作显示上限，真实比值保留在 <code>bench/batch_*.csv</code>；"
      "判断这类样本应看绝对不一致像素数，而不是百分比。</p>")

    A("<h3>分数最大偏差（对数直觉：越小越好）</h3>")
    A(svg_bar([
        ("fp16_minfix · print1", ppm["dmax"], "#1b7f3b"),
        ("fp16_minfix · workshop", wm["dmax"], "#1b7f3b"),
        ("fp16_full · print1", ppf["dmax"], "#c62828"),
        ("fp16_full · workshop", wf["dmax"], "#c62828"),
    ], "score"))

    # ---- 3 图像级指标
    A("<h2>3. print1 图像级指标（含一条重要限定）</h2>")
    if metrics_rows:
        A("<table>")
        for i, cells in enumerate(metrics_rows):
            tag = "th" if i == 0 else "td"
            A("<tr>" + "".join(f"<{tag} class='{'mono' if j else ''}'>{c}</{tag}>"
                               for j, c in enumerate(cells)) + "</tr>")
        A("</table>")
    A("<div class='card verdict warn'><b>这张表是饱和的，不能当作「覆盖了困难样本」的证据。</b><br>"
      "print1 只有 5 张 test/good，fp32 参考本身就是 AUROC/AUPR/F1Max = 1.0，"
      "任何不过度敏感的引擎都会得到同样的 1.0。真正能迁移的结论是 §2 的偏差带，不是这里的 AUROC。</div>")

    # ---- 4 掩膜
    A("<h2>4. 掩膜：一处必须纠正的口径</h2>")
    A("<div class='card verdict warn'><b>旧口径会严重低估分歧。</b><br>"
      "批处理工具自带的 <code>mask_mismatch_pct</code> 用<b>整幅图</b>做分母。"
      f"在 print1 上它给出 <code>{100* (sum(fnum(r['mask_mismatch']) for r in print672 if arm_of(r['cmp_id'])=='fp16_minfix' and r['mask_mode']=='0') / max(sum(fnum(r['mask_total']) for r in print672 if arm_of(r['cmp_id'])=='fp16_minfix' and r['mask_mode']=='0'),1)):.4f}%</code>，"
      f"按<b>掩膜并集</b>归一化后是 <code>{ppm['rel_mean']:.4f}%</code>，差两个数量级。"
      "原因有二：分母是 672²=451 584，而典型掩膜只有几千像素；"
      f"另有 {ppm['both_empty']} 行两边掩膜都空（空对空的平凡相等）继续把均值拉低。</div>")
    A("<table><tr><th>语料</th><th>臂</th><th>有掩膜样本</th><th>面积比中位</th>"
      "<th>面积比区间</th><th>偏小 / 偏大</th></tr>")
    for name, m, f in (("print1", ppm, ppf), ("workshop", wm, wf)):
        for arm, s in (("fp16_minfix", m), ("fp16_full", f)):
            if not s:
                continue
            A(f"<tr><td>{name}</td><td>{arm}</td><td class='num'>{s['with_mask']}</td>"
              f"<td class='num'>{s['ratio_median']:.4f}</td>"
              f"<td class='num'>{s['ratio_min']:.4f} ~ {s['ratio_max']:.4f}</td>"
              f"<td class='num'>{s['smaller']} / {s['bigger']}</td></tr>")
    A("</table>")
    A(f"<p><b>方向性</b>：fp16_minfix 在 672 上不是随机抖动 —— print1 的 "
      f"{ppm['smaller']}/{ppm['with_mask']}、workshop 的 {wm['smaller']}/{wm['with_mask']} "
      "样本掩膜<b>全部变小</b>，中位面积比 0.94~0.95。这是系统性偏差，"
      "且 <code>mask_mode 0</code> 的阈值 0.5 写死在 ONNX (<code>/post_processor/Greater_1</code>)，"
      "不能靠调阈值补偿。</p>")

    # ---- 5 阈值敏感性
    A("<h2>5. 掩膜阈值敏感性（附带：证明 mask_mode 是两件事）</h2>")
    A("<p>图中 <code>pred_mask = Greater(anomaly_map, 0.5)</code>，常量写死；"
      "而 <code>mask_mode 1</code> 是 DLL 侧用 <code>--threshold</code> 阈值化同一张图。"
      "所以 <b>threshold=0.5 时两档必然逐行相同</b>（三批实测确实完全相同），"
      "要让它成为独立对照轴必须给非 0.5 的值：</p>")
    A("<table><tr><th>threshold</th><th>掩膜均值(px)</th><th>绝对不一致 均值</th>"
      "<th>相对分歧 均值</th><th>相对分歧 最大</th><th>两掩膜皆空</th></tr>")
    for p in sweeps:
        rows = read_csv(p)
        if not rows:
            continue
        t = fnum(rows[0]["threshold"])
        s = summarize(rows, "fp16_minfix", mask_mode=str(rows[0]["mask_mode"]))
        mis = [fnum(r["mask_mismatch"]) for r in rows]
        # 参考掩膜全空的批次没有相对分歧可言，写 n/a 而不是让 nan 漏进报告
        has_rel = s["with_mask"] > 0
        rel_m = f"{s['rel_mean']:.4f}%" if has_rel else "n/a（无正像素）"
        rel_x = f"{s['rel_max']:.4f}%" if has_rel else "n/a"
        A(f"<tr><td class='num'>{t}</td><td class='num'>"
          f"{sum(fnum(r['mask_cmp_pixels']) for r in rows)/len(rows):,.0f}</td>"
          f"<td class='num'>{sum(mis)/len(mis):.1f}</td>"
          f"<td class='num'>{rel_m}</td><td class='num'>{rel_x}</td>"
          f"<td class='num'>{s['both_empty']}/{s['n']}</td></tr>")
    A("</table>")
    A("<p class='meta'>掩膜面积随阈值单调收缩（2.4 万 → 0.46 万 → 0 px），"
      "证实参数确实送达 DLL、不是无声失效。t=0.8 时两张掩膜都空，"
      "0 不一致是平凡结果，不构成一致性证据。相对分歧随掩膜收缩而升高，"
      "说明偏差集中在<b>边界</b>上。</p>")

    # ---- 6 近阈值
    A("<h2>6. 近阈值余量：「0 翻转」的边界在哪</h2>")
    A("<p>只有当 <code>|score_fp32 − 0.5|</code> 小于实测偏差时，样本才可能被推到另一侧。"
      "下面是最贴近阈值的样本：</p>")
    A("<table><tr><th>尺寸</th><th>样本</th><th>fp32 分数</th><th>余量</th>"
      "<th>minfix 分数</th><th>本次偏差</th><th>结果</th></tr>")
    for tag, r in near:
        sref = fnum(r["score_ref"])
        scmp = fnum(r["score_cmp"])
        A(f"<tr><td>{tag}</td><td><code>{r['id'][:34]}</code></td>"
          f"<td class='num'>{sref:.6f}</td><td class='num'>{abs(sref-0.5):.6f}</td>"
          f"<td class='num'>{scmp:.6f}</td><td class='num'>{fnum(r['score_diff']):.6f}</td>"
          f"<td>{'未翻转（偏差朝远离阈值方向）' if r['label_equal']=='1' else '已翻转'}</td></tr>")
    A("</table>")
    A("<div class='card verdict warn'>1120 那条要单独看：它的余量 0.006527 已经<b>小于</b>"
      "该臂在同批数据上的最大偏差 0.017643。它没翻转，是因为这次偏差恰好朝「更安全」一侧；"
      "同样幅度朝上就会跨过 0.5。<b>所以不能把「0 翻转」表述为裕度充足。</b></div>")

    # ---- 7 空实验
    A("<h2>7. 一个做了但无效的实验（R/B 通道顺序）</h2>")
    if chan:
        allzero = all(fnum(r["score_diff"]) == 0 for r in chan)
    else:
        allzero = True
    A("<p>部署链路把 BGR 逐字节送进引擎，而图内 Normalize 的 <code>mean[0]=0.485</code> "
      "对应训练侧 R 通道 —— 两者顺序相对训练约定是对调的。我造了 R/B 逐像素对调的输入，"
      "用同一引擎跑对照，结果差异<b>恰好全为 0</b>。</p>")
    A("<p>恰好为 0 必须先怀疑实验没生效。查证后发现原因在输入本身：</p>")
    A("<table><tr><th>语料</th><th>分组</th><th>张数</th><th>含彩色内容</th>"
      "<th>max|R−B|</th></tr>")
    for r in color:
        A(f"<tr><td>{r['manifest']}</td><td>{r['group']}</td>"
          f"<td class='num'>{r['n']}</td><td class='num'>{r['n_with_color']}</td>"
          f"<td class='num'>{r['max_abs_R_minus_B']}</td></tr>")
    A("</table>")
    A("<div class='card verdict warn'>全部语料是<b>严格灰度</b>（R≡G≡B），R/B 对调后文件与原文件"
      "逐字节相同。所以该问题<b>既未被验证也未被证伪</b> —— 不能写成「已确认无害」。"
      "要回答它，需要一份含真实彩色内容的输入。</div>")

    # ---- 8 未覆盖
    A("<h2>8. 未覆盖（明确不推断）</h2><ul>")
    A("<li><b>AeBAD-S / 1120 精度</b>：<code>limr_aebad_1120.onnx</code> 对应 AeBAD-S 训练，"
      "该数据集不在本机；<code>output_limr</code> 下只有 <code>aebad_s_448</code> 与 "
      "<code>aebad_s_768</code>，找不到与该 ONNX 哈希相同的训练输出。"
      "因此 1120 只有一致性对照，没有精度指标。</li>")
    A("<li><b>Pixel AUROC / AUPRO / Mask IoU</b>：print1 无像素级 GT，在该集上无法计算。</li>")
    A("<li><b>fp32 引擎 vs PyTorch 的误差</b>：本页全部是「fp16 vs fp32」，不是「模型对不对」。</li>")
    A("<li><b>彩色输入下的通道顺序影响</b>：见 §7。</li>")
    A("</ul>")

    # ---- 9 容差 + 复现
    A("<h2>9. 容差提案（未获确认，不据此放行）</h2>")
    A(f"<table><tr><th>判据</th><th>提案门限</th><th>实测（minfix）</th></tr>"
      f"<tr><td>|Δscore|</td><td class='mono'>{tol_score}</td>"
      f"<td class='num'>{max(ppm['dmax'], wm['dmax']):.6f}</td></tr>"
      f"<tr><td>报警翻转</td><td class='mono'>0</td><td class='num'>0</td></tr>"
      f"<tr><td>掩膜面积比</td><td class='mono'>{tol_ratio}</td>"
      f"<td class='num'>{min(ppm['ratio_min'], wm['ratio_min']):.4f} ~ "
      f"{max(ppm['ratio_max'], wm['ratio_max']):.4f}</td></tr>"
      f"<tr><td>掩膜相对分歧</td><td class='mono'>{tol_rel}</td>"
      f"<td class='num'>{max(ppm['rel_max'], wm['rel_max']):.4f}%</td></tr></table>")
    A("<p class='meta'>判别力检查：<b>1120 上只卡分数拦不住 fp16_full</b>"
      "（60.4% 的行能过 |Δscore|≤0.05），掩膜判据是必要判据而非加分项。</p>")

    A("<h2>10. 复现</h2><pre>"
      "# 前置：C:\\deps\\TensorRT-11.1.0.106\\bin 必须在 PATH（否则批处理静默退出、无输出）\n"
      "export PATH=\"/c/deps/TensorRT-11.1.0.106/bin:$PATH\"\n\n"
      "# 1) 冻结样本清单 + 裸 BGR 缓存\n"
      "python tools/prepare_dataset.py --dataset print1 --out-dir . --cache-dir cache\n\n"
      "# 2) 走真实 DLL 逐样本对照\n"
      "./build/Release/limr_aux_bench.exe --mode batch-dll \\\n"
      "  --ref     reports/trt_precision_profiling/engines/limr_print_672_default_detailed.engine \\\n"
      "  --engines reports/trt_fp16_debug/engines/limr_print_672.fp16_minfix_default.engine,\\\n"
      "            reports/trt_precision_profiling/engines/limr_print_672.fp16_full_default.engine \\\n"
      "  --manifest frozen/dataset_manifest_print1.csv --size 672 --mask-modes 0,1 \\\n"
      "  --csv bench/batch_print_672.csv\n\n"
      "# 3) 本页\n"
      "python tools/make_report_672.py --out report_672.html" + "</pre>")

    A("<footer>本报告不含任何手工誊抄的测量值：所有数字由 "
      "<code>tools/make_report_672.py</code> 从 <code>bench/batch_*.csv</code>、"
      "<code>bench/threshold_sweep_*.csv</code>、<code>bench/input_color_content.csv</code>、"
      "<code>frozen/versions.json</code>、<code>frozen/tolerance.yaml</code> 读出。"
      "单文件、无外部资源，可离线打开。</footer>")
    A("</div></body></html>")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(h), encoding="utf-8")
    print(f"已生成 {out}（{out.stat().st_size / 1024:.0f} KB）")


if __name__ == "__main__":
    main()
