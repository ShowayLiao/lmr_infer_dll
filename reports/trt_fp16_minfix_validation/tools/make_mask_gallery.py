#!/usr/bin/env python3
"""make_mask_gallery.py - 把逐像素掩膜做成可看的对比图 + HTML 画廊。

掩膜由 limr_aux_bench 的 `--mode batch-dll --mask-out <dir> --ids <...>` 导出（PGM P5），
是**生产 DLL 实际输出的位图**，不是事后用 anomaly_map 重新阈值化的近似。

每个样本出一张两行图：
  第一行：原图 | fp32 参考掩膜 | fp16_minfix 掩膜 | fp16_full 掩膜
  第二行：差异(ref vs minfix) | 差异区域放大 | 差异(ref vs full) | 差异区域放大

差异图的配色（固定，避免读图时猜）：
  灰   = 两者都判为背景
  绿   = 两者都判为缺陷（一致）
  红   = 参考判缺陷、对照臂漏了  ← 「漏检」
  蓝   = 参考判背景、对照臂多判了 ← 「误检」

用法：
    python tools/make_mask_gallery.py --manifest frozen/dataset_manifest_print1.csv \
        --mask-dir cache/mask_out --ids 24116_39_37,26016_39_42 --out-dir mask_gallery
"""
from __future__ import annotations

import argparse
import csv
import html
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:
        pass

import cv2
import numpy as np

PANEL = 480           # 单个面板边长（像素）
BG = (28, 30, 34)     # 面板背景（BGR）
TEXT = (235, 238, 242)
GRAY_BG = (60, 63, 68)
GREEN = (60, 200, 90)
RED = (60, 60, 230)
BLUE = (230, 140, 60)


def read_pgm(path: Path) -> np.ndarray:
    """读 P5 PGM。自己解析而不是依赖 cv2 对 netpbm 的支持差异。"""
    data = path.read_bytes()
    # 头部：P5 <w> <h> <maxval>\n
    parts, idx = [], 0
    while len(parts) < 4:
        while idx < len(data) and data[idx : idx + 1].isspace():
            idx += 1
        if data[idx : idx + 1] == b"#":
            while idx < len(data) and data[idx : idx + 1] != b"\n":
                idx += 1
            continue
        start = idx
        while idx < len(data) and not data[idx : idx + 1].isspace():
            idx += 1
        parts.append(data[start:idx])
    idx += 1  # 跳过 maxval 后的单个换行
    magic, w, h, _ = parts
    assert magic == b"P5", f"不是 P5 PGM: {path}"
    w, h = int(w), int(h)
    px = np.frombuffer(data[idx : idx + w * h], dtype=np.uint8).reshape(h, w)
    return (px > 127).astype(np.uint8)


def find_mask(mask_dir: Path, sample_id: str, arm_key: str) -> np.ndarray | None:
    """按 `<id>__m0__k<k>__<arm>.pgm` 找文件；arm_key 用于区分 ref / minfix / full。"""
    for p in sorted(mask_dir.glob(f"{sample_id}__*.pgm")):
        name = p.name
        if arm_key == "ref" and "__k0__ref" in name:
            return read_pgm(p)
        if arm_key == "minfix" and "minfix" in name:
            return read_pgm(p)
        if arm_key == "full" and "fp16_full" in name:
            return read_pgm(p)
    return None


def panel(img: np.ndarray, label: str, bg=BG) -> np.ndarray:
    """把图像等比缩放并贴到固定尺寸面板上，顶部留一条写标签。"""
    bar = 34
    out = np.full((PANEL + bar, PANEL, 3), bg, np.uint8)
    h, w = img.shape[:2]
    s = min(PANEL / w, PANEL / h)
    rw, rh = max(1, int(w * s)), max(1, int(h * s))
    resized = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_AREA)
    x0 = (PANEL - rw) // 2
    y0 = bar + (PANEL - rh) // 2
    out[y0 : y0 + rh, x0 : x0 + rw] = resized
    cv2.putText(out, label, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, TEXT, 1, cv2.LINE_AA)
    return out


def mask_rgb(mask: np.ndarray, color) -> np.ndarray:
    img = np.zeros((*mask.shape, 3), np.uint8)
    img[mask.astype(bool)] = color
    return img


def diff_rgb(ref: np.ndarray, cmp: np.ndarray) -> np.ndarray:
    img = np.full((*ref.shape, 3), 0, np.uint8)
    r, c = ref.astype(bool), cmp.astype(bool)
    img[r & c] = GREEN
    img[r & ~c] = RED
    img[~r & c] = BLUE
    return img


def zoom_diff_region(orig_gray: np.ndarray, ref: np.ndarray, cmp: np.ndarray,
                     pad: int = 10) -> tuple[np.ndarray, int]:
    """把差异发生的位置裁出来放大，并把差异像素**填色**（不是画轮廓）。

    上一版只画 1 px 轮廓：当画面里存在大片"两边都判缺陷"的绿色区域时，
    几百个像素的差异被压在绿色里根本看不出来 —— 而这正是要看的量。
    现在把原图压暗作底，差异像素直接填成红/蓝，并膨胀 1 px 保证缩放到
    480 面板后仍然可见。
    """
    r, c = ref.astype(bool), cmp.astype(bool)
    diff = r ^ c
    if not diff.any():
        # 没有差异可放大时退化成整幅近邻放大。注意要补成 3 通道：panel() 往 3 通道
        # 画布上贴图，返回灰度会让 numpy 广播失败。
        return cv2.cvtColor(cv2.resize(orig_gray, (PANEL, PANEL),
                                       interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR), 0
    ys, xs = np.where(diff)
    h, w = orig_gray.shape
    y0, y1 = max(0, ys.min() - pad), min(h, ys.max() + pad)
    x0, x1 = max(0, xs.min() - pad), min(w, xs.max() + pad)
    base = cv2.cvtColor(orig_gray[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR)
    base = (base.astype(np.float32) * 0.45).astype(np.uint8)   # 压暗，避免抢色
    miss = (r & ~c)[y0:y1, x0:x1]
    extra = (~r & c)[y0:y1, x0:x1]
    k = np.ones((3, 3), np.uint8)
    base[cv2.dilate(miss.astype(np.uint8), k).astype(bool)] = RED
    base[cv2.dilate(extra.astype(np.uint8), k).astype(bool)] = BLUE
    return cv2.resize(base, (PANEL, PANEL), interpolation=cv2.INTER_NEAREST), int(diff.sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--mask-dir", required=True)
    ap.add_argument("--ids", required=True, help="逗号分隔")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prefix", default="", help="画廊标题前缀（如 print1 / workshop）")
    args = ap.parse_args()

    mask_dir = Path(args.mask_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = [x.strip() for x in args.ids.split(",") if x.strip()]

    rows = {}
    with open(args.manifest, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows[r["id"]] = r

    cards = []
    for sid in ids:
        r = rows.get(sid)
        if r is None:
            print(f"[跳过] 清单里没有 {sid}")
            continue
        raw = np.fromfile(r["raw_bgr"], dtype=np.uint8)
        img = raw.reshape(int(r["h"]), int(r["w"]), 3)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        ref = find_mask(mask_dir, sid, "ref")
        mn = find_mask(mask_dir, sid, "minfix")
        fu = find_mask(mask_dir, sid, "full")
        if ref is None or mn is None:
            print(f"[跳过] {sid} 缺掩膜文件")
            continue

        # 面板尺寸统一到 672（引擎输出分辨率），原图按同一坐标系缩放
        side = ref.shape[0]
        if gray.shape[0] != side or gray.shape[1] != side:
            gray = cv2.resize(gray, (side, side), interpolation=cv2.INTER_AREA)
        orig = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        r1 = [
            panel(orig, "original (resized)"),
            panel(mask_rgb(ref, GREEN), f"fp32 ref mask  {int(ref.sum())} px"),
            panel(mask_rgb(mn, GREEN), f"fp16 minfix  {int(mn.sum())} px"),
        ]
        if fu is not None:
            r1.append(panel(mask_rgb(fu, RED), f"fp16 full  {int(fu.sum())} px"))
        else:
            r1.append(panel(np.zeros((2, 2, 3), np.uint8), "fp16 full: n/a"))

        d_mn = diff_rgb(ref, mn)
        z_mn, n_mn = zoom_diff_region(gray, ref, mn)
        r2 = [
            panel(d_mn, f"diff ref vs minfix  {int((ref ^ mn).sum())} px"),
            panel(z_mn, f"zoom @ diff  ({n_mn} px)"),
        ]
        if fu is not None:
            d_fu = diff_rgb(ref, fu)
            z_fu, n_fu = zoom_diff_region(gray, ref, fu)
            r2.append(panel(d_fu, f"diff ref vs full  {int((ref ^ fu).sum())} px"))
            r2.append(panel(z_fu, f"zoom @ diff  ({n_fu} px)"))
        else:
            r2.append(panel(np.zeros((2, 2, 3), np.uint8), "n/a"))
            r2.append(panel(np.zeros((2, 2, 3), np.uint8), "n/a"))

        grid = np.vstack([np.hstack(r1), np.hstack(r2)])
        fn = f"{args.prefix + '__' if args.prefix else ''}{sid}.png"
        cv2.imwrite(str(out_dir / fn), grid)
        print(f"已生成 {fn}")

        # 供 HTML 用的说明
        rel = ""
        if ref.sum() + mn.sum() > 0:
            union = int((ref | mn).sum())
            rel = f"，minfix 相对分歧 {100.0 * int((ref ^ mn).sum()) / max(union, 1):.2f}%"
        cards.append({
            "id": sid,
            "split": r.get("split", ""),
            "file": fn,
            "ref": int(ref.sum()), "minfix": int(mn.sum()),
            "full": int(fu.sum()) if fu is not None else -1,
            "n_mn": int((ref ^ mn).sum()),
            "n_fu": int((ref ^ fu).sum()) if fu is not None else -1,
            "rel": rel,
        })

    # ---- HTML 画廊
    # 分两次调用（print1 / workshop）时不能让后一次覆盖前一次的索引，
    # 所以每次把自己这批卡片写成 _cards_<prefix>.json，索引统一从全部卡片重建。
    import json
    (out_dir / f"_cards_{args.prefix or 'all'}.json").write_text(
        json.dumps(cards, ensure_ascii=False, indent=2), encoding="utf-8")
    all_cards = []
    for p in sorted(out_dir.glob("_cards_*.json")):
        all_cards.extend(json.loads(p.read_text(encoding="utf-8")))
    cards = all_cards

    h = ['<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">',
         "<title>FP16 掩膜对比画廊</title>",
         "<style>body{margin:0;background:#15171a;color:#e6edf3;"
         "font:15px/1.7 -apple-system,'Segoe UI','Microsoft YaHei',sans-serif}"
         ".wrap{max-width:1100px;margin:0 auto;padding:28px 20px 60px}"
         "h1{font-size:22px} h2{font-size:17px;margin:34px 0 8px;color:#9fd0ff}"
         "img{width:100%;border:1px solid #2b3038;border-radius:8px;display:block}"
         ".meta{color:#8b949e;font-size:13.5px}"
         ".key span{display:inline-block;margin-right:16px;font-size:13.5px}"
         ".sw{display:inline-block;width:12px;height:12px;border-radius:3px;"
         "vertical-align:-1px;margin-right:5px}"
         "</style></head><body><div class='wrap'>",
         "<h1>FP16 掩膜对比 · 全部样本</h1>",
         "<p class='meta'>掩膜为生产 DLL 实际输出位图（<code>lmr_infer</code> 的 "
         "<code>pred_mask</code>），非事后阈值化近似。差异放大图用轮廓标边界："
         "<b style='color:#3cc85a'>绿=参考</b>、<b style='color:#e63c3c'>红=对照臂</b>。</p>",
         "<p class='key'><span><i class='sw' style='background:#3cc85a'></i>两者都判缺陷</span>"
         "<span><i class='sw' style='background:#e63c3c'></i>参考有、对照臂漏</span>"
         "<span><i class='sw' style='background:#3c8ce6'></i>参考无、对照臂多判</span></p>"]
    for c in cards:
        full_txt = "n/a" if c["full"] < 0 else f"{c['full']} px"
        h.append(f"<h2>{html.escape(c['id'])} <span class='meta'>· {html.escape(c['split'])}</span></h2>")
        h.append(f"<p class='meta'>参考 {c['ref']} px · minfix {c['minfix']} px · "
                 f"full {full_txt} · 不一致 minfix {c['n_mn']} px"
                 + (f" / full {c['n_fu']} px" if c["n_fu"] >= 0 else "")
                 + f"{c['rel']}</p>")
        h.append(f"<a href='{html.escape(c['file'])}'><img src='{html.escape(c['file'])}'></a>")
    h.append("</div></body></html>")
    (out_dir / "index.html").write_text("\n".join(h), encoding="utf-8")
    print(f"\n画廊 -> {out_dir / 'index.html'}")


if __name__ == "__main__":
    main()
