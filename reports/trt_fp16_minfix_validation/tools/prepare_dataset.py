#!/usr/bin/env python3
"""prepare_dataset.py - 冻结数据集清单，并把图片解码成「引擎侧同一份」裸 BGR。

H1-F1/F2 要求的是「全数据集」验证，因此这里做两件事：

  1. 逐样本记录来源文件的 sha256、像素尺寸、所属 split 与图像级标签，
     写成 frozen/dataset_manifest.jsonl（可审计）与 frozen/dataset_manifest.csv
     （给 C++ 批处理工具读）。
  2. 用 cv2 解码成 3 通道交错裸 BGR 落到 cache/ 下。这一步只做**无损解码**，
     不缩放、不裁剪、不归一化 —— 缩放/裁剪/归一化全部留给 DLL 侧真实的
     NPP + layoutConvertNorm 路径，这样 fp32 与 fp16 两组拿到的字节完全一致，
     且与 F6 真实客户端走的是同一条预处理代码。

注意：ff16 与 fp32 的输入必须逐字节相同，所以 cache 只生成一次、两组共用。

用法：
    python prepare_dataset.py --dataset print1 \\
        --print-root h:/LiMR-/datasets/print/print1 \\
        --cache cache/print1 --out frozen

    python prepare_dataset.py --dataset print1 --verify-only   # 只校验已冻结清单

数据集注册表里记录了已知缺口：AeBAD_S 与 ZipperAD 的可用性随机器状态变化，
脚本会如实报告「缺什么」，不会因为目录不存在就静默跳过。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:
        pass

import cv2
import numpy as np

# split 名 -> (相对目录, 图像级标签)。AeBAD/print 这类只有图像级标签的数据集，
# 标签直接来自目录语义：good=0、defective/异常域=1。
IMG_EXT = {".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff"}

# 分厂目录名 -> ASCII slug（缓存文件名与 C++ 清单路径必须是 ASCII）
GROUP_SLUG = {
    "塑钢分厂": "sugang",
    "尼龙分厂": "nilong",
    "注塑分厂": "zhusu",
    "金属分厂": "jinshu",
}


def _ascii_slug(text: str) -> str:
    """把含中文/空格的名字压成 ASCII 标识；保留可读部分，必要时补哈希防重名。"""
    keep = "".join(ch if (ch.isalnum() and ord(ch) < 128) or ch in "-_." else "_" for ch in text)
    keep = keep.strip("_") or "x"
    if keep != text:
        keep = f"{keep}_{hashlib.sha1(text.encode('utf-8')).hexdigest()[:6]}"
    return keep


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def collect_samples(dataset: str, root: Path, limit_per_group: int | None = None) -> list[dict]:
    """按数据集注册表枚举样本；缺失的子目录会被记录下来而不抛异常。"""
    if dataset == "print1":
        # 与 tools/limr/test_print_672.bat 的 --folder-normal-dir / --folder-abnormal-dir 一致
        splits = [("train", "train/good", 0),
                  ("test", "test/good", 0),
                  ("test", "test/defective", 1)]
        samples: list[dict] = []
        for split, rel, label in splits:
            d = root / rel
            if not d.is_dir():
                print(f"[缺口] {dataset}: 目录不存在 {d}")
                continue
            files = sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXT)
            for p in files:
                samples.append({"id": p.stem, "src": str(p), "split": split,
                                "group": rel, "gt_label": label})
            print(f"[收集] {rel}: {len(files)} 张（gt_label={label}）")
        return samples

    if dataset == "workshop":
        # 各分厂漏检/难检示例：真实产线图，**没有标签**（gt_label=-1，不做图像级指标，
        # 只用来衡量两个引擎在同一份真实输入上的一致性，以及 F2 的动态范围）。
        #
        # 目录名是中文，而 C++ 侧用 std::ifstream 打开的是窄字符路径（按 ANSI 代码页解析），
        # 中文路径必然打不开 —— 实测报「读不出裸 BGR（清单尺寸与实际字节数不符）」。
        # 所以缓存文件名与清单里的路径列一律用 ASCII slug，中文原名只留在 jsonl 里备查。
        samples = []
        for top in sorted(os.listdir(root)):
            d = root / top
            if not d.is_dir():
                continue
            slug = GROUP_SLUG.get(top) or _ascii_slug(top)
            files = sorted(p for dp, _, fs in os.walk(d) for p in [Path(dp) / f for f in fs]
                           if p.suffix.lower() in IMG_EXT)
            if limit_per_group:
                files = files[:limit_per_group]
            for p in files:
                stem = _ascii_slug(p.stem)
                samples.append({"id": f"{slug}__{stem}", "src": str(p), "split": slug,
                                "group": slug, "group_zh": top, "gt_label": -1})
            print(f"[收集] {top} -> {slug}: 取 {len(files)} 张（无标签）")
        return samples

    raise SystemExit(f"未注册的数据集: {dataset}")


def decode_to_raw(src: Path, dst: Path) -> tuple[int, int, str]:
    """PNG/BMP -> 3 通道交错裸 BGR。只解码，不做任何几何/数值变换。"""
    buf = np.fromfile(str(src), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)  # IMREAD_COLOR 永远给 3 通道 BGR
    if img is None:
        raise SystemExit(f"解码失败: {src}")
    img = np.ascontiguousarray(img)
    dst.parent.mkdir(parents=True, exist_ok=True)
    img.tofile(str(dst))
    return img.shape[1], img.shape[0], sha256_of(dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["print1", "workshop"])
    ap.add_argument("--print-root", default=None)
    ap.add_argument("--root", default=None, help="数据集根目录（workshop 用它）")
    ap.add_argument("--limit-per-group", type=int, default=None,
                    help="每个分组最多取多少张（workshop 用；裸 BGR 每张可达十几 MB）")
    ap.add_argument("--cache", default=None, help="裸 BGR 缓存目录，默认 <out>/cache/<dataset>")
    ap.add_argument("--out", default="frozen", help="冻结产物目录")
    ap.add_argument("--verify-only", action="store_true",
                    help="只重算 sha256 与清单比对，不重新解码")
    args = ap.parse_args()

    default_roots = {"print1": "h:/LiMR-/datasets/print/print1",
                     "workshop": "h:/LiMR-/datasets/各分厂漏检和难以检测示例"}
    root = Path(args.root or args.print_root or default_roots[args.dataset])
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache) if args.cache else out_dir / "cache" / args.dataset

    samples = collect_samples(args.dataset, root, args.limit_per_group)
    if not samples:
        raise SystemExit("没有收集到任何样本，检查 --print-root")

    if args.verify_only:
        n_bad = 0
        for line in (out_dir / f"dataset_manifest_{args.dataset}.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            got = sha256_of(Path(rec["src"]))
            if got != rec["src_sha256"]:
                print(f"[不一致] {rec['src']} 期望 {rec['src_sha256']} 实得 {got}")
                n_bad += 1
        print(f"校验完成: {'全部一致' if n_bad == 0 else str(n_bad) + ' 个文件已变化'}")
        return

    records: list[dict] = []
    for i, s in enumerate(samples, 1):
        src = Path(s["src"])
        dst = cache / (s["id"] + ".bgr")
        w, h, raw_sha = decode_to_raw(src, dst)
        rec = dict(s)
        rec.update({
            "src_sha256": sha256_of(src),
            "raw_bgr": str(dst).replace("\\", "/"),
            "raw_sha256": raw_sha,
            "raw_bytes": os.path.getsize(dst),
            "w": w, "h": h,
            "pixel_gt": False,  # print1 不带 ground_truth/，像素级 GT 不存在
        })
        records.append(rec)
        if i % 10 == 0 or i == len(samples):
            print(f"  解码 {i}/{len(samples)}")

    # JSONL：审计用，逐样本可追溯
    with open(out_dir / f"dataset_manifest_{args.dataset}.jsonl", "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # CSV：C++ 批处理工具读这个（列顺序 = 前 6 列固定）
    with open(out_dir / f"dataset_manifest_{args.dataset}.csv", "w", encoding="utf-8") as f:
        f.write("id,raw_bgr,w,h,split,gt_label\n")
        for rec in records:
            f.write(f"{rec['id']},{rec['raw_bgr']},{rec['w']},{rec['h']},"
                    f"{rec['split']},{rec['gt_label']}\n")

    labeled = [r for r in records if r["gt_label"] in (0, 1)]
    n_pos = sum(r["gt_label"] for r in labeled)
    notes = {
        "print1": "print1 无 ground_truth/，只能出图像级指标（AUROC/AUPR/F1Max/PB5）；"
                  "像素级指标（Pixel AUROC/F1、AUPRO、Mask IoU）在本数据集上不可能计算。",
        "workshop": "各分厂示例无标签（gt_label=-1）：只能衡量「两个引擎在同一份真实输入上的一致性」"
                    "与动态范围，不能得出精度指标。",
    }
    summary = {
        "dataset": args.dataset,
        "root": str(root).replace("\\", "/"),
        "n_samples": len(records),
        "n_labeled": len(labeled),
        "n_normal": len(labeled) - n_pos,
        "n_anomalous": n_pos,
        "by_group": {k: sum(1 for r in records if r["group"] == k)
                     for k in sorted({r["group"] for r in records})},
        "pixel_gt": False,
        "note": notes[args.dataset],
    }
    (out_dir / f"dataset_summary_{args.dataset}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
