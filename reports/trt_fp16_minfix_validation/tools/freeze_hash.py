#!/usr/bin/env python3
"""freeze_hash.py - 冻结本次验证涉及的一切可变量：仓库 commit、引擎/ONNX/权重哈希、环境版本、运行配置。

H1-F5/F6 要求「记录两个仓库的 commit」，而 F1 的可复现性取决于「当时用的是哪个引擎、
哪份 ONNX、哪个参数文件」。这些都不该靠记忆，所以统一落到 frozen/versions.json。

用法：
    python freeze_hash.py --out frozen/versions.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:
        pass

# 本次验证真正用到的产物：既包括 fp32 参考，也包括失败对照组与最小修复组
ARTIFACTS = [
    ("onnx_print_672",            "h:/trans/limr_print_672.onnx"),
    ("onnx_aebad_1120",           "h:/trans/limr_aebad_1120.onnx"),
    ("ckpt_print_672",            "h:/LiMR-/output_limr/print_672/print1/LiMR/print1/v1/weights/lightning/model.ckpt"),
    ("engine_ref_672",            "h:/trans/lmr_infer_dll/reports/trt_precision_profiling/engines/limr_print_672_default_detailed.engine"),
    ("engine_fp16full_672",       "h:/trans/lmr_infer_dll/reports/trt_precision_profiling/engines/limr_print_672.fp16_full_default.engine"),
    ("engine_fp16minfix_672",     "h:/trans/lmr_infer_dll/reports/trt_fp16_debug/engines/limr_print_672.fp16_minfix_default.engine"),
    ("engine_ref_1120",           "h:/trans/lmr_infer_dll/reports/trt_precision_profiling/engines/limr_aebad_1120_default_detailed.engine"),
    ("engine_fp16full_1120",      "h:/trans/lmr_infer_dll/reports/trt_precision_profiling/engines/limr_aebad_1120.fp16_full_default.engine"),
    ("engine_fp16minfix_1120",    "h:/trans/lmr_infer_dll/reports/trt_fp16_debug/engines/limr_aebad_1120.fp16_minfix_default.engine"),
    ("minfix_onnx_672",           "h:/trans/lmr_infer_dll/reports/trt_fp16_debug/exp_onnx/limr_print_672.fp16_minfix.onnx"),
    ("minfix_onnx_1120",          "h:/trans/lmr_infer_dll/reports/trt_fp16_debug/exp_onnx/limr_aebad_1120.fp16_minfix.onnx"),
]

REPOS = ["h:/trans/lmr_infer_dll", "h:/LiMR-", "h:/LiMR", "h:/trans/clientX20260213ok"]


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git(path: str, *args: str) -> str:
    try:
        r = subprocess.run(["git", "-C", path, *args], capture_output=True, text=True, timeout=60)
        return r.stdout.strip() if r.returncode == 0 else f"<error {r.returncode}: {r.stderr.strip()[:120]}>"
    except Exception as e:
        return f"<error {type(e).__name__}: {e}>"


def nvidia_smi() -> str:
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=60)
        return r.stdout.strip() or r.stderr.strip()
    except Exception as e:
        return f"<error {type(e).__name__}>"


def params_cfg_lines(path: str) -> dict:
    """抓出 d:\\exe\\params.cfg 里与 LiMR 相关的行 —— 换引擎时要改的就是这里。"""
    p = Path(path)
    if not p.is_file():
        return {"exists": False}
    out = {"exists": True, "path": str(p), "lines": []}
    for i, line in enumerate(p.read_text(encoding="gbk", errors="replace").splitlines(), 1):
        if "LiMR" in line or "limr" in line:
            out["lines"].append({"line_no": i, "text": line.strip()})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="frozen/versions.json")
    ap.add_argument("--params-cfg", default=r"d:\exe\params.cfg")
    args = ap.parse_args()

    doc: dict = {"generated_by": "reports/trt_fp16_minfix_validation/tools/freeze_hash.py"}

    doc["repos"] = {}
    for r in REPOS:
        p = Path(r)
        if not (p / ".git").exists():
            doc["repos"][r] = {"is_git": False, "exists": p.exists()}
            continue
        doc["repos"][r] = {
            "is_git": True,
            "branch": git(r, "rev-parse", "--abbrev-ref", "HEAD"),
            "head": git(r, "rev-parse", "HEAD"),
            "head_date": git(r, "log", "-1", "--format=%cI"),
            "dirty_tracked_files": git(r, "status", "--porcelain", "--untracked-files=no").splitlines(),
        }

    doc["artifacts"] = {}
    for name, p in ARTIFACTS:
        f = Path(p)
        if f.is_file():
            doc["artifacts"][name] = {"path": p.replace("\\", "/"), "bytes": f.stat().st_size,
                                      "sha256": sha256_of(f)}
        else:
            doc["artifacts"][name] = {"path": p.replace("\\", "/"), "missing": True}

    doc["environment"] = {
        "gpu": nvidia_smi(),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "note": "TensorRT / CUDA 版本由 limr_aux_bench 启动时打印（[INFO] TensorRT 11.1.0 (build 106), CUDA runtime 12040），"
                "见 bench/ 下的运行记录；driver 见上面的 nvidia-smi 行。",
    }
    doc["runtime_params_cfg"] = params_cfg_lines(args.params_cfg)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(doc, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
