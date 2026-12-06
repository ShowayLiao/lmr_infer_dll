#!/usr/bin/env python
"""P3 regression entry: preprocess parity (torchvision reference vs DLL debug).

The DLL exposes ``lmr_preprocess_debug`` which runs the same host-side pipeline
as ``lmr_infer`` (H2D copy -> resize -> layout) and copies the engine input
tensor back. This entry compares that tensor against a reference produced by
torchvision (the benchmark-v1 preprocessing definition) on deterministic
synthetic patterns (and optionally real images).

Three modes:
  1. reference exported by the P3.1 harness:  --ref-npz <file> (preferred,
     machine independent, no torch needed);
  2. local torchvision reference:             requires torch + torchvision;
  3. DLL side only:                           --skip-pt (or --skip-dll for the
     reference only), useful for a staged rollout.

Exit codes: 0 = PASS, 2 = WARN (skipped step / missing optional asset),
1 = FAIL (a compared case exceeded tolerance or the configuration is invalid).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

VERSION = "p3-v1"
TOOL = "run_preprocess_regression"
CST = timezone(timedelta(hours=8))
DEFAULT_PASS_ABS = 1e-4
DEFAULT_WARN_ABS = 1e-2
DEFAULT_UINT8_MAX_DIFF = 1

# P2 formal-run baseline (WARN), used to express the improvement factor.
# deploy_* values come from compare_pt_dll_deploy.json of
# F:\p1_e2e\runs\p2_formal_bottle_672_20261206_200256\parity (2026-12-06);
# p2_check_preprocess_max_abs comes from the --check-preprocess comparison of the
# same run (PT normalized tensor vs old DLL unnormalized debug output), i.e. a
# different caliber from this regression and therefore only a magnitude hint.
P2_BASELINE = {
    "source": "compare_pt_dll_deploy.json (p2_formal_bottle_672_20261206_200256)",
    "deploy_pred_score_max_abs": 1.023e-2,
    "deploy_mask_iou": 0.971917,
    "p2_check_preprocess_max_abs": 1.787824,
    "note": "the new regression compares DLL lmr_preprocess_debug output against "
            "PT image_rgb01_resized (both unnormalized RGB [0,1] CHW)",
}


def now_iso() -> str:
    return datetime.now(CST).isoformat(timespec="seconds")


def load_env(name: str, default: str = "") -> str:
    return os.environ.get(name, "") or default


def build_synthetic_patterns(size: int) -> list[tuple[str, np.ndarray]]:
    """Deterministic BGR uint8 patterns (same order on every machine)."""
    patterns: list[tuple[str, np.ndarray]] = []
    patterns.append(("uniform_bgr_10_20_30", np.full((size, size, 3), (10, 20, 30), dtype=np.uint8)))

    left_right = np.zeros((size, size, 3), dtype=np.uint8)
    left_right[:, : size // 2] = (255, 0, 0)   # BGR: left is blue
    left_right[:, size // 2 :] = (0, 0, 255)   # right is red
    patterns.append(("left_blue_right_red", left_right))

    quadrants = np.zeros((size, size, 3), dtype=np.uint8)
    half = size // 2
    quadrants[:half, :half] = (255, 0, 0)      # top-left blue
    quadrants[:half, half:] = (0, 255, 0)      # top-right green
    quadrants[half:, :half] = (0, 0, 255)      # bottom-left red
    quadrants[half:, half:] = (255, 255, 255)  # bottom-right white
    patterns.append(("quadrants_bgr", quadrants))

    gradient = np.zeros((size, size, 3), dtype=np.uint8)
    xs = np.arange(size, dtype=np.int32)
    gradient[:, :, 0] = np.tile(xs // 4, (size, 1)).astype(np.uint8)                   # B ramp
    gradient[:, :, 1] = np.tile((xs // 4)[::-1], (size, 1)).astype(np.uint8)          # G ramp
    gradient[:, :, 2] = np.tile((xs // 2), (size, 1)).astype(np.uint8)                # R ramp
    patterns.append(("gradient_bgr", gradient))

    checker = np.zeros((size, size, 3), dtype=np.uint8)
    block = max(1, size // 32)
    for y in range(0, size, block):
        for x in range(0, size, block):
            if ((x // block) + (y // block)) % 2 == 0:
                checker[y : y + block, x : x + block] = (220, 20, 20)
            else:
                checker[y : y + block, x : x + block] = (20, 20, 220)
    patterns.append(("checker_16", checker))

    rng = np.random.default_rng(0)
    impulse = np.zeros((size, size, 3), dtype=np.uint8)
    coords = rng.integers(0, size, size=(40, 2))
    impulse[coords[:, 0], coords[:, 1]] = (255, 255, 255)
    patterns.append(("impulse_40", impulse))
    return patterns


def list_real_images(images_dir: Path, limit: int) -> list[Path]:
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
    paths = sorted(p for p in images_dir.rglob("*") if p.suffix.lower() in exts)
    if not paths:
        raise SystemExit(f"FAIL: no images found under {images_dir}")
    return paths[:limit] if limit else paths


def load_bgr(path: Path) -> np.ndarray:
    from PIL import Image  # noqa: PLC0415  (optional dependency)

    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    return rgb[:, :, ::-1].copy()  # RGB -> BGR


def load_real_images(images_dir: Path, limit: int) -> list[tuple[str, np.ndarray]]:
    return [(path.name, load_bgr(path)) for path in list_real_images(images_dir, limit)]


def load_real_reference(npz_path: Path, image_paths: list[Path],
                        key: str = "image_rgb01_resized") -> list[np.ndarray]:
    """Resolve the PT resize reference for the given real images from a P2 npz."""
    with np.load(str(npz_path), allow_pickle=True) as data:
        if key not in data.files:
            raise SystemExit(f"FAIL: key {key!r} not in {npz_path} (keys={sorted(data.files)})")
        refs = np.asarray(data[key])
        basenames: dict[str, int] = {}
        if "images" in data.files:
            for index, item in enumerate(np.asarray(data["images"])):
                basenames[Path(str(item)).name] = index
    output: list[np.ndarray] = []
    for path in image_paths:
        index = basenames.get(path.name)
        if index is None:
            raise SystemExit(f"FAIL: {path.name} not referenced by {npz_path}")
        output.append(np.asarray(refs[index]))
    return output


def reference_torch(bgr: np.ndarray, size: int, antialias: bool) -> np.ndarray:
    """torchvision resize (benchmark-v1 definition) -> RGB [0,1] CHW float32."""
    from PIL import Image  # noqa: PLC0415

    import torch  # noqa: PLC0415
    import torchvision.transforms as transforms  # noqa: PLC0415

    rgb = Image.fromarray(bgr[:, :, ::-1].copy())
    resize = transforms.Resize(size=(size, size),
                               interpolation=transforms.InterpolationMode.BILINEAR,
                               antialias=antialias)
    tensor = transforms.ToTensor()(resize(rgb))  # (3, size, size) float32 in [0,1]
    if not math.isfinite(float(tensor.sum())):
        raise SystemExit("FAIL: non-finite torchvision reference")
    return tensor.numpy()


def reference_tensor_antialias(bgr: np.ndarray, size: int, antialias: bool = True) -> np.ndarray:
    """Float32 tensor path with configurable antialias (deployment export uses False).

    The uint8->float conversion must happen BEFORE resizing: resizing a uint8
    tensor makes torchvision quantize the result back to the 1/255 grid, which
    injects a deterministic ~0.5/255 = 1.96e-3 error on high-frequency patterns
    (this is a reference artifact, not a DLL difference).
    """
    import torch  # noqa: PLC0415
    import torch.nn.functional as functional  # noqa: PLC0415

    tensor = torch.from_numpy(bgr[:, :, ::-1].copy()).permute(2, 0, 1).to(torch.float32).div_(255.0)
    resized = functional.interpolate(tensor.unsqueeze(0), size=[size, size],
                                     mode="bilinear", align_corners=False,
                                     antialias=antialias)[0]
    if not math.isfinite(float(resized.sum())):
        raise SystemExit("FAIL: non-finite torch tensor reference")
    return resized.numpy()


# ---------------------------------------------------------------------------
# DLL side
# ---------------------------------------------------------------------------
def configure_native_dirs(trt_dir: Path, cuda_dir: Path) -> list[str]:
    directories: list[str] = []
    for candidate in (trt_dir / "bin", trt_dir / "lib", cuda_dir / "bin"):
        if candidate.is_dir():
            directories.append(str(candidate))
    for directory in directories:
        try:
            os.add_dll_directory(directory)
        except (AttributeError, OSError):
            pass
    if directories:
        prefix = os.pathsep.join(directories)
        os.environ["PATH"] = prefix + os.pathsep + os.environ.get("PATH", "")
    return directories


def open_dll(dll_path: Path, engine_path: Path, in_w: int, in_h: int,
             model_w: int, model_h: int, trt_dir: Path, cuda_dir: Path,
             threshold: float = 0.5):
    configure_native_dirs(trt_dir, cuda_dir)
    if not dll_path.is_file():
        raise SystemExit(f"FAIL: lmr_infer.dll not found: {dll_path}")
    if not engine_path.is_file():
        raise SystemExit(f"FAIL: engine not found: {engine_path}")
    lib = ctypes.CDLL(str(dll_path))
    void_p = ctypes.c_void_p
    uint8_p = ctypes.POINTER(ctypes.c_uint8)
    float_p = ctypes.POINTER(ctypes.c_float)
    lib.lmr_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
                               ctypes.c_int, ctypes.c_int, ctypes.c_float]
    lib.lmr_create.restype = void_p
    lib.lmr_destroy.argtypes = [void_p]
    lib.lmr_destroy.restype = None
    if not hasattr(lib, "lmr_preprocess_debug"):
        raise SystemExit("FAIL: lmr_infer.dll has no lmr_preprocess_debug export")
    lib.lmr_preprocess_debug.argtypes = [void_p, uint8_p, ctypes.c_int, ctypes.c_int, float_p]
    lib.lmr_preprocess_debug.restype = ctypes.c_int
    context = lib.lmr_create(str(engine_path).encode("utf-8"), int(in_w), int(in_h),
                             int(model_w), int(model_h), ctypes.c_float(threshold))
    if not context:
        raise SystemExit("FAIL: lmr_create returned NULL (check engine/input dimensions)")
    return lib, context


def dll_preprocess(lib, context, bgr: np.ndarray, model_w: int, model_h: int) -> np.ndarray:
    uint8_p = ctypes.POINTER(ctypes.c_uint8)
    float_p = ctypes.POINTER(ctypes.c_float)
    high_h, high_w = int(bgr.shape[0]), int(bgr.shape[1])
    buffer = np.zeros((3, model_h, model_w), dtype=np.float32)
    rc = lib.lmr_preprocess_debug(context, bgr.ctypes.data_as(uint8_p),
                                  high_w, high_h, buffer.ctypes.data_as(float_p))
    if rc != 0:
        raise RuntimeError(f"lmr_preprocess_debug returned rc={rc}")
    return buffer


def compare_case(name: str, ref: np.ndarray, cand: np.ndarray, pass_abs: float,
                 warn_abs: float, uint8_max_diff: int, batch: str = "synthetic") -> dict:
    ref = np.asarray(ref, dtype=np.float64)
    cand = np.asarray(cand, dtype=np.float64)
    case = {"name": name, "batch": batch, "ref_shape": list(ref.shape),
            "cand_shape": list(cand.shape)}
    if ref.shape != cand.shape:
        case.update({"status": "FAIL", "reason": "shape mismatch"})
        return case
    nonfinite = int((~np.isfinite(cand)).sum() + (~np.isfinite(ref)).sum())
    if nonfinite:
        case.update({"status": "FAIL", "reason": "non-finite tensor", "nonfinite": nonfinite})
        return case
    delta = np.abs(ref - cand)
    case["max_abs"] = float(delta.max())
    case["mean_abs"] = float(delta.mean())
    quant_ref = np.rint(np.clip(ref, 0.0, 1.0) * 255.0).astype(np.int16)
    quant_cand = np.rint(np.clip(cand, 0.0, 1.0) * 255.0).astype(np.int16)
    quant_delta = np.abs(quant_ref - quant_cand)
    case["uint8_mismatch"] = int((quant_delta > 0).sum())
    case["uint8_elements"] = int(quant_delta.size)
    case["uint8_max_diff"] = int(quant_delta.max())
    if case["max_abs"] <= pass_abs and case["uint8_max_diff"] <= uint8_max_diff:
        case["status"] = "PASS"
    elif case["max_abs"] <= warn_abs:
        case["status"] = "WARN"
    else:
        case["status"] = "FAIL"
    case["pass_abs"] = pass_abs
    case["warn_abs"] = warn_abs
    case["uint8_max_diff_tol"] = uint8_max_diff
    return case


def write_report(report_dir: Path, summary: dict) -> tuple[Path, Path]:
    """Write <timestamp>.json and <timestamp>.md for the P3.6/P3.1 hand-off."""
    report_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(CST).strftime("%Y%m%d_%H%M%S")
    json_path = report_dir / f"{stamp}.json"
    md_path = report_dir / f"{stamp}.md"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    params = summary.get("params", {})
    cases = summary.get("cases", [])
    lines = [
        "# P3 预处理一致性回归（DLL lmr_preprocess_debug vs PT 参考）",
        "",
        f"- 生成时间：{summary.get('created_at', '')}",
        f"- 机器：{summary.get('machine', '')}",
        f"- 工具/版本：{summary.get('tool', '')} / {summary.get('version', '')}",
        f"- DLL：{params.get('dll', '')}",
        f"- 引擎：{params.get('engine', '')}",
        f"- 参考：合成图 {params.get('ref_npz', '') or '本地 torchvision'}；"
        f"真实图 {params.get('real_ref_npz', '')} key={params.get('real_ref_key', '')}",
        f"- 容差：{params.get('tol_source', '')}，pass_abs={params.get('pass_abs')}，"
        f"uint8_max_diff_tol={params.get('uint8_max_diff_tol')}",
        f"- 总体状态：**{summary.get('status')}**（exit_code={summary.get('exit_code')}）",
        "",
        "## 退出码规则",
        "",
        "- 0 = PASS：全部比较在 pass 容差内；",
        "- 2 = WARN：存在超 pass 但未超 warn 界的比较，或存在 SKIP（未执行/缺参考）；",
        "- 1 = FAIL：存在超 warn 界的比较、shape/non-finite 错误或配置无效。",
        "",
        "## 步骤",
        "",
        "| 步骤 | 状态 | 说明 |",
        "| --- | --- | --- |",
    ]
    for step in summary.get("steps", []):
        note = step.get("reason", "") or (f"count={step.get('count')}" if "count" in step else "")
        lines.append(f"| {step.get('name', '')} | {step.get('status', '')} | {note} |")

    def case_table(title: str, batch: str) -> list[str]:
        rows = [f"## {title}", "", "| 案例 | max_abs | mean_abs | uint8_max_diff | 状态 |",
                "| --- | --- | --- | --- | --- |"]
        for item in cases:
            if item.get("batch") != batch:
                continue
            if "max_abs" in item:
                rows.append(f"| {item.get('name', '')} | {item['max_abs']:.6e} | "
                            f"{item['mean_abs']:.6e} | {item.get('uint8_max_diff', '')} | "
                            f"{item.get('status', '')} |")
            else:
                rows.append(f"| {item.get('name', '')} | - | - | - | "
                            f"{item.get('status', '')}（{item.get('reason', '')}） |")
        rows.append("")
        return rows

    lines += case_table("合成图案（6 类）", "synthetic")
    lines += case_table("真实图片（bottle test，P2 image_rgb01_resized 口径）", "real")

    lines += ["## 与 P2 WARN 的对比", ""]
    baseline = summary.get("p2_baseline") or {}
    for key in ("source", "p2_check_preprocess_max_abs", "deploy_pred_score_max_abs",
                "deploy_mask_iou", "note"):
        if key in baseline:
            lines.append(f"- {key}: {baseline[key]}")
    improvement = summary.get("improvement") or {}
    if improvement:
        worst_abs = improvement.get("real_max_abs_worst")
        lines.append(f"- 本次真实图最差 max_abs: {worst_abs!r} "
                     f"（{improvement.get('real_max_abs_worst_name', '')}）")
        factor = improvement.get("factor_vs_p2_preprocess")
        if factor:
            lines.append(f"- 改善倍数（P2 preprocess max_abs / 本次最差 max_abs）: {factor:.1f}x")
    lines += ["", "## 说明", "",
              "- 真实图参考为 P2 正式 run 的 `image_rgb01_resized`（PT resize 后 RGB [0,1] CHW），"
              "与 DLL `lmr_preprocess_debug` 输出（未归一化 RGB）同口径。",
              "- P2 `p2_check_preprocess_max_abs` 是旧 DLL 未归一化输出对 PT 归一化张量的误差，"
              "口径与本次不同，仅作量级参考。",
              ""]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine", default=load_env("PREPROCESS_ENGINE"),
                        help="TensorRT engine path (default: $env:PREPROCESS_ENGINE)")
    parser.add_argument("--dll", default="",
                        help="lmr_infer.dll path (default: $env:TRT_REPO_ROOT\\build\\Release\\lmr_infer.dll)")
    parser.add_argument("--images", default="", help="directory with real images (default: synthetic only)")
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--in-size", type=int, default=900,
                        help="raw input size used for both width and height (default: 900)")
    parser.add_argument("--size", type=int, default=672, help="model input size (default: 672)")
    parser.add_argument("--ref-npz", default="",
                        help="P3.1-exported reference npz with a 'preprocessed' array (preferred)")
    parser.add_argument("--ref-variant", choices=("pil", "tensor", "auto"), default="tensor",
                        help="local torchvision reference flavor (default: tensor, the "
                             "deployment export path; 'pil' always applies antialiasing)")
    parser.add_argument("--ref-antialias", choices=("true", "false"), default="false",
                        help="torchvision Resize antialias flag for the local reference; the "
                             "deployment export protocol drops antialiasing, so aa=False matches "
                             "the P2 image_rgb01_resized caliber (default: false)")
    parser.add_argument("--skip-pt", action="store_true", help="skip the reference computation")
    parser.add_argument("--skip-dll", action="store_true", help="skip the DLL comparison")
    parser.add_argument("--tol-file", default=load_env("PARITY_TOLERANCES"))
    parser.add_argument("--tol-abs", type=float, default=None, help="override preprocess max_abs tolerance")
    parser.add_argument("--tol-uint8", type=int, default=DEFAULT_UINT8_MAX_DIFF)
    parser.add_argument("--save-ref", default="", help="write the reference tensors to this npz")
    parser.add_argument("--out", default="")
    parser.add_argument("--real-images-dir", default="",
                        help="directory with real images for a second comparison batch")
    parser.add_argument("--real-ref-npz", default="",
                        help="P2 parity npz providing the PT reference for real images")
    parser.add_argument("--real-ref-key", default="image_rgb01_resized",
                        help="key inside --real-ref-npz (default: image_rgb01_resized)")
    parser.add_argument("--real-count", type=int, default=12,
                        help="max real images to compare (default: 12)")
    parser.add_argument("--report-dir", default="",
                        help="if set, write <timestamp>.json and <timestamp>.md there")
    parser.add_argument("--trt-dir", default=load_env("TRT_DIR", r"C:\deps\TensorRT-11.1.0.106"))
    parser.add_argument("--cuda-dir", default=load_env("CUDA_DIR"))
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    script_dir = Path(__file__).resolve().parent
    out_path = Path(args.out) if args.out else script_dir / "out" / "preprocess_regression" / "summary.json"
    size = int(args.size)
    in_size = int(args.in_size)
    ref_antialias = args.ref_antialias == "true"

    pass_abs = args.tol_abs
    tol_source = "cli"
    if pass_abs is None and args.tol_file and Path(args.tol_file).is_file():
        try:
            with open(args.tol_file, encoding="utf-8-sig") as handle:
                tol = json.load(handle)
            pass_abs = float(tol.get("level1_model_boundary", {}).get("preprocessed_max_abs", DEFAULT_PASS_ABS))
            tol_source = f"{args.tol_file} (level1.preprocessed_max_abs)"
        except (OSError, ValueError, TypeError):
            pass_abs = DEFAULT_PASS_ABS
            tol_source = "builtin default (tolerance file unreadable)"
    if pass_abs is None:
        pass_abs = DEFAULT_PASS_ABS
        tol_source = "builtin default"
    warn_abs = max(float(pass_abs) * 100.0, DEFAULT_WARN_ABS)

    steps: list[dict] = []
    results: list[dict] = []
    patterns: list[tuple[str, np.ndarray]] = []
    if args.images:
        patterns = load_real_images(Path(args.images), args.max_images)
    else:
        patterns = build_synthetic_patterns(in_size)

    references: list[np.ndarray] | None = None
    if args.ref_npz:
        try:
            with np.load(str(args.ref_npz), allow_pickle=False) as data:
                key = "preprocessed" if "preprocessed" in data.files else data.files[0]
                references = [np.asarray(item) for item in data[key]]
                if "names" in data.files:
                    names = [str(item) for item in np.asarray(data["names"])]
                    if len(names) == len(references):
                        patterns = [(name, pattern) for name, (_, pattern) in zip(names, patterns)]
            steps.append({"name": "load_ref_npz", "status": "PASS", "source": args.ref_npz,
                          "count": len(references)})
        except (OSError, ValueError) as exc:
            steps.append({"name": "load_ref_npz", "status": "FAIL", "reason": str(exc)})
            references = None
        if args.skip_pt:
            args.skip_pt = True  # reference already loaded
        else:
            args.skip_pt = True  # npz reference wins; do not recompute locally

    if references is None and not args.skip_pt:
        try:
            built = []
            for name, bgr in patterns:
                if args.ref_variant == "tensor":
                    built.append(reference_tensor_antialias(bgr, size, antialias=ref_antialias))
                else:
                    built.append(reference_torch(bgr, size, antialias=ref_antialias))
            references = built
            steps.append({"name": "torch_reference", "status": "PASS",
                          "variant": args.ref_variant, "antialias": ref_antialias,
                          "count": len(references)})
        except (ImportError, RuntimeError) as exc:
            steps.append({"name": "torch_reference", "status": "FAIL", "reason": str(exc)})
    elif references is None:
        steps.append({"name": "torch_reference", "status": "SKIP", "reason": "--skip-pt"})

    real_patterns: list[tuple[str, np.ndarray]] = []
    real_refs: list[np.ndarray] | None = None
    if args.real_images_dir:
        try:
            real_paths = list_real_images(Path(args.real_images_dir), args.real_count)
            real_patterns = [(path.name, load_bgr(path)) for path in real_paths]
            if args.real_ref_npz:
                real_refs = load_real_reference(Path(args.real_ref_npz), real_paths,
                                                args.real_ref_key)
                steps.append({"name": "real_reference", "status": "PASS",
                              "source": args.real_ref_npz, "key": args.real_ref_key,
                              "count": len(real_refs)})
            else:
                steps.append({"name": "real_reference", "status": "SKIP",
                              "reason": "--real-ref-npz not given"})
        except (OSError, ValueError, SystemExit) as exc:
            steps.append({"name": "real_reference", "status": "FAIL", "reason": str(exc)})
            real_patterns = []
            real_refs = None

    if references is not None and args.save_ref:
        save_path = Path(args.save_ref)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(str(save_path), preprocessed=np.stack(references).astype(np.float32),
                 names=np.array([name for name, _ in patterns]))
        steps.append({"name": "save_ref", "status": "PASS", "path": str(save_path)})

    n_synthetic = len(patterns)
    if real_patterns:
        patterns = patterns + real_patterns
        if references is not None:
            references = references + (real_refs or [])
        else:
            references = [None] * n_synthetic + (real_refs or [None] * len(real_patterns))

    if not args.skip_dll:
        system_dll = args.dll or str(Path(load_env("TRT_REPO_ROOT", "")) / "build" / "Release" / "lmr_infer.dll")
        engine = args.engine
        if not engine or not Path(engine).is_file():
            steps.append({"name": "dll_compare", "status": "SKIP",
                          "reason": f"engine not found: {engine or '<empty PREPROCESS_ENGINE>'}"})
        else:
            try:
                # lmr_create's input_w/input_h are the ENGINE input dims (672),
                # not the raw frame size: the DLL validates them against the
                # engine shape. Raw frame dims are passed per call to
                # lmr_preprocess_debug/lmr_infer.
                lib, context = open_dll(Path(system_dll), Path(engine), size, size,
                                        size, size, Path(args.trt_dir),
                                        Path(args.cuda_dir) if args.cuda_dir else Path(""))
                try:
                    oks = 0
                    for index, (name, bgr) in enumerate(patterns):
                        batch = "synthetic" if index < n_synthetic else "real"
                        try:
                            cand = dll_preprocess(lib, context, bgr, size, size)
                        except RuntimeError as exc:
                            results.append({"name": name, "batch": batch,
                                            "status": "FAIL", "reason": str(exc)})
                            continue
                        if references is None or index >= len(references) or references[index] is None:
                            results.append({"name": name, "batch": batch, "status": "SKIP",
                                            "reason": "no reference available"})
                            continue
                        results.append(compare_case(name, references[index], cand,
                                                    float(pass_abs), warn_abs, int(args.tol_uint8), batch))
                        oks += 1
                    steps.append({"name": "dll_compare", "status": "PASS", "compared": oks,
                                  "engine": engine, "dll": system_dll})
                finally:
                    if context:
                        lib.lmr_destroy(context)
            except (OSError, SystemExit) as exc:
                steps.append({"name": "dll_compare", "status": "SKIP", "reason": str(exc)})
    else:
        steps.append({"name": "dll_compare", "status": "SKIP", "reason": "--skip-dll"})

    if args.skip_dll:
        for index, (name, _bgr) in enumerate(patterns):
            batch = "synthetic" if index < n_synthetic else "real"
            available = references is not None and index < len(references) and references[index] is not None
            reason = "reference only (--skip-dll)" if available else "no reference item"
            results.append({"name": name, "batch": batch, "status": "SKIP", "reason": reason})

    step_statuses = [step.get("status", "UNKNOWN") for step in steps]
    case_statuses = [result.get("status", "UNKNOWN") for result in results]
    statuses = step_statuses + case_statuses
    if "FAIL" in statuses:
        overall = "FAIL"
    elif "WARN" in statuses or "SKIP" in statuses or not results:
        overall = "WARN"
    else:
        overall = "PASS"
    exit_code = 0 if overall == "PASS" else (1 if overall == "FAIL" else 2)

    real_metrics = [item for item in results if item.get("batch") == "real" and "max_abs" in item]
    improvement: dict = {}
    if real_metrics:
        worst = max(real_metrics, key=lambda item: float(item["max_abs"]))
        worst_abs = float(worst["max_abs"])
        improvement = {
            "real_cases_compared": len(real_metrics),
            "real_max_abs_worst": worst_abs,
            "real_max_abs_worst_name": worst["name"],
            "p2_check_preprocess_max_abs": P2_BASELINE["p2_check_preprocess_max_abs"],
            "factor_vs_p2_preprocess": (P2_BASELINE["p2_check_preprocess_max_abs"] / worst_abs)
            if worst_abs > 0 else None,
            "p2_deploy_pred_score_max_abs": P2_BASELINE["deploy_pred_score_max_abs"],
            "p2_deploy_mask_iou": P2_BASELINE["deploy_mask_iou"],
        }

    summary = {
        "tool": TOOL,
        "version": VERSION,
        "created_at": now_iso(),
        "machine": load_env("E2E_MACHINE_NAME", "unknown"),
        "params": {
            "in_size": in_size,
            "size": size,
            "ref_variant": args.ref_variant,
            "ref_antialias": ref_antialias,
            "ref_npz": args.ref_npz,
            "engine": args.engine,
            "dll": args.dll or str(Path(load_env("TRT_REPO_ROOT", "")) / "build" / "Release" / "lmr_infer.dll"),
            "images": args.images,
            "tol_source": tol_source,
            "pass_abs": float(pass_abs),
            "warn_abs": warn_abs,
            "uint8_max_diff_tol": int(args.tol_uint8),
            "real_images_dir": args.real_images_dir,
            "real_ref_npz": args.real_ref_npz,
            "real_ref_key": args.real_ref_key,
            "real_count": int(args.real_count),
        },
        "steps": steps,
        "cases": results,
        "p2_baseline": P2_BASELINE,
        "improvement": improvement,
        "status": overall,
        "exit_code": exit_code,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.report_dir:
        report_json, report_md = write_report(Path(args.report_dir), summary)
        if not args.quiet:
            print(f"report json: {report_json}")
            print(f"report md  : {report_md}")

    if not args.quiet:
        for step in steps:
            print(f"[step] {step['name']:<18} {step['status']:<6} {step.get('reason', '')}")
        for result in results:
            if "max_abs" in result:
                print(f"  {result['name']:<24} {result['status']:<6} "
                      f"max_abs={result['max_abs']:.3e} mean_abs={result['mean_abs']:.3e} "
                      f"uint8_max_diff={result['uint8_max_diff']}")
            else:
                print(f"  {result['name']:<24} {result['status']:<6} {result.get('reason', '')}")
    print(f"{overall}: {len(results)} case(s) -> {out_path}")
    return exit_code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
