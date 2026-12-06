#!/usr/bin/env python
"""P3.1 operator-level preprocessing parity harness (NPP vs torchvision).

The benchmark-v1 deployment reference preprocesses an image with
``torchvision Resize(bilinear, antialias=False)`` on a float32 RGB [0,1] image
(the exported graph cannot carry antialiasing; see
``F:\\p1_e2e\\LiMR-\\src\\anomalib\\pre_processing\\utils\\transform.py``).
The P2 DLL instead resized 8-bit packed BGR with NPP and converted channel order
afterwards. This script quantifies the difference stage by stage:

  layer A  torchvision antialias=True  vs antialias=False   (training protocol
           vs exported/deployment protocol: the algorithmic, unfixable part)
  layer B  torchvision antialias=False (the strict P2 acceptance reference)
  layer C  NPP variants / custom kernel vs layer B

It drives ``test_preprocess_parity.exe`` (built from ``test/
test_preprocess_parity.cu`` + ``src/kernels/preprocess.cu``), which writes the
float32 RGB CHW tensor for each algorithm; the reference tensors are produced
here with torch + torchvision. Synthetic cases are self-contained (no dataset),
real cases can be supplied with ``--images-dir``.

Typical invocation (run inside the algorithm venv so torch is available):

  H:\\LiMR-\\.venv\\Scripts\\python.exe tools\\preprocess_parity.py `
      --images-dir F:\\p1_e2e\\runs\\<run>\\parity\\images_flat --real-count 12

JSON/markdown results go to H:\\LiMR-\\reports\\p3_e2e\\data\\preprocess\\ by
default; nothing is written into the working tree.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
DEFAULT_EXE = REPO_DIR / "build" / "Release" / "test_preprocess_parity.exe"
DEFAULT_OUT = Path(r"H:\LiMR-\reports\p3_e2e\data\preprocess")
DEFAULT_TORCH = Path(r"H:\LiMR-\.venv\Scripts\python.exe")
DEFAULT_TRT_BIN = Path(r"C:\deps\TensorRT-11.1.0.106\bin")
DEFAULT_CUDA_BIN = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin")

MODES = [
    "npp_linear_u8",
    "npp_linear_f32",
    "npp_cubic_u8",
    "npp_lanczos_u8",
    "npp_super_u8",
    "custom",
]

SYNTHETIC_CASES = [
    "const_white",
    "const_black",
    "quadrants_bgr",
    "gradient_h",
    "gradient_v",
    "checker_2",
    "checker_17",
    "impulse_center",
    "thin_line_v",
    "thin_line_h",
    "non_square_900x1200",
    "noise_seeded",
]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _die(message: str) -> "None":
    print("preprocess_parity: %s" % message, file=sys.stderr)
    raise SystemExit(2)


# ---------------------------------------------------------------------------
# synthetic images (RGB uint8 HWC)
# ---------------------------------------------------------------------------
def make_synthetic(name: str) -> np.ndarray:
    h = w = 900
    if name == "const_white":
        return np.full((h, w, 3), 255, dtype=np.uint8)
    if name == "const_black":
        return np.zeros((h, w, 3), dtype=np.uint8)
    if name == "quadrants_bgr":
        image = np.zeros((h, w, 3), dtype=np.uint8)
        image[: h // 2, : w // 2] = (0, 0, 255)  # red
        image[: h // 2, w // 2 :] = (0, 255, 0)  # green
        image[h // 2 :, : w // 2] = (255, 0, 0)  # blue
        image[h // 2 :, w // 2 :] = (255, 255, 255)
        return image
    if name == "gradient_h":
        ramp = np.tile(np.arange(w, dtype=np.uint8), (h, 1))
        return np.stack([ramp, ramp, ramp], axis=-1)
    if name == "gradient_v":
        ramp = np.tile(np.arange(h, dtype=np.uint8)[:, None], (1, w))
        return np.stack([ramp, ramp, ramp], axis=-1)
    if name == "checker_2":
        yy, xx = np.mgrid[0:h, 0:w]
        mask = ((xx // 1 + yy // 1) % 2 == 0).astype(np.uint8) * 255
        return np.stack([mask, mask, mask], axis=-1)
    if name == "checker_17":
        yy, xx = np.mgrid[0:h, 0:w]
        mask = (((xx // 17) + (yy // 17)) % 2 == 0).astype(np.uint8) * 255
        return np.stack([mask, mask, mask], axis=-1)
    if name == "impulse_center":
        image = np.zeros((h, w, 3), dtype=np.uint8)
        image[h // 2, w // 2] = (255, 255, 255)
        return image
    if name == "thin_line_v":
        image = np.zeros((h, w, 3), dtype=np.uint8)
        image[:, w // 2] = (255, 255, 255)
        return image
    if name == "thin_line_h":
        image = np.zeros((h, w, 3), dtype=np.uint8)
        image[h // 2, :] = (255, 255, 255)
        return image
    if name == "non_square_900x1200":
        hh, ww = 900, 1200
        ramp = np.tile(np.arange(ww, dtype=np.uint8) // 4, (hh, 1))
        return np.stack([ramp, np.flipud(ramp), ramp // 2], axis=-1)
    if name == "noise_seeded":
        rng = np.random.default_rng(54)
        return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    _die("unknown synthetic case " + name)
    return np.zeros((1, 1, 3), dtype=np.uint8)


# ---------------------------------------------------------------------------
# torchvision reference
# ---------------------------------------------------------------------------
def reference_tensors(rgb_u8: np.ndarray, size: tuple[int, int]):
    import torch
    import torch.nn.functional as F

    rgb01 = torch.from_numpy(np.ascontiguousarray(rgb_u8)).permute(2, 0, 1).float() / 255.0
    rgb01 = rgb01.unsqueeze(0)
    ref_no_aa = F.interpolate(rgb01, size=size, mode="bilinear", align_corners=False, antialias=False)
    ref_aa = F.interpolate(rgb01, size=size, mode="bilinear", align_corners=False, antialias=True)
    return ref_no_aa[0].numpy(), ref_aa[0].numpy()


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def compare(ref: np.ndarray, cand: np.ndarray) -> dict:
    diff = np.abs(ref.astype(np.float64) - cand.astype(np.float64))
    mse = float(np.mean(diff * diff))
    ref_u8 = np.clip(np.rint(ref * 255.0), 0, 255).astype(np.int16)
    cand_u8 = np.clip(np.rint(cand * 255.0), 0, 255).astype(np.int16)
    u8_diff = np.abs(ref_u8 - cand_u8)
    return {
        "max_abs": float(np.max(diff)),
        "mean_abs": float(np.mean(diff)),
        "p99_abs": float(np.percentile(diff, 99.0)),
        "psnr_db": float(10.0 * math.log10(1.0 / mse)) if mse > 0.0 else float("inf"),
        "argmax_abs_position": [int(v) for v in np.unravel_index(int(np.argmax(diff)), diff.shape)],
        "uint8_diff_pixels": int(np.count_nonzero(u8_diff)),
        "uint8_diff_fraction": float(np.count_nonzero(u8_diff) / u8_diff.size),
        "uint8_max_diff": int(np.max(u8_diff)),
        "uint8_histogram": {str(int(k)): int(v) for k, v in zip(*np.unique(u8_diff, return_counts=True)) if k != 0},
    }


def run_exe(exe: Path, mode: str, src_path: Path, src_w: int, src_h: int,
            dst: tuple[int, int], norm: str, iters: int, env: dict) -> tuple[np.ndarray, str]:
    dst_w, dst_h = dst
    out_path = src_path.with_suffix(".%s.%s.%dx%d.f32" % (mode, norm, dst_w, dst_h))
    cmd = [
        str(exe),
        "--mode", mode,
        "--src", str(src_path),
        "--sw", str(src_w),
        "--sh", str(src_h),
        "--dw", str(dst_w),
        "--dh", str(dst_h),
        "--out", str(out_path),
        "--norm", norm,
        "--iters", str(iters),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        _die("test_preprocess_parity failed (%s): %s" % (mode, (proc.stderr or proc.stdout).strip()))
    array = np.fromfile(out_path, dtype=np.float32)
    expected = 3 * dst_w * dst_h
    if array.size != expected:
        _die("output size mismatch for %s: %d != %d" % (mode, array.size, expected))
    array = array.reshape(3, dst_h, dst_w)
    return array, (proc.stdout or "").strip()


def mean_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a.astype(np.float64) - b.astype(np.float64))))


def build_env() -> dict:
    env = dict(os.environ)
    parts = [p for p in (str(DEFAULT_TRT_BIN), str(DEFAULT_CUDA_BIN)) if Path(p).is_dir()]
    env["PATH"] = os.pathsep.join(parts + [env.get("PATH", "")])
    return env


def load_model(checkpoint: Path, preprocess_json: Path, device: str):
    """Load the P2 formal LiMR checkpoint exactly like p2_e2e_eval.py dump-pt."""
    import torch

    limr_src = Path(r"F:\p1_e2e\LiMR-\src")
    if str(limr_src) not in sys.path:
        sys.path.insert(0, str(limr_src))
    from anomalib.models.image.limr.lightning_model import LiMR
    from anomalib.pre_processing.benchmark import (
        BenchmarkPreprocessConfig,
        build_benchmark_preprocessor,
    )

    config = BenchmarkPreprocessConfig.load(str(preprocess_json))
    state = torch.load(str(checkpoint), map_location="cpu", weights_only=False)["state_dict"]
    hyper = torch.load(str(checkpoint), map_location="cpu", weights_only=False)["hyper_parameters"]
    hyper = {k: v for k, v in hyper.items() if k not in {"pre_processor", "post_processor", "evaluator", "visualizer"}}
    model = LiMR(**hyper, pre_processor=build_benchmark_preprocessor(config), evaluator=False, visualizer=False)
    filtered = {k: v for k, v in state.items() if not k.startswith("evaluator.")}
    model.load_state_dict(filtered, strict=True)
    model.eval()
    model.model = model.model.to(device)
    return model


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exe", type=Path, default=DEFAULT_EXE, help="test_preprocess_parity.exe")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT, help="JSON/markdown output directory")
    parser.add_argument("--images-dir", type=Path, default=None, help="real image directory (png/jpg/bmp)")
    parser.add_argument("--real-count", type=int, default=12, help="number of real images to use")
    parser.add_argument("--dst", type=int, nargs=2, default=[672, 672], help="destination size (w h)")
    parser.add_argument("--iters", type=int, default=50, help="timing iterations inside the EXE")
    parser.add_argument("--skip-model", action="store_true", help="skip the downstream torch model amplification")
    parser.add_argument("--checkpoint", type=Path,
                        default=Path(r"F:\p1_e2e\delivery\p2_formal_bottle_672_20261206_200256\model\model.ckpt"))
    parser.add_argument("--preprocess-json", type=Path,
                        default=Path(r"F:\p1_e2e\runs\p2_formal_bottle_672_20261206_200256\benchmark_preprocess.json"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    exe: Path = args.exe
    if not exe.is_file():
        _die("EXE not found: %s (build the test_preprocess_parity target first)" % exe)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = out_dir / ("tensors_%s" % datetime.now().strftime("%Y%m%d_%H%M%S"))
    data_dir.mkdir(parents=True, exist_ok=True)
    env = build_env()

    cases = []  # (name, source, rgb_u8)
    for name in SYNTHETIC_CASES:
        cases.append((name, "synthetic", make_synthetic(name)))
    real_images: list[Path] = []
    if args.images_dir is not None:
        if not args.images_dir.is_dir():
            _die("images dir not found: %s" % args.images_dir)
        exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
        paths = sorted(p for p in args.images_dir.iterdir() if p.suffix.lower() in exts)
        if len(paths) < args.real_count:
            _die("only %d real images found, requested %d" % (len(paths), args.real_count))
        # spread the selection across the sorted list so good/broken classes mix
        step = max(1, len(paths) // args.real_count)
        real_images = paths[::step][: args.real_count]
        from PIL import Image

        for path in real_images:
            rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
            cases.append((path.stem, "real", rgb))

    import torch
    print("preprocess_parity: torch %s cuda %s" % (torch.__version__, torch.cuda.is_available()))

    dst_w, dst_h = args.dst
    dst = (dst_w, dst_h)
    results = []
    for name, source, rgb in cases:
        src_h, src_w = rgb.shape[0], rgb.shape[1]
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        src_path = data_dir / ("%s_%dx%d.bgr" % (name, src_w, src_h))
        bgr.tofile(src_path)
        ref_no_aa, ref_aa = reference_tensors(rgb, dst)
        # layer A: the algorithmic antialias difference (training vs export protocol)
        layer_a = compare(ref_no_aa, ref_aa)
        case_entry = {
            "case": name,
            "source": source,
            "original_size": [src_w, src_h],
            "dst_size": [dst_w, dst_h],
            "layer_a_aa_true_vs_aa_false": layer_a,
            "modes": {},
        }
        for mode in MODES:
            cand, log = run_exe(exe, mode, src_path, src_w, src_h, dst, "none", args.iters, env)
            metrics = compare(ref_no_aa, cand)
            metrics["vs_aa_true"] = compare(ref_aa, cand)
            metrics["exe_log"] = log
            case_entry["modes"][mode] = metrics
            print("[%s/%s] max_abs=%.6g mean_abs=%.6g uint8_diff=%.4f%% psnr=%.2f" % (
                name, mode, metrics["max_abs"], metrics["mean_abs"],
                100.0 * metrics["uint8_diff_fraction"], metrics["psnr_db"]))
        results.append(case_entry)

    # ---- aggregate matrix -------------------------------------------------
    matrix = {}
    for mode in MODES:
        max_abs = [r["modes"][mode]["max_abs"] for r in results]
        mean_abs = [r["modes"][mode]["mean_abs"] for r in results]
        p99 = [r["modes"][mode]["p99_abs"] for r in results]
        psnr = [r["modes"][mode]["psnr_db"] for r in results]
        u8_frac = [r["modes"][mode]["uint8_diff_fraction"] for r in results]
        u8_max = [r["modes"][mode]["uint8_max_diff"] for r in results]
        aa = [r["modes"][mode]["vs_aa_true"]["max_abs"] for r in results]
        matrix[mode] = {
            "max_abs_over_cases": float(np.max(max_abs)),
            "mean_abs_over_cases": float(np.mean(mean_abs)),
            "p99_abs_over_cases": float(np.max(p99)),
            "worst_case": results[int(np.argmax(max_abs))]["case"],
            "psnr_db_min": float(np.min(psnr)),
            "uint8_diff_fraction_mean": float(np.mean(u8_frac)),
            "uint8_diff_fraction_max": float(np.max(u8_frac)),
            "uint8_max_diff_max": int(np.max(u8_max)),
            "max_abs_vs_aa_true_mean": float(np.mean(aa)),
            "avg_ms": _mode_timing(results, mode),
        }
    layer_a_agg = {
        "max_abs_over_cases": float(np.max([r["layer_a_aa_true_vs_aa_false"]["max_abs"] for r in results])),
        "mean_abs_over_cases": float(np.mean([r["layer_a_aa_true_vs_aa_false"]["mean_abs"] for r in results])),
        "p99_abs_over_cases": float(np.max([r["layer_a_aa_true_vs_aa_false"]["p99_abs"] for r in results])),
        "uint8_diff_fraction_mean": float(np.mean([r["layer_a_aa_true_vs_aa_false"]["uint8_diff_fraction"] for r in results])),
    }

    # ---- downstream amplification (PT raw model) -------------------------
    downstream = {}
    if not args.skip_model and torch.cuda.is_available() and args.checkpoint.is_file():
        try:
            device = args.device
            model = load_model(args.checkpoint, args.preprocess_json, device)
            with torch.no_grad():
                # compare raw model outputs for the deployment reference tensor
                # (aa=False) versus every candidate resize tensor, on real images
                # when available, otherwise on the synthetic set.
                selected = [r for r in results if r["source"] == "real"] or results
                for mode in MODES:
                    score_diffs = []
                    map_diffs = []
                    for entry in selected:
                        name = entry["case"]
                        matching = [c for c in cases if c[0] == name][0]
                        rgb = matching[2]
                        src_h, src_w = rgb.shape[0], rgb.shape[1]
                        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
                        src_path = data_dir / ("%s_%dx%d.bgr" % (name, src_w, src_h))
                        if not src_path.exists():
                            bgr.tofile(src_path)
                        cand, _ = run_exe(exe, mode, src_path, src_w, src_h, dst, "none", 1, env)
                        ref_t = torch.from_numpy(np.ascontiguousarray(entry and rgb)).permute(2, 0, 1).float() / 255.0
                        ref_t = ref_t.unsqueeze(0).to(device)
                        ref_resized = torch.nn.functional.interpolate(
                            ref_t, size=dst, mode="bilinear", align_corners=False, antialias=False)
                        cand_t = torch.from_numpy(np.ascontiguousarray(cand)).unsqueeze(0).to(device)
                        ref_out = model.model(ref_resized)
                        cand_out = model.model(cand_t)
                        score_diffs.append(float(torch.max(torch.abs(ref_out.pred_score - cand_out.pred_score)).cpu()))
                        map_diffs.append(float(torch.max(torch.abs(ref_out.anomaly_map - cand_out.anomaly_map)).cpu()))
                    downstream[mode] = {
                        "cases": len(selected),
                        "raw_pred_score_max_abs": float(np.max(score_diffs)),
                        "raw_pred_score_mean_abs": float(np.mean(score_diffs)),
                        "raw_anomaly_map_max_abs": float(np.max(map_diffs)),
                        "raw_anomaly_map_mean_abs": float(np.mean(map_diffs)),
                    }
                    print("[downstream/%s] score_max_abs=%.6g map_max_abs=%.6g" % (
                        mode, downstream[mode]["raw_pred_score_max_abs"], downstream[mode]["raw_anomaly_map_max_abs"]))
            del model
            torch.cuda.empty_cache()
        except Exception as exc:  # noqa: BLE001 - experiment harness: report instead of aborting
            downstream = {"error": "%s: %s" % (type(exc).__name__, exc)}
            print("WARNING: downstream amplification skipped: %s" % downstream["error"])

    payload = {
        "tool": "tools/preprocess_parity.py",
        "created_at": _now(),
        "exe": str(exe),
        "exe_sha256": _sha256(exe),
        "reference": {
            "torch": torch.__version__,
            "torchvision": getattr(__import__("torchvision"), "__version__", "unknown"),
            "note": "torchvision/F.interpolate bilinear, align_corners=False; aa=False is the "
                    "benchmark-v1 deployment reference (export transform disables antialias)",
        },
        "destination_size": [dst_w, dst_h],
        "cases": results,
        "matrix": matrix,
        "layer_a_antialias_effect": layer_a_agg,
        "downstream_raw_model": downstream,
        "real_images": [str(p) for p in real_images],
        "notes": [
            "layer A quantifies the training protocol (antialias=True) vs the exported/deployment "
            "protocol (antialias=False); it is an algorithm-side discrepancy and is not fixed here.",
            "PASS target is layer C == layer B within float32 tolerance, then the end-to-end DLL "
            "comparison against the P2 strict tolerances.",
            "uint8_diff_* re-quantizes both float tensors to 8 bit only as a human-readable scale; "
            "the DLL consumes float32.",
        ],
    }
    json_path = out_dir / "preprocess_parity.json"
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    md_path = out_dir / "preprocess_parity.md"
    md_path.write_text(_markdown(payload), encoding="utf-8")
    print("wrote %s" % json_path)
    print("wrote %s" % md_path)
    print("tensor dumps: %s" % data_dir)
    return 0


def _mode_timing(results: list, mode: str) -> float:
    values = []
    for entry in results:
        log = entry["modes"][mode].get("exe_log", "")
        marker = "avg_ms="
        if marker in log:
            try:
                values.append(float(log.split(marker, 1)[1].split()[0]))
            except ValueError:
                pass
    return float(np.mean(values)) if values else float("nan")


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _markdown(payload: dict) -> str:
    lines = []
    lines.append("# Preprocessing parity matrix (NPP vs torchvision)")
    lines.append("")
    lines.append("- generated: %s" % payload["created_at"])
    lines.append("- reference: torchvision bilinear align_corners=False, aa=False (deployment export protocol)")
    lines.append("- destination: %s" % payload["destination_size"])
    lines.append("")
    lines.append("## Layer A: torchvision aa=True (training) vs aa=False (export)")
    lines.append("")
    layer_a = payload["layer_a_antialias_effect"]
    lines.append("| metric | value |")
    lines.append("| --- | --- |")
    for key in ("max_abs_over_cases", "mean_abs_over_cases", "p99_abs_over_cases", "uint8_diff_fraction_mean"):
        lines.append("| %s | %.6g |" % (key, layer_a[key]))
    lines.append("")
    lines.append("## Layer C: candidate resize vs torchvision aa=False")
    lines.append("")
    lines.append("| mode | max_abs | mean_abs | p99_abs | psnr_db_min | uint8_diff_frac_mean | uint8_max_diff | max_abs_vs_aa_true | avg_ms |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for mode, row in payload["matrix"].items():
        lines.append("| %s | %.6g | %.6g | %.6g | %.2f | %.5f | %d | %.6g | %.3f |" % (
            mode, row["max_abs_over_cases"], row["mean_abs_over_cases"], row["p99_abs_over_cases"],
            row["psnr_db_min"], row["uint8_diff_fraction_mean"], row["uint8_max_diff_max"],
            row["max_abs_vs_aa_true_mean"], row["avg_ms"]))
    lines.append("")
    if payload.get("downstream_raw_model") and "error" not in payload["downstream_raw_model"]:
        lines.append("## Downstream raw-model amplification (PT model, same image)")
        lines.append("")
        lines.append("| mode | cases | raw score max_abs | raw map max_abs |")
        lines.append("| --- | --- | --- | --- |")
        for mode, row in payload["downstream_raw_model"].items():
            lines.append("| %s | %d | %.6g | %.6g |" % (
                mode, row["cases"], row["raw_pred_score_max_abs"], row["raw_anomaly_map_max_abs"]))
        lines.append("")
    lines.append("## Per-case worst offenders (max_abs vs aa=False)")
    lines.append("")
    lines.append("| case | source | " + " | ".join(payload["matrix"].keys()) + " |")
    lines.append("| --- | --- | " + " | ".join(["---"] * len(payload["matrix"])) + " |")
    for entry in payload["cases"]:
        row = [entry["case"], entry["source"]]
        for mode in payload["matrix"]:
            row.append("%.4g" % entry["modes"][mode]["max_abs"])
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
