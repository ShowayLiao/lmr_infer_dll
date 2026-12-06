#!/usr/bin/env python
"""P3 regression entry: PT <-> ONNX Runtime / TensorRT / DLL output parity.

Compares npz dumps produced by the P2/P3 harness (``--dump`` stages in
``p2_e2e_eval.py``) against the frozen tolerance file
``parity_tolerances.json`` (version ``p2-parity-v1``).

The script is machine independent: directories and the tolerance file come from
CLI arguments or from the environment variables exported by
``local.env.ps1`` (``PARITY_NPZ_DIR``, ``PARITY_TOLERANCES``).

Classification (same rule as the frozen tolerance file):
  PASS  -> within level1 (raw model boundary) and level2 (end-to-end) bounds
  WARN  -> beyond the P2 bounds but within the outer v2 proposal bounds
  FAIL  -> beyond the outer bounds, any non-finite output, label flips,
           segmentation beyond the outer mask bounds, or a shape/key mismatch

Exit codes: 0 = PASS, 2 = WARN (also used when pairs are skipped/missing),
1 = FAIL (including configuration errors).

Examples
--------
  C:\\Python312\\python.exe run_parity_regression.py --npz-dir <run>\\parity
  C:\\Python312\\python.exe run_parity_regression.py --max-items 8 --out out\\parity.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

VERSION = "p3-v1"
TOOL = "run_parity_regression"
CST = timezone(timedelta(hours=8))

DEFAULT_PAIRS = (
    {"name": "raw_pt_ort", "ref": "pt_raw.npz", "cand": "ort_raw.npz", "mode": "raw"},
    {"name": "raw_pt_trt", "ref": "pt_raw.npz", "cand": "trt_raw.npz", "mode": "raw"},
    {"name": "deploy_pt_ort", "ref": "pt_deploy.npz", "cand": "ort_deploy.npz", "mode": "deployment"},
    {"name": "deploy_pt_trt", "ref": "pt_deploy.npz", "cand": "trt_deploy.npz", "mode": "deployment"},
    {"name": "deploy_pt_dll", "ref": "pt_deploy.npz", "cand": "dll_deploy.npz", "mode": "deployment"},
)

RANK = {"PASS": 0, "SKIP": 1, "WARN": 2, "FAIL": 3, "UNKNOWN": 2}


def now_iso() -> str:
    return datetime.now(CST).isoformat(timespec="seconds")


def worst(statuses: list[str]) -> str:
    return max(statuses, key=lambda item: RANK.get(item, 2)) if statuses else "PASS"


def load_env(name: str, default: str = "") -> str:
    return os.environ.get(name, "") or default


def load_npz(path: Path, max_items: int = 0) -> dict[str, np.ndarray]:
    """Load every array of an npz file, optionally slicing the first axis."""
    arrays: dict[str, np.ndarray] = {}
    with np.load(str(path), allow_pickle=False) as data:
        for key in data.files:
            array = data[key]
            if max_items and array.ndim >= 1 and array.shape[0] > max_items and key != "meta_json":
                array = array[:max_items]
            arrays[key] = array
    return arrays


def get_meta(arrays: dict[str, np.ndarray]) -> dict:
    raw = arrays.get("meta_json")
    if raw is None or getattr(raw, "size", 0) == 0:
        return {}
    try:
        return json.loads(str(np.asarray(raw).reshape(-1)[0]))
    except (TypeError, ValueError):
        return {}


def load_tolerances(path: Path) -> dict:
    with open(path, encoding="utf-8-sig") as handle:
        return json.load(handle)


def as_map(array: np.ndarray) -> np.ndarray:
    value = np.asarray(array)
    if value.ndim == 4 and value.shape[1] == 1:
        value = value[:, 0]
    if value.ndim == 3 and value.shape[0] == 1 and value.shape[1] != 1:
        value = value[0]
    return value


def metric_status(value: float, pass_tol: float, warn_tol: float | None) -> str:
    if not math.isfinite(value):
        return "FAIL"
    if value <= pass_tol:
        return "PASS"
    if warn_tol is not None and value <= warn_tol:
        return "WARN"
    return "FAIL"


def compare_scalar(key: str, ref: np.ndarray, cand: np.ndarray, pass_tol: float,
                   warn_tol: float | None, mode: str) -> dict:
    ref_arr = np.asarray(ref, dtype=np.float64).reshape(-1)
    cand_arr = np.asarray(cand, dtype=np.float64).reshape(-1)
    check = {"check": "score", "key": key, "cand_key": "pred_score", "mode": mode}
    if ref_arr.shape != cand_arr.shape:
        check.update({"status": "FAIL", "reason": f"shape mismatch ref={ref_arr.shape} cand={cand_arr.shape}"})
        return check
    finite = np.isfinite(ref_arr) & np.isfinite(cand_arr)
    nonfinite = int((~finite).sum())
    if nonfinite:
        check.update({"status": "FAIL", "nonfinite": nonfinite, "reason": "non-finite output"})
        return check
    delta = np.abs(ref_arr - cand_arr)
    check.update({
        "count": int(ref_arr.size),
        "max_abs": float(delta.max()),
        "mean_abs": float(delta.mean()),
        "max_abs_tol": pass_tol,
        "warn_abs_tol": warn_tol,
    })
    check["status"] = metric_status(check["max_abs"], pass_tol, warn_tol)
    return check


def compare_map(key: str, ref: np.ndarray, cand: np.ndarray, pass_tol: float,
                warn_tol: float | None, mode: str,
                check_name: str = "anomaly_map", cand_key: str = "anomaly_map") -> dict:
    ref_map = as_map(np.asarray(ref, dtype=np.float64))
    cand_map = as_map(np.asarray(cand, dtype=np.float64))
    check = {"check": check_name, "key": key, "cand_key": cand_key, "mode": mode,
             "ref_shape": list(ref_map.shape), "cand_shape": list(cand_map.shape)}
    if ref_map.shape != cand_map.shape:
        check.update({"status": "FAIL", "reason": "shape mismatch"})
        return check
    finite = np.isfinite(ref_map) & np.isfinite(cand_map)
    nonfinite = int((~finite).sum())
    if nonfinite:
        check.update({"status": "FAIL", "nonfinite": nonfinite, "reason": "non-finite output"})
        return check
    delta = np.abs(ref_map - cand_map)
    check.update({
        "count": int(ref_map.size),
        "max_abs": float(delta.max()),
        "mean_abs": float(delta.mean()),
        "max_abs_tol": pass_tol,
        "warn_abs_tol": warn_tol,
    })
    check["status"] = metric_status(check["max_abs"], pass_tol, warn_tol)
    return check


def compare_label(ref: np.ndarray, cand: np.ndarray) -> dict:
    ref_label = np.asarray(ref).reshape(-1).astype(np.int64)
    cand_label = np.asarray(cand).reshape(-1).astype(np.int64)
    check = {"check": "pred_label", "key": "pred_label", "cand_key": "pred_label"}
    if ref_label.shape != cand_label.shape:
        check.update({"status": "FAIL", "reason": "shape mismatch"})
        return check
    flips = int((ref_label != cand_label).sum())
    check.update({"count": int(ref_label.size), "flips": flips,
                  "max_flips_tol": 0, "status": "PASS" if flips == 0 else "FAIL"})
    if flips:
        check["reason"] = "predicted label changes are forbidden"
    return check


def compare_mask(ref: np.ndarray, cand: np.ndarray, pass_iou: float,
                 warn_iou: float, area_range: list[float], warn_area_range: list[float]) -> dict:
    ref_mask = as_map(np.asarray(ref).astype(bool))
    cand_mask = as_map(np.asarray(cand).astype(bool))
    check = {"check": "pred_mask", "key": "pred_mask", "cand_key": "pred_mask"}
    if ref_mask.shape != cand_mask.shape:
        check.update({"status": "FAIL", "reason": "shape mismatch"})
        return check
    intersection = np.logical_and(ref_mask, cand_mask).sum()
    union = np.logical_or(ref_mask, cand_mask).sum()
    ref_area = int(ref_mask.sum())
    cand_area = int(cand_mask.sum())
    iou = 1.0 if union == 0 else float(intersection / union)
    area_ratio = 1.0 if ref_area == 0 else float(cand_area / ref_area)
    disagreement = 0.0 if union == 0 else float(1.0 - iou)
    check.update({
        "iou": iou,
        "jaccard_disagreement": disagreement,
        "area_ratio": area_ratio,
        "ref_area": ref_area,
        "cand_area": cand_area,
        "iou_min": pass_iou,
        "warn_iou_min": warn_iou,
        "area_ratio_range": area_range,
    })
    pass_ok = iou >= pass_iou and area_range[0] <= area_ratio <= area_range[1]
    warn_ok = iou >= warn_iou and warn_area_range[0] <= area_ratio <= warn_area_range[1]
    check["status"] = "PASS" if pass_ok else ("WARN" if warn_ok else "FAIL")
    return check


def compare_threshold_flips(ref: np.ndarray, cand: np.ndarray, meta: dict) -> dict | None:
    threshold = meta.get("pixel_threshold")
    if threshold is None:
        return None
    ref_map = as_map(np.asarray(ref, dtype=np.float64))
    cand_map = as_map(np.asarray(cand, dtype=np.float64))
    if ref_map.shape != cand_map.shape:
        return None
    ref_bin = ref_map >= float(threshold)
    cand_bin = cand_map >= float(threshold)
    flips = int((ref_bin != cand_bin).sum())
    fraction = float(flips) / float(ref_bin.size) if ref_bin.size else 0.0
    return {
        "check": "threshold_flips",
        "threshold": float(threshold),
        "flips": flips,
        "fraction": fraction,
        "fraction_max": 1e-5,
        "status": "PASS" if fraction <= 1e-5 else ("WARN" if fraction <= 1e-3 else "FAIL"),
    }


def compare_pair(name: str, ref_path: Path, cand_path: Path, mode: str,
                 tol: dict, max_items: int, check_preprocess: bool = False) -> dict:
    result = {"name": name, "mode": mode, "ref": str(ref_path), "cand": str(cand_path),
              "checks": [], "status": "UNKNOWN"}
    if not ref_path.is_file() or not cand_path.is_file():
        result.update({"status": "SKIP", "reason": "npz file missing"})
        return result
    try:
        ref = load_npz(ref_path, max_items)
        cand = load_npz(cand_path, max_items)
    except (OSError, ValueError) as exc:
        result.update({"status": "FAIL", "reason": f"cannot load npz: {exc}"})
        return result

    ref_meta = get_meta(ref)
    cand_meta = get_meta(cand)
    l1 = tol.get("level1_model_boundary", {})
    l2 = tol.get("level2_end_to_end", {})
    outer = tol.get("outer_bound_from_existing_proposals", {})
    dep = tol.get("deployment_anomaly_map", {})
    raw_mode = mode == "raw"
    score_pass = float(l1.get("raw_pred_score_abs", 1e-3) if raw_mode else l2.get("pred_score_abs", 0.01))
    map_pass = float(l1.get("raw_anomaly_map_abs", 1e-3) if raw_mode else l2.get("anomaly_map_abs", 0.01))
    outer_score = outer.get("score_abs_diff_max")
    warn_score = float(outer_score) if outer_score is not None else None

    checks: list[dict] = []
    ref_score_key = "raw_pred_score" if raw_mode else "pred_score"
    ref_map_key = "raw_anomaly_map" if raw_mode else "anomaly_map"
    if ref_score_key in ref and "pred_score" in cand:
        checks.append(compare_scalar(ref_score_key, ref[ref_score_key], cand["pred_score"],
                                     score_pass, warn_score, mode))
    else:
        checks.append({"check": "score", "status": "SKIP", "reason": "missing key"})

    if ref_map_key in ref and "anomaly_map" in cand:
        warn_map = warn_score
        try:
            checks.append(compare_map(ref_map_key, ref[ref_map_key], cand["anomaly_map"],
                                      map_pass, warn_map, mode))
        except (TypeError, ValueError) as exc:
            checks.append({"check": "anomaly_map", "status": "FAIL", "reason": str(exc)})
    else:
        checks.append({"check": "anomaly_map", "status": "SKIP", "reason": "missing key"})

    compare_thr = compare_threshold_flips(ref.get(ref_map_key, np.empty(0)), cand.get("anomaly_map", np.empty(0)), ref_meta)
    if compare_thr:
        checks.append(compare_thr)

    if raw_mode:
        pass  # label/mask are only defined on the deployment side
    else:
        if "pred_label" in ref and "pred_label" in cand:
            checks.append(compare_label(ref["pred_label"], cand["pred_label"]))
        if "pred_mask" in ref and "pred_mask" in cand:
            try:
                checks.append(compare_mask(ref["pred_mask"], cand["pred_mask"],
                                           float(l2.get("pred_mask_iou_min", 0.99)),
                                           1.0 - float(outer.get("mask_relative_disagreement_max", 0.15)),
                                           list(l2.get("pred_mask_area_ratio_range", [0.9, 1.1])),
                                           list(outer.get("mask_area_ratio_range", [0.75, 1.1]))))
            except (TypeError, ValueError) as exc:
                checks.append({"check": "pred_mask", "status": "FAIL", "reason": str(exc)})

    if check_preprocess:
        ref_pre_key = None
        cand_pre_key = None
        for key in ("preprocessed", "image_rgb01_resized"):
            if key in ref:
                ref_pre_key = key
                break
        for key in ("preprocessed", "preprocessed_dll"):
            if key in cand:
                cand_pre_key = key
                break
        if ref_pre_key and cand_pre_key:
            pass_tol = float(l1.get("preprocessed_max_abs", 1e-4))
            checks.append(compare_map(ref_pre_key, ref[ref_pre_key], cand[cand_pre_key],
                                      pass_tol, pass_tol * 10.0, "preprocess",
                                      check_name="preprocess", cand_key=cand_pre_key))

    statuses = [check.get("status", "UNKNOWN") for check in checks]
    result.update({
        "checks": checks,
        "status": worst(statuses) if statuses else "SKIP",
        "ref_meta_keys": sorted(ref_meta.keys())[:12],
        "cand_meta_keys": sorted(cand_meta.keys())[:12],
    })
    for check in checks:
        check.setdefault("status", "UNKNOWN")
    return result


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--npz-dir", default=load_env("PARITY_NPZ_DIR"),
                        help="directory containing pt_*.npz / ort_*.npz / trt_*.npz / dll_*.npz")
    parser.add_argument("--tol", default=load_env("PARITY_TOLERANCES"),
                        help="frozen parity_tolerances.json (default: $env:PARITY_TOLERANCES)")
    parser.add_argument("--pairs", default="",
                        help="comma separated pair names (default: all built-in pairs)")
    parser.add_argument("--max-items", type=int, default=0,
                        help="compare only the first N items per pair (default: all)")
    parser.add_argument("--check-preprocess", action="store_true",
                        help="also compare the preprocessed tensors when both npz expose them "
                             "(off by default: preprocess parity is tracked by run_preprocess_regression.py)")
    parser.add_argument("--out", default="", help="summary JSON path")
    parser.add_argument("--quiet", action="store_true", help="only print the final line")
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    script_dir = Path(__file__).resolve().parent
    out_path = Path(args.out) if args.out else script_dir / "out" / "parity_regression" / "summary.json"
    npz_dir = Path(args.npz_dir) if args.npz_dir else None
    tol_path = Path(args.tol) if args.tol else None

    errors: list[str] = []
    if npz_dir is None or not npz_dir.is_dir():
        errors.append("npz dir not found; pass --npz-dir or set PARITY_NPZ_DIR")
    if tol_path is None or not tol_path.is_file():
        errors.append("tolerance file not found; pass --tol or set PARITY_TOLERANCES")
    if errors:
        print(f"FAIL: {'; '.join(errors)}", file=sys.stderr)
        return 1

    tol = load_tolerances(tol_path)
    selected = {name.strip() for name in args.pairs.split(",") if name.strip()}
    pairs = [pair for pair in DEFAULT_PAIRS if not selected or pair["name"] in selected]
    if not pairs:
        print(f"FAIL: unknown --pairs selection: {args.pairs}", file=sys.stderr)
        return 1

    results = []
    for pair in pairs:
        print(f"[pair] {pair['name']}: {pair['ref']} vs {pair['cand']} ({pair['mode']})", flush=True)
        results.append(compare_pair(pair["name"], npz_dir / pair["ref"], npz_dir / pair["cand"],
                                    pair["mode"], tol, args.max_items, args.check_preprocess))

    statuses = [result["status"] for result in results]
    overall = "FAIL" if "FAIL" in statuses else ("WARN" if ("WARN" in statuses or "SKIP" in statuses) else "PASS")
    counts = {status: statuses.count(status) for status in ("PASS", "WARN", "FAIL", "SKIP")}
    summary = {
        "tool": TOOL,
        "version": VERSION,
        "created_at": now_iso(),
        "npz_dir": str(npz_dir),
        "tol_file": str(tol_path),
        "tol_version": tol.get("version"),
        "tol_status": tol.get("status"),
        "max_items": args.max_items,
        "status": overall,
        "exit_code": 0 if overall == "PASS" else (1 if overall == "FAIL" else 2),
        "pairs": results,
        "summary": counts,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    for result in results:
        line = f"  {result['name']:<16} {result['status']:<6}"
        details = []
        for check in result.get("checks", []):
            if check.get("check") in ("score", "anomaly_map"):
                if "max_abs" in check:
                    details.append(f"{check['check']}_max_abs={check['max_abs']:.3e}")
        print(line + " " + " ".join(details))
    print(f"{overall}: {counts} -> {out_path}")
    return summary["exit_code"]


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
