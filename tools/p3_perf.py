#!/usr/bin/env python3
"""P3.3 unified performance measurement driver (lmr_infer_dll).

This is the parameterised command-line entry point for the P3.3 protocol. It
wraps three kinds of work:

* ``prepare-frames``  raw 900x900 BGR frame bag for ``p3_perf_components.exe``
* ``components``     staged latency / DLL end-to-end / staged-memory runs
* ``parity``         83-image PT/ORT/TRT/DLL cross-backend npz+json outputs
* ``summarize``      aggregation of the measurement JSONs into one summary
* ``env-check``      environment and asset fingerprint record

The tool never edits the production DLL and never pushes/branches. All outputs
go to explicit paths (defaults point at the P3.3 directories).

Reproduce (from F:\\p1_e2e\\lmr_infer_dll):

    C:\\Python312\\python.exe tools\\p3_perf.py env-check
    C:\\Python312\\python.exe tools\\p3_perf.py prepare-frames
    C:\\Python312\\python.exe tools\\p3_perf.py components --modes info,stages,dll
    C:\\Python312\\python.exe tools\\p3_perf.py components --modes mem
    C:\\Python312\\python.exe tools\\p3_perf.py parity --n 0
    C:\\Python312\\python.exe tools\\p3_perf.py summarize
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
P1_ROOT = REPO.parent
RUN_DIR = P1_ROOT / "runs" / "p2_formal_bottle_672_20261206_200256"
REPORT_DIR = P1_ROOT / "reports" / "p3_perf"
PARITY_DIR = RUN_DIR / "parity" / "p3"
IMAGES_DIR = RUN_DIR / "parity" / "images_flat"
DELIVERY = P1_ROOT / "delivery" / "p2_formal_bottle_672_20261206_200256"

ENGINE_DEPLOY = P1_ROOT / "engines" / "p2_formal_p2_formal_bottle_672_20261206_200256_deploy.engine"
ENGINE_RAW = P1_ROOT / "engines" / "p2_formal_p2_formal_bottle_672_20261206_200256_raw.engine"
EXE = REPO / "build" / "Release" / "p3_perf_components.exe"
DLL = REPO / "build" / "Release" / "lmr_infer.dll"
TRT_BIN = Path(r"C:\deps\TensorRT-11.1.0.106\bin")
CUDA_BIN = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin")
TRT_LIB = Path(r"C:\deps\TensorRT-11.1.0.106\lib")
TRTPY = REPO / "run_1120" / "_trtpy"
P2_EVAL = REPO / "p2_e2e_eval.py"
VENV_PYTHON = Path(r"H:\LiMR-\.venv\Scripts\python.exe")
SYS_PYTHON = Path(r"C:\Python312\python.exe")
ALGO_ROOT = P1_ROOT / "LiMR-"
TOLERANCE_FILE = P1_ROOT / "parity_tolerances.json"
CHECKPOINT = DELIVERY / "model" / "model.ckpt"
ONNX_DEPLOY = DELIVERY / "model" / "model.onnx"
ONNX_RAW = DELIVERY / "model" / "model_raw.onnx"
PREPROCESS_JSON = RUN_DIR / "benchmark_preprocess.json"
CALIBRATION_JSON = RUN_DIR / "benchmark_calibration.json"
FRAMES_BIN = REPORT_DIR / "frames_900x900_bgr.bin"


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def base_env() -> dict:
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join(
        [str(TRT_BIN), str(CUDA_BIN)] + env.get("PATH", "").split(os.pathsep)
    )
    return env


def env_with(paths=(), pythonpath=()) -> dict:
    env = base_env()
    if pythonpath:
        existing = env.get("PYTHONPATH", "")
        parts = [str(item) for item in pythonpath] + ([existing] if existing else [])
        env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def run_step(name: str, cmd, cwd: Path, env: dict, log_dir: Path, dry_run: bool = False) -> dict:
    record = {
        "name": name,
        "cmd": [str(item) for item in cmd],
        "cwd": str(cwd),
        "started_at": now_iso(),
    }
    if dry_run:
        record.update({"dry_run": True, "rc": None, "duration_s": None})
        print("[dry-run] " + name + ": " + " ".join(record["cmd"]))
        return record
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / (name.replace(" ", "_") + ".log")
    started = time.perf_counter()
    with log_path.open("wb") as log:
        completed = subprocess.run(
            [str(item) for item in cmd],
            cwd=str(cwd),
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    record.update(
        {
            "rc": int(completed.returncode),
            "duration_s": round(time.perf_counter() - started, 3),
            "log": str(log_path),
        }
    )
    status = "OK" if completed.returncode == 0 else "FAIL(rc=%d)" % completed.returncode
    print("[%s] %s  %.1fs  %s" % (status, name, record["duration_s"], log_path.name))
    return record


# ---------------------------------------------------------------------------
# prepare-frames
# ---------------------------------------------------------------------------


def collect_images(images_dir: Path):
    suffixes = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    files = sorted(
        item for item in images_dir.iterdir()
        if item.is_file() and item.suffix.lower() in suffixes
    )
    return files


def cmd_prepare_frames(args) -> int:
    import cv2

    files = collect_images(Path(args.images_dir))
    if not files:
        print("ERROR: no images under %s" % args.images_dir)
        return 2
    if args.n > 0:
        files = files[: args.n]
    frames = []
    for item in files:
        image = cv2.imread(str(item), cv2.IMREAD_COLOR)
        if image is None:
            print("ERROR: cv2.imread failed: %s" % item)
            return 2
        if image.shape[1] != args.width or image.shape[0] != args.height:
            print(
                "ERROR: %s is %dx%d, expected %dx%d"
                % (item, image.shape[1], image.shape[0], args.width, args.height)
            )
            return 2
        frames.append(image.tobytes())
    out_bin = Path(args.out_bin)
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    with out_bin.open("wb") as handle:
        for payload in frames:
            handle.write(payload)
    manifest = {
        "created_at": now_iso(),
        "images_dir": str(Path(args.images_dir).resolve()),
        "width": args.width,
        "height": args.height,
        "channels": 3,
        "order": "BGR (cv2.imread IMREAD_COLOR)",
        "frame_bytes": args.width * args.height * 3,
        "count": len(files),
        "total_bytes": out_bin.stat().st_size,
        "bin": str(out_bin.resolve()),
        "bin_sha256": sha256_file(out_bin),
        "images": [
            {
                "index": index,
                "name": item.name,
                "path": str(item.resolve()),
                "sha256": sha256_file(item),
            }
            for index, item in enumerate(files)
        ],
    }
    write_json(Path(args.manifest_out), manifest)
    print("prepared %d frames -> %s (%d bytes)" % (len(files), out_bin, out_bin.stat().st_size))
    print("manifest -> %s" % args.manifest_out)
    return 0


# ---------------------------------------------------------------------------
# components
# ---------------------------------------------------------------------------


def cmd_components(args) -> int:
    exe = Path(args.exe)
    if not exe.is_file():
        print("ERROR: %s missing; build the p3_perf_components target first" % exe)
        return 2
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = out_dir / "logs"
    modes = [item.strip() for item in args.modes.split(",") if item.strip()]
    env = base_env()
    records = []
    for mode in modes:
        json_out = out_dir / ("components_%s.json" % mode)
        cmd = [exe, "--mode", mode, "--engine", args.engine, "--json-out", json_out]
        if mode in ("stages", "mem", "dll"):
            cmd += ["--warmup", str(args.warmup), "--iters", str(args.iters)]
            cmd += ["--mem-iters", str(args.mem_iters)]
            if args.frames_bin:
                cmd += ["--frames-bin", args.frames_bin]
        if mode == "stages":
            cmd += ["--mask-mode", str(args.mask_mode), "--threshold", str(args.threshold)]
            cmd += ["--csv-out", str(out_dir / "components_stages.csv")]
        if mode == "dll":
            cmd += ["--mask-mode", str(args.mask_mode), "--threshold", str(args.threshold)]
            if args.dll:
                cmd += ["--dll", args.dll]
        if mode == "mem":
            cmd += ["--mask-mode", str(args.mask_mode), "--threshold", str(args.threshold)]
        if args.extra_args:
            cmd += args.extra_args.split()
        records.append(run_step("components_" + mode, cmd, Path(args.cwd), env, log_dir, args.dry_run))
    manifest = {
        "created_at": now_iso(),
        "exe": str(exe.resolve()),
        "exe_sha256": sha256_file(exe),
        "engine": str(Path(args.engine).resolve()),
        "engine_sha256": sha256_file(Path(args.engine)),
        "frames_bin": str(Path(args.frames_bin).resolve()) if args.frames_bin else None,
        "warmup": args.warmup,
        "iters": args.iters,
        "mem_iters": args.mem_iters,
        "mask_mode": args.mask_mode,
        "threshold": args.threshold,
        "steps": records,
    }
    write_json(out_dir / "components_manifest.json", manifest)
    failed = [item for item in records if item.get("rc") not in (None, 0)]
    if failed:
        print("FAILED steps: %s" % ", ".join(item["name"] for item in failed))
        return 1
    print("components runs complete -> %s" % out_dir)
    return 0


# ---------------------------------------------------------------------------
# parity: 83-image PT / ORT / TRT / DLL outputs for exp-index
# ---------------------------------------------------------------------------

STEP_SPECS = ("dump_pt", "ort_raw", "ort_deploy", "trt_raw", "trt_deploy", "dll_deploy", "split_pt", "compare")


def parity_steps(args) -> list:
    out_dir = Path(args.out_dir)
    n = str(args.n)
    p2eval = str(Path(args.p2_eval))
    images = str(Path(args.images_dir))
    steps = []

    steps.append({
        "name": "dump_pt",
        "cmd": [
            str(Path(args.venv_python)), p2eval, "dump-pt",
            "--checkpoint", args.checkpoint,
            "--preprocess-json", args.preprocess_json,
            "--calibration-json", args.calibration_json,
            "--images-dir", images,
            "--out", str(out_dir / "p3_pt.npz"),
            "--n", n, "--device", "cuda", "--pt-transform", "export",
        ],
        "cwd": Path(args.repo),
        "env": env_with(pythonpath=[Path(args.algo_root) / "src"]),
    })
    steps.append({
        "name": "ort_raw",
        "cmd": [str(Path(args.sys_python)), p2eval, "run-ort",
                "--onnx", args.onnx_raw,
                "--npz", str(out_dir / "p3_pt.npz"),
                "--out", str(out_dir / "p3_ort_raw.npz"),
                "--mode", "raw",
                "--provider", "CPUExecutionProvider",
                "--input-array", "image_rgb01_resized"],
        "cwd": Path(args.repo),
        "env": base_env(),
    })
    steps.append({
        "name": "ort_deploy",
        "cmd": [str(Path(args.sys_python)), p2eval, "run-ort",
                "--onnx", args.onnx_deploy,
                "--npz", str(out_dir / "p3_pt.npz"),
                "--out", str(out_dir / "p3_ort_deploy.npz"),
                "--mode", "deployment",
                "--provider", "CPUExecutionProvider",
                "--input-array", "image_rgb01_resized"],
        "cwd": Path(args.repo),
        "env": base_env(),
    })
    trt_env = env_with(pythonpath=[Path(args.trtpy)])
    steps.append({
        "name": "trt_raw",
        "cmd": [str(Path(args.sys_python)), p2eval, "run-trt",
                "--engine", args.engine_raw,
                "--npz", str(out_dir / "p3_pt.npz"),
                "--out", str(out_dir / "p3_trt_raw.npz"),
                "--input-array", "image_rgb01_resized",
                "--trt-lib", args.trt_lib],
        "cwd": Path(args.repo),
        "env": trt_env,
    })
    steps.append({
        "name": "trt_deploy",
        "cmd": [str(Path(args.sys_python)), p2eval, "run-trt",
                "--engine", args.engine_deploy,
                "--npz", str(out_dir / "p3_pt.npz"),
                "--out", str(out_dir / "p3_trt_deploy.npz"),
                "--input-array", "image_rgb01_resized",
                "--trt-lib", args.trt_lib],
        "cwd": Path(args.repo),
        "env": trt_env,
    })
    if not args.skip_dll:
        steps.append({
            "name": "dll_deploy",
            "cmd": [str(Path(args.sys_python)), p2eval, "run-dll",
                    "--engine", args.engine_deploy,
                    "--images-dir", images,
                    "--out", str(out_dir / "p3_dll_deploy.npz"),
                    "--n", n,
                    "--w", "672", "--h", "672",
                    "--model-w", "672", "--model-h", "672",
                    "--mask-mode", str(args.mask_mode),
                    "--dll", args.dll,
                    "--trt-lib", args.trt_lib],
            "cwd": Path(args.repo),
            "env": trt_env,
        })
    for ref, cand, tag, mode in (
        ("p3_pt.npz", "p3_ort_raw.npz", "compare_pt_ort_raw", "raw"),
        ("p3_pt.npz", "p3_trt_raw.npz", "compare_pt_trt_raw", "raw"),
        ("p3_pt.npz", "p3_ort_deploy.npz", "compare_pt_ort_deploy", "deployment"),
        ("p3_pt.npz", "p3_trt_deploy.npz", "compare_pt_trt_deploy", "deployment"),
    ):
        steps.append({
            "name": tag,
            "cmd": [str(Path(args.sys_python)), p2eval, "compare",
                    "--ref", str(out_dir / ref),
                    "--cand", str(out_dir / cand),
                    "--out", str(out_dir / (tag + ".json")),
                    "--tol", args.tolerance,
                    "--mode", mode],
            "cwd": Path(args.repo),
            "env": base_env(),
        })
    if not args.skip_dll:
        steps.append({
            "name": "compare_pt_dll_deploy",
            "cmd": [str(Path(args.sys_python)), p2eval, "compare",
                    "--ref", str(out_dir / "p3_pt.npz"),
                    "--cand", str(out_dir / "p3_dll_deploy.npz"),
                    "--out", str(out_dir / "compare_pt_dll_deploy.json"),
                    "--tol", args.tolerance,
                    "--mode", "deployment"],
            "cwd": Path(args.repo),
            "env": base_env(),
        })
    return steps


def split_pt_npz(path: Path) -> dict:
    """Write raw/deployment *views* of the combined dump-pt npz (all keys kept).

    ``p2_e2e_eval.py dump-pt`` already stores raw and deployment outputs in one
    npz (P2 convention).  For consumers that distinguish the two semantics we
    additionally write ``*_pt_raw.npz`` / ``*_pt_deploy.npz`` copies with only
    the ``meta_json.mode`` tag adjusted; every array is preserved so that
    ``compare`` keeps its thresholds/ref metadata.
    """
    import numpy as np

    data = dict(np.load(path, allow_pickle=False))
    meta = {}
    if "meta_json" in data:
        try:
            raw_meta = data["meta_json"]
            text = raw_meta.tolist() if hasattr(raw_meta, "tolist") else raw_meta
            if isinstance(text, (list, tuple)):
                text = text[0]
            meta = json.loads(str(text))
        except Exception:
            meta = {}

    def _view(mode: str) -> dict:
        view = dict(data)
        payload = dict(meta)
        payload["mode"] = mode
        view["meta_json"] = np.array([json.dumps(payload, ensure_ascii=True, sort_keys=False)])
        return view

    raw_out = path.with_name(path.stem.replace("_pt", "_pt_raw") + ".npz")
    deploy_out = path.with_name(path.stem.replace("_pt", "_pt_deploy") + ".npz")
    raw_view = _view("raw")
    deploy_view = _view("deployment")
    np.savez_compressed(raw_out, **raw_view)
    np.savez_compressed(deploy_out, **deploy_view)
    return {
        "raw": {"path": str(raw_out), "keys": sorted(raw_view)},
        "deploy": {"path": str(deploy_out), "keys": sorted(deploy_view)},
        "meta_mode": meta.get("mode"),
    }


def cmd_parity(args) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = out_dir / "logs"
    steps = parity_steps(args)
    only = None
    if args.only:
        only = [item.strip() for item in args.only.split(",") if item.strip()]
    records = []
    split_record = None

    def ensure_split():
        nonlocal split_record
        if split_record is not None:
            return
        pt_npz = out_dir / "p3_pt.npz"
        if not pt_npz.is_file():
            split_record = {"error": "p3_pt.npz not found"}
            print("WARN: split_pt skipped: %s" % split_record["error"])
            return
        try:
            split_record = split_pt_npz(pt_npz)
            print("split pt npz -> %s | %s" % (split_record["raw"]["path"], split_record["deploy"]["path"]))
        except Exception as error:  # keep parity outputs usable even if split fails
            split_record = {"error": str(error)}
            print("WARN: split_pt failed: %s" % error)

    for step in steps:
        if only and step["name"] not in only:
            continue
        if step["name"].startswith("compare") and not args.dry_run:
            ensure_split()
        target = out_dir / (step["name"] + ".json")
        if args.skip_existing and step["name"].startswith("compare") and target.exists():
            print("[skip-existing] %s" % step["name"])
            continue
        record = run_step(step["name"], step["cmd"], step["cwd"], step["env"], log_dir, args.dry_run)
        records.append(record)
        if step["name"] == "dump_pt" and not args.dry_run and record.get("rc") == 0:
            ensure_split()
    if not args.dry_run:
        ensure_split()
    manifest = {
        "created_at": now_iso(),
        "run_dir": str(Path(args.run_dir).resolve()),
        "out_dir": str(out_dir.resolve()),
        "n": args.n,
        "tolerance": args.tolerance,
        "tolerance_sha256": sha256_file(Path(args.tolerance)) if Path(args.tolerance).is_file() else None,
        "checkpoint_sha256": sha256_file(Path(args.checkpoint)),
        "onnx_deploy_sha256": sha256_file(Path(args.onnx_deploy)),
        "onnx_raw_sha256": sha256_file(Path(args.onnx_raw)),
        "engine_deploy_sha256": sha256_file(Path(args.engine_deploy)),
        "engine_raw_sha256": sha256_file(Path(args.engine_raw)),
        "dll": str(Path(args.dll).resolve()) if Path(args.dll).is_file() else None,
        "dll_sha256": sha256_file(Path(args.dll)) if Path(args.dll).is_file() else None,
        "steps": records,
        "split_pt": split_record,
    }
    write_json(out_dir / "p3_parity_manifest.json", manifest)
    if args.dry_run:
        print("[dry-run] parity plan written (no commands executed)")
        return 0
    failed = [item for item in records if item.get("rc") not in (None, 0)]
    if failed:
        print("FAILED steps: %s" % ", ".join(item["name"] for item in failed))
        return 1
    print("parity outputs complete -> %s" % out_dir)
    return 0


# ---------------------------------------------------------------------------
# summarize
# ---------------------------------------------------------------------------


def load_compare(path: Path):
    if not path.is_file():
        return None
    payload = read_json(path)
    checks = payload.get("checks") or []
    failed = [item for item in checks if not item.get("passed", True)]
    return {
        "pass": bool(payload.get("pass")),
        "summary": payload.get("summary"),
        "failed": [item.get("key") for item in failed],
        "tolerance_source": payload.get("tolerance_source"),
        "path": str(path),
    }


def cmd_summarize(args) -> int:
    perf_dir = Path(args.perf_dir)
    parity_dir = Path(args.parity_dir)
    summary = {"created_at": now_iso(), "perf_dir": str(perf_dir), "parity_dir": str(parity_dir)}
    stages = perf_dir / "components_stages.json"
    if stages.is_file():
        payload = read_json(stages)
        metrics = payload.get("metrics") or {}
        if isinstance(metrics, str):
            metrics = json.loads(metrics)
        isolated = {key: value for key, value in metrics.items() if isinstance(value, dict)}
        summary["stages"] = {
            "engine": payload.get("engine"),
            "config": json.loads(payload["config"]) if isinstance(payload.get("config"), str) else payload.get("config"),
            "last_output": payload.get("last_output"),
            "stages": isolated,
        }
    dll = perf_dir / "components_dll.json"
    if dll.is_file():
        payload = read_json(dll)
        metrics = payload.get("metrics") or {}
        if isinstance(metrics, str):
            metrics = json.loads(metrics)
        summary["dll"] = {
            "dll": payload.get("dll"),
            "create_ms": payload.get("create_ms"),
            "metrics": metrics,
            "last_output": payload.get("last_output"),
        }
    mem = perf_dir / "components_mem.json"
    if mem.is_file():
        payload = read_json(mem)
        phases = payload.get("phases") or []
        if isinstance(phases, str):
            phases = json.loads(phases)
        summary["memory"] = {
            "phases": [json.loads(item) if isinstance(item, str) else item for item in phases],
        }
    compares = {}
    for name in (
        "compare_pt_ort_raw", "compare_pt_trt_raw",
        "compare_pt_ort_deploy", "compare_pt_trt_deploy", "compare_pt_dll_deploy",
    ):
        payload = load_compare(parity_dir / (name + ".json"))
        if payload:
            compares[name] = payload
    if compares:
        summary["parity"] = compares
    out = Path(args.out_json)
    if not out.is_absolute():
        out = perf_dir / out.name
    write_json(out, summary)
    print("summary -> %s" % out)
    return 0


# ---------------------------------------------------------------------------
# env-check
# ---------------------------------------------------------------------------


def probe(python: Path, snippet: str):
    try:
        completed = subprocess.run(
            [str(python), "-c", snippet],
            capture_output=True, text=True, timeout=180, env=base_env(),
        )
        if completed.returncode != 0:
            return {"error": (completed.stderr or "").strip()[-400:]}
        return completed.stdout.strip()
    except Exception as error:  # pragma: no cover - probe diagnostics only
        return {"error": str(error)}


def cmd_env_check(args) -> int:
    out = Path(args.out_json)
    report = {
        "created_at": now_iso(),
        "repo": str(REPO),
        "repo_head": probe(SYS_PYTHON, "import subprocess;print(subprocess.run(['git','-C',r'%s','rev-parse','HEAD'],capture_output=True,text=True).stdout.strip())" % REPO),
        "python": {
            "venv": {"path": str(VENV_PYTHON), "probe": probe(VENV_PYTHON, "import sys;print(sys.version.split()[0])")},
            "system": {"path": str(SYS_PYTHON), "probe": probe(SYS_PYTHON, "import sys;print(sys.version.split()[0])")},
        },
        "libraries": {
            "system": probe(SYS_PYTHON, "import numpy,onnxruntime,cv2;print({'numpy':numpy.__version__,'onnxruntime':onnxruntime.__version__,'cv2':cv2.__version__,'providers':onnxruntime.get_available_providers()})"),
            "venv_torch": probe(VENV_PYTHON, "import torch;print({'torch':torch.__version__,'cuda':torch.cuda.is_available(),'device':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None})"),
        },
        "gpu": probe(SYS_PYTHON, "import subprocess;print(subprocess.run(['nvidia-smi','--query-gpu=name,driver_version,memory.total,clocks.sm','--format=csv,noheader'],capture_output=True,text=True).stdout.strip())"),
        "paths": {
            "exe": {"path": str(EXE), "exists": EXE.is_file(), "sha256": sha256_file(EXE) if EXE.is_file() else None},
            "dll": {"path": str(DLL), "exists": DLL.is_file(), "sha256": sha256_file(DLL) if DLL.is_file() else None},
            "engine_deploy": {"path": str(ENGINE_DEPLOY), "exists": ENGINE_DEPLOY.is_file(), "sha256": sha256_file(ENGINE_DEPLOY) if ENGINE_DEPLOY.is_file() else None},
            "engine_raw": {"path": str(ENGINE_RAW), "exists": ENGINE_RAW.is_file(), "sha256": sha256_file(ENGINE_RAW) if ENGINE_RAW.is_file() else None},
            "checkpoint": {"path": str(CHECKPOINT), "exists": CHECKPOINT.is_file(), "sha256": sha256_file(CHECKPOINT) if CHECKPOINT.is_file() else None},
            "onnx_deploy": {"path": str(ONNX_DEPLOY), "exists": ONNX_DEPLOY.is_file(), "sha256": sha256_file(ONNX_DEPLOY) if ONNX_DEPLOY.is_file() else None},
            "onnx_raw": {"path": str(ONNX_RAW), "exists": ONNX_RAW.is_file(), "sha256": sha256_file(ONNX_RAW) if ONNX_RAW.is_file() else None},
            "preprocess_json": {"path": str(PREPROCESS_JSON), "exists": PREPROCESS_JSON.is_file()},
            "calibration_json": {"path": str(CALIBRATION_JSON), "exists": CALIBRATION_JSON.is_file()},
            "tolerances": {"path": str(TOLERANCE_FILE), "exists": TOLERANCE_FILE.is_file(), "sha256": sha256_file(TOLERANCE_FILE) if TOLERANCE_FILE.is_file() else None},
            "images_dir": {"path": str(IMAGES_DIR), "exists": IMAGES_DIR.is_dir(), "count": len(collect_images(IMAGES_DIR)) if IMAGES_DIR.is_dir() else 0},
        },
        "tools": {
            "cmake": "C:/Program Files/Microsoft Visual Studio/2022/Community/Common7/IDE/CommonExtensions/Microsoft/CMake/CMake/bin/cmake.exe",
            "trt_bin": str(TRT_BIN),
            "cuda_bin": str(CUDA_BIN),
        },
    }
    write_json(out, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("env-check -> %s" % out)
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="p3_perf.py",
        description="P3.3 unified performance measurement driver (lmr_infer_dll).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    frames = sub.add_parser("prepare-frames", help="build raw BGR frame bag for p3_perf_components.exe")
    frames.add_argument("--images-dir", default=str(IMAGES_DIR))
    frames.add_argument("--out-bin", default=str(FRAMES_BIN))
    frames.add_argument("--manifest-out", default=str(REPORT_DIR / "frames_manifest.json"))
    frames.add_argument("--width", type=int, default=900)
    frames.add_argument("--height", type=int, default=900)
    frames.add_argument("--n", type=int, default=0, help="limit frame count (0 = all)")
    frames.set_defaults(handler=cmd_prepare_frames)

    components = sub.add_parser("components", help="run p3_perf_components.exe modes")
    components.add_argument("--exe", default=str(EXE))
    components.add_argument("--engine", default=str(ENGINE_DEPLOY))
    components.add_argument("--modes", default="info,stages,dll,mem")
    components.add_argument("--out-dir", default=str(REPORT_DIR))
    components.add_argument("--cwd", default=str(REPO / "build" / "Release"))
    components.add_argument("--frames-bin", default=None)
    components.add_argument("--dll", default=str(DLL))
    components.add_argument("--warmup", type=int, default=20)
    components.add_argument("--iters", type=int, default=100)
    components.add_argument("--mem-iters", type=int, default=100)
    components.add_argument("--mask-mode", type=int, default=0, choices=[0, 1])
    components.add_argument("--threshold", type=float, default=0.5)
    components.add_argument("--extra-args", default=None)
    components.add_argument("--dry-run", action="store_true")
    components.set_defaults(handler=cmd_components)

    parity = sub.add_parser("parity", help="83-image PT/ORT/TRT/DLL outputs + compare json")
    parity.add_argument("--repo", default=str(REPO))
    parity.add_argument("--run-dir", default=str(RUN_DIR))
    parity.add_argument("--out-dir", default=str(PARITY_DIR))
    parity.add_argument("--p2-eval", default=str(P2_EVAL))
    parity.add_argument("--venv-python", default=str(VENV_PYTHON))
    parity.add_argument("--sys-python", default=str(SYS_PYTHON))
    parity.add_argument("--algo-root", default=str(ALGO_ROOT))
    parity.add_argument("--trtpy", default=str(TRTPY))
    parity.add_argument("--trt-lib", default=str(TRT_LIB))
    parity.add_argument("--images-dir", default=str(IMAGES_DIR))
    parity.add_argument("--checkpoint", default=str(CHECKPOINT))
    parity.add_argument("--preprocess-json", default=str(PREPROCESS_JSON))
    parity.add_argument("--calibration-json", default=str(CALIBRATION_JSON))
    parity.add_argument("--onnx-deploy", default=str(ONNX_DEPLOY))
    parity.add_argument("--onnx-raw", default=str(ONNX_RAW))
    parity.add_argument("--engine-deploy", default=str(ENGINE_DEPLOY))
    parity.add_argument("--engine-raw", default=str(ENGINE_RAW))
    parity.add_argument("--dll", default=str(DLL))
    parity.add_argument("--tolerance", default=str(TOLERANCE_FILE))
    parity.add_argument("--n", type=int, default=0, help="0 = all images")
    parity.add_argument("--mask-mode", type=int, default=0, choices=[0, 1])
    parity.add_argument("--skip-dll", action="store_true", help="skip DLL steps (until P3.1 fix lands)")
    parity.add_argument("--skip-existing", action="store_true", help="skip compare steps whose json exists")
    parity.add_argument("--only", default=None, help="comma-separated subset of steps")
    parity.add_argument("--dry-run", action="store_true")
    parity.set_defaults(handler=cmd_parity)

    summary = sub.add_parser("summarize", help="aggregate measurement JSONs")
    summary.add_argument("--perf-dir", default=str(REPORT_DIR))
    summary.add_argument("--parity-dir", default=str(PARITY_DIR))
    summary.add_argument("--out-json", default="p3_perf_summary.json")
    summary.set_defaults(handler=cmd_summarize)

    envcheck = sub.add_parser("env-check", help="record environment and asset fingerprints")
    envcheck.add_argument("--out-json", default=str(REPORT_DIR / "p3_env.json"))
    envcheck.set_defaults(handler=cmd_env_check)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = args.handler
    return int(handler(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
