#!/usr/bin/env python
"""Cross-backend consistency and performance harness for the LiMR TensorRT deployment.

Subcommands
-----------
dump-pt   Run PyTorch LiMR (checkpoint + benchmark preprocess config) on a fixed
          image list and dump preprocessed tensor, raw network outputs and the
          full deployment pipeline outputs to an npz file.
run-ort   Run an ONNX model with onnxruntime (CPU by default) on npz.preprocessed
          and dump every ONNX output to an npz file.
run-trt   Run a serialized TensorRT engine on npz.preprocessed and dump every
          I/O binding to an npz file.
run-dll   Run the built lmr_infer.dll (lmr_create / lmr_infer) on raw BGR images
          and dump mask / score / label; also dumps the DLL preprocessing tensor
          through lmr_preprocess_debug when that export exists.
compare   Compare two npz dumps (max_abs / mean_abs / rel / NaN-Inf / mask IoU /
          threshold flips) and emit a pass-fail JSON report.
perf      Measure DLL end-to-end latency, engine-only latency and GPU memory.

Typical environment
-------------------
dump-pt   H:\\LiMR-\\.venv\\Scripts\\python.exe   (PYTHONPATH=F:\\p1_e2e\\LiMR-\\src)
run-ort   C:\\Python312\\python.exe
run-trt   system python with PATH+=C:\\deps\\TensorRT-11.1.0.106\\lib
          and PYTHONPATH+=F:\\p1_e2e\\lmr_infer_dll\\run_1120\\_trtpy
run-dll   system python (ctypes, lmr_infer.dll)
perf      system python; the TensorRT python package is needed only for the
          engine-only latency part (it is skipped with a note when unavailable).

All outputs are plain npz files.  Array names are normalized to identifiers;
the original output/binding names are recorded under ``meta_json``.
"""

from __future__ import annotations

import argparse
import ctypes
import glob
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_TRT_LIB = Path(os.environ.get("LMR_TRT_LIB", r"C:\deps\TensorRT-11.1.0.106\lib"))
DEFAULT_TRT_BIN = DEFAULT_TRT_LIB.parent / "bin"
DEFAULT_TRT_PY = SCRIPT_DIR / "run_1120" / "_trtpy"
DEFAULT_DLL = SCRIPT_DIR / "build" / "Release" / "lmr_infer.dll"
DEFAULT_TOLERANCE_PATH = Path(os.environ.get("PARITY_TOLERANCES", r"F:\p1_e2e\parity_tolerances.json"))
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
META_KEYS = {"meta_json", "images", "image_sha256"}

DEFAULT_TOLERANCES = {
    "default": {"max_abs": 1e-4},
    "preprocessed": {"max_abs": 1e-4},
    "raw_pred_score": {"max_abs": 1e-4},
    "pred_score": {"max_abs": 1e-4},
    "raw_anomaly_map": {"max_abs": 1e-4},
    "anomaly_map": {"max_abs": 1e-4},
    "deployment_anomaly_map": {"max_abs": 1e-4},
    "pred_label": {"exact": True},
    "pred_mask": {"iou_min": 0.99},
}

COMPARE_TARGETS = (
    ("preprocessed", ("preprocessed", "preprocessed_dll")),
    ("raw_pred_score", ("raw_pred_score",)),
    ("raw_anomaly_map", ("raw_anomaly_map",)),
    ("pred_score", ("pred_score",)),
    ("anomaly_map", ("anomaly_map",)),
    ("pred_label", ("pred_label",)),
    ("pred_mask", ("pred_mask",)),
)


# ---------------------------------------------------------------------------
# generic helpers
# ---------------------------------------------------------------------------
def die(message, code=2):
    """Print an error and exit with a non-zero status."""
    print("ERROR: %s" % message, file=sys.stderr)
    raise SystemExit(code)


def now_iso():
    """Return the local time as an ISO-8601 string."""
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def sha256_file(path, chunk_size=1 << 20):
    """Return the hex sha256 digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def write_json(path, payload):
    """Write JSON (UTF-8, with a trailing newline)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=True)
        handle.write("\n")


def _run_cmd(command, timeout=30):
    """Run a command and return stripped stdout, or None on failure."""
    try:
        proc = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def _merge_nested(base, override):
    """Recursively merge dict ``override`` into a copy of ``base``."""
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge_nested(result[key], value)
        else:
            result[key] = value
    return result


def _now_stamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


# ---------------------------------------------------------------------------
# environment helpers
# ---------------------------------------------------------------------------
def collect_env():
    """Collect interpreter / GPU / CUDA information for the JSON reports."""
    env = {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "cwd": os.getcwd(),
    }
    smi = _run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,memory.used",
            "--format=csv,noheader,nounits",
        ]
    )
    if smi:
        first = smi.splitlines()[0]
        parts = [part.strip() for part in first.split(",")]
        if len(parts) >= 4:
            env["gpu"] = {
                "name": parts[0],
                "driver": parts[1],
                "memory_total_mib": _safe_float(parts[2]),
                "memory_used_mib": _safe_float(parts[3]),
            }
    smi_text = _run_cmd(["nvidia-smi"])
    if smi_text:
        match = re.search(r"CUDA Version:\s*([0-9.]+)", smi_text)
        if match:
            env["cuda_driver_version"] = match.group(1)
    return env


def _safe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def gpu_memory_used_mib():
    """Return current GPU memory usage in MiB (first GPU) or None."""
    out = _run_cmd(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
    if not out:
        return None
    try:
        return float(out.splitlines()[0].strip())
    except (ValueError, IndexError):
        return None


def _find_cuda_bin():
    """Return the CUDA toolkit ``bin`` directory if one can be found."""
    candidates = []
    for env_name in ("CUDA_HOME", "CUDA_PATH"):
        env_value = os.environ.get(env_name)
        if env_value:
            candidates.append(Path(env_value) / "bin")
    candidates.extend(
        Path(item) for item in sorted(glob.glob(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*\bin"), reverse=True)
    )
    for candidate in candidates:
        if list(candidate.glob("cudart64_*.dll")):
            return candidate
    return None


_DLL_DIR_HANDLES = []


def configure_native_dirs(trt_lib=None):
    """Register TensorRT / CUDA DLL directories for ctypes loads.

    TensorRT 11 ships the importable DLLs in ``bin``; ``lib`` only holds the
    ``.lib`` import stubs.  Both the explicit ``trt_lib`` directory and its
    sibling ``bin`` are registered so that ``import tensorrt`` and
    ``ctypes.CDLL(lmr_infer.dll)`` can resolve ``nvinfer_11.dll`` and cudart.
    """
    candidates = []
    if trt_lib:
        candidates.append(Path(trt_lib))
    candidates.append(DEFAULT_TRT_LIB)
    candidates.append(DEFAULT_TRT_BIN)
    for base in list(candidates):
        candidates.append(base.parent / "bin")
    cuda_bin = _find_cuda_bin()
    dirs = []
    for candidate in candidates:
        if candidate and candidate.is_dir():
            resolved = str(candidate.resolve())
            if resolved not in dirs:
                dirs.append(resolved)
    if cuda_bin:
        resolved = str(cuda_bin.resolve())
        if resolved not in dirs:
            dirs.append(resolved)
    for item in dirs:
        try:
            _DLL_DIR_HANDLES.append(os.add_dll_directory(item))
        except (AttributeError, OSError):
            pass
    if dirs:
        prefix = os.pathsep.join(dirs)
        current = os.environ.get("PATH", "")
        if not current.startswith(prefix):
            os.environ["PATH"] = prefix + os.pathsep + current
    return dirs


# ---------------------------------------------------------------------------
# npz helpers
# ---------------------------------------------------------------------------
def load_npz(path):
    """Load an npz file into a plain dict (no pickles)."""
    target = Path(path)
    if not target.is_file():
        die("npz file not found: %s" % target)
    with np.load(str(target), allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def save_npz(path, arrays):
    """Write arrays to an npz file at exactly ``path`` (no extension munging)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "wb") as handle:
        np.savez(handle, **arrays)


def get_meta(arrays):
    """Extract the ``meta_json`` payload from a loaded npz dict."""
    raw = arrays.get("meta_json")
    if raw is None or getattr(raw, "size", 0) == 0:
        return {}
    try:
        text = str(np.asarray(raw).reshape(-1)[0])
        return json.loads(text)
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}


def put_meta(arrays, payload):
    """Attach a JSON meta payload to an npz array dict."""
    arrays["meta_json"] = np.array([json.dumps(payload, ensure_ascii=True, sort_keys=False)])


def as_str_array(values):
    """Convert a sequence of strings into a numpy unicode array."""
    return np.array([str(value) for value in values], dtype=str)


def _sanitize_key(name):
    key = re.sub(r"[^0-9A-Za-z_]+", "_", str(name)).strip("_")
    return key or "output"


def _unique_key(arrays, base):
    if base not in arrays:
        return base
    index = 2
    while "%s_%d" % (base, index) in arrays:
        index += 1
    return "%s_%d" % (base, index)


def _stack_minibatch(chunks):
    """Stack per-batch outputs into a single array."""
    if not chunks:
        return np.zeros((0,), dtype=np.float32)
    prepared = []
    for chunk in chunks:
        array = np.asarray(chunk)
        prepared.append(array[None, ...] if array.ndim == 0 else array)
    try:
        return np.concatenate(prepared, axis=0)
    except ValueError as exc:
        shapes = [tuple(item.shape) for item in prepared]
        die("inconsistent output shapes across batches: %s (%s)" % (shapes, exc))
    return None


# ---------------------------------------------------------------------------
# ctypes CUDA runtime wrapper (no torch / pycuda required)
# ---------------------------------------------------------------------------
class Cudart:
    """Minimal cuda runtime wrapper used for engine latency measurement."""

    H2D = 1
    D2H = 2

    def __init__(self):
        lib = None
        loaded = None
        last_error = None
        for candidate in self._candidates():
            try:
                lib = ctypes.CDLL(candidate)
                loaded = candidate
                break
            except OSError as exc:
                last_error = exc
        if lib is None:
            raise RuntimeError("cuda runtime DLL not found (%s)" % last_error)
        self.path = loaded
        self.lib = lib
        self._buffers = []
        self._streams = []
        self._events = []
        self._keepalive = []
        self._bind()

    @staticmethod
    def _candidates():
        env = os.environ.get("LMR_CUDART")
        if env:
            yield env
        for name in ("cudart64_13.dll", "cudart64_12.dll", "cudart64_11.dll"):
            yield name
        cuda_bin = _find_cuda_bin()
        if cuda_bin:
            for dll in sorted(cuda_bin.glob("cudart64_*.dll")):
                yield str(dll)

    def _bind(self):
        lib = self.lib
        lib.cudaMalloc.restype = ctypes.c_int
        lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        lib.cudaFree.restype = ctypes.c_int
        lib.cudaFree.argtypes = [ctypes.c_void_p]
        lib.cudaMemcpyAsync.restype = ctypes.c_int
        lib.cudaMemcpyAsync.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.cudaStreamCreate.restype = ctypes.c_int
        lib.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        lib.cudaStreamDestroy.restype = ctypes.c_int
        lib.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
        lib.cudaStreamSynchronize.restype = ctypes.c_int
        lib.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
        lib.cudaEventCreate.restype = ctypes.c_int
        lib.cudaEventCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        lib.cudaEventRecord.restype = ctypes.c_int
        lib.cudaEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.cudaEventSynchronize.restype = ctypes.c_int
        lib.cudaEventSynchronize.argtypes = [ctypes.c_void_p]
        lib.cudaEventElapsedTime.restype = ctypes.c_int
        lib.cudaEventElapsedTime.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.cudaEventDestroy.restype = ctypes.c_int
        lib.cudaEventDestroy.argtypes = [ctypes.c_void_p]

    @staticmethod
    def _check(rc, what):
        if rc != 0:
            raise RuntimeError("%s failed (cuda error %s)" % (what, rc))

    def malloc(self, nbytes):
        pointer = ctypes.c_void_p()
        self._check(self.lib.cudaMalloc(ctypes.byref(pointer), ctypes.c_size_t(int(nbytes))), "cudaMalloc")
        self._buffers.append(pointer)
        return int(pointer.value)

    def create_stream(self):
        stream = ctypes.c_void_p()
        self._check(self.lib.cudaStreamCreate(ctypes.byref(stream)), "cudaStreamCreate")
        self._streams.append(stream)
        return stream

    def sync(self, stream):
        self._check(self.lib.cudaStreamSynchronize(stream), "cudaStreamSynchronize")

    def memcpy_h2d(self, device_pointer, host_array, stream):
        host = np.ascontiguousarray(host_array)
        self._keepalive.append(host)
        rc = self.lib.cudaMemcpyAsync(
            ctypes.c_void_p(int(device_pointer)),
            host.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_size_t(host.nbytes),
            self.H2D,
            stream,
        )
        self._check(rc, "cudaMemcpyAsync(H2D)")

    def memcpy_d2h(self, host_array, device_pointer, stream):
        host = host_array
        self._keepalive.append(host)
        rc = self.lib.cudaMemcpyAsync(
            host.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_void_p(int(device_pointer)),
            ctypes.c_size_t(host.nbytes),
            self.D2H,
            stream,
        )
        self._check(rc, "cudaMemcpyAsync(D2H)")

    def event_create(self):
        event = ctypes.c_void_p()
        self._check(self.lib.cudaEventCreate(ctypes.byref(event)), "cudaEventCreate")
        self._events.append(event)
        return event

    def event_record(self, event, stream):
        self._check(self.lib.cudaEventRecord(event, stream), "cudaEventRecord")

    def event_elapsed_ms(self, start_event, end_event):
        millis = ctypes.c_float()
        self._check(
            self.lib.cudaEventElapsedTime(ctypes.byref(millis), start_event, end_event),
            "cudaEventElapsedTime",
        )
        return float(millis.value)

    def release(self):
        for event in self._events:
            self.lib.cudaEventDestroy(event)
        for stream in self._streams:
            self.lib.cudaStreamDestroy(stream)
        for pointer in self._buffers:
            self.lib.cudaFree(pointer)
        self._events.clear()
        self._streams.clear()
        self._buffers.clear()
        self._keepalive.clear()


# ---------------------------------------------------------------------------
# TensorRT helpers
# ---------------------------------------------------------------------------
def ensure_tensorrt():
    """Import the tensorrt python package, adding the local wheel path if needed."""
    import importlib

    candidates = [
        os.environ.get("TENSORRT_PY"),
        str(DEFAULT_TRT_PY),
        str(SCRIPT_DIR / "run_1120"),
        str(SCRIPT_DIR / "run_1120" / "_trtpy"),
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_dir() and candidate not in sys.path:
            sys.path.insert(0, candidate)
    try:
        return importlib.import_module("tensorrt")
    except (ImportError, OSError) as exc:
        die(
            "cannot import tensorrt (%s); ensure PATH contains %s and the CUDA v12.4 bin directory, "
            "and that PYTHONPATH contains %s" % (exc, DEFAULT_TRT_BIN, DEFAULT_TRT_PY)
        )


def np_dtype_from_trt(trt, dtype):
    """Map a tensorrt DataType to a numpy dtype."""
    try:
        return np.dtype(trt.nptype(dtype))
    except Exception:  # noqa: BLE001
        pass
    name = str(dtype).split(".")[-1].upper()
    mapping = {
        "FLOAT": np.float32,
        "FP32": np.float32,
        "HALF": np.float16,
        "FP16": np.float16,
        "BF16": np.uint16,
        "INT32": np.int32,
        "INT8": np.int8,
        "UINT8": np.uint8,
        "BOOL": np.bool_,
        "INT64": np.int64,
        "DOUBLE": np.float64,
    }
    if name in mapping:
        return np.dtype(mapping[name])
    raise RuntimeError("unsupported TensorRT dtype: %r" % (dtype,))


def file_version(path):
    """Return the Windows file version of ``path`` as a dotted string or None."""
    try:
        version_dll = ctypes.WinDLL("version")
        size = version_dll.GetFileVersionInfoSizeW(str(path), None)
        if not size:
            return None
        buffer = ctypes.create_string_buffer(size)
        if not version_dll.GetFileVersionInfoW(str(path), 0, size, buffer):
            return None
        pointer = ctypes.c_void_p()
        length = ctypes.c_uint()
        if not version_dll.VerQueryValueW(buffer, "\\", ctypes.byref(pointer), ctypes.byref(length)):
            return None

        class FixedFileInfo(ctypes.Structure):
            _fields_ = [
                ("dwSignature", ctypes.c_uint32),
                ("dwStrucVersion", ctypes.c_uint32),
                ("dwFileVersionMS", ctypes.c_uint32),
                ("dwFileVersionLS", ctypes.c_uint32),
            ]

        info = ctypes.cast(pointer, ctypes.POINTER(FixedFileInfo)).contents
        ms = int(info.dwFileVersionMS)
        ls = int(info.dwFileVersionLS)
        return "%d.%d.%d.%d" % (ms >> 16, ms & 0xFFFF, ls >> 16, ls & 0xFFFF)
    except Exception:  # noqa: BLE001
        return None


def tensorrt_version():
    """Best-effort TensorRT version string."""
    try:
        trt = ensure_tensorrt()
        version = getattr(trt, "__version__", None)
        if version:
            return str(version)
    except ImportError:
        pass
    for pattern in (
        str(DEFAULT_TRT_LIB / "nvinfer_*.dll"),
        os.environ.get("LMR_TRT_LIB_GLOB", r"C:\deps\TensorRT-*\lib\nvinfer_*.dll"),
    ):
        matches = sorted(glob.glob(pattern))
        if matches:
            return file_version(matches[-1])
    return None


# ---------------------------------------------------------------------------
# LiMR inference DLL helpers
# ---------------------------------------------------------------------------
def _define_dll_prototypes(lib):
    void_p = ctypes.c_void_p
    uint8_p = ctypes.POINTER(ctypes.c_uint8)
    float_p = ctypes.POINTER(ctypes.c_float)
    int_p = ctypes.POINTER(ctypes.c_int)
    lib.lmr_create.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
    ]
    lib.lmr_create.restype = void_p
    lib.lmr_infer.argtypes = [void_p, uint8_p, ctypes.c_int, ctypes.c_int, uint8_p, float_p, int_p]
    lib.lmr_infer.restype = ctypes.c_int
    lib.lmr_set_mask_mode.argtypes = [void_p, ctypes.c_int]
    lib.lmr_set_mask_mode.restype = None
    lib.lmr_destroy.argtypes = [void_p]
    lib.lmr_destroy.restype = None
    if hasattr(lib, "lmr_preprocess_debug"):
        lib.lmr_preprocess_debug.argtypes = [void_p, uint8_p, ctypes.c_int, ctypes.c_int, float_p]
        lib.lmr_preprocess_debug.restype = ctypes.c_int


def _encode_path(path):
    return str(path).encode("utf-8", errors="strict")


def open_dll_context(args):
    """Load lmr_infer.dll, create a context and return the pieces needed later."""
    configure_native_dirs(getattr(args, "trt_lib", None))
    dll_path = Path(args.dll) if getattr(args, "dll", None) else DEFAULT_DLL
    if not dll_path.is_file():
        die("lmr_infer.dll not found: %s (build it first or pass --dll)" % dll_path)
    try:
        lib = ctypes.CDLL(str(dll_path))
    except OSError as exc:
        die(
            "failed to load %s (%s); ensure the TensorRT 11 bin directory (%s) and the CUDA v12.4 "
            "bin directory are on PATH, or run via run_1120/lmr_setup.add_runtime_dll_dirs" % (dll_path, exc, DEFAULT_TRT_BIN)
        )
    _define_dll_prototypes(lib)
    engine_path = Path(args.engine)
    if not engine_path.is_file():
        die("engine file not found: %s" % engine_path)
    context = lib.lmr_create(
        _encode_path(engine_path),
        int(args.w),
        int(args.h),
        int(args.model_w),
        int(args.model_h),
        ctypes.c_float(float(args.threshold)),
    )
    if not context:
        die("lmr_create returned NULL (engine cannot be loaded; check input/model dims)")
    has_debug = hasattr(lib, "lmr_preprocess_debug")
    if getattr(args, "mask_mode", None) is not None:
        lib.lmr_set_mask_mode(context, int(args.mask_mode))
    return {
        "lib": lib,
        "context": context,
        "dll_path": dll_path,
        "engine_path": engine_path,
        "has_debug": has_debug,
    }


def call_dll_infer(lib, context, bgr, model_w, model_h):
    """Call lmr_infer on one BGR image; returns (rc, mask, score, label)."""
    mask = np.zeros(int(model_w) * int(model_h), dtype=np.uint8)
    score = ctypes.c_float(0.0)
    label = ctypes.c_int(0)
    uint8_p = ctypes.POINTER(ctypes.c_uint8)
    rc = lib.lmr_infer(
        context,
        bgr.ctypes.data_as(uint8_p),
        int(bgr.shape[1]),
        int(bgr.shape[0]),
        mask.ctypes.data_as(uint8_p),
        ctypes.byref(score),
        ctypes.byref(label),
    )
    return int(rc), mask, float(score.value), int(label.value)


def call_dll_preprocess_debug(lib, context, bgr, input_w, input_h):
    """Call lmr_preprocess_debug; returns (rc, CHW float32 tensor)."""
    buffer = np.zeros((3, int(input_h), int(input_w)), dtype=np.float32)
    uint8_p = ctypes.POINTER(ctypes.c_uint8)
    float_p = ctypes.POINTER(ctypes.c_float)
    rc = lib.lmr_preprocess_debug(
        context,
        bgr.ctypes.data_as(uint8_p),
        int(bgr.shape[1]),
        int(bgr.shape[0]),
        buffer.ctypes.data_as(float_p),
    )
    return int(rc), buffer


# ---------------------------------------------------------------------------
# image helpers
# ---------------------------------------------------------------------------
def list_images(directory, limit=0):
    """List image files in ``directory`` (sorted, flat)."""
    root = Path(directory)
    if not root.is_dir():
        die("images directory not found: %s" % root)
    paths = sorted(
        (item for item in root.iterdir() if item.is_file() and item.suffix.lower() in IMAGE_EXTS),
        key=lambda item: item.name.lower(),
    )
    if not paths:
        die("no images found in %s" % root)
    if limit and int(limit) > 0:
        paths = paths[: int(limit)]
    return paths


def _import_cv2():
    try:
        import cv2  # noqa: PLC0415

        return cv2
    except ImportError as exc:  # pragma: no cover - environment dependent
        die("opencv-python (cv2) is required for this subcommand: %s" % exc)


def read_image_rgb01(path):
    """Read an image as a contiguous RGB float32 CHW tensor in [0, 1]."""
    cv2 = _import_cv2()
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        die("cannot read image: %s" % path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    array = np.ascontiguousarray(rgb.astype(np.float32) / 255.0)
    return array.transpose(2, 0, 1)


def read_image_bgr(path):
    """Read an image as a contiguous BGR uint8 array."""
    cv2 = _import_cv2()
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        die("cannot read image: %s" % path)
    return np.ascontiguousarray(bgr)


# ---------------------------------------------------------------------------
# torch helpers (dump-pt)
# ---------------------------------------------------------------------------
def _ensure_limr_src():
    candidates = [
        os.environ.get("LMR_SRC"),
        str(SCRIPT_DIR.parent / "LiMR-" / "src"),
        os.environ.get("LIMR_SRC", r"F:\p1_e2e\LiMR-\src"),
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_dir() and candidate not in sys.path:
            sys.path.insert(0, candidate)


def _tensor_numpy(value):
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return value
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _as_map(value):
    array = _tensor_numpy(value)
    if array is None:
        return None
    array = np.asarray(array, dtype=np.float32)
    if array.ndim < 2:
        return None
    if array.ndim > 2:
        array = array.reshape(-1, array.shape[-2], array.shape[-1])[0]
    return array


def _as_scalar(value):
    array = _tensor_numpy(value)
    if array is None:
        return None
    return float(np.asarray(array).reshape(-1)[0])


def _as_label(value):
    array = _tensor_numpy(value)
    if array is None:
        return None
    return int(np.asarray(array).reshape(-1)[0])


def _as_mask(value):
    array = _tensor_numpy(value)
    if array is None:
        return None
    array = np.asarray(array)
    if array.ndim > 2:
        array = array.reshape(-1, array.shape[-2], array.shape[-1])[0]
    return array.astype(np.uint8)


def _extract_thresholds(model):
    info = {}
    try:
        import torch
    except ImportError:
        return info
    post_processor = getattr(model, "post_processor", None)
    if post_processor is None:
        return info
    for name in ("_image_threshold", "_pixel_threshold", "image_min", "image_max", "pixel_min", "pixel_max"):
        if not hasattr(post_processor, name):
            continue
        try:
            value = getattr(post_processor, name)
            tensor = torch.as_tensor(value).detach().float().cpu().reshape(-1)
            if tensor.numel() >= 1:
                scalar = float(tensor[0].item())
                info[name] = scalar if math.isfinite(scalar) else None
        except Exception:  # noqa: BLE001
            continue
    for name in ("normalize_image_scores", "enable_thresholding", "enable_normalization"):
        if hasattr(post_processor, name):
            try:
                info[name] = bool(getattr(post_processor, name))
            except Exception:  # noqa: BLE001
                continue
    return info


def _load_limr_from_checkpoint(LiMR, build_preprocessor, preprocess_config, checkpoint_path):
    import inspect

    import torch

    checkpoint = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
        die("checkpoint has no 'state_dict' entry: %s" % checkpoint_path)
    state = checkpoint["state_dict"]
    hparams_source = checkpoint.get("hyper_parameters") or checkpoint.get("hparams") or {}
    if not isinstance(hparams_source, dict):
        die("checkpoint 'hyper_parameters' is not a dict")
    excluded = {"pre_processor", "post_processor", "evaluator", "visualizer"}
    accepted = set(inspect.signature(LiMR.__init__).parameters) - {"self"}
    hparams = {
        key: value
        for key, value in hparams_source.items()
        if key in accepted and key not in excluded
    }
    hparams.update(
        {
            "load_timm_weights": False,
            "teacher_pretrained": False,
            "pre_processor": build_preprocessor(preprocess_config),
            "evaluator": False,
            "visualizer": False,
        }
    )
    model = LiMR(**hparams)
    filtered_state = {key: value for key, value in state.items() if not key.startswith("evaluator.")}
    load_info = {"strict": True, "missing": [], "unexpected": []}
    try:
        model.load_state_dict(filtered_state, strict=True)
    except RuntimeError as exc:
        print("WARNING: strict state_dict load failed (%s); retrying strict=False" % exc)
        result = model.load_state_dict(filtered_state, strict=False)
        load_info = {
            "strict": False,
            "missing": list(result.missing_keys),
            "unexpected": list(result.unexpected_keys),
        }
    model.eval()
    return model, load_info


def cmd_dump_pt(args):
    """Dump preprocessed tensors and PyTorch outputs for a fixed image list."""
    import torch

    _ensure_limr_src()
    try:
        from anomalib.models.image.limr.lightning_model import LiMR
        from anomalib.pre_processing.benchmark import (
            BenchmarkPreprocessConfig,
            build_benchmark_preprocessor,
        )
    except ImportError as exc:
        die(
            "cannot import anomalib (%s); run with H:\\LiMR-\\.venv\\Scripts\\python.exe "
            "and PYTHONPATH=F:\\p1_e2e\\LiMR-\\src" % exc
        )

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file():
        die("checkpoint not found: %s" % checkpoint_path)
    config_path = Path(args.preprocess_json)
    if not config_path.is_file():
        die("preprocess json not found: %s" % config_path)
    try:
        preprocess_config = BenchmarkPreprocessConfig.load(str(config_path))
    except Exception as exc:  # noqa: BLE001
        # Windows-authored JSON may carry a UTF-8 BOM; retry through utf-8-sig.
        try:
            with open(config_path, "r", encoding="utf-8-sig") as handle:
                payload = json.load(handle)
            preprocess_config = BenchmarkPreprocessConfig.from_dict(payload)
        except Exception as retry_exc:  # noqa: BLE001
            die("failed to load benchmark preprocess config (%s; BOM retry: %s)" % (exc, retry_exc))

    model, load_info = _load_limr_from_checkpoint(
        LiMR,
        build_benchmark_preprocessor,
        preprocess_config,
        checkpoint_path,
    )
    device = "cuda" if str(args.device).lower().startswith("cuda") and torch.cuda.is_available() else "cpu"
    if str(args.device).lower().startswith("cuda") and device == "cpu":
        print("WARNING: CUDA requested but unavailable; falling back to cpu")
    tf32_disabled = False
    if device == "cuda":
        # The P2 reference path is strict FP32: TF32 must be off so PT and the
        # CPU ONNX Runtime / FP32 TensorRT engine compare the same math.
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        tf32_disabled = True
    model = model.to(device)
    pre_processor = model.pre_processor
    pre_processor = pre_processor.to(device)
    transform = pre_processor.export_transform if args.pt_transform == "export" else pre_processor.transform
    if transform is None:
        transform = pre_processor.transform

    # The benchmark ONNX graph embeds Normalize (and a no-op Resize at the pinned
    # size), so its input is the *resized RGB [0,1]* image, not the normalized
    # tensor. Save that input as well so ORT/TRT runs use the graph contract.
    from anomalib.data.transforms.utils import extract_transforms_by_type
    from torchvision.transforms.v2 import Resize

    resize_transforms = extract_transforms_by_type(transform, Resize)
    if not resize_transforms:
        die("preprocess transform does not contain a Resize transform")
    resize_transform = resize_transforms[0]

    images = list_images(args.images_dir, args.n)
    calibration_info = None
    if args.calibration_json:
        from anomalib.post_processing.calibration import BenchmarkCalibration, apply_calibration

        calibration_path = Path(args.calibration_json)
        if not calibration_path.is_file():
            die("calibration json not found: %s" % calibration_path)
        if model.post_processor is None:
            die("model has no post-processor; cannot apply calibration")
        calibration = BenchmarkCalibration.load(str(calibration_path))
        apply_calibration(model.post_processor, calibration)
        calibration_info = {
            "path": str(calibration_path.resolve()),
            "sha256": sha256_file(calibration_path),
            "payload": calibration.to_dict(),
        }
        print("dump-pt: applied calibration %s" % calibration_path)
    thresholds = _extract_thresholds(model)
    records = []
    pre_list, raw_input_list, raw_score, raw_map, score, anomaly_map, label, mask = [], [], [], [], [], [], [], []
    label_present = True
    mask_present = True

    with torch.no_grad():
        for image_path in images:
            image_bytes_sha = sha256_file(image_path)
            rgb01 = read_image_rgb01(image_path)
            height, width = int(rgb01.shape[1]), int(rgb01.shape[2])
            tensor = torch.from_numpy(rgb01).unsqueeze(0).to(device)
            pre_batch = transform(tensor)
            if not torch.is_tensor(pre_batch):
                die("preprocess transform did not return a tensor")
            pre_batch = pre_batch.detach().to(dtype=torch.float32)
            raw_input = resize_transform(torch.from_numpy(rgb01)).detach().to(dtype=torch.float32)
            raw_outputs = model.model(pre_batch) if args.mask_ratio is None else model.model(
                pre_batch, mask_ratio=float(args.mask_ratio)
            )
            full_outputs = model(tensor)

            pre_array = np.asarray(pre_batch.detach().cpu().float().numpy())[0]
            raw_pred_score = _as_scalar(getattr(raw_outputs, "pred_score", None))
            raw_anomaly_map = _as_map(getattr(raw_outputs, "anomaly_map", None))
            full_pred_score = _as_scalar(getattr(full_outputs, "pred_score", None))
            full_anomaly_map = _as_map(getattr(full_outputs, "anomaly_map", None))
            full_pred_label = _as_label(getattr(full_outputs, "pred_label", None))
            full_pred_mask = _as_mask(getattr(full_outputs, "pred_mask", None))
            if raw_pred_score is None or raw_anomaly_map is None:
                die("raw model output missing pred_score/anomaly_map")
            if full_pred_score is None or full_anomaly_map is None:
                die("full pipeline output missing pred_score/anomaly_map")
            if full_pred_label is None:
                label_present = False
            if full_pred_mask is None:
                mask_present = False
            pre_list.append(np.ascontiguousarray(pre_array, dtype=np.float32))
            raw_input_list.append(np.ascontiguousarray(raw_input.detach().cpu().float().numpy(), dtype=np.float32))
            raw_score.append(raw_pred_score)
            raw_map.append(np.ascontiguousarray(raw_anomaly_map, dtype=np.float32))
            score.append(full_pred_score)
            anomaly_map.append(np.ascontiguousarray(full_anomaly_map, dtype=np.float32))
            if full_pred_label is not None:
                label.append(full_pred_label)
            if full_pred_mask is not None:
                mask.append(np.ascontiguousarray(full_pred_mask, dtype=np.uint8))
            records.append(
                {
                    "path": str(image_path.resolve()),
                    "sha256": image_bytes_sha,
                    "original_height": height,
                    "original_width": width,
                    "preprocessed_shape": list(pre_array.shape),
                }
            )
            print(
                "dump-pt: %s -> preprocessed=%s raw_score=%.6f score=%.6f"
                % (image_path.name, tuple(pre_array.shape), raw_pred_score, full_pred_score)
            )

    arrays = {
        "preprocessed": np.stack(pre_list, axis=0).astype(np.float32),
        "image_rgb01_resized": np.stack(raw_input_list, axis=0).astype(np.float32),
        "raw_pred_score": np.asarray(raw_score, dtype=np.float32),
        "raw_anomaly_map": np.stack(raw_map, axis=0).astype(np.float32),
        "pred_score": np.asarray(score, dtype=np.float32),
        "anomaly_map": np.stack(anomaly_map, axis=0).astype(np.float32),
        "pred_label": (
            np.asarray(label, dtype=np.int64)
            if label_present and len(label) == len(images)
            else np.zeros((len(images), 0), dtype=np.int64)
        ),
        "pred_mask": (
            np.stack(mask, axis=0).astype(np.uint8)
            if mask_present and len(mask) == len(images)
            else np.zeros((0, 0, 0), dtype=np.uint8)
        ),
        "images": as_str_array([str(item.resolve()) for item in images]),
        "image_sha256": as_str_array([record["sha256"] for record in records]),
    }
    meta = {
        "tool": "p2_e2e_eval.py",
        "command": "dump-pt",
        "created_at": now_iso(),
        "checkpoint": {
            "path": str(checkpoint_path.resolve()),
            "sha256": sha256_file(checkpoint_path),
            "size_bytes": checkpoint_path.stat().st_size,
        },
        "preprocess_json": {
            "path": str(config_path.resolve()),
            "config": preprocess_config.to_dict() if hasattr(preprocess_config, "to_dict") else None,
        },
        "device": device,
        "tf32_disabled": tf32_disabled,
        "torch": torch.__version__,
        "cuda": getattr(torch.version, "cuda", None),
        "model_class": type(model).__name__,
        "pt_transform": args.pt_transform,
        "mask_ratio": args.mask_ratio,
        "calibration": calibration_info,
        "images": records,
        "thresholds": thresholds,
        "pred_label_present": bool(label_present),
        "pred_mask_present": bool(mask_present),
        "load": load_info,
        "array_shapes": {key: list(np.asarray(value).shape) for key, value in arrays.items()},
    }
    put_meta(arrays, meta)
    save_npz(args.out, arrays)
    print("dump-pt: wrote %s (%d images)" % (Path(args.out).resolve(), len(images)))
    return 0


# ---------------------------------------------------------------------------
# onnxruntime helpers
# ---------------------------------------------------------------------------
def _iter_batches(array):
    arr = np.asarray(array, dtype=np.float32)
    if arr.ndim == 4:
        return [np.ascontiguousarray(arr[index]) for index in range(arr.shape[0])]
    if arr.ndim == 3:
        return [np.ascontiguousarray(arr)]
    die("expected a 3D (C,H,W) or 4D (N,C,H,W) array, got shape %s" % (tuple(arr.shape),))
    return []


def cmd_run_ort(args):
    """Run an ONNX model with onnxruntime on npz.preprocessed."""
    try:
        import onnxruntime as ort
    except ImportError as exc:
        die("onnxruntime is required: %s" % exc)
    onnx_path = Path(args.onnx)
    if not onnx_path.is_file():
        die("ONNX file not found: %s" % onnx_path)
    data = load_npz(args.npz)
    if args.input_array not in data:
        die("input array %r not found in %s (arrays: %s)" % (args.input_array, args.npz, sorted(data)))
    batches = _iter_batches(data[args.input_array])
    providers = [args.provider] if args.provider else ["CPUExecutionProvider"]
    try:
        session = ort.InferenceSession(str(onnx_path), providers=providers)
    except Exception as exc:  # noqa: BLE001
        die("failed to create onnxruntime session: %s" % exc)
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    if not inputs:
        die("ONNX model has no inputs")
    available = session.get_providers()
    selected = inputs[0].name if not args.input_name else args.input_name
    if selected not in [item.name for item in inputs]:
        die("input name %r not found; ONNX inputs: %s" % (selected, [item.name for item in inputs]))
    if len(inputs) > 1 and not args.input_name:
        die("ONNX model has multiple inputs (%s); pass --input-name" % ([item.name for item in inputs],))
    output_names = [item.name for item in outputs]
    accum = {name: [] for name in output_names}
    for index, batch in enumerate(batches):
        feed = np.ascontiguousarray(batch[None, ...], dtype=np.float32)
        try:
            run_outputs = session.run(output_names, {selected: feed})
        except Exception as exc:  # noqa: BLE001
            die("onnxruntime inference failed at batch %d: %s" % (index, exc))
        for name, value in zip(output_names, run_outputs):
            accum[name].append(np.asarray(value))
        print("run-ort: batch %d/%d done" % (index + 1, len(batches)))
    arrays = {}
    name_map = {}
    for name in output_names:
        key = _unique_key(arrays, _sanitize_key(name))
        arrays[key] = _stack_minibatch(accum[name])
        name_map[key] = name
    meta = {
        "tool": "p2_e2e_eval.py",
        "command": "run-ort",
        "created_at": now_iso(),
        "mode": args.mode,
        "onnx": {"path": str(onnx_path.resolve()), "sha256": sha256_file(onnx_path), "size_bytes": onnx_path.stat().st_size},
        "npz": str(Path(args.npz).resolve()),
        "providers_available": available,
        "provider_used": session.get_providers(),
        "inputs": [{"name": item.name, "shape": item.shape, "type": item.type} for item in inputs],
        "outputs": [{"name": item.name, "shape": item.shape, "type": item.type} for item in outputs],
        "output_key_map": name_map,
        "array_shapes": {key: list(np.asarray(value).shape) for key, value in arrays.items()},
        "note": "preprocessed tensor was fed as the ONNX input without additional normalization",
    }
    put_meta(arrays, meta)
    save_npz(args.out, arrays)
    print("run-ort: wrote %s (provider=%s)" % (Path(args.out).resolve(), ",".join(session.get_providers())))
    return 0


# ---------------------------------------------------------------------------
# TensorRT engine helpers
# ---------------------------------------------------------------------------
def cmd_run_trt(args):
    """Run a serialized TensorRT engine on npz.preprocessed."""
    engine_path = Path(args.engine)
    if not engine_path.is_file():
        die("engine file not found: %s" % engine_path)
    data = load_npz(args.npz)
    if args.input_array not in data:
        die("input array %r not found in %s (arrays: %s)" % (args.input_array, args.npz, sorted(data)))
    configure_native_dirs(args.trt_lib)
    trt = ensure_tensorrt()
    batches = _iter_batches(data[args.input_array])
    try:
        logger = trt.Logger(trt.Logger.ERROR)
        runtime = trt.Runtime(logger)
        with open(engine_path, "rb") as handle:
            engine = runtime.deserialize_cuda_engine(handle.read())
    except Exception as exc:  # noqa: BLE001
        die("failed to deserialize engine: %s" % exc)
    if engine is None:
        die("failed to deserialize engine: %s" % engine_path)
    context = engine.create_execution_context()
    names = [engine.get_tensor_name(index) for index in range(engine.num_io_tensors)]
    input_names = [name for name in names if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT]
    output_names = [name for name in names if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT]
    if len(input_names) != 1:
        die("expected exactly one engine input, got %s" % input_names)
    input_name = args.input_name or input_names[0]
    if input_name not in input_names:
        die("input binding %r not found; engine inputs: %s" % (input_name, input_names))
    input_dtype = np_dtype_from_trt(trt, engine.get_tensor_dtype(input_name))
    cudart = Cudart()
    stream = cudart.create_stream()
    buffers = {}
    accum = {name: [] for name in output_names}
    try:
        for index, batch in enumerate(batches):
            feed = np.ascontiguousarray(batch[None, ...], dtype=input_dtype)
            try:
                context.set_input_shape(input_name, tuple(int(dim) for dim in feed.shape))
            except Exception:  # noqa: BLE001
                pass
            shape_in = tuple(int(dim) for dim in context.get_tensor_shape(input_name))
            if shape_in != tuple(int(dim) for dim in feed.shape):
                die(
                    "engine input shape %s does not match npz.preprocessed batch %s; "
                    "pass a matching --input-array or reshape the engine" % (shape_in, tuple(feed.shape))
                )
            input_bytes = int(np.prod(shape_in)) * np.dtype(input_dtype).itemsize
            if input_name not in buffers or buffers[input_name][1] < input_bytes:
                buffers[input_name] = (cudart.malloc(input_bytes), input_bytes)
            context.set_tensor_address(input_name, buffers[input_name][0])
            for name in output_names:
                shape = tuple(int(dim) for dim in context.get_tensor_shape(name))
                if any(dim < 0 for dim in shape):
                    die("unresolved dynamic shape for binding %r: %s" % (name, shape))
                dtype = np_dtype_from_trt(trt, engine.get_tensor_dtype(name))
                nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
                if name not in buffers or buffers[name][1] < nbytes:
                    buffers[name] = (cudart.malloc(nbytes), nbytes)
                context.set_tensor_address(name, buffers[name][0])
            cudart.memcpy_h2d(buffers[input_name][0], feed, stream)
            cudart.sync(stream)
            context.execute_async_v3(int(stream.value))
            cudart.sync(stream)
            for name in output_names:
                shape = tuple(int(dim) for dim in context.get_tensor_shape(name))
                dtype = np_dtype_from_trt(trt, engine.get_tensor_dtype(name))
                host = np.empty(shape, dtype=dtype)
                cudart.memcpy_d2h(host, buffers[name][0], stream)
                cudart.sync(stream)
                accum[name].append(host)
            print("run-trt: batch %d/%d done" % (index + 1, len(batches)))
    finally:
        cudart.release()
    arrays = {}
    name_map = {}
    for name in output_names:
        key = _unique_key(arrays, _sanitize_key(name))
        arrays[key] = _stack_minibatch(accum[name])
        name_map[key] = name
    meta = {
        "tool": "p2_e2e_eval.py",
        "command": "run-trt",
        "created_at": now_iso(),
        "mode": "deployment",
        "engine": {
            "path": str(engine_path.resolve()),
            "sha256": sha256_file(engine_path),
            "size_bytes": engine_path.stat().st_size,
        },
        "tensorrt_version": getattr(trt, "__version__", None),
        "cuda_runtime_dll": cudart.path,
        "npz": str(Path(args.npz).resolve()),
        "bindings": [
            {
                "name": name,
                "mode": "input" if name in input_names else "output",
                "shape": [int(dim) for dim in engine.get_tensor_shape(name)],
                "dtype": str(engine.get_tensor_dtype(name)),
            }
            for name in names
        ],
        "input_name": input_name,
        "output_key_map": name_map,
        "array_shapes": {key: list(np.asarray(value).shape) for key, value in arrays.items()},
        "note": "npz.preprocessed fed as engine input after casting to the binding dtype",
    }
    put_meta(arrays, meta)
    save_npz(args.out, arrays)
    print("run-trt: wrote %s" % Path(args.out).resolve())
    return 0


# ---------------------------------------------------------------------------
# DLL runner
# ---------------------------------------------------------------------------
def cmd_run_dll(args):
    """Run lmr_infer.dll on raw BGR images and dump the deployment outputs."""
    state = open_dll_context(args)
    lib = state["lib"]
    context = state["context"]
    images = list_images(args.images_dir, args.n)
    masks, scores, labels, rcs, debug_tensors = [], [], [], [], []
    sha_list = []
    try:
        for index, image_path in enumerate(images):
            bgr = read_image_bgr(image_path)
            sha_list.append(sha256_file(image_path))
            rc, mask, score, label = call_dll_infer(lib, context, bgr, args.model_w, args.model_h)
            rcs.append(rc)
            masks.append(mask.reshape(int(args.model_h), int(args.model_w)).astype(np.uint8))
            scores.append(score)
            labels.append(label)
            if state["has_debug"]:
                debug_rc, debug_tensor = call_dll_preprocess_debug(lib, context, bgr, args.w, args.h)
                if debug_rc != 0:
                    print("WARNING: lmr_preprocess_debug rc=%d at %s" % (debug_rc, image_path.name))
                debug_tensors.append(debug_tensor)
            print("run-dll: %d/%d rc=%d score=%.6f label=%d" % (index + 1, len(images), rc, score, label))
    finally:
        lib.lmr_destroy(context)
    arrays = {
        "pred_mask": np.stack(masks, axis=0).astype(np.uint8),
        "pred_score": np.asarray(scores, dtype=np.float32),
        "pred_label": np.asarray(labels, dtype=np.int64),
        "rc": np.asarray(rcs, dtype=np.int32),
        "images": as_str_array([str(item.resolve()) for item in images]),
        "image_sha256": as_str_array(sha_list),
    }
    if debug_tensors:
        arrays["preprocessed_dll"] = np.stack(debug_tensors, axis=0).astype(np.float32)
    meta = {
        "tool": "p2_e2e_eval.py",
        "command": "run-dll",
        "created_at": now_iso(),
        "mode": "deployment",
        "dll": {"path": str(state["dll_path"].resolve()), "sha256": sha256_file(state["dll_path"])},
        "engine": {
            "path": str(state["engine_path"].resolve()),
            "sha256": sha256_file(state["engine_path"]),
            "size_bytes": state["engine_path"].stat().st_size,
        },
        "input_dims": {"w": int(args.w), "h": int(args.h)},
        "model_dims": {"w": int(args.model_w), "h": int(args.model_h)},
        "threshold": float(args.threshold),
        "mask_mode": args.mask_mode,
        "has_preprocess_debug": bool(state["has_debug"]),
        "images": [{"path": str(item.resolve()), "sha256": sha} for item, sha in zip(images, sha_list)],
        "rc": rcs,
        "array_shapes": {key: list(np.asarray(value).shape) for key, value in arrays.items()},
    }
    put_meta(arrays, meta)
    save_npz(args.out, arrays)
    print("run-dll: wrote %s (%d images)" % (Path(args.out).resolve(), len(images)))
    return 0


# ---------------------------------------------------------------------------
# compare helpers
# ---------------------------------------------------------------------------
def _load_tolerances(path):
    tolerances = json.loads(json.dumps(DEFAULT_TOLERANCES))
    if path and Path(path).is_file():
        try:
            with open(path, "r", encoding="utf-8-sig") as handle:
                user = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            die("failed to load tolerance file %s: %s" % (path, exc))
        if not isinstance(user, dict):
            die("tolerance file %s must contain a JSON object" % path)
        tolerances = _merge_nested(tolerances, user)
    return tolerances


def _load_key_map(path):
    if not path:
        return {}
    if not Path(path).is_file():
        die("key map file not found: %s" % path)
    with open(path, "r", encoding="utf-8-sig") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        die("key map file must contain a JSON object")
    mapping = payload.get("map", payload)
    if not isinstance(mapping, dict):
        die("key map must be an object or {'map': {...}}")
    return mapping


def _tolerance_for(ref_key, tolerances):
    if ref_key == "anomaly_map":
        merged = dict(tolerances.get("anomaly_map", {}))
        merged.update(tolerances.get("deployment_anomaly_map", {}))
        return merged
    if ref_key in tolerances:
        return tolerances[ref_key]
    if ref_key == "raw_pred_score":
        return tolerances.get("pred_score", tolerances.get("default", {}))
    if ref_key == "raw_anomaly_map":
        return tolerances.get("anomaly_map", tolerances.get("default", {}))
    if ref_key == "anomaly_map":
        return tolerances.get("deployment_anomaly_map", tolerances.get("anomaly_map", tolerances.get("default", {})))
    if ref_key == "pred_score":
        return tolerances.get("pred_score", tolerances.get("default", {}))
    return tolerances.get("default", {})


def _threshold_for(ref_key, tolerance, ref_meta, cand_meta):
    for source in (tolerance if isinstance(tolerance, dict) else {}, tolerances_default()):
        if isinstance(source, dict) and source.get("threshold") is not None:
            return float(source["threshold"])
    candidates = []
    if ref_key == "pred_score":
        candidates = [("ref", "_image_threshold"), ("cand", "_image_threshold")]
    elif ref_key in ("anomaly_map", "raw_anomaly_map"):
        candidates = [("ref", "_pixel_threshold"), ("cand", "_pixel_threshold")]
    for side, key in candidates:
        meta = ref_meta if side == "ref" else cand_meta
        thresholds = meta.get("thresholds")
        if isinstance(thresholds, dict) and thresholds.get(key) is not None:
            try:
                return float(thresholds[key])
            except (TypeError, ValueError):
                continue
    for meta in (ref_meta, cand_meta):
        value = meta.get("threshold")
        if value is not None:
            try:
                return float(value)
            except (TypeError, ValueError):
                continue
    return None


def tolerances_default():
    return {}


def _resolve_candidate(cand_arrays, aliases):
    keys = [key for key in cand_arrays if key not in META_KEYS]
    for alias in aliases:
        if alias in keys:
            return alias
    for alias in aliases:
        for key in keys:
            base = key.split("/")[-1].lstrip("_")
            if base == alias:
                return key
    for alias in aliases:
        for key in keys:
            base = key.split("/")[-1].lstrip("_").lower()
            if base == alias.lower():
                return key
    return None


def _numeric_metrics(ref_array, cand_array, eps=1e-12, chunk=4_000_000):
    ref_flat = np.asarray(ref_array).reshape(-1)
    cand_flat = np.asarray(cand_array).reshape(-1)
    if ref_flat.size != cand_flat.size:
        return None
    nan_ref = nan_cand = inf_ref = inf_cand = 0
    nonfinite_mismatch = 0
    max_abs = 0.0
    sum_abs = 0.0
    max_rel = 0.0
    sum_rel = 0.0
    count = 0
    size = ref_flat.size
    for start in range(0, size, chunk):
        ref_chunk = ref_flat[start : start + chunk].astype(np.float64, copy=False)
        cand_chunk = cand_flat[start : start + chunk].astype(np.float64, copy=False)
        nan_ref += int(np.isnan(ref_chunk).sum())
        nan_cand += int(np.isnan(cand_chunk).sum())
        inf_ref += int(np.isinf(ref_chunk).sum())
        inf_cand += int(np.isinf(cand_chunk).sum())
        finite_ref = np.isfinite(ref_chunk)
        finite_cand = np.isfinite(cand_chunk)
        nonfinite_mismatch += int(np.count_nonzero(finite_ref != finite_cand))
        valid = finite_ref & finite_cand
        if not valid.any():
            continue
        ref_valid = ref_chunk[valid]
        cand_valid = cand_chunk[valid]
        diff = np.abs(ref_valid - cand_valid)
        max_abs = max(max_abs, float(diff.max()))
        sum_abs += float(diff.sum())
        denom = np.maximum(np.abs(ref_valid), eps)
        rel = diff / denom
        max_rel = max(max_rel, float(rel.max()))
        sum_rel += float(rel.sum())
        count += int(diff.size)
    if count:
        mean_abs = sum_abs / count
        mean_rel = sum_rel / count
    else:
        mean_abs = None
        mean_rel = None
    return {
        "count": count,
        "max_abs": max_abs,
        "mean_abs": mean_abs,
        "max_rel": max_rel,
        "mean_rel": mean_rel,
        "nan_ref": nan_ref,
        "nan_cand": nan_cand,
        "inf_ref": inf_ref,
        "inf_cand": inf_cand,
        "nonfinite_mismatch": nonfinite_mismatch,
    }


def _compare_numeric(ref_key, ref_array, cand_key, cand_array, tolerance, ref_meta, cand_meta, eps):
    ref_array = np.asarray(ref_array)
    cand_array = np.asarray(cand_array)
    check = {
        "key": ref_key,
        "cand_key": cand_key,
        "status": "compared",
        "ref_shape": list(ref_array.shape),
        "cand_shape": list(cand_array.shape),
    }
    flat_ref = ref_array.reshape(-1)
    flat_cand = cand_array.reshape(-1)
    if ref_array.shape != cand_array.shape:
        if flat_ref.size == flat_cand.size:
            check["shape_match"] = False
            check["reshaped"] = True
        else:
            check.update({"passed": False, "reason": "shape mismatch"})
            return check
    else:
        check["shape_match"] = True
    metrics = _numeric_metrics(flat_ref, flat_cand, eps=eps)
    if metrics is None:
        check.update({"passed": False, "reason": "element count mismatch"})
        return check
    check.update(metrics)
    max_abs_tol = tolerance.get("max_abs", DEFAULT_TOLERANCES["default"]["max_abs"])
    rel_max_tol = tolerance.get("rel_max")
    check["max_abs_tol"] = max_abs_tol
    check["rel_max_tol"] = rel_max_tol
    reasons = []
    if metrics["max_abs"] is None or metrics["max_abs"] > float(max_abs_tol):
        reasons.append("max_abs %s > %s" % (metrics["max_abs"], max_abs_tol))
    if rel_max_tol is not None and metrics["max_rel"] is not None and metrics["max_rel"] > float(rel_max_tol):
        reasons.append("max_rel %s > %s" % (metrics["max_rel"], rel_max_tol))
    if metrics["nonfinite_mismatch"]:
        reasons.append("%d finite/non-finite mismatches" % metrics["nonfinite_mismatch"])
    if metrics["nan_ref"] != metrics["nan_cand"]:
        reasons.append("nan count %d vs %d" % (metrics["nan_ref"], metrics["nan_cand"]))
    threshold = _threshold_for(ref_key, tolerance, ref_meta, cand_meta)
    if threshold is not None and metrics["count"]:
        ref_bool = flat_ref > threshold
        cand_bool = flat_cand > threshold
        check["threshold"] = threshold
        check["threshold_flips"] = int(np.count_nonzero(ref_bool != cand_bool))
        flip_fraction = check["threshold_flips"] / float(metrics["count"])
        flip_fraction_max = float(tolerance.get("threshold_flip_fraction_max", 0.0))
        check["threshold_flip_fraction"] = flip_fraction
        check["threshold_flip_fraction_max"] = flip_fraction_max
        if flip_fraction > flip_fraction_max:
            reasons.append(
                "%d threshold flips (%.3g > %.3g fraction, > %.6f)"
                % (check["threshold_flips"], flip_fraction, flip_fraction_max, threshold)
            )
    check["passed"] = not reasons
    check["reason"] = "; ".join(reasons) if reasons else "ok"
    return check


def _compare_label(ref_key, ref_array, cand_key, cand_array):
    ref_flat = np.asarray(ref_array).reshape(-1)
    cand_flat = np.asarray(cand_array).reshape(-1)
    check = {
        "key": ref_key,
        "cand_key": cand_key,
        "status": "compared",
        "ref_shape": list(np.asarray(ref_array).shape),
        "cand_shape": list(np.asarray(cand_array).shape),
    }
    if ref_flat.size != cand_flat.size:
        check.update({"passed": False, "reason": "element count mismatch"})
        return check
    flips = int(np.count_nonzero(ref_flat != cand_flat))
    check["label_flips"] = flips
    check["passed"] = flips == 0
    check["reason"] = "ok" if flips == 0 else "%d label flips" % flips
    return check


def _compare_mask(ref_key, ref_array, cand_key, cand_array, tolerance):
    ref_bool = np.asarray(ref_array).reshape(-1).astype(bool)
    cand_bool = np.asarray(cand_array).reshape(-1).astype(bool)
    check = {
        "key": ref_key,
        "cand_key": cand_key,
        "status": "compared",
        "ref_shape": list(np.asarray(ref_array).shape),
        "cand_shape": list(np.asarray(cand_array).shape),
    }
    if ref_bool.size != cand_bool.size:
        check.update({"passed": False, "reason": "element count mismatch"})
        return check
    intersection = int(np.count_nonzero(ref_bool & cand_bool))
    union = int(np.count_nonzero(ref_bool | cand_bool))
    iou = 1.0 if union == 0 else intersection / union
    flips = int(np.count_nonzero(ref_bool != cand_bool))
    iou_min = float(tolerance.get("iou_min", DEFAULT_TOLERANCES["pred_mask"]["iou_min"]))
    check.update({"mask_iou": iou, "mask_flips": flips, "iou_min": iou_min, "intersection": intersection, "union": union})
    passed = iou >= iou_min
    check["passed"] = passed
    check["reason"] = "ok" if passed else "mask IoU %.6f < %.6f (%d flipped pixels)" % (iou, iou_min, flips)
    return check


def _outer_bound_warn(ref_key, check, outer):
    """Return (is_warn, reason) for a check that exceeded the P2 bounds.

    The outer bound comes from the frozen tolerance_v2 proposal and only decides
    whether a P2 failure is downgraded to WARN; it never upgrades a FAIL.
    """
    if not outer:
        return False, "no outer bound configured"
    if check.get("nonfinite_mismatch") or check.get("nan_ref") != check.get("nan_cand"):
        return False, "non-finite mismatch exceeds any outer bound"
    if ref_key in ("pred_score", "raw_pred_score", "anomaly_map", "raw_anomaly_map"):
        limit = float(outer.get("score_abs_diff_max", 0.05))
        value = check.get("max_abs")
        if value is None or float(value) > limit:
            return False, "max_abs %s > outer %s" % (value, limit)
        return True, "max_abs %.6g <= outer %.6g" % (float(value), limit)
    if ref_key == "pred_label":
        limit = int(outer.get("label_flips_max", 0))
        flips = int(check.get("label_flips", 0))
        return (flips <= limit), "%d label flips vs outer %d" % (flips, limit)
    if ref_key == "pred_mask":
        jaccard = 1.0 - float(check.get("mask_iou", 0.0))
        limit = float(outer.get("mask_relative_disagreement_max", 0.15))
        return (jaccard <= limit), "jaccard disagreement %.6g <= outer %.6g" % (jaccard, limit)
    return False, "no outer bound for %s" % ref_key


def cmd_compare(args):
    """Compare two npz dumps and emit a pass/fail JSON report."""
    ref_arrays = load_npz(args.ref)
    cand_arrays = load_npz(args.cand)
    ref_meta = get_meta(ref_arrays)
    cand_meta = get_meta(cand_arrays)
    tolerances = _load_tolerances(args.tol)
    key_map = _load_key_map(args.key_map)
    cand_mode = args.mode or cand_meta.get("mode") or "deployment"
    ref_mode = ref_meta.get("mode")
    checks = []
    failed = []
    warned = []
    diagnostics = []
    skipped = []
    outer_bound = tolerances.get("outer_bound_from_existing_proposals", {})
    for ref_key, aliases in COMPARE_TARGETS:
        mapped = key_map.get(ref_key)
        if mapped:
            if mapped not in ref_arrays:
                checks.append({"key": ref_key, "cand_key": None, "status": "skipped", "reason": "key_map target %r missing in ref" % mapped})
                skipped.append(ref_key)
                continue
            effective_ref_key = mapped
        else:
            effective_ref_key = ref_key
        effective_aliases = aliases
        if cand_mode == "raw" and ref_key in ("pred_score", "anomaly_map") and "raw_" + ref_key in ref_arrays:
            effective_ref_key = "raw_" + ref_key
        elif cand_mode == "deployment" and ref_key == "pred_score" and "pred_score" not in ref_arrays and "raw_pred_score" in ref_arrays:
            effective_ref_key = "raw_pred_score"
        if effective_ref_key not in ref_arrays:
            checks.append(
                {
                    "key": ref_key,
                    "cand_key": None,
                    "status": "skipped",
                    "reason": "missing in ref (ref keys: %s)" % sorted(ref_arrays),
                }
            )
            skipped.append(effective_ref_key)
            continue
        cand_key = _resolve_candidate(cand_arrays, effective_aliases)
        if cand_key is None:
            checks.append(
                {
                    "key": effective_ref_key,
                    "cand_key": None,
                    "status": "skipped",
                    "reason": "missing in cand (cand keys: %s)" % sorted(k for k in cand_arrays if k not in META_KEYS),
                }
            )
            skipped.append(effective_ref_key)
            continue
        ref_array = ref_arrays[effective_ref_key]
        cand_array = cand_arrays[cand_key]
        if effective_ref_key == "pred_label":
            check = _compare_label(effective_ref_key, ref_array, cand_key, cand_array)
        elif effective_ref_key == "pred_mask":
            check = _compare_mask(effective_ref_key, ref_array, cand_key, cand_array, _tolerance_for("pred_mask", tolerances))
        else:
            check = _compare_numeric(
                effective_ref_key,
                ref_array,
                cand_key,
                cand_array,
                _tolerance_for(effective_ref_key, tolerances),
                ref_meta,
                cand_meta,
                eps=args.eps,
            )
        if effective_ref_key == "preprocessed" and cand_mode == "deployment":
            check["status"] = "diagnostic"
            check["passed"] = None
            check["diagnostic"] = True
            diagnostics.append(effective_ref_key)
            checks.append(check)
            print("[DIAG] %-16s cand=%-24s %s" % (effective_ref_key, cand_key, _format_check(check)))
            continue
        if check.get("passed"):
            check["status"] = "pass"
            print(
                "[PASS] %-16s cand=%-24s %s"
                % (effective_ref_key, cand_key, _format_check(check))
            )
        else:
            is_warn, warn_reason = _outer_bound_warn(effective_ref_key, check, outer_bound)
            if is_warn:
                check["status"] = "warn"
                check["outer_bound"] = warn_reason
                warned.append(effective_ref_key)
                print(
                    "[WARN] %-16s cand=%-24s %s (outer: %s)"
                    % (effective_ref_key, cand_key, _format_check(check), warn_reason)
                )
            else:
                check["status"] = "fail"
                failed.append(effective_ref_key)
                print(
                    "[FAIL] %-16s cand=%-24s %s"
                    % (effective_ref_key, cand_key, _format_check(check))
                )
        checks.append(check)
    overall = not failed
    status = "FAIL" if failed else ("WARN" if warned else "PASS")
    payload = {
        "tool": "p2_e2e_eval.py",
        "command": "compare",
        "created_at": now_iso(),
        "pass": overall,
        "status": status,
        "ref": str(Path(args.ref).resolve()),
        "cand": str(Path(args.cand).resolve()),
        "ref_mode": ref_mode,
        "cand_mode": cand_mode,
        "tolerance_source": str(Path(args.tol).resolve()) if args.tol and Path(args.tol).is_file() else "builtin_defaults",
        "tolerances": tolerances,
        "ref_meta": _compact_meta(ref_meta),
        "cand_meta": _compact_meta(cand_meta),
        "checks": checks,
        "summary": {
            "compared": len([item for item in checks if item.get("status") in ("pass", "warn", "fail")]),
            "failed": failed,
            "warned": warned,
            "diagnostics": diagnostics,
            "skipped": skipped,
        },
    }
    write_json(args.out, payload)
    print("compare: %s (json: %s)" % (status, Path(args.out).resolve()))
    return 0 if overall else 1


def _compact_meta(meta):
    keep = ("tool", "command", "mode", "created_at", "thresholds", "device", "pred_label_present", "pred_mask_present")
    return {key: meta.get(key) for key in keep if key in meta}


def _format_check(check):
    if check.get("status") == "skipped":
        return "skipped: %s" % check.get("reason")
    parts = []
    if "max_abs" in check:
        parts.append("max_abs=%s" % check.get("max_abs"))
        parts.append("mean_abs=%s" % check.get("mean_abs"))
        parts.append("tol=%s" % check.get("max_abs_tol"))
    if "mask_iou" in check:
        parts.append("iou=%.6f" % check.get("mask_iou"))
        parts.append("flips=%s" % check.get("mask_flips"))
    if "label_flips" in check:
        parts.append("flips=%s" % check.get("label_flips"))
    if check.get("threshold_flips") is not None:
        parts.append("threshold_flips=%s" % check.get("threshold_flips"))
    parts.append("reason=%s" % check.get("reason"))
    return " ".join(parts)


# ---------------------------------------------------------------------------
# stats / engine-only timing / perf
# ---------------------------------------------------------------------------
def _timing_stats(values):
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return {}
    ordered = np.sort(array)

    def percentile(percent):
        if ordered.size == 1:
            return float(ordered[0])
        index = int(round(percent / 100.0 * (ordered.size - 1)))
        return float(ordered[max(0, min(index, ordered.size - 1))])

    mean = float(array.mean())
    return {
        "count": int(array.size),
        "mean_ms": mean,
        "p50_ms": percentile(50),
        "p95_ms": percentile(95),
        "min_ms": float(array.min()),
        "max_ms": float(array.max()),
        "std_ms": float(array.std(ddof=0)),
        "fps_serial": (1000.0 / mean) if mean > 0 else None,
    }


def _measure_engine_only(engine_path, engine_inputs, warmup, iters, trt_lib):
    """Measure TensorRT engine execution latency (H2D excluded) with CUDA events."""
    configure_native_dirs(trt_lib)
    trt = ensure_tensorrt()
    engine_path = Path(engine_path)
    logger = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(logger)
    with open(engine_path, "rb") as handle:
        engine = runtime.deserialize_cuda_engine(handle.read())
    if engine is None:
        raise RuntimeError("failed to deserialize engine: %s" % engine_path)
    context = engine.create_execution_context()
    names = [engine.get_tensor_name(index) for index in range(engine.num_io_tensors)]
    input_names = [name for name in names if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT]
    output_names = [name for name in names if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT]
    if len(input_names) != 1:
        raise RuntimeError("expected exactly one engine input, got %s" % input_names)
    input_name = input_names[0]
    input_dtype = np_dtype_from_trt(trt, engine.get_tensor_dtype(input_name))
    engine_shape = tuple(int(dim) for dim in engine.get_tensor_shape(input_name))
    uses = []
    input_source = "provided"
    if engine_inputs:
        for item in engine_inputs:
            array = np.ascontiguousarray(np.asarray(item, dtype=input_dtype))
            uses.append(array)
        uses[0] = uses[0]
    else:
        input_source = "random_fallback"
        if any(dim < 0 for dim in engine_shape):
            raise RuntimeError(
                "engine input shape is dynamic (%s) and no preprocessed tensor is available"
                " (lmr_preprocess_debug missing); cannot build fallback input" % (engine_shape,)
            )
        rng = np.random.default_rng(0)
        uses.append(rng.random(engine_shape, dtype=np.float32).astype(input_dtype))
    first_shape = tuple(int(dim) for dim in uses[0].shape)
    try:
        context.set_input_shape(input_name, first_shape)
    except Exception:  # noqa: BLE001
        pass
    resolved_shape = tuple(int(dim) for dim in context.get_tensor_shape(input_name))
    if resolved_shape != first_shape:
        raise RuntimeError(
            "engine input shape %s does not match supplied tensor shape %s; adjust --w/--h"
            % (resolved_shape, first_shape)
        )
    for tensor in uses:
        if tuple(tensor.shape) != resolved_shape:
            raise RuntimeError("inconsistent engine input shapes: %s vs %s" % (tuple(tensor.shape), resolved_shape))
    cudart = Cudart()
    stream = cudart.create_stream()
    times = []
    events_ok = True
    start_event = end_event = None
    try:
        input_bytes = int(np.prod(resolved_shape)) * np.dtype(input_dtype).itemsize
        input_address = cudart.malloc(input_bytes)
        context.set_tensor_address(input_name, input_address)
        for name in output_names:
            shape = tuple(int(dim) for dim in context.get_tensor_shape(name))
            if any(dim < 0 for dim in shape):
                raise RuntimeError("unresolved dynamic output shape for binding %r: %s" % (name, shape))
            dtype = np_dtype_from_trt(trt, engine.get_tensor_dtype(name))
            nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
            context.set_tensor_address(name, cudart.malloc(nbytes))
        try:
            start_event = cudart.event_create()
            end_event = cudart.event_create()
        except RuntimeError:
            events_ok = False
        total = max(1, int(warmup)) + max(1, int(iters))
        for index in range(total):
            tensor = uses[index % len(uses)]
            cudart.memcpy_h2d(input_address, tensor, stream)
            cudart.sync(stream)
            if index < int(warmup):
                context.execute_async_v3(int(stream.value))
                cudart.sync(stream)
                continue
            if events_ok:
                cudart.event_record(start_event, stream)
                context.execute_async_v3(int(stream.value))
                cudart.event_record(end_event, stream)
                cudart.sync(stream)
                times.append(cudart.event_elapsed_ms(start_event, end_event))
            else:
                begin = time.perf_counter()
                context.execute_async_v3(int(stream.value))
                cudart.sync(stream)
                times.append((time.perf_counter() - begin) * 1000.0)
    finally:
        cudart.release()
    stats = _timing_stats(times)
    stats["input_source"] = input_source
    stats["input_shape"] = list(resolved_shape)
    stats["timing"] = "cuda_events" if events_ok else "perf_counter"
    stats["note"] = "H2D copy excluded from the timed region (copied and synchronized before each execution)"
    return stats, engine_path, getattr(trt, "__version__", None)


def cmd_perf(args):
    """Measure DLL end-to-end latency, engine-only latency and GPU memory."""
    state = open_dll_context(args)
    lib = state["lib"]
    context = state["context"]
    images = list_images(args.images_dir, args.n)
    frames = [read_image_bgr(item) for item in images]
    env = collect_env()
    result = {
        "tool": "p2_e2e_eval.py",
        "command": "perf",
        "created_at": now_iso(),
        "engine": {
            "path": str(state["engine_path"].resolve()),
            "sha256": sha256_file(state["engine_path"]),
            "size_bytes": state["engine_path"].stat().st_size,
        },
        "dll": {"path": str(state["dll_path"].resolve()), "sha256": sha256_file(state["dll_path"])},
        "input_dims": {"w": int(args.w), "h": int(args.h)},
        "model_dims": {"w": int(args.model_w), "h": int(args.model_h)},
        "threshold": float(args.threshold),
        "mask_mode": args.mask_mode,
        "images": {
            "directory": str(Path(args.images_dir).resolve()),
            "count": len(images),
            "files": [item.name for item in images],
        },
        "env": env,
        "warmup": int(args.warmup),
        "iters": int(args.iters),
        "e2e": {},
        "engine_only": {"available": False},
        "memory": {},
        "notes": [
            "e2e timing covers only the lmr_infer() call (image decode excluded; frames preloaded)",
            "DLL runs serially (batch size 1)",
        ],
    }
    baseline_memory = gpu_memory_used_mib()
    try:
        for index in range(int(args.warmup)):
            frame = frames[index % len(frames)]
            call_dll_infer(lib, context, frame, args.model_w, args.model_h)
        samples = []
        e2e_times = []
        sample_every = max(1, int(args.iters) // 10)
        for index in range(int(args.iters)):
            frame = frames[index % len(frames)]
            begin = time.perf_counter()
            rc, _mask, _score, _label = call_dll_infer(lib, context, frame, args.model_w, args.model_h)
            e2e_times.append((time.perf_counter() - begin) * 1000.0)
            if rc != 0:
                die("lmr_infer failed with rc=%d at iteration %d" % (rc, index))
            if index % sample_every == 0:
                samples.append(gpu_memory_used_mib())
        e2e_stats = _timing_stats(e2e_times)
        e2e_stats["note"] = "lmr_infer() call only, frames preloaded, serial loop"
        result["e2e"] = e2e_stats
        samples.append(gpu_memory_used_mib())
        valid_samples = [value for value in samples if value is not None]
        if baseline_memory is not None:
            valid_samples.append(baseline_memory)
        if valid_samples:
            result["memory"] = {
                "gpu_memory_baseline_mib": baseline_memory,
                "gpu_memory_samples_mib": samples,
                "gpu_memory_peak_mib": max(valid_samples),
                "gpu_memory_delta_mib": (max(valid_samples) - baseline_memory) if baseline_memory is not None else None,
                "source": "nvidia-smi --query-gpu=memory.used",
            }
    finally:
        lib.lmr_destroy(context)

    if not args.no_engine_only:
        engine_inputs = None
        input_source = "unavailable"
        debug_error = None
        if state["has_debug"]:
            try:
                debug_state = open_dll_context(args)
                debug_lib = debug_state["lib"]
                debug_context = debug_state["context"]
                try:
                    built = []
                    for frame in frames:
                        debug_rc, tensor = call_dll_preprocess_debug(debug_lib, debug_context, frame, args.w, args.h)
                        if debug_rc != 0:
                            raise RuntimeError("lmr_preprocess_debug rc=%d" % debug_rc)
                        built.append(np.ascontiguousarray(tensor[None, ...], dtype=np.float32))
                    engine_inputs = built
                    input_source = "lmr_preprocess_debug"
                finally:
                    debug_lib.lmr_destroy(debug_context)
            except Exception as exc:  # noqa: BLE001
                debug_error = "%s: %s" % (type(exc).__name__, exc)
        try:
            engine_stats, _engine_path, trt_version = _measure_engine_only(
                args.engine, engine_inputs, args.warmup, args.iters, args.trt_lib
            )
            result["engine_only"] = {
                "available": True,
                "input_source": input_source,
                "tensorrt_version": trt_version,
                "note": engine_stats.pop("note", ""),
                **engine_stats,
            }
        except Exception as exc:  # noqa: BLE001
            result["engine_only"] = {
                "available": False,
                "error": "%s: %s" % (type(exc).__name__, exc),
                "input_source": input_source,
            }
            if debug_error:
                result["engine_only"]["debug_error"] = debug_error
        result["engine_only"]["tensorrt_version"] = result["engine_only"].get("tensorrt_version") or tensorrt_version()

    write_json(args.out, result)
    print(
        "perf: e2e p50=%.3f ms p95=%.3f ms fps=%.2f"
        % (
            result["e2e"].get("p50_ms", float("nan")),
            result["e2e"].get("p95_ms", float("nan")),
            result["e2e"].get("fps_serial") or float("nan"),
        )
    )
    if result["engine_only"].get("available"):
        print(
            "perf: engine-only p50=%.3f ms p95=%.3f ms (%s)"
            % (
                result["engine_only"].get("p50_ms", float("nan")),
                result["engine_only"].get("p95_ms", float("nan")),
                result["engine_only"].get("timing"),
            )
        )
    else:
        print("perf: engine-only unavailable: %s" % result["engine_only"].get("error"))
    print("perf: wrote %s" % Path(args.out).resolve())
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _add_common_dll_args(parser):
    parser.add_argument("--engine", required=True, help="serialized TensorRT engine path")
    parser.add_argument("--w", type=int, default=672, help="engine input width (default: 672)")
    parser.add_argument("--h", type=int, default=672, help="engine input height (default: 672)")
    parser.add_argument("--model-w", type=int, default=672, help="model output map width (default: 672)")
    parser.add_argument("--model-h", type=int, default=672, help="model output map height (default: 672)")
    parser.add_argument("--threshold", type=float, default=0.5, help="threshold passed to lmr_create (default: 0.5)")
    parser.add_argument("--mask-mode", type=int, default=None, choices=[0, 1], help="0=pred_mask, 1=thresholded anomaly_map")
    parser.add_argument("--dll", default=None, help="override lmr_infer.dll path (default: build/Release/lmr_infer.dll)")
    parser.add_argument("--trt-lib", default=str(DEFAULT_TRT_LIB), help="TensorRT lib directory added to the DLL search path")


def build_parser():
    parser = argparse.ArgumentParser(
        prog="p2_e2e_eval.py",
        description="Cross-backend consistency and performance harness for LiMR TensorRT deployment.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    dump_pt = subparsers.add_parser(
        "dump-pt",
        help="dump PyTorch preprocessing / raw network / full pipeline outputs",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    dump_pt.add_argument("--checkpoint", required=True, help="LiMR checkpoint (.ckpt) path")
    dump_pt.add_argument("--preprocess-json", required=True, help="benchmark_preprocess.json path")
    dump_pt.add_argument(
        "--calibration-json",
        default=None,
        help="benchmark_calibration.json to apply to the deployment post-processor (required for calibrated pred_label/pred_mask)",
    )
    dump_pt.add_argument("--images-dir", required=True, help="directory with test images")
    dump_pt.add_argument("--out", required=True, help="output npz path")
    dump_pt.add_argument("--n", type=int, default=16, help="number of images (0 = all)")
    dump_pt.add_argument("--device", default="cuda", help="cuda or cpu")
    dump_pt.add_argument("--pt-transform", choices=["export", "train"], default="export", help="which torch transform to use")
    dump_pt.add_argument("--mask-ratio", type=float, default=None, help="override mask_ratio (default: model default)")
    dump_pt.set_defaults(handler=cmd_dump_pt)

    run_ort = subparsers.add_parser(
        "run-ort",
        help="run an ONNX model with onnxruntime on npz.preprocessed",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    run_ort.add_argument("--onnx", required=True, help="ONNX model path")
    run_ort.add_argument("--npz", required=True, help="npz produced by dump-pt")
    run_ort.add_argument("--out", required=True, help="output npz path")
    run_ort.add_argument("--mode", choices=["raw", "deployment"], default="raw", help="semantic tag of the ONNX outputs")
    run_ort.add_argument("--input-array", default="preprocessed", help="npz array fed to the ONNX input")
    run_ort.add_argument("--input-name", default=None, help="ONNX input name override")
    run_ort.add_argument("--provider", default="CPUExecutionProvider", help="onnxruntime provider")
    run_ort.set_defaults(handler=cmd_run_ort)

    run_trt = subparsers.add_parser(
        "run-trt",
        help="run a TensorRT engine on npz.preprocessed",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    run_trt.add_argument("--engine", required=True, help="serialized TensorRT engine path")
    run_trt.add_argument("--npz", required=True, help="npz produced by dump-pt")
    run_trt.add_argument("--out", required=True, help="output npz path")
    run_trt.add_argument("--input-array", default="preprocessed", help="npz array fed to the engine input")
    run_trt.add_argument("--input-name", default=None, help="engine input binding override")
    run_trt.add_argument("--trt-lib", default=str(DEFAULT_TRT_LIB), help="TensorRT lib directory added to the DLL search path")
    run_trt.set_defaults(handler=cmd_run_trt)

    run_dll = subparsers.add_parser(
        "run-dll",
        help="run lmr_infer.dll on raw BGR images",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    run_dll.add_argument("--images-dir", required=True, help="directory with raw RGB images")
    run_dll.add_argument("--out", required=True, help="output npz path")
    run_dll.add_argument("--n", type=int, default=16, help="number of images (0 = all)")
    _add_common_dll_args(run_dll)
    run_dll.set_defaults(handler=cmd_run_dll)

    compare = subparsers.add_parser(
        "compare",
        help="compare two npz dumps and emit a pass/fail json report",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    compare.add_argument("--ref", required=True, help="reference npz")
    compare.add_argument("--cand", required=True, help="candidate npz")
    compare.add_argument("--out", required=True, help="output json report path")
    compare.add_argument("--tol", default=str(DEFAULT_TOLERANCE_PATH), help="tolerance json (builtin defaults if missing)")
    compare.add_argument("--key-map", default=None, help="optional json {'map': {cand_basename: ref_key}}")
    compare.add_argument("--mode", choices=["raw", "deployment"], default=None, help="override cand mode for ref key aliasing")
    compare.add_argument("--eps", type=float, default=1e-12, help="epsilon for relative error denominator")
    compare.set_defaults(handler=cmd_compare)

    perf = subparsers.add_parser(
        "perf",
        help="measure DLL end-to-end / engine-only latency and GPU memory",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    perf.add_argument("--images-dir", required=True, help="directory with raw RGB images")
    perf.add_argument("--out", required=True, help="output json path")
    perf.add_argument("--n", type=int, default=16, help="number of images to preload (0 = all)")
    perf.add_argument("--warmup", type=int, default=20, help="warmup iterations")
    perf.add_argument("--iters", type=int, default=100, help="measured iterations")
    perf.add_argument("--no-engine-only", action="store_true", help="skip the engine-only latency measurement")
    _add_common_dll_args(perf)
    perf.set_defaults(handler=cmd_perf)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 2
    return int(handler(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
