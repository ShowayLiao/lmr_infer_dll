#!/usr/bin/env python3
r"""P2 environment check (read-only).

统一检查 P2 运行入口依赖的环境，输出 JSON + Markdown：
    <reports-root>/env_check.json
    <reports-root>/env_check.md

推荐调用方式（由 scripts/e2e/env_check.ps1 完成 PATH/PYTHONPATH 设置）::

    python tools/e2e/env_check.py --expected-head <sha-prefix>

退出码：0 = 无严重不一致；1 = 发现严重不一致（见 issues）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

def _env_path(name: str, fallback: str) -> Path:
    """Resolve a path from an environment variable, then the legacy B-machine default."""
    value = os.environ.get(name)
    return Path(value).expanduser() if value else Path(fallback)

REPO_ROOT = _env_path("LIMR_REPO_ROOT", r"F:\p1_e2e\LiMR-")
DLL_REPO = _env_path("TRT_REPO_ROOT", r"F:\p1_e2e\lmr_infer_dll")
VENV_PYTHON = _env_path("PYTHON_VENV", r"H:\LiMR-\.venv\Scripts\python.exe")
SYS_PYTHON = _env_path("PYTHON_SYSTEM", r"C:\Python312\python.exe")
TRT_ROOT = _env_path("TRT_DIR", r"C:\deps\TensorRT-11.1.0.106")
TRT_BIN = TRT_ROOT / "bin"
TRT_LIB = TRT_ROOT / "lib"
TRT_PY = _env_path("TRT_PY_DIR", str(DLL_REPO / "run_1120" / "_trtpy"))
VS_CMAKE = _env_path(
    "VS_CMAKE",
    r"C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE"
    r"\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe",
)
VSWHERE = _env_path(
    "LMR_VSWHERE",
    r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe",
)
DATASETS_ROOT = _env_path("DATASETS_ROOT", r"H:\LiMR-\datasets")
DATASET_ROOT = DATASETS_ROOT / "mvtec"
BOTTLE = DATASET_ROOT / "bottle"
EXPECTED_BOTTLE_FILES = 357
DLL_PATH = DLL_REPO / "build" / "Release" / "lmr_infer.dll"
DEFAULT_OUT = _env_path("REPORTS_ROOT", r"F:\p1_e2e\reports")
DEFAULT_EXPECTED_HEAD = os.environ.get("P2_EXPECTED_HEAD") or "a50bac03"

TRT_REQUIRED_DLLS = [
    "nvinfer_11.dll",
    "nvinfer_plugin_11.dll",
    "nvonnxparser_11.dll",
    "nvinfer_builder_resource_sm86_11.dll",
]
HARDCODED_PATTERNS = ["I:\\exp", "H:\\LiMR-", "H:\\datasets", "C:\\deps", "D:\\exe"]
SCAN_SKIP_DIRS = {
    ".git", ".venv", ".venv2", ".venv_broken", "__pycache__", "datasets",
    "output", "output_limr", "output_inpformer", "output_patchcore",
    "output_efficient_ad", "out", "wandb", "results", "audit", "build",
    "node_modules", ".pytest_cache", ".mypy_cache", ".ruff_cache",
}
SCAN_EXTS = {
    ".py", ".bat", ".ps1", ".sh", ".md", ".json", ".yaml", ".yml", ".toml",
    ".cfg", ".txt", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".c", ".cmake",
    ".in", ".bat", ".cmd", ".sql", ".csv",
}

TZ = timezone(timedelta(hours=8))


def _now() -> str:
    return datetime.now(TZ).strftime("%Y-%m-%dT%H:%M:%S%z")


def _run(cmd, *, env=None, cwd=None, timeout=300):
    """Run a command, return (returncode, stdout, stderr)."""
    try:
        proc = subprocess.run(
            [str(part) for part in cmd],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            cwd=str(cwd) if cwd else None,
            env=env,
        )
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except FileNotFoundError as exc:
        return 127, "", f"not found: {exc}"
    except subprocess.TimeoutExpired:
        return 124, "", f"timeout after {timeout}s"
    except OSError as exc:
        return 126, "", f"os error: {exc}"


def _tail(text: str, limit: int = 1800) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else "..." + text[-limit:]


def _python_json(exe: Path, code: str, *, extra_env=None, timeout=300):
    """Run python -c code expected to print one JSON object; return (data, raw, err)."""
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    if extra_env:
        env.update(extra_env)
    rc, out, err = _run([exe, "-c", code], env=env, timeout=timeout)
    data = None
    for line in reversed(out.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                data = json.loads(line)
                break
            except json.JSONDecodeError:
                continue
    if data is None:
        data = {"_returncode": rc, "_stdout": _tail(out, 400), "_stderr": _tail(err, 1200)}
    return data, out, err


# --------------------------------------------------------------------------- checks


def check_interpreters(issues, warnings):
    info = {}
    for label, exe in (("venv", VENV_PYTHON), ("system", SYS_PYTHON)):
        entry = {"path": str(exe), "exists": exe.is_file()}
        if exe.is_file():
            rc, out, err = _run([exe, "--version"])
            entry["version"] = out or _tail(err, 200)
            entry["version_ok"] = rc == 0
        else:
            entry["version"] = None
            entry["version_ok"] = False
            issues.append(f"{label} python 不存在: {exe}")
        info[label] = entry
    return info


def check_venv_stack(issues, warnings):
    entry = {"expected_repo_src": str((REPO_ROOT / "src").resolve())}
    if not VENV_PYTHON.is_file():
        issues.append("venv python 缺失，跳过 torch/anomalib 检查")
        return entry
    code = r"""
import json, sys
import torch, torchvision
import anomalib
print(json.dumps({
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "torch_cuda": torch.version.cuda,
    "cudnn": torch.backends.cudnn.version(),
    "cuda_available": bool(torch.cuda.is_available()),
    "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
    "torchvision": torchvision.__version__,
    "anomalib_file": str(anomalib.__file__),
    "anomalib_version": getattr(anomalib, "__version__", None),
}, ensure_ascii=False))
"""
    py_path = [str(REPO_ROOT / "src"), str(REPO_ROOT)]
    data, out, err = _python_json(
        VENV_PYTHON, code, extra_env={"PYTHONPATH": os.pathsep.join(py_path)}
    )
    entry.update(data)
    if "_returncode" in data:
        issues.append("venv 内 import torch/anomalib 失败: " + _tail(data["_stderr"], 600))
        return entry
    anomalib_file = Path(data.get("anomalib_file") or "")
    expected_src = (REPO_ROOT / "src").resolve()
    entry["anomalib_from_p2_worktree"] = expected_src == anomalib_file.parent.parent
    if not entry["anomalib_from_p2_worktree"]:
        issues.append(
            "anomalib 导入路径不是 P2 worktree: "
            f"{anomalib_file} (期望 {expected_src}\\anomalib\\__init__.py)"
        )
    if not data.get("cuda_available"):
        issues.append("venv torch.cuda.is_available() 为 False（GPU 不可用）")
    if not str(data.get("python", "")).startswith("3.12"):
        warnings.append(f"venv python 版本非 3.12: {data.get('python')}")
    if not str(data.get("torch", "")).startswith("2.8"):
        warnings.append(f"torch 版本非 2.8.x: {data.get('torch')}")
    return entry


def check_system_stack(issues, warnings):
    entry = {}
    if not SYS_PYTHON.is_file():
        issues.append("系统 python 缺失，跳过 ORT/onnx 检查")
        return entry
    code = r"""
import json, sys
import numpy
import onnx
import onnxruntime as ort
print(json.dumps({
    "python": sys.version.split()[0],
    "onnxruntime": ort.__version__,
    "providers": list(ort.get_available_providers()),
    "onnx": onnx.__version__,
    "numpy": numpy.__version__,
    "onnxruntime_file": str(ort.__file__),
}, ensure_ascii=False))
"""
    data, out, err = _python_json(SYS_PYTHON, code)
    entry.update(data)
    if "_returncode" in data:
        issues.append("系统 python import onnxruntime/onnx/numpy 失败: " + _tail(data["_stderr"], 600))
        return entry
    if "CPUExecutionProvider" not in (data.get("providers") or []):
        issues.append("系统 python ORT 缺少 CPUExecutionProvider")
    return entry


def check_trt_binding(issues, warnings):
    entry = {"trt_root": str(TRT_ROOT), "trt_bin": str(TRT_BIN), "trt_lib": str(TRT_LIB)}
    entry["dlls"] = {name: str(TRT_BIN / name) for name in TRT_REQUIRED_DLLS}
    entry["dlls_present"] = {name: (TRT_BIN / name).is_file() for name in TRT_REQUIRED_DLLS}
    missing = [name for name, ok in entry["dlls_present"].items() if not ok]
    if missing:
        issues.append(f"TensorRT DLL 缺失: {', '.join(missing)} (目录 {TRT_BIN})")
    entry["lib_dll_count"] = (
        len(list(TRT_LIB.glob("*.dll"))) if TRT_LIB.is_dir() else 0
    )
    entry["trt_py_binding_dir"] = str(TRT_PY)
    entry["trt_py_binding_exists"] = (TRT_PY / "tensorrt").is_dir()
    if not entry["trt_py_binding_exists"]:
        issues.append(f"TensorRT python 绑定目录缺失: {TRT_PY}")
        return entry
    code = r"""
import json
try:
    import tensorrt
    print(json.dumps({"ok": True, "version": tensorrt.__version__,
                      "file": tensorrt.__file__}, ensure_ascii=False))
except Exception as exc:
    print(json.dumps({"ok": False, "error": type(exc).__name__ + ": " + str(exc)},
                     ensure_ascii=False))
"""
    env = os.environ.copy()
    env["PATH"] = f"{TRT_BIN};{TRT_LIB};" + env.get("PATH", "")
    env["PYTHONPATH"] = str(TRT_PY)
    env["PYTHONIOENCODING"] = "utf-8"
    data, out, err = _python_json(SYS_PYTHON, code, extra_env={
        "PATH": env["PATH"], "PYTHONPATH": env["PYTHONPATH"],
    })
    entry.update(data)
    if not data.get("ok"):
        issues.append(
            "TensorRT python 绑定 import 失败（需要 PATH 含 "
            f"{TRT_BIN}）: {_tail(str(data.get('error') or err), 800)}"
        )
    elif not str(data.get("version", "")).startswith("11.1"):
        warnings.append(f"TensorRT python 版本非 11.1.x: {data.get('version')}")
    return entry


def check_gpu(issues, warnings):
    entry = {}
    rc, out, err = _run([
        "nvidia-smi",
        "--query-gpu=name,memory.total,memory.used,driver_version,utilization.gpu,temperature.gpu",
        "--format=csv,noheader",
    ], timeout=60)
    entry["nvidia_smi_rc"] = rc
    entry["nvidia_smi"] = out.splitlines() if out else []
    entry["nvidia_smi_error"] = _tail(err, 400) if rc != 0 else None
    if rc != 0:
        issues.append("nvidia-smi 调用失败: " + _tail(err, 400))
    else:
        entry["gpu_count"] = len([line for line in out.splitlines() if line.strip()])
        if entry["gpu_count"] < 1:
            issues.append("nvidia-smi 未返回 GPU")
    nvcc = Path(os.environ.get("CUDA_PATH", r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4")) / "bin" / "nvcc.exe"
    entry["nvcc_path"] = str(nvcc)
    if nvcc.is_file():
        rc, out, err = _run([nvcc, "--version"], timeout=60)
        entry["nvcc"] = [line for line in out.splitlines() if "release" in line or "Build" in line][-2:]
        entry["nvcc_rc"] = rc
    else:
        entry["nvcc"] = None
        warnings.append(f"nvcc 未找到: {nvcc}")
    entry["CUDA_PATH"] = os.environ.get("CUDA_PATH")
    return entry


def check_toolchain(issues, warnings):
    entry = {}
    cmake_path = shutil.which("cmake")
    entry["cmake_on_path"] = cmake_path
    if cmake_path:
        rc, out, err = _run([cmake_path, "--version"], timeout=60)
        entry["cmake_on_path_version"] = out.splitlines()[0] if out else None
        if entry["cmake_on_path_version"] and entry["cmake_on_path_version"].split()[-1] < "3.21":
            warnings.append(
                f"PATH cmake 版本过低（{entry['cmake_on_path_version']}，不支持 VS17 generator），构建脚本会使用 VS 内置 cmake"
            )
    if VS_CMAKE.is_file():
        rc, out, err = _run([VS_CMAKE, "--version"], timeout=60)
        entry["vs_cmake_version"] = out.splitlines()[0] if out else None
        entry["vs_cmake_path"] = str(VS_CMAKE)
    else:
        entry["vs_cmake_version"] = None
        issues.append(f"VS 内置 cmake 缺失: {VS_CMAKE}")
    if VSWHERE.is_file():
        rc, out, err = _run([VSWHERE, "-latest", "-products", "*", "-property", "installationVersion"], timeout=60)
        entry["vs_installation_version"] = out or None
    else:
        entry["vs_installation_version"] = None
        warnings.append("vswhere 未找到，无法确认 VS 版本")
    rc, out, err = _run(["git", "--version"], timeout=60)
    entry["git_version"] = out or None
    return entry


def _worktree_status(repo):
    rc, out, err = _run(["git", "-C", str(repo), "status", "--porcelain"], timeout=120)
    if rc != 0:
        return ["git status 失败: " + _tail(err, 300)]
    return [line for line in out.splitlines() if line.strip()]


def check_worktrees(issues, warnings, expected_head):
    result = {}
    specs = [
        ("LiMR-", REPO_ROOT, expected_head, ("tools/p2_runtime.py",)),
        ("lmr_infer_dll", DLL_REPO, None, ()),
    ]
    for label, repo, head_expect, expected_untracked in specs:
        entry = {"path": str(repo), "exists": repo.is_dir()}
        if not repo.is_dir():
            issues.append(f"worktree 不存在: {repo}")
            result[label] = entry
            continue
        rc, out, _ = _run(["git", "-C", str(repo), "rev-parse", "HEAD"], timeout=120)
        entry["head"] = out or None
        if rc != 0:
            issues.append(f"{label} 不是 git 仓库或 HEAD 读取失败")
        rc, out, _ = _run(["git", "-C", str(repo), "rev-parse", "--abbrev-ref", "HEAD"], timeout=60)
        entry["branch"] = out or None
        status = _worktree_status(repo)
        entry["status"] = status
        tracked = [line for line in status if not line.startswith("??")]
        untracked = [line[3:] for line in status if line.startswith("??")]
        expected = [u for u in untracked if u in expected_untracked]
        unexpected_untracked = [u for u in untracked if u not in expected_untracked]
        entry["expected_untracked"] = expected
        entry["unexpected_untracked"] = unexpected_untracked
        if tracked:
            warnings.append(f"{label} worktree 有已跟踪文件修改: {tracked[:5]}")
        if unexpected_untracked:
            warnings.append(f"{label} worktree 有非预期未跟踪文件: {unexpected_untracked[:5]}")
        if head_expect:
            entry["expected_head"] = head_expect
            entry["head_matches"] = bool(entry["head"]) and entry["head"].startswith(head_expect)
            if not entry["head_matches"]:
                issues.append(f"{label} HEAD 不匹配: {entry['head']} 不以期望 {head_expect} 开头")
        result[label] = entry
    return result


def check_dataset(issues, warnings):
    entry = {"path": str(BOTTLE)}
    if not BOTTLE.is_dir():
        issues.append(f"bottle 数据集缺失: {BOTTLE}")
        return entry
    files = 0
    total = 0
    for dirpath, dirnames, filenames in os.walk(BOTTLE):
        for name in filenames:
            full = os.path.join(dirpath, name)
            files += 1
            try:
                total += os.path.getsize(full)
            except OSError:
                pass
    entry.update({"files": files, "size_mb": round(total / (1024 * 1024), 1),
                  "expected_files": EXPECTED_BOTTLE_FILES})
    if files != EXPECTED_BOTTLE_FILES:
        warnings.append(f"bottle 文件数 {files} != 历史实测 {EXPECTED_BOTTLE_FILES}")
    return entry


def check_disk(issues, warnings):
    entry = {}
    for drive in ["C", "D", "E", "F", "H"]:
        root = drive + ":\\"
        if not os.path.isdir(root):
            continue
        try:
            usage = shutil.disk_usage(root)
        except OSError as exc:
            entry[drive] = {"error": str(exc)}
            continue
        entry[drive] = {
            "total_gb": round(usage.total / 1024**3, 1),
            "free_gb": round(usage.free / 1024**3, 1),
        }
        if drive == "F" and usage.free < 100 * 1024**3:
            warnings.append(f"F: 剩余空间偏低: {entry[drive]['free_gb']} GB")
        if drive == "H" and usage.free < 50 * 1024**3:
            warnings.append(f"H: 剩余空间偏低: {entry[drive]['free_gb']} GB")
    return entry


def check_dll(issues, warnings):
    entry = {"expected_path": str(DLL_PATH), "exists": DLL_PATH.is_file()}
    if not DLL_PATH.is_file():
        warnings.append(f"尚未构建 DLL（预期，P2 构建后生成）: {DLL_PATH}")
        return entry
    stat = DLL_PATH.stat()
    entry["size_mb"] = round(stat.st_size / (1024 * 1024), 2)
    entry["mtime"] = datetime.fromtimestamp(stat.st_mtime, TZ).strftime("%Y-%m-%d %H:%M:%S")
    digest = hashlib.sha256()
    with open(DLL_PATH, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    entry["sha256"] = digest.hexdigest()
    return entry


def check_hardcoded(issues, warnings):
    result = {}
    for pattern in HARDCODED_PATTERNS:
        files = 0
        occurrences = 0
        samples = []
        for root in (REPO_ROOT, DLL_REPO):
            if not root.is_dir():
                continue
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = [d for d in dirnames if d not in SCAN_SKIP_DIRS]
                for name in filenames:
                    path = Path(dirpath) / name
                    if path.suffix.lower() not in SCAN_EXTS and name not in ("CMakeLists.txt", "Dockerfile"):
                        continue
                    try:
                        if path.stat().st_size > 5 * 1024 * 1024:
                            continue
                        text = path.read_text(encoding="utf-8", errors="ignore")
                    except OSError:
                        continue
                    count = text.count(pattern)
                    if count:
                        files += 1
                        occurrences += count
                        if len(samples) < 5:
                            try:
                                samples.append(str(path.relative_to(root)))
                            except ValueError:
                                samples.append(str(path))
        result[pattern] = {"files": files, "occurrences": occurrences, "samples": samples}
        if pattern == "I:\\exp" and occurrences:
            warnings.append(f"代码库仍含 {occurrences} 处 I:\\exp 引用（{files} 个文件），P2 入口不得依赖 scripts/*.bat")
    return result


def check_p2_runtime(issues, warnings):
    runtime = REPO_ROOT / "tools" / "p2_runtime.py"
    entry = {"path": str(runtime), "exists": runtime.is_file()}
    if not runtime.is_file():
        warnings.append("tools/p2_runtime.py 不存在：run_venv.ps1 将使用内置 import 校验")
    return entry


def check_env_vars(issues, warnings):
    keys = ["VIRTUAL_ENV", "CONDA_PREFIX", "PYTHONPATH", "CUDA_PATH", "PATH",
            "P2_REPO_ROOT", "P2_VENV_PYTHON", "P2_EXPECTED_HEAD", "P2_ALLOW_DIRTY", "P2_SYS_PYTHON"]
    entry = {}
    for key in keys:
        value = os.environ.get(key)
        if key == "PATH" and value:
            value = os.pathsep.join(
                part for part in value.split(os.pathsep)
                if any(token in part.lower() for token in ("tensorrt", "cuda", "p1_e2e", "limr", "python"))
            )
        entry[key] = value
    return entry


# --------------------------------------------------------------------------- report


def build_markdown(report: dict) -> str:
    checks = report["checks"]
    lines = []
    lines.append("# P2 环境检查报告")
    lines.append("")
    lines.append(f"- 生成时间：{report['generated_at']}")
    lines.append(f"- 主机：{report['host']}；执行账户：{report['operator']}")
    lines.append(f"- 总体状态：{'OK' if report['ok'] else 'FAILED'}（issues={len(report['issues'])}，warnings={len(report['warnings'])}）")
    lines.append("")
    if report["issues"]:
        lines.append("## 严重问题（issues，导致 exit 1）")
        lines.append("")
        for item in report["issues"]:
            lines.append(f"- {item}")
        lines.append("")
    if report["warnings"]:
        lines.append("## 警告（warnings）")
        lines.append("")
        for item in report["warnings"]:
            lines.append(f"- {item}")
        lines.append("")

    interp = checks.get("interpreters", {})
    lines.append("## 解释器")
    lines.append("")
    lines.append("| 项 | 路径 | 存在 | 版本 |")
    lines.append("| --- | --- | --- | --- |")
    for label in ("venv", "system"):
        item = interp.get(label, {})
        lines.append(f"| {label} | `{item.get('path')}` | {item.get('exists')} | {item.get('version') or ''} |")
    lines.append("")

    venv = checks.get("venv_stack", {})
    lines.append("## venv 训练环境（仓库实际使用）")
    lines.append("")
    lines.append("| 项 | 值 |")
    lines.append("| --- | --- |")
    for key in ("python", "torch", "torch_cuda", "cudnn", "cuda_available", "device",
                "capability", "torchvision", "anomalib_version", "anomalib_file",
                "anomalib_from_p2_worktree"):
        lines.append(f"| {key} | {venv.get(key)} |")
    lines.append("")

    sys_stack = checks.get("system_stack", {})
    lines.append("## 系统 python（ONNX/ORT 校验用）")
    lines.append("")
    lines.append("| 项 | 值 |")
    lines.append("| --- | --- |")
    for key in ("python", "onnxruntime", "onnx", "numpy", "providers", "onnxruntime_file"):
        lines.append(f"| {key} | {sys_stack.get(key)} |")
    lines.append("")

    trt = checks.get("trt_binding", {})
    lines.append("## TensorRT python 绑定")
    lines.append("")
    lines.append("| 项 | 值 |")
    lines.append("| --- | --- |")
    for key in ("ok", "version", "file", "error", "trt_py_binding_dir",
                "trt_py_binding_exists", "lib_dll_count"):
        if key in trt:
            lines.append(f"| {key} | {trt.get(key)} |")
    lines.append("")
    lines.append("| 必需 DLL | 存在 |")
    lines.append("| --- | --- |")
    for name, ok in (trt.get("dlls_present") or {}).items():
        lines.append(f"| {name} | {ok} |")
    lines.append("")

    gpu = checks.get("gpu", {})
    lines.append("## GPU / CUDA")
    lines.append("")
    lines.append("| 项 | 值 |")
    lines.append("| --- | --- |")
    lines.append(f"| nvidia-smi | {gpu.get('nvidia_smi')} |")
    lines.append(f"| GPU 数量 | {gpu.get('gpu_count')} |")
    lines.append(f"| nvcc | {gpu.get('nvcc')} |")
    lines.append(f"| CUDA_PATH | {gpu.get('CUDA_PATH')} |")
    lines.append("")

    tool = checks.get("toolchain", {})
    lines.append("## 构建工具链")
    lines.append("")
    lines.append("| 项 | 值 |")
    lines.append("| --- | --- |")
    for key in ("cmake_on_path", "cmake_on_path_version", "vs_cmake_path",
                "vs_cmake_version", "vs_installation_version", "git_version"):
        lines.append(f"| {key} | {tool.get(key)} |")
    lines.append("")

    lines.append("## Git worktree")
    lines.append("")
    for label, item in (checks.get("worktrees") or {}).items():
        lines.append(f"### {label}")
        lines.append("")
        lines.append(f"- path: `{item.get('path')}`")
        lines.append(f"- branch: `{item.get('branch')}`；HEAD: `{item.get('head')}`")
        if "expected_head" in item:
            lines.append(f"- expected HEAD: `{item.get('expected_head')}`；matches: {item.get('head_matches')}")
        lines.append(f"- status: {item.get('status')}")
        lines.append("")

    disk = checks.get("disk", {})
    lines.append("## 磁盘余量")
    lines.append("")
    lines.append("| 盘 | 总容量 GB | 剩余 GB |")
    lines.append("| --- | --- | --- |")
    for drive, item in disk.items():
        lines.append(f"| {drive}: | {item.get('total_gb')} | {item.get('free_gb')} |")
    lines.append("")

    bottle = checks.get("dataset_bottle", {})
    lines.append("## 数据集（mvtec/bottle）")
    lines.append("")
    lines.append(f"- 路径：`{bottle.get('path')}`")
    lines.append(f"- 文件数：{bottle.get('files')}（历史实测 {bottle.get('expected_files')}）；大小：{bottle.get('size_mb')} MB")
    lines.append("")

    dll = checks.get("dll", {})
    lines.append("## 部署 DLL")
    lines.append("")
    lines.append(f"- 期望路径：`{dll.get('expected_path')}`")
    lines.append(f"- 存在：{dll.get('exists')}；大小：{dll.get('size_mb')} MB；mtime：{dll.get('mtime')}")
    lines.append(f"- sha256：`{dll.get('sha256')}`")
    lines.append("")

    hard = checks.get("hardcoded", {})
    lines.append("## 硬编码路径统计")
    lines.append("")
    lines.append("| 模式 | 文件数 | 出现次数 | 示例 |")
    lines.append("| --- | --- | --- | --- |")
    for pattern, item in hard.items():
        lines.append(f"| `{pattern}` | {item.get('files')} | {item.get('occurrences')} | {item.get('samples')} |")
    lines.append("")

    envs = checks.get("env_vars", {})
    lines.append("## 环境变量快照")
    lines.append("")
    lines.append("| 变量 | 值 |")
    lines.append("| --- | --- |")
    for key, value in envs.items():
        shown = value if value is None or len(str(value)) < 300 else str(value)[:300] + "..."
        lines.append(f"| {key} | {shown} |")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append(f"由 `{Path(__file__).as_posix()}` 生成（只读检查）。")
    lines.append("")
    return "\n".join(lines)


def main(argv=None):
    global REPO_ROOT, DLL_REPO, VENV_PYTHON, SYS_PYTHON, TRT_ROOT, TRT_BIN, TRT_LIB
    global TRT_PY, VS_CMAKE, VSWHERE, DATASET_ROOT, BOTTLE, DLL_PATH
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    parser = argparse.ArgumentParser(description="P2 environment check")
    parser.add_argument("--expected-head", default=os.environ.get("P2_EXPECTED_HEAD") or DEFAULT_EXPECTED_HEAD)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--md-out", type=Path, default=None)
    parser.add_argument("--algo-repo", type=Path, default=REPO_ROOT)
    parser.add_argument("--trt-repo", type=Path, default=DLL_REPO)
    parser.add_argument("--venv-python", type=Path, default=VENV_PYTHON)
    parser.add_argument("--sys-python", type=Path, default=SYS_PYTHON)
    parser.add_argument("--trt-root", type=Path, default=TRT_ROOT)
    parser.add_argument("--trt-py-dir", type=Path, default=TRT_PY)
    parser.add_argument("--dataset-root", type=Path, default=DATASET_ROOT, help="MVTec AD root (contains bottle/)")
    parser.add_argument("--vs-cmake", type=Path, default=VS_CMAKE)
    parser.add_argument("--vswhere", type=Path, default=VSWHERE)
    args = parser.parse_args(argv)

    REPO_ROOT = args.algo_repo.resolve()
    DLL_REPO = args.trt_repo.resolve()
    VENV_PYTHON = args.venv_python.resolve()
    SYS_PYTHON = args.sys_python.resolve()
    TRT_ROOT = args.trt_root.resolve()
    TRT_BIN = TRT_ROOT / "bin"
    TRT_LIB = TRT_ROOT / "lib"
    TRT_PY = args.trt_py_dir.resolve()
    DATASET_ROOT = args.dataset_root.resolve()
    BOTTLE = DATASET_ROOT / "bottle"
    DLL_PATH = DLL_REPO / "build" / "Release" / "lmr_infer.dll"
    VS_CMAKE = args.vs_cmake
    VSWHERE = args.vswhere

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    json_out = args.json_out or (out_dir / "env_check.json")
    md_out = args.md_out or (out_dir / "env_check.md")

    issues = []
    warnings = []
    checks = {
        "interpreters": check_interpreters(issues, warnings),
        "venv_stack": check_venv_stack(issues, warnings),
        "system_stack": check_system_stack(issues, warnings),
        "trt_binding": check_trt_binding(issues, warnings),
        "gpu": check_gpu(issues, warnings),
        "toolchain": check_toolchain(issues, warnings),
        "worktrees": check_worktrees(issues, warnings, args.expected_head),
        "dataset_bottle": check_dataset(issues, warnings),
        "disk": check_disk(issues, warnings),
        "dll": check_dll(issues, warnings),
        "hardcoded": check_hardcoded(issues, warnings),
        "p2_runtime": check_p2_runtime(issues, warnings),
        "env_vars": check_env_vars(issues, warnings),
    }

    report = {
        "generated_at": _now(),
        "host": socket.gethostname(),
        "operator": os.environ.get("USERNAME") or os.environ.get("USER"),
        "expected_head": args.expected_head,
        "ok": not issues,
        "issues": issues,
        "warnings": warnings,
        "checks": checks,
    }

    json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_out.write_text(build_markdown(report), encoding="utf-8")

    print(f"[env_check] json: {json_out}")
    print(f"[env_check] md  : {md_out}")
    print(f"[env_check] status: {'OK' if report['ok'] else 'FAILED'}")
    for item in issues:
        print(f"[env_check][ISSUE] {item}")
    for item in warnings:
        print(f"[env_check][WARN ] {item}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())