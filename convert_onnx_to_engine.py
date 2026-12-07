"""onnx -> TensorRT .engine 转换脚本（随发布包分发）。

用法：
    # 默认：fp32 计算（TF32 关闭），H/W 从 ONNX 输入静态维度推断
    python convert_onnx_to_engine.py --onnx model.onnx --out model.engine

    # 显式指定输入尺寸（ONNX 为 -1 动态维度时必须传）
    python convert_onnx_to_engine.py --onnx model.onnx --out model.engine --h 672 --w 672

    # FP16 请求 + TF32 + 构建元数据/日志
    python convert_onnx_to_engine.py --onnx model.onnx --out model.engine \
        --precision fp16 --tf32 on --workspace-gb 1 \
        --meta model.meta.json --log model.build.log

    # 兼容旧参数：--fp16 等价于 --precision fp16
    python convert_onnx_to_engine.py --onnx model.onnx --out model.engine --w 224 --h 224 --fp16

要求：机器装有与 lmr_infer.dll 相同版本的 TensorRT（pip install tensorrt）与 NVIDIA 驱动。
生成的 .engine 绑定本机 CUDA/TensorRT 版本，切勿跨不同版本混用。

TRT 11 说明：TRT 11 的 network 恒为 strong-typed，引擎实际数值精度由 ONNX 各张量的 dtype
决定。本脚本的 --precision fp16 只在 Python binding 暴露 BuilderFlag.FP16 且平台支持
fast FP16 时才设置对应 builder flag；TRT 11.1 的 Python binding 已移除该 flag，
脚本会记录 fp16_flag_supported=false 并在 notes 中说明，不会静默假装成功。
"""
from __future__ import annotations

import argparse
import ctypes
import datetime
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback

import tensorrt as trt

SCHEMA_VERSION = 2

# P4 (2026-12-07): provenance sidecar contract version. Must match
# trt::kDeliveryContractVersion in include/engine/TrtEngine.h; the engine cache
# identity also encodes it (".cv<contract_version>").
CONTRACT_VERSION = 2

_DTYPE_NAMES = {
    "FLOAT": "float32",
    "HALF": "float16",
    "BF16": "bfloat16",
    "INT8": "int8",
    "INT32": "int32",
    "INT64": "int64",
    "UINT8": "uint8",
    "UINT32": "uint32",
    "BOOL": "bool",
    "FP8": "fp8",
    "FP4": "fp4",
}

_ONNX_DTYPE_NAMES = {
    1: "float32",
    2: "uint8",
    3: "int8",
    5: "int16",
    6: "int32",
    7: "int64",
    9: "bool",
    10: "float16",
    11: "float64",
    16: "bfloat16",
}


def sha256_file(path: str) -> str:
    """算文件 SHA256（1 MiB 分块，避免大 ONNX/engine 占内存）。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dtype_name(dtype) -> str:
    """TensorRT DataType -> 小写字符串（如 FLOAT -> float32）。"""
    name = getattr(dtype, "name", str(dtype))
    return _DTYPE_NAMES.get(name, str(name).lower())


def _run_nvidia_smi(query: str):
    try:
        out = subprocess.check_output(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
            stderr=subprocess.DEVNULL,
        )
        return [line.strip() for line in out.splitlines() if line.strip()]
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None


def gpu_info() -> dict:
    """读 GPU 名称/驱动/显存；失败返回字段为 None（不阻塞构建）。"""
    info = {"name": None, "driver_version": None, "memory_total_mib": None}
    rows = _run_nvidia_smi("name,driver_version,memory.total")
    if rows:
        parts = [p.strip() for p in rows[0].split(",")]
        if len(parts) >= 3:
            info["name"] = parts[0]
            info["driver_version"] = parts[1]
            try:
                info["memory_total_mib"] = int(float(parts[2]))
            except ValueError:
                pass
    return info


def _cuda_dll_candidates():
    """列出本机可能存在的 cudart DLL 绝对路径。

    Python 3.8+ 的 ctypes.CDLL 按名字加载时不走 PATH 搜索，因此优先用已知目录
    （CUDA_PATH/CUDA_HOME、PATH 中含 cuda 的目录、CUDA Toolkit 默认安装目录）的绝对路径。
    """
    import glob

    dirs = []
    for var in ("CUDA_PATH", "CUDA_HOME", "CUDA_ROOT"):
        value = os.environ.get(var)
        if value:
            dirs.append(os.path.join(value, "bin"))
    for part in os.environ.get("PATH", "").split(os.pathsep):
        if part and "cuda" in part.lower():
            dirs.append(part)
    dirs.extend(glob.glob(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin"))

    candidates = []
    seen = set()
    for d in dirs:
        d = os.path.normpath(d)
        if d.lower() in seen or not os.path.isdir(d):
            continue
        seen.add(d.lower())
        for dll in ("cudart64_13.dll", "cudart64_12.dll", "cudart64_11.dll"):
            full = os.path.join(d, dll)
            if os.path.isfile(full):
                candidates.append(full)
    return candidates


def cuda_runtime_version():
    """通过 ctypes 调 cudaRuntimeGetVersion 取本机 CUDA runtime 版本；失败返回 None。"""
    dlls = _cuda_dll_candidates()
    # 兜底：按名字加载（老 Python / PATH 可见的安装）
    dlls += ["cudart64_13.dll", "cudart64_12.dll", "cudart64_11.dll"]
    for dll in dlls:
        try:
            lib = ctypes.CDLL(dll)
        except OSError:
            continue
        try:
            ver = ctypes.c_int(0)
            if lib.cudaRuntimeGetVersion(ctypes.byref(ver)) == 0 and ver.value > 0:
                return f"{ver.value // 1000}.{(ver.value % 1000) // 10}"
        except Exception:
            continue
    return None


def infer_hw_from_onnx(onnx_path: str):
    """从 ONNX 图输入读静态 H/W（NCHW 的第 2/3 维）。

    返回 (h, w, note)；无法推断（动态维/非 4 维/onnx 不可用）时抛出带说明的 RuntimeError，
    由调用方提示必须显式传 --h/--w。
    """
    try:
        import onnx  # 延迟导入：仅推断尺寸时需要
    except ImportError as exc:  # pragma: no cover - 取决于环境
        raise RuntimeError(
            "无法自动推断 H/W：未安装 onnx，请显式传 --h 与 --w"
        ) from exc

    model = onnx.load(onnx_path, load_external_data=False)
    initializers = {t.name for t in model.graph.initializer}
    inputs = [i for i in model.graph.input if i.name not in initializers]
    if not inputs:
        raise RuntimeError("ONNX 图中没有计算图输入，无法推断 H/W，请显式传 --h 与 --w")
    tensor_type = inputs[0].type.tensor_type
    dims = []
    for d in tensor_type.shape.dim:
        dims.append(d.dim_value if d.HasField("dim_value") else -1)
    if len(dims) != 4:
        raise RuntimeError(
            f"ONNX 输入 rank={len(dims)}（期望 NCHW 4 维），无法推断 H/W，请显式传 --h 与 --w"
        )
    h, w = int(dims[2]), int(dims[3])
    if h <= 0 or w <= 0:
        raise RuntimeError(
            f"ONNX 输入 H/W 含动态维（shape={dims}），无法推断，请显式传 --h 与 --w"
        )
    return h, w, f"从 ONNX 输入静态维度推断：shape={dims}"


class BuildLogger(trt.ILogger):
    """TensorRT logger：--log 时全量写文件，WARNING 及以上同时打印到 stderr。"""

    def __init__(self, log_path: str = None):
        trt.ILogger.__init__(self)
        self._fh = open(log_path, "w", encoding="utf-8") if log_path else None

    def log(self, severity, msg):
        line = f"[{severity}] {msg}\n"
        if self._fh is not None:
            self._fh.write(line)
            self._fh.flush()
        if severity <= trt.ILogger.Severity.WARNING:
            sys.stderr.write(f"[TRT {severity}] {msg}\n")
            sys.stderr.flush()

    def close(self):
        if self._fh is not None:
            self._fh.close()
            self._fh = None


def _destroy(obj):
    """TRT 显式销毁：旧 binding 有 destroy()，TRT 11 仅支持引用释放（best-effort）。"""
    if obj is None:
        return
    try:
        if hasattr(obj, "destroy"):
            obj.destroy()
    except Exception:
        pass


def engine_io(engine, logger, network) -> dict:
    """提取引擎 I/O 名称/shape/dtype；TRT 11 用 num_io_tensors API，失败回退 network 张量。"""
    io_items = []
    source = "engine"
    try:
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            mode = engine.get_tensor_mode(name)
            io_items.append(
                {
                    "name": name,
                    "mode": "input" if mode == trt.TensorIOMode.INPUT else "output",
                    "shape": [int(d) for d in engine.get_tensor_shape(name)],
                    "dtype": dtype_name(engine.get_tensor_dtype(name)),
                }
            )
    except Exception as exc:  # pragma: no cover - 取决于 binding
        logger.log(
            trt.ILogger.Severity.WARNING,
            f"engine I/O 读取失败（回退 network 张量）：{type(exc).__name__}: {exc}",
        )
        source = "network"
        io_items = []
        inputs = [network.get_input(i) for i in range(network.num_inputs)]
        outputs = [network.get_output(i) for i in range(network.num_outputs)]
        for t in inputs:
            io_items.append(
                {
                    "name": t.name,
                    "mode": "input",
                    "shape": [int(d) for d in t.shape],
                    "dtype": dtype_name(t.dtype),
                }
            )
        for t in outputs:
            io_items.append(
                {
                    "name": t.name,
                    "mode": "output",
                    "shape": [int(d) for d in t.shape],
                    "dtype": dtype_name(t.dtype),
                }
            )
    inputs = [item for item in io_items if item["mode"] == "input"]
    outputs = [item for item in io_items if item["mode"] == "output"]
    return {"source": source, "input": inputs[0] if inputs else None,
            "inputs": inputs, "outputs": outputs}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="Convert ONNX to TensorRT engine (TRT11 strong-typed aware, with metadata JSON)"
    )
    ap.add_argument("--onnx", required=True, help="input .onnx path")
    ap.add_argument("--out", required=True, help="output .engine path")
    ap.add_argument("--w", type=int, default=None, help="input width；缺省从 ONNX 静态维度推断")
    ap.add_argument("--h", type=int, default=None, help="input height；缺省从 ONNX 静态维度推断")
    ap.add_argument(
        "--precision", choices=["fp32", "fp16"], default="fp32",
        help="请求的计算精度（fp16 仅在平台/绑定支持 FP16 builder flag 时生效；默认 fp32）",
    )
    ap.add_argument("--tf32", choices=["on", "off"], default="off",
                    help="TF32 开关（默认 off：显式 clear_flag(TF32)）")
    ap.add_argument("--workspace-gb", type=float, default=1.0,
                    help="workspace 上限（GiB，默认 1）")
    ap.add_argument("--meta", default=None,
                    help="engine 元数据 JSON 输出路径（默认 <out>.meta.json）")
    ap.add_argument("--log", default=None, help="TensorRT 构建日志输出路径")
    # 兼容旧调用：--fp16 等价 --precision fp16
    ap.add_argument("--fp16", action="store_true",
                    help="[兼容] 等价于 --precision fp16")
    return ap.parse_args(argv)


def build(args) -> int:
    t_start = time.perf_counter()
    onnx_path = os.path.abspath(args.onnx)
    out_path = os.path.abspath(args.out)
    if not os.path.isfile(onnx_path):
        raise RuntimeError(f"ONNX 文件不存在：{onnx_path}")

    # 不覆盖 H:\trans 下的历史 engine（保护 P0/P1 追溯资产）
    if os.path.exists(out_path) and out_path.lower().startswith("h:\\trans\\"):
        raise RuntimeError(
            f"拒绝覆盖 H:\\trans 下已有 engine（历史资产受保护）：{out_path}"
        )

    precision = "fp16" if (args.fp16 or args.precision == "fp16") else "fp32"
    notes = []

    # 1) 输入尺寸：显式优先；否则从 ONNX 静态维度推断
    if args.h is not None and args.w is not None:
        h, w = int(args.h), int(args.w)
        size_source = "explicit"
    else:
        h_infer, w_infer, note = infer_hw_from_onnx(onnx_path)
        h = int(args.h) if args.h is not None else h_infer
        w = int(args.w) if args.w is not None else w_infer
        size_source = "inferred_onnx"
        notes.append(note)
        if args.h is not None or args.w is not None:
            notes.append("仅显式传了单边尺寸，另一边从 ONNX 静态维度推断补齐")
    if h <= 0 or w <= 0:
        raise RuntimeError(f"非法输入尺寸：h={h} w={w}")
    static_shape = (1, 3, h, w)

    log_path = os.path.abspath(args.log) if args.log else None
    if log_path:
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    logger = BuildLogger(log_path)
    builder = None
    network = None
    parser = None
    config = None
    profile = None
    runtime = None
    engine = None
    try:
        # 2) 解析 ONNX
        builder = trt.Builder(logger)
        network = builder.create_network(0)  # TRT 11: 显式 batch 模式
        parser = trt.OnnxParser(network, logger)
        t_parse = time.perf_counter()
        with open(onnx_path, "rb") as f:
            raw = f.read()
        if not parser.parse(raw):
            errs = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
            raise RuntimeError(f"ONNX 解析失败：\n{errs}")
        parse_seconds = time.perf_counter() - t_parse

        input_tensor = network.get_input(0)
        if input_tensor is None:
            raise RuntimeError("network 没有输入张量")
        input_name = input_tensor.name

        # 3) 静态输入：显式把 network input shape 设为 (1,3,h,w)
        shape_set = False
        shape_set_error = None
        try:
            input_tensor.shape = static_shape
            shape_set = True
        except Exception as exc:  # pragma: no cover - 取决于 binding
            shape_set_error = f"{type(exc).__name__}: {exc}"
            notes.append(f"network input shape 显式设置失败：{shape_set_error}")
        effective_in_shape = [int(d) for d in input_tensor.shape]
        if shape_set and effective_in_shape != list(static_shape):
            notes.append(
                f"input shape 设置后回读为 {effective_in_shape}（期望 {list(static_shape)}）"
            )

        # 4) builder config：workspace / TF32 / FP16
        config = builder.create_builder_config()
        workspace_bytes = int(args.workspace_gb * (1 << 30))
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_bytes)

        tf32_flag_present = hasattr(trt.BuilderFlag, "TF32")
        tf32_effective = None
        if tf32_flag_present:
            if args.tf32 == "on":
                config.set_flag(trt.BuilderFlag.TF32)
            else:
                config.clear_flag(trt.BuilderFlag.TF32)
            tf32_effective = bool(config.get_flag(trt.BuilderFlag.TF32))
        else:
            notes.append("本机 TensorRT binding 无 BuilderFlag.TF32，无法切换 TF32")

        fp16_flag_present = hasattr(trt.BuilderFlag, "FP16")
        platform_query_present = hasattr(builder, "platform_has_fast_fp16")
        platform_fast_fp16 = None
        if platform_query_present:
            try:
                platform_fast_fp16 = bool(builder.platform_has_fast_fp16)
            except Exception:
                platform_fast_fp16 = None
        fp16_requested = precision == "fp16"
        fp16_effective = None
        if fp16_requested:
            if fp16_flag_present and (platform_fast_fp16 is not False):
                try:
                    config.set_flag(trt.BuilderFlag.FP16)
                    fp16_effective = bool(config.get_flag(trt.BuilderFlag.FP16))
                except Exception as exc:  # pragma: no cover - 取决于 binding
                    fp16_effective = False
                    notes.append(f"设置 FP16 flag 失败：{type(exc).__name__}: {exc}")
            else:
                fp16_effective = False
                if not fp16_flag_present:
                    notes.append(
                        "TRT 11.1 binding 无 BuilderFlag.FP16：--precision fp16 不会改变引擎数值精度，"
                        "实际精度由 ONNX dtype 决定（与 reports/README 的 TRT11 说明一致）"
                    )
                elif platform_fast_fp16 is False:
                    notes.append("平台不支持 fast FP16（platform_has_fast_fp16=False），未设置 FP16 flag")
        else:
            fp16_effective = False

        # 5) optimization profile：min = opt = max = 静态输入形状
        #    注：TRT 11 的 IOptimizationProfile.set_shape() 为 void，成功返回 None；
        #    旧版 binding 返回 bool。只有显式 False 才视为失败。
        profile = builder.create_optimization_profile()
        shape_ret = profile.set_shape(input_name, static_shape, static_shape, static_shape)
        if shape_ret is False:
            raise RuntimeError(f"profile.set_shape 失败：input={input_name} shape={static_shape}")
        if shape_ret is None:
            notes.append("profile.set_shape 返回 None（TRT 11 void 返回，视为成功）")
        add_ret = config.add_optimization_profile(profile)
        if add_ret is False or (isinstance(add_ret, int) and add_ret < 0):
            raise RuntimeError(f"add_optimization_profile 失败：{add_ret}")

        # 6) 构建并序列化
        t_build = time.perf_counter()
        serialized = builder.build_serialized_network(network, config)
        build_seconds = time.perf_counter() - t_build
        if serialized is None:
            raise RuntimeError("engine build 失败（build_serialized_network 返回 None，见 --log）")
        blob = bytes(serialized)
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "wb") as f:
            f.write(blob)

        # 7) 反序列化回读 I/O（只检查，不执行推理）
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(blob)
        if engine is None:
            raise RuntimeError("engine 写入后反序列化失败")
        io = engine_io(engine, logger, network)
        if io["input"] is None:
            raise RuntimeError("engine I/O 中没有输入张量")

        # 9) provenance sidecar：命名严格按引擎文件基名去 .engine +
        # .meta.json（x.engine -> x.meta.json），与 TrtEngine::load 的
        # primary 查找命名一致；旧命名（x.engine.meta.json）兼容且运行时报 WARNING。
        if args.meta:
            meta_path = os.path.abspath(args.meta)
        else:
            meta_base, meta_ext = os.path.splitext(out_path)
            if meta_ext.lower() == ".engine":
                meta_path = meta_base + ".meta.json"
            else:
                meta_path = out_path + ".meta.json"
        os.makedirs(os.path.dirname(meta_path) or ".", exist_ok=True)
        gpu = gpu_info()
        meta = {
            "schema_version": SCHEMA_VERSION,
            "contract_version": CONTRACT_VERSION,
            "created_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
            "command_line": " ".join([sys.executable] + sys.argv),
            "script": os.path.abspath(__file__),
            "onnx": {
                "path": onnx_path,
                "sha256": sha256_file(onnx_path),
                "bytes": os.path.getsize(onnx_path),
            },
            "engine": {
                "path": out_path,
                "sha256": sha256_file(out_path),
                "bytes": os.path.getsize(out_path),
            },
            "precision": precision,
            "tf32": args.tf32,
            "flags": {
                "tf32_flag_present": tf32_flag_present,
                "tf32_flag_effective": tf32_effective,
                "fp16_flag_present": fp16_flag_present,
                "fp16_flag_requested": fp16_requested,
                "fp16_flag_effective": fp16_effective,
                "platform_has_fast_fp16": platform_fast_fp16,
            },
            "input_size": {
                "h": h,
                "w": w,
                "static_shape": list(static_shape),
                "source": size_source,
            },
            "input": io["input"],
            "outputs": io["outputs"],
            "io_source": io["source"],
            "tensorrt_version": trt.__version__,
            "cuda_runtime_version": cuda_runtime_version(),
            "driver_version": gpu["driver_version"],
            "gpu_name": gpu["name"],
            "gpu_memory_total_mib": gpu["memory_total_mib"],
            "workspace_gb": args.workspace_gb,
            "workspace_bytes": workspace_bytes,
            "parse_seconds": round(parse_seconds, 3),
            "build_seconds": round(build_seconds, 3),
            "total_seconds": round(time.perf_counter() - t_start, 3),
            "trt_log": log_path,
            "notes": notes,
            "destroy": {
                "builder_destroy_available": hasattr(builder, "destroy"),
                "network_destroy_available": hasattr(network, "destroy"),
            },
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
            f.write("\n")
        print(json.dumps(meta, ensure_ascii=False, indent=2))
        return 0
    finally:
        # 9) 显式销毁（旧 binding）/释放引用（TRT 11）
        for obj in (engine, runtime, profile, config, parser, network, builder):
            _destroy(obj)
        engine = runtime = profile = config = parser = network = builder = None
        gc.collect()
        logger.close()


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        return build(args)
    except Exception as exc:
        sys.stderr.write(f"ERROR: {type(exc).__name__}: {exc}\n")
        if args.log:
            try:
                with open(args.log, "a", encoding="utf-8") as f:
                    f.write("\n[python exception]\n")
                    traceback.print_exc(file=f)
            except OSError:
                pass
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
