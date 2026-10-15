#!/usr/bin/env python3
"""run_precision_experiment.py - 跑完精度对照实验：速度、显存、数值一致性。

统一条件（与 Aux Streams 实验一致，且本次**只变精度**这一个变量）：
  batch=1、同一份输入、同一 GPU、相同输入尺寸、相同 Optimization Profile、
  相同 Aux Streams 策略（全部 maxAuxStreams=-1，即 TRT 默认启发式）、
  CUDA Graph 关闭、同一测量工具、同样 100 次热身 + 300×3 次计时。

用法：
    python run_prec/run_precision_experiment.py --size 672
"""
import argparse
import csv
import os
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BENCH = os.path.join(ROOT, "build", "Release", "limr_aux_bench.exe")
REPORT = os.path.join(ROOT, "reports", "trt_precision_profiling")
ENGINES = os.path.join(REPORT, "engines")
OUT = os.path.join(REPORT, "out")
TENSORS = os.path.join(REPORT, "tensors")
IN_DIR = os.path.join(ROOT, "run_aux", "in")

TRT_BIN = r"C:\deps\TensorRT-11.1.0.106\bin"
CUDA_BIN = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin"

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding=_s.encoding or "utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

# 逻辑名 -> 引擎文件；FP32 基线直接用生产引擎（未经任何改动）
def engine_paths(res):
    if res == "672":
        prod = r"h:\trans\limr_print_672.fp16.672x672.onnx-6d2bcc2387623278.engine"
        return [
            ("fp32_prod", prod),
            ("fp16_full", os.path.join(ENGINES, "limr_print_672.fp16_full_default.engine")),
            ("fp16_notail", os.path.join(ENGINES, "limr_print_672.fp16_notail_default.engine")),
            ("fp16_mixed", os.path.join(ENGINES, "limr_print_672.fp16_mixed_default.engine")),
        ]
    prod = r"h:\trans\limr_aebad_1120.fp16.1120x1120.onnx-b63b56eaa37c1cb6.engine"
    return [
        ("fp32_prod", prod),
        ("fp16_full", os.path.join(ENGINES, "limr_aebad_1120.fp16_full_default.engine")),
        ("fp16_notail", os.path.join(ENGINES, "limr_aebad_1120.fp16_notail_default.engine")),
        ("fp16_mixed", os.path.join(ENGINES, "limr_aebad_1120.fp16_mixed_default.engine")),
    ]


def run(cmd, log=None):
    env = dict(os.environ)
    env["PATH"] = TRT_BIN + ";" + CUDA_BIN + ";" + env.get("PATH", "")
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env,
                          encoding="utf-8", errors="replace")
    if log:
        with open(log, "w", encoding="utf-8") as f:
            f.write(" ".join(cmd) + "\n\n" + proc.stdout + "\n" + proc.stderr)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout[-3000:] + proc.stderr[-3000:])
        raise SystemExit(f"命令失败 rc={proc.returncode}: {' '.join(cmd)}")
    return proc.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", required=True)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--skip-bench", action="store_true")
    ap.add_argument("--skip-dump", action="store_true")
    a = ap.parse_args()
    res = a.size
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(os.path.join(TENSORS, res), exist_ok=True)

    engines = [(n, p) for n, p in engine_paths(res) if os.path.exists(p)]
    missing = [n for n, p in engine_paths(res) if not os.path.exists(p)]
    if missing:
        print(f"注意: 以下引擎不存在，将跳过 -> {missing}", file=sys.stderr)
    if not engines:
        raise SystemExit("没有任何可用引擎")

    engine_input = os.path.join(IN_DIR, f"engine_{res}.f32")
    frame = os.path.join(IN_DIR, "frame_full.bgr")
    bench_csv = os.path.join(OUT, "precision_benchmark.csv")

    # 1) 速度 + 显存：纯引擎前向 & DLL 端到端
    if not a.skip_bench:
        for name, path in engines:
            print(f"---- {name} ----", flush=True)
            run([BENCH, "--mode", "engine", "--engine", path, "--id", name,
                 "--input-bytes", engine_input, "--size", str(res),
                 "--iters", str(a.iters), "--warmup", str(a.warmup),
                 "--rounds", str(a.rounds), "--csv", bench_csv],
                os.path.join(OUT, f"bench_engine_{res}_{name}.log"))
            run([BENCH, "--mode", "dll", "--engine", path, "--id", name,
                 "--image", frame, "--image-size", "3024x3024", "--size", str(res),
                 "--iters", str(a.iters), "--warmup", str(a.warmup),
                 "--rounds", str(a.rounds), "--csv", bench_csv],
                os.path.join(OUT, f"bench_dll_{res}_{name}.log"))

    # 2) 数值一致性：导出各引擎原始输出张量
    if not a.skip_dump:
        print("---- 导出原始张量 ----", flush=True)
        run([BENCH, "--mode", "dump-tensors",
             "--engines", ",".join(p for _, p in engines),
             "--ids", ",".join(n for n, _ in engines),
             "--input-bytes", engine_input, "--size", str(res),
             "--out-dir", os.path.join(TENSORS, res)],
            os.path.join(OUT, f"dumptensors_{res}.log"))

    print("\n完成。下一步: python run_prec/analyze_numerics.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
