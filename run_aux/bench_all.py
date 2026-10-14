#!/usr/bin/env python3
"""bench_all.py - 跑完一个分辨率下 A0–A3（+ P）的全部测量并汇总成 CSV。

测量全部由 C++ 工具完成（tools/limr_aux_bench.cpp），本脚本只负责编排、传参与落盘，
不参与任何计时或数值计算，避免把 Python 解释器开销混进延迟数字。

用法：
    python run_aux/bench_all.py --size 672 --prefix limr_print_672 --streams -1,0,1,2,3
"""
import argparse
import os
import subprocess
import sys
import time

# C++ 工具用 /utf-8 编译，stdout 是 UTF-8 字节；本驱动按 UTF-8 解码。
# 控制台若为 GBK，打印时退化为占位符而不是抛 UnicodeEncodeError。
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding=_stream.encoding or "utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BENCH = os.path.join(ROOT, "build", "Release", "limr_aux_bench.exe")

TRT_BIN = r"C:\deps\TensorRT-11.1.0.106\bin"
CUDA_BIN = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin"


def run(cmd, log_path=None):
    print(">>", " ".join(cmd), flush=True)
    env = dict(os.environ)
    env["PATH"] = TRT_BIN + ";" + CUDA_BIN + ";" + env.get("PATH", "")
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env,
                          encoding="utf-8", errors="replace")
    dt = time.perf_counter() - t0
    if log_path:
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(" ".join(cmd) + "\n\n" + proc.stdout + "\n" + proc.stderr)
    sys.stdout.write(proc.stdout)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        raise SystemExit(f"命令失败 rc={proc.returncode}: {' '.join(cmd)}")
    print(f"   ({dt:.1f}s)", flush=True)
    return proc.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--streams", default="-1,0,1,2,3")
    ap.add_argument("--engines-dir", default=None)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=5, help="compare 模式每个引擎重复次数")
    ap.add_argument("--skip-dll", action="store_true")
    ap.add_argument("--with-graph", action="store_true",
                    help="额外做 CUDA Graph 对照（同一引擎、同一测量口径）")
    ap.add_argument("--only", default="all",
                    choices=["all", "compare", "dll-compare", "bench"],
                    help="只跑其中一段，便于补跑而不重测其它")
    a = ap.parse_args()

    size = a.size
    engines_dir = a.engines_dir or os.path.join(HERE, f"engines_{size}")
    in_dir = os.path.join(HERE, "in")
    out_dir = os.path.join(HERE, "out")
    log_dir = os.path.join(HERE, "logs")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    engine_input = os.path.join(in_dir, f"engine_{size}.f32")
    frame = os.path.join(in_dir, "frame_full.bgr")
    benchmark_csv = os.path.join(out_dir, "benchmark.csv")
    correctness_csv = os.path.join(out_dir, "correctness.csv")
    dll_correctness_csv = os.path.join(out_dir, "dll_correctness.csv")

    streams = [int(s) for s in a.streams.split(",")]
    groups = []
    for n in streams:
        gid = "P" if n < 0 else f"A{n}"
        suffix = "_default" if n < 0 else f"_aux{n}"
        path = os.path.join(engines_dir, f"{a.prefix}{suffix}.engine")
        if not os.path.exists(path):
            print(f"跳过 {gid}: 找不到 {path}", file=sys.stderr)
            continue
        groups.append((gid, n, path))

    if not groups:
        raise SystemExit("没有可用的引擎")

    print(f"==== {size}x{size}: {[g[0] for g in groups]} ====\n")

    ref = next((g for g in groups if g[0] == "A0"), groups[0])
    engine_list = ",".join(g[2] for g in groups)

    # 1) 引擎原始张量的数值一致性（所有组 vs A0）
    if a.only in ("all", "compare"):
        run([BENCH, "--mode", "compare",
             "--engines", engine_list,
             "--ref", ref[2],
             "--input-bytes", engine_input,
             "--size", str(size),
             "--repeats", str(a.repeats),
             "--csv", correctness_csv],
            os.path.join(log_dir, f"correctness_{size}.log"))

    # 2) DLL 最终输出的一致性（走真实导出接口，mask_mode 0/1 各测一遍）
    if a.only in ("all", "dll-compare"):
        run([BENCH, "--mode", "dll-compare",
             "--engines", engine_list,
             "--ref", ref[2],
             "--image", frame, "--image-size", "3024x3024",
             "--size", str(size),
             "--csv", dll_correctness_csv],
            os.path.join(log_dir, f"dll_correctness_{size}.log"))

    # 只跑正确性那两段时到此为止；--only all 要继续往下做计时
    if a.only in ("compare", "dll-compare"):
        return 0

    # 3) 逐组测量：纯引擎 + DLL 端到端
    for gid, n, path in groups:
        print(f"\n---- {gid} ----", flush=True)
        engine_mode = "engine-graph" if a.with_graph else "engine"
        run([BENCH, "--mode", engine_mode, "--engine", path, "--id", gid,
             "--input-bytes", engine_input, "--size", str(size),
             "--max-aux", str(n), "--iters", str(a.iters), "--warmup", str(a.warmup),
             "--rounds", str(a.rounds), "--csv", benchmark_csv],
            os.path.join(log_dir, f"bench_engine_{size}_{gid}.log"))

        if not a.skip_dll:
            run([BENCH, "--mode", "dll", "--engine", path, "--id", gid,
                 "--image", frame, "--image-size", "3024x3024", "--size", str(size),
                 "--iters", str(a.iters), "--warmup", str(a.warmup),
                 "--rounds", str(a.rounds), "--csv", benchmark_csv],
                os.path.join(log_dir, f"bench_dll_{size}_{gid}.log"))

    print(f"\n完成: {benchmark_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
