#!/usr/bin/env python3
"""capture_nsys.py - 采集 A0/A1（以及可选其它组）的 CUDA 时间线，并量化 kernel 重叠。

为什么需要它：`maxAuxStreams > 0` 与 `getNbAuxStreams() > 0` 都只能证明
「引擎被允许/声明使用辅助流」，**不能**证明 GPU 上真的发生了 kernel 并发。
唯一直接证据是时间线：同一个引擎一次 enqueueV3 期间，是否有多条 CUDA stream
上的 kernel 在时间上真正重叠。

做法：
  1. nsys profile 抓一次短跑（迭代数刻意调小，否则轨迹巨大）；
  2. nsys stats --report cuda_gpu_trace 导出逐 kernel 的 (stream, start, duration)；
  3. 用区间并集算：总忙时 = Σ 时长；墙钟跨度 = 并集长度；
     两者之差即「多流重叠出来的时间」，为 0 就说明没有真实并发。

用法：
    python run_aux/capture_nsys.py --size 672 --groups A0,A1,A2,A3
"""
import argparse
import csv
import os
import subprocess
import sys
from collections import defaultdict

# 控制台若为 GBK，中文/数学符号打印时退化为占位符而不是抛 UnicodeEncodeError。
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding=_stream.encoding or "utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BENCH = os.path.join(ROOT, "build", "Release", "limr_aux_bench.exe")
NSYS = r"C:\Program Files\NVIDIA Corporation\Nsight Systems 2023.4.4\target-windows-x64\nsys.exe"
TRT_BIN = r"C:\deps\TensorRT-11.1.0.106\bin"
CUDA_BIN = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin"


def env_with_dlls():
    env = dict(os.environ)
    env["PATH"] = TRT_BIN + ";" + CUDA_BIN + ";" + env.get("PATH", "")
    return env


def run(cmd, **kw):
    print(">>", " ".join(cmd), flush=True)
    return subprocess.run(cmd, env=env_with_dlls(), errors="replace", **kw)


def parse_trace(csv_path):
    """返回 [(start_ns, end_ns, stream_id, kernel_name)]。"""
    intervals = []
    with open(csv_path, newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        cols = {c.strip().lower(): c for c in (reader.fieldnames or [])}

        def pick(*names):
            for n in names:
                if n in cols:
                    return cols[n]
            return None

        # nsys 2023.4 的 cuda_gpu_trace 列名是 Start (ns) / Duration (ns) / Strm / Name，
        # 老版本用过 Stream，两种都认。
        c_start = pick("start (ns)", "start")
        c_dur = pick("duration (ns)", "duration")
        c_stream = pick("strm", "stream")
        c_name = pick("name")
        if not (c_start and c_dur and c_stream):
            print("  ! cuda_gpu_trace 列名不匹配，实际列: " + repr(reader.fieldnames),
                  file=sys.stderr)
            return intervals
        for row in reader:
            raw_start = (row.get(c_start) or "").strip().replace(",", "")
            raw_dur = (row.get(c_dur) or "").strip().replace(",", "")
            raw_stream = (row.get(c_stream) or "").strip()
            if not raw_start or not raw_dur or not raw_dur.isdigit():
                continue
            try:
                start = int(raw_start)
                dur = int(raw_dur)
            except ValueError:
                continue
            intervals.append((start, start + dur, raw_stream,
                              (row.get(c_name) or "").strip() if c_name else ""))
    return intervals


def union_length(intervals):
    if not intervals:
        return 0
    spans = sorted((s, e) for s, e, _, _ in intervals)
    total = 0
    cur_s, cur_e = spans[0]
    for s, e in spans[1:]:
        if s > cur_e:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    total += cur_e - cur_s
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--groups", default="A0,A1,A2,A3")
    ap.add_argument("--prefix", required=True)
    # 默认迭代数刻意很小：这张网络每次推理有 300 个左右 kernel，一次抓 30 轮会产生
    # 上万条记录，nsys 的缓冲容易丢数据（实测会丢成只剩几百条 kernel）。宁可少抓几轮，
    # 也要保证轨迹完整——重叠比的是流之间的时间关系，不需要很多轮。
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=4)
    a = ap.parse_args()

    engines_dir = os.path.join(HERE, f"engines_{a.size}")
    nsys_dir = os.path.join(HERE, "out", "nsys")
    os.makedirs(nsys_dir, exist_ok=True)
    engine_input = os.path.join(HERE, "in", f"engine_{a.size}.f32")

    if not os.path.exists(NSYS):
        print(f"FAIL: 找不到 nsys: {NSYS}", file=sys.stderr)
        return 1

    summary = []
    for gid in [g.strip() for g in a.groups.split(",") if g.strip()]:
        if gid == "P":
            engine = os.path.join(engines_dir, f"{a.prefix}_default.engine")
        else:
            engine = os.path.join(engines_dir, f"{a.prefix}_aux{gid[1:]}.engine")
        if not os.path.exists(engine):
            print(f"跳过 {gid}: 缺少 {engine}", file=sys.stderr)
            continue

        base = os.path.join(nsys_dir, f"aux_{a.size}_{gid}")
        rep = base + ".nsys-rep"
        run([NSYS, "profile", "--trace=cuda", "--sample=none", "--cpuctxsw=none",
             # 关键：不加这个，nsys 2023.4.4 采集这条网络时会报
             # “Wrong event order has been detected”，分析阶段整条 GPU 轨迹被丢弃
             # （.nsys-rep 里没有 GPU trace data）。定时 flush 可以避开。
             "--cuda-flush-interval=500",
             "--force-overwrite=true", "--output", base,
             BENCH, "--mode", "engine", "--engine", engine, "--id", gid,
             "--input-bytes", engine_input, "--size", str(a.size),
             "--iters", str(a.iters), "--warmup", str(a.warmup), "--rounds", "1"],
            capture_output=True, text=True)

        # 导出逐 kernel 轨迹
        stem = base + "_cuda_gpu_trace.csv"
        run([NSYS, "stats", "--report", "cuda_gpu_trace", "--format", "csv",
             "--force-export=true", "--output", base + "_trace", rep],
            capture_output=True, text=True)

        candidates = [p for p in (base + "_trace_cuda_gpu_trace.csv", stem)
                      if os.path.exists(p)]
        if not candidates:
            print(f"  {gid}: nsys stats 未能导出 kernel 轨迹", file=sys.stderr)
            summary.append((gid, None))
            continue

        intervals = parse_trace(candidates[0])
        if not intervals:
            print(f"  {gid}: 轨迹为空", file=sys.stderr)
            summary.append((gid, None))
            continue

        streams = defaultdict(list)
        for s, e, sid, _ in intervals:
            streams[sid].append((s, e))
        busy = sum(e - s for s, e, _, _ in intervals)
        wall = union_length(intervals)
        overlap = busy - wall
        t0 = min(s for s, _, _, _ in intervals)
        t1 = max(e for _, e, _, _ in intervals)

        total_infers = a.iters + a.warmup
        per_infer = len(intervals) / total_infers if total_infers else 0
        threshold = max(1, len(intervals) // 100)
        active_ids = sorted(k for k, v in streams.items() if len(v) >= threshold)
        active = len(active_ids)
        lines = [
            f"==== {gid} · {a.size}x{a.size} · nsys kernel 重叠分析 ====",
            f"kernel 数量        : {len(intervals)}",
            f"每次推理 kernel 数  : {per_infer:.1f}  ({len(intervals)} / {total_infers} 次推理)",
            f"出现的 stream 数    : {len(streams)}  (stream id: {sorted(streams)})",
            # 只统计“真的有活”的流：nsys 会把驱动/运行时的一次性小流也记进来，
            # A0（单流引擎）也会出现几十条只有 1 个 kernel 的流，直接用总数会误导。
            f"有效 stream 数      : {active}  (kernel 数 >= 1% 总数的流，stream id: {sorted(active_ids)})",
            f"各 stream kernel 数 : " + ", ".join(f"{k}={len(v)}" for k, v in sorted(streams.items())),
            f"GPU 忙时合计       : {busy/1e6:.3f} ms",
            f"GPU 墙钟跨度(并集)  : {wall/1e6:.3f} ms",
            f"重叠节省时间       : {overlap/1e6:.3f} ms  ({(overlap/wall*100 if wall else 0):.2f}% of 墙钟)",
            f"观测窗口           : {(t1-t0)/1e6:.3f} ms",
            "",
            "说明：重叠节省时间 = Σ(kernel 时长) − 所有 kernel 时间区间的并集长度。",
            "     该值显著大于 0 才说明真的同时有多条 stream 上的 kernel 在跑；",
            "     若接近 0，则即便 getNbAuxStreams()>0，也没有产生实际并发收益。",
        ]
        text = "\n".join(lines)
        print(text, flush=True)
        with open(base + "_overlap.txt", "w", encoding="utf-8") as f:
            f.write(text + "\n")
        summary.append((gid, (len(streams), busy, wall, overlap)))

    print("\n==== 汇总 ====")
    print(f"{'组':<4}{'stream 数':>10}{'GPU 忙时(ms)':>16}{'墙钟(ms)':>12}{'重叠(ms)':>12}")
    for gid, v in summary:
        if v is None:
            print(f"{gid:<4}{'n/a':>10}")
        else:
            nstream, busy, wall, overlap = v
            print(f"{gid:<4}{nstream:>10}{busy/1e6:>16.3f}{wall/1e6:>12.3f}{overlap/1e6:>12.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
