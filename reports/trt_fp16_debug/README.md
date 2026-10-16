# TRT FP16 数值异常根因定位 —— 交付说明与复现指南

> 任务：AI Action｜H1-E：TensorRT FP16 数值异常根因定位
> 仓库：`h:\trans\lmr_infer_dll`（LiMR/FastVision 的 TensorRT 推理部署侧）
> 范围：只动部署侧。**PyTorch 训练仓库未做任何修改**（见 §6 合规声明）。

---

## 0. 一句话结论

两个分辨率的失败**同一个根因**：LiMR 尾部余弦相似度链里 `Σa² × Σb²` 这个中间乘积
超出 fp16 动态范围（65504），产生 Inf / NaN。

- **672**：更早在 encoder 的 `stage2.0/block/conv_3x3/Conv` 就溢出，
  最终 `anomaly_map` **全部 451584 个元素为 NaN**，`pred_score` 0.0，掩膜 0 像素，IoU 0.0。
- **1120**：encoder 全程干净，干净到余弦链 `/model/Mul_7` 才溢出；
  因为 Inf 只走 `Div → 0 → Sub(1−cos)=1` 这条"洗白"通道，**没有任何 NaN**，
  `pred_label` 仍是 1（不报警），但掩膜过分割 1.65 倍，**IoU 0.6048**（与任务书给的 0.605 完全一致）。

两者的**可复现错误传播链**、**最小修复**与**修复后实测数据**见
[root_cause.md](root_cause.md)；逐张量的 13 字段证据见
[first_failure.md](first_failure.md) 与 [tensor_diff.csv](tensor_diff.csv)。

---

## 1. 交付物清单

| 文件 | 阶段 | 回答什么 |
|------|------|----------|
| [conversion_audit.md](conversion_audit.md) | B | FP16 ONNX 转换本身是否正确：节点结构不变性、权重/常量往返、被**替换**（非舍入）的常量、LayerNorm eps 与注意力 scale、Cast 位置、`If` 子图、checker/shape-inference。**结论：转换是对的** |
| [tensor_diff.csv](tensor_diff.csv) | D/E | 239 行 × 30 列。每个被观察张量的 13 字段：Tensor Name、Module、Producer Node、OpType、dtype、shape、min、max、max(abs)、NaN Count、Inf Count、Max Error、Mean Error（+相对误差、fp32 参考值、超限倍数等） |
| [first_failure.md](first_failure.md) | D/E | 672 与 1120 的"最后一个健康张量 → 第一个出错张量"定位表，含生产算子、初始化器名、超限倍数；以及融合点（Inf 藏在寄存器里）的说明 |
| [root_cause.md](root_cause.md) | D/E/F | 根因全文：7 个目标问题的逐条回答、两条完整传播链、6 项 DoD 验证表、残留像素归因、性能账、8 个最终问题的回答、证据边界与遗留问题 |
| [fix_experiment.csv](fix_experiment.csv) | F | 9 个变体 × 20 列（引擎体积、构建耗时、aux streams、提升节点数、时延、显存、map 非有限数、map 峰值误差、pred_score、pred_label 一致性、掩膜像素、不一致像素、IoU、判定、备注） |
| [report.html](report.html) | 汇总 | 中文离线报告（单文件、无外链），突出错误传播链、最小修复与遗留问题 |
| **README.md** | — | 本文件：交付物索引、环境口径、**工具链与复现命令**、证据边界、合规声明 |

支撑证据（不是交付物，但都留在仓库里可复查）：

| 目录 | 内容 |
|------|------|
| `out/` | 每次构建的完整日志（`build_*.log`、`minfix*.log`）、转换审计 JSON/日志、逐张量对照 CSV、`residual_mismatch.csv`、ORT 运行 JSON、`nodes_672.txt`（按面板顺序的节点清单，1250 行） |
| `tensors/<res>/` | 端到端引擎的 4 个输出张量实体（`pred_score` / `pred_label` / `anomaly_map` / `pred_mask`）+ `manifest.jsonl` |
| `tensors/<res>_diag/` | 诊断引擎导出的中间张量实体 + `manifest.jsonl`（记录引擎路径、张量名、shape、dtype、字节数、`actual_aux`） |
| `exp_onnx/` | 临时诊断 ONNX（添加了中间输出的**副本**，生产 ONNX 未被触碰） |
| `engines/` | 本次新建的临时诊断/最小修复引擎 |
| `bench/` | `limr_aux_bench --mode engine` 的原始 CSV |
| `raw/` | `trtexec --saveAllDebugTensors` 的原始 `run.log` 与 `tensor_summary.json`（Phase E 的第二种尝试） |

---

## 2. 环境与测量口径

| 项 | 值 |
|----|----|
| GPU | NVIDIA GeForce RTX 3060 12287 MiB，sm_86，driver API 8.6 |
| GPU 驱动 | 13030 |
| CUDA | runtime 12040 |
| TensorRT | **11.1.0.106**（strongly-typed，`kSTRONGLY_TYPED`；没有 `BuilderFlag::kFP16`，引擎精度只由 ONNX dtype 决定） |
| ONNX | opset 18；`onnxconverter_common.float16`，`min_positive_val=6e-8`、`max_finite_val=65504.0` |
| Python | 3.12（注意：`python -I` 会屏蔽用户级 numpy/onnx，**必须用 `python`**） |

口径（与任务书 Phase A 要求一致）：

1. **CUDA Graph 关闭**（`--noCudaGraph`），所有时延均为普通多次迭代口径。
2. **记录 aux streams**：每个引擎在 `manifest.jsonl` / bench CSV 里都有 `actual_aux`
   （本次涉及的生产/对照引擎实测均为 2；`fp16_mixed` / `fp16_normfp32` 为 1）。
3. **672 与 1120 当作两个独立模型**：输入边长不同、引擎不同、构建产物不同，任何结论不跨分辨率外推。
4. **fp32 参考有两个来源，且互相印证**：
   - `default_detailed` 构建的 fp32 引擎（672：106406180 B，1120：129659908 B），端到端输出；
   - **ORT-CPU FP32**（`SessionOptions.ORT_DISABLE_ALL`）对同一 fp32 ONNX、同一输入逐张量求值，
     用于给中间张量提供 fp32 参考值。
   两者与 ORT-FP32 逐元素一致，说明这条 fp32 基线是可靠的。

> ⚠️ **honest note**：引擎元数据 JSON 里的 `precision` 字段写的是 `"FP16"`，
> 但那只是记录 CLI 传入的参数，**不代表 fp32 引擎真的是 fp16**。
> 判据是引擎体积（106 MB vs 54 MB）与和 ORT-FP32 的逐元素一致性。这一点在
> `root_cause.md` 里也已写明，不让读者误以为 fp32 基线是 fp16。

---

## 3. 两条错误传播链（数据来源：真实 TensorRT 引擎）

### 3.1 672：encoder Conv 先溢出 → 全图 NaN

| 序 | 张量 | 生产算子 | dtype | shape | |max| | fp32 |max| | 倍数 | NaN | Inf |
|----|------|----------|-------|-------|------|------------|------|-----|-----|
| 1 | `encoder/stage1.1/block/conv_3x3_act/LeakyRelu_output_0` | LeakyRelu | fp16 | 1x448x168x168 | 24624 | 24644.99 | 0.376× | 0 | 0 |
| 2 | **`encoder/stage2.0/block/conv_3x3/Conv_output_0`** | **Conv** | fp16 | 1x448x84x84 | — | 121347.90 | **1.853×** | 0 | **2970** |
| 4 | `encoder/stage2.0/block/red_1x1/Conv_output_0` | Conv | fp16 | 1x448x84x84 | — | 94472.99 | — | 0 | **1330560** |
| 5 | `encoder/stage2.1/local_rep/local_rep.0/local_rep.0.0/Conv_output_0` | Conv | fp16 | 1x448x84x84 | — | 125763.70 | — | **1265981** | **346173** |
| 6 | `encoder/stage2.1/.../pre_norm_attn.0/Mul_output_0` | Mul(LN 平方) | fp16 | 1x224x4x1764 | — | 538559488 | **8221.7×** | 861952 | 426986 |
| 10 | `/model/Mul_3_output_0` | Mul(Σa²×Σb²) | fp16 | 1x168x168 | — | 205740.63 | 3.141× | **28224** | 0 |
| 11 | `/model/Mul_7_output_0` | Mul | fp16 | 1x84x84 | — | 658673.56 | 10.055× | 7056 | 0 |
| 12 | `/model/Mul_11_output_0` | Mul | fp16 | 1x42x42 | — | 2604988.25 | 39.768× | 1764 | 0 |
| 13 | `/model/Add_2` | Add | fp16 | 1x672x672 | — | 0.9752 | — | **451584** | 0 |

链：`Conv` 溢出出 Inf → 逐级放大 → 注意力 LayerNorm 的平方 `Mul` 暴涨到 8221× → NaN →
注入余弦链 → `Add_2` 全 NaN → `anomaly_map` 全 NaN、`pred_score` 0.0、`pred_label` 0（fp32 为 1）、掩膜 0 像素、IoU 0.0。

### 3.2 1120：encoder 干净，余弦链溢出 → 无 NaN 的过分割

| 张量 | 生产算子 | shape | fp16 |max| | fp32 |max| | 倍数 | Inf | 说明 |
|------|----------|-------|------------|------------|------|-----|------|
| `encoder/stage4.1/global_rep/global_rep.3/Mul` | Mul | 1x448x1x1225 | 11528 | — | 0.176× | 0 | encoder 全程最"重"的张量，健康 |
| `/model/Mul_3` | Mul | 1x280x280 | — | 29729.80 | 0.454× | 0 | 健康 |
| **`/model/Mul_7`** | **Mul** | 1x140x140 | — | 74917.24 | **1.144×** | **2** | 首次越界 |
| `/model/Sqrt_1` / `Max_1` | Sqrt/Max | 1x140x140 | 255.375 | 273.71 | — | 2 | Sqrt(Inf)=Inf |
| `/model/Div_1` | Div | 1x140x140 | — | — | — | n_zero=2 | 有限 ÷ Inf = **0**（Inf 被洗成有限值） |
| `/model/Sub_1` | Sub(1−cos) | 1x140x140 | **1.0** | 0.23607 | rel 9.27 | — | 被钉在 1.0（"最异常"） |
| **`/model/Mul_11`** | **Mul** | 1x70x70 | — | 312518.69 | **4.771×** | **1033** | 第二次越界 |
| `/model/Div_2` | Div | 1x70x70 | — | — | — | n_zero=1033 | 同上 |
| `/model/Sub_2` | Sub(1−cos) | 1x70x70 | **1.0** | 0.34672 | rel 33.99 | — | 再次被钉在 1.0 |
| `/model/Add_2` | Add | 1x1120x1120 | 2.06445 | 0.62064 | rel 13.50 | — | 最终异常图源，误差 1.68 |

链：`Mul_7/Mul_11` 的 `Σa²×Σb²` 溢出 → `Sqrt=Inf` → `Div=0` → `Sub(1−cos)` 被钉成 1.0
→ 上采样求和 → 仿射归一化 + 0.5 阈值 → **过分割且不报警**。

> **为什么 trtexec 在 1120 上看不到任何 Inf**：`Mul_7/Mul_11/Sqrt_1/Sqrt_2/Div_1/Div_2/Sub_1/Sub_2`
> 被 TensorRT 融合成同一个 pointwise region，Inf 只活在寄存器里，region 的输出
> `/model/Add_2` 已经是有限值。这就是"936 个张量 0 个 Inf"却 IoU 0.60 的原因。

---

## 4. 工具链

### 4.1 C++ 工具（仓库根 `tools/`，本次未改动导出 ABI）

```
limr_aux_builder --onnx <onnx> --size <N> [--out-dir <dir>] [--prefix <name>]
                 [--streams -1,0,1,2,3] [--fp16|--fp32] [--profiling-verbosity <N>]
limr_aux_builder --inspect <engine.engine>
```

- `--size` 必须与 ONNX 的 profile 一致（672 / 1120）。
- `--streams -1` = 不设置 `setMaxAuxStreams`（TensorRT 默认启发式，即现有生产引擎的构建方式），
  产物文件名后缀为 `_default`。
- 构建日志里会打印 `getNbAuxStreams()` 实测值、引擎设备显存上界、输入输出 tensor 的 dtype/shape。

```
limr_aux_bench - Aux Streams 对照测量工具
  --mode engine        --engine <e.engine> --input-bytes <raw> --size <N> [--max-aux <N>] [--id <A0>]
  --mode engine-graph  同上，额外做一次 CUDA Graph 对照（同一引擎、同一口径）
  --mode dll           --engine <e.engine> --input-bytes <raw> --image <bmp|-> --image-size <WxH> --size <N>
  --mode compare       --engines <a.engine,b.engine,...> --ref <a0.engine> --input-bytes <raw> [--repeats <N>]
  --mode dll-compare   --engines <...> --ref <a0.engine> --image <bmp|raw> --image-size <WxH> --size <N>
  公共：--iters <N> --warmup <N> --rounds <N> --csv <path>
```

另外还有一个 `--mode dump-tensors`（在 `printUsage()` 之外，但代码里已接线）：

```
limr_aux_bench --mode dump-tensors --engines <e1.engine,e2.engine,...> --ids <id1,id2,...> \
               --input-bytes <raw> --size <N> --out-dir <dir>
```

它按 `--engines` 与 `--ids` 的**下标一一对应**给每个引擎的每个输出张量落盘
（`<id>__<tensor>.bin`），并追加写 `manifest.jsonl`（记录引擎路径、分辨率、`actual_aux`）。

实时渲染/推理侧的 DLL 路径（`--mode dll*`）本次只用于确认"不影响生产流程"，
不作为数值证据来源。

### 4.2 Python 工具（`reports/trt_fp16_debug/tools/`）

| 脚本 | 作用 | 主要参数 |
|------|------|----------|
| `audit_conversion.py` | 复现 `fp16_full` 转换流水线并逐项审计（Phase B） | `--tag {672,1120}` `[--json]` |
| `graph_audit.py` | fp32 vs fp16 ONNX 结构对比 | `[--res]` |
| `scan_magnitude.py` | ORT-FP32 全图数值 magnitude 扫描，找"需要保护的张量" | `--onnx --input --size --tag [--f16onnx] [--chunk] [--prefix] [--csv]` |
| `make_diag_onnx.py` | 在 fp16 ONNX **副本**上追加中间输出，生成诊断图 | `--onnx --tensors --out [--input] [--size]` |
| `make_minfix_onnx.py` | 生成最小修复 ONNX（对指定节点做 fp32 保留） | `--tag [--scan] [--watch-floor] [--max-iter]` |
| `ort_run.py` | ORT 跑同一输入，输出统计（可存 npz 供逐张量比对） | `--onnx --input --size --tag [--extra-outputs] [--npz] [--ref-npz] [--json-out]` |
| `fp16_probe.py` | ORT-FP32 / ORT-FP16 双向取证 | `--tag [--tensors] [--from-file] [--fp16-onnx] [--json-out]` |
| `locate_first_nonfinite.py` | 在单张 ONNX 图上二分/分块定位第一个非有限张量 | `--onnx --size --input --tag [--scan] [--chunk] [--max-tensors]` |
| `analyze_diag_dump.py` | 把诊断引擎 dump 与 ORT-FP32 参考对齐，产出 13 字段表 | `--size --dumps --id --fp32-onnx --fp32-input --order --csv [--extra-order]` |
| `compare_outputs.py` | 四个路线的端到端对照（fp32/fp16/其它） | `--size --csv [--dumps] [--ref-id] [--ref] [--cand]` |
| `compare_trt_ort.py` | TRT 诊断汇总 vs ORT 逐张量交叉验证 | `--trt-summary --onnx --fp16-onnx --input --size --tag --csv [--limit]` |
| `merge_tensor_diff.py` | 合并多个来源的对照表为一份 `tensor_diff.csv` | — |
| `residual_mismatch.py` | 修复后残留不一致像素的归因（阈值带抖动 vs 结构性差异） | 无需参数 |

> 运行提示：日志里要写中文请设 `PYTHONIOENCODING=utf-8`，否则 Windows 默认 cp936
> 会把日志写成 GBK，用 UTF-8 读会乱码。**不要**加 `-I`（会屏蔽用户级 numpy/onnx）。

### 4.3 复现步骤

以下命令均在仓库根 `h:\trans\lmr_infer_dll` 下执行，产物路径与仓库中现存文件一致。
（长耗时步骤的完整构建日志已保存在 `out/`，其中包含引擎 SHA256、实测 aux、显存上界。）

```bash
ROOT=h:/trans/lmr_infer_dll
DBG=$ROOT/reports/trt_fp16_debug
PY="python"                                   # 不加 -I（会屏蔽用户级 numpy/onnx）
BIN=$ROOT/build/Release                      # limr_aux_bench.exe / limr_aux_builder.exe
export PATH="$BIN:$PATH"
export PATH="C:/deps/TensorRT-11.1.0.106/bin:$PATH"   # trtexec 与 TRT 运行时 DLL

# ── Phase A：统一输入口径 ───────────────────────────────────────────────
# 672 与 1120 各自的 fp32 原始输入（NCHW float32，已落盘供所有路线复用）
ls $ROOT/run_aux/in/engine_672.f32  $ROOT/run_aux/in/engine_1120.f32

# ── Phase B：FP16 ONNX 转换正确性审计 ───────────────────────────────────
PYTHONIOENCODING=utf-8 $PY $DBG/tools/audit_conversion.py --tag 672  > $DBG/out/conversion_audit_672.log
PYTHONIOENCODING=utf-8 $PY $DBG/tools/audit_conversion.py --tag 1120 > $DBG/out/conversion_audit_1120.log

# ── Phase C：ORT 四路线（R0 fp32-ORT / R2 fp16-ORT） ─────────────────────
PYTHONIOENCODING=utf-8 $PY $DBG/tools/ort_run.py \
  --onnx h:/trans/limr_print_672.onnx --input $ROOT/run_aux/in/engine_672.f32 --size 672 \
  --tag 672 --json-out $DBG/out/ort_fp32_672.json
PYTHONIOENCODING=utf-8 $PY $DBG/tools/ort_run.py \
  --onnx $ROOT/reports/trt_precision_profiling/exp_onnx/limr_print_672.fp16_full.onnx \
  --input $ROOT/run_aux/in/engine_672.f32 --size 672 --tag 672 \
  --json-out $DBG/out/ort_fp16full_672.json

# ── Phase D：先看端到端（R1 fp32-TRT / R3 fp16-TRT）──────────────────────
# 端到端输出落盘：一件引擎一项，--ids 与 --engines 下标一一对应
limr_aux_bench --mode dump-tensors \
  --engines $ROOT/reports/trt_precision_profiling/engines/limr_print_672_default_detailed.engine,\
$ROOT/reports/trt_precision_profiling/engines/limr_print_672.fp16_full_default.engine,\
$ROOT/reports/trt_fp16_debug/engines/limr_print_672.fp16_minfix_default.engine,\
$ROOT/reports/trt_precision_profiling/engines/limr_print_672.fp16_mixed_default.engine,\
$ROOT/reports/trt_precision_profiling/engines/limr_print_672.fp16_normfp32_default.engine \
  --ids fp32_prod,fp16_full,fp16_minfix,fp16_mixed,fp16_normfp32 \
  --input-bytes $ROOT/run_aux/in/engine_672.f32 --size 672 --out-dir $DBG/tensors/672

PYTHONIOENCODING=utf-8 $PY $DBG/tools/compare_outputs.py \
  --size 672 --dumps $DBG/tensors/672 --csv $DBG/out/output_compare_672_trt.csv

# ── Phase E：抓中间张量（诊断引擎） ─────────────────────────────────────
# 1) 在 fp16 ONNX 的副本上追加中间输出（生产 ONNX 不动）
#    --tensors 接受"每行一个张量、# 开头为注释"的清单。
#    $DBG/out/diag_672.txt（13 个张量）与 out/diag_1120.txt（22 个张量）就是
#    生成现存 diag 图所用的清单；out/watch_672_early.txt 是早期二分用的 5 个边界张量；
#    out/diag_672_minfix.txt / diag_1120_minfix.txt 用于修复后的 diag 引擎。
PYTHONIOENCODING=utf-8 $PY $DBG/tools/make_diag_onnx.py \
  --onnx $ROOT/reports/trt_precision_profiling/exp_onnx/limr_print_672.fp16_full.onnx \
  --tensors $DBG/out/diag_672.txt \
  --out $DBG/exp_onnx/limr_print_672.fp16_full.diag.onnx
# 2) 构建诊断引擎（追加输出会切断融合，因此数值可信、时延不可比）
limr_aux_builder --onnx $DBG/exp_onnx/limr_print_672.fp16_full.diag.onnx \
  --size 672 --streams -1 --prefix limr_print_672.fp16_full.diag --out-dir $DBG/engines
# 3) dump 中间张量
limr_aux_bench --mode dump-tensors \
  --engines $DBG/engines/limr_print_672.fp16_full.diag_default.engine \
  --ids fp16_full_diag --input-bytes $ROOT/run_aux/in/engine_672.f32 \
  --size 672 --out-dir $DBG/tensors/672_diag
# 4) 与 ORT-FP32 参考对齐，产出 13 字段表
PYTHONIOENCODING=utf-8 $PY $DBG/tools/analyze_diag_dump.py \
  --size 672 --dumps $DBG/tensors/672_diag --id fp16_full_diag \
  --fp32-onnx h:/trans/limr_print_672.onnx --fp32-input $ROOT/run_aux/in/engine_672.f32 \
  --order $DBG/out/nodes_672.txt --csv $DBG/out/tensor_diff_672_fp16full.csv

# ── Phase F：最小修复 ───────────────────────────────────────────────────
PYTHONIOENCODING=utf-8 $PY $DBG/tools/scan_magnitude.py \
  --onnx h:/trans/limr_print_672.onnx --input $ROOT/run_aux/in/engine_672.f32 \
  --size 672 --tag 672 --csv $DBG/out/magnitude_scan_672.csv
PYTHONIOENCODING=utf-8 $PY $DBG/tools/make_minfix_onnx.py --tag 672   # 只把"必要的点"提升到 fp32
limr_aux_builder --onnx $DBG/exp_onnx/limr_print_672.fp16_minfix.onnx \
  --size 672 --streams -1 --prefix limr_print_672.fp16_minfix --out-dir $DBG/engines
# 时延/显存对照（CUDA Graph 关闭口径）
limr_aux_bench --mode engine --engine $DBG/engines/limr_print_672.fp16_minfix_default.engine \
  --input-bytes $ROOT/run_aux/in/engine_672.f32 --size 672 \
  --iters 300 --warmup 100 --rounds 3 --csv $DBG/bench/engine_672_fp16_minfix.csv
# 残留不一致像素归因（读 out/output_compare_<res>_trt.csv 与 tensors/ 下的实体）
PYTHONIOENCODING=utf-8 $PY $DBG/tools/residual_mismatch.py

# ── Phase E 备用路线：trtexec 内置 debug tensor ────────────────────────
# （本次两条路线都跑了；trtexec 路线因融合看不到 1120 的 Inf，故以诊断引擎为准）
trtexec --onnx=$ROOT/reports/trt_precision_profiling/exp_onnx/limr_print_672.fp16_full.onnx \
  --memPoolSize=workspace:1024 --markUnfusedTensorsAsDebugTensors \
  --saveAllDebugTensors=summary --loadInputs=input:$ROOT/run_aux/in/engine_672.f32 \
  --iterations=1 --warmUp=1 --noCudaGraph

# C++ 工具重编译（若需）
$DBG/out/_rebuild_bench.bat
```

1120 同构，把 `672` 换成 `1120`、ONNX/前缀换成 `limr_aebad_1120` 即可；
对应的产物在仓库中均已在位（`engines/limr_aebad_1120.*`、`tensors/1120*`、
`out/output_compare_1120_trt.csv`、`bench/engine_1120_*.csv` 等）。

---

## 5. 证据边界（哪些是实测，哪些是推理）

**实测（真实 TensorRT 引擎的 dump）**

1. 672 / 1120 的每一个中间张量的 dtype、shape、min/max/|max|、NaN/Inf 计数、饱和计数。
2. 672 首个非有限张量与生产算子：`Conv /model/encoder/stage2.0/block/conv_3x3/Conv`，
   初始化器 `onnx::Conv_2162` [448,1,3,3] / `onnx::Conv_2163` [448]，2970 个 Inf，
   fp32 参考 |max| 121347.8984375（1.853×）。
3. 1120 首个越界张量 `/model/Mul_7`（fp32 参考 74917.2421875，1.144×，2 个 Inf）
   与第二个 `/model/Mul_11`（312518.6875，4.771×，1033 个 Inf）。
4. 最小修复后两个模型的全部输出：0 非有限、map 峰值误差、IoU、掩膜像素、
   残留不一致像素的余量分布（`out/residual_mismatch.csv`）。
5. 时延与设备显存（`bench/*.csv`）：672 minfix 20.21 ms / 108.10 MiB，
   1120 minfix 44.12 ms / 271.56 MiB。
6. 转换审计的每一项（SHA 复现、节点数、Cast 数、被替换常量与权重、`If` 子图）。
7. **DLL 真实导出接口验证**（`limr_create` / `lmr_infer`，2026-10-16 补测）：
   用 `--mode dll` / `--mode dll-compare`（即 `build/Release/lmr_infer.dll` 的公开 C 接口，
   不是引擎直连）跑真实 3024×3024 帧：
   - 两个 minfix 引擎都**通过了 `lmr_create` 的全部契约校验**（输入 1x3xNxN、
     `anomaly_map` kFLOAT 且尺寸相符、`pred_score` kFLOAT / `pred_label` kBOOL /
     `pred_mask` kBOOL），没有被静默禁用；
   - `mask_mode=0`（模型自带 `pred_mask`）与 `mask_mode=1`（阈值化 `anomaly_map`，阈值 0.5）
     两种模式结果一致，`pred_label` 与 fp32 引擎**全部一致**；
   - 掩膜不一致：672 = 966 / 451584 = **0.2139%**，1120 = 8351 / 1254400 = **0.6657%**；
     `pred_score` 差 0.002497 / 0.006836；
   - DLL 端到端（含预处理与后处理）：672 **36.253 → 22.924 ms（1.58×）**，
     1120 **91.385 → 48.544 ms（1.88×）**；设备显存 260.13 → 108.10 MiB（2.41×）、
     727.34 → 271.56 MiB（2.68×）。
   - 原始数据：`bench/dll_compare_672.csv`、`bench/dll_compare_1120.csv`、
     `bench/dll_672_*.csv`、`bench/dll_1120_*.csv`
     （672 用 `--iters 300 --warmup 100 --rounds 3`；1120 用 `--iters 100 --warmup 40 --rounds 3`，口径差异已注明）。

**推理（有数据支撑但不是直接测量）**

7. 672 首个出错的**算子**是那个 Conv：其输入张量健康、输出出现 Inf，故错在算子本身
   —— 这是排除法，不是逐中间值的直接测量。
8. 1120 的"Inf 被 `Div→0` 洗成有限值"：由 `Div_1` n_zero=2 / `Div_2` n_zero=1033
   与上游 Inf 计数逐一对应得出，属高置信推理。
9. 融合把 `Mul_7/Mul_11/Sqrt/Div/Sub` 藏进同一 region：由"936 个张量 0 Inf 但输出误差 1.68"
   与诊断引擎切分后的对照共同支持。

**未能取得 / 未做**

10. **`If` 子图内部的张量**不能作为引擎输出任意抓取，其内部数值未直接测量；
    对它们的讨论一律基于子图外用算子与结构审计，未当作已确认结论。
11. **未做**：`op_block_list` 逐算子消融实验（任务书提到可选）。
    现有 `fp16_mixed`/`fp16_normfp32` 的失败原因已能解释（见 `root_cause.md` §4.3），
    但缺一条"逐算子提升"的完整矩阵，已在遗留问题里列出。
12. **未做**：把 minfix 引擎接进**生产客户端**（`clientX20260213ok` / `DaVisionClient.exe`）
    跑现场数据的验证。上面第 7 条的 DLL 接口验证是在独立 harness 里调
    `lmr_infer.dll` 的公开接口完成的，**不等于**客户端接线验证（客户端还要过
    `params.cfg` 的引擎路径、四个尺寸与 `LiMRBridge` 的初始化路径）。

---

## 6. 工程限制合规声明

| 约束 | 状态 |
|------|------|
| 不修改 PyTorch 训练仓库 | ✅ 全程未进入、未改动训练仓库 |
| 不重新训练模型 | ✅ |
| 不修改 Teacher / Student 权重 | ✅ 所有权重未改；minfix 只改**执行精度**，不改数值来源 |
| 不覆盖生产 ONNX 或 Engine | ✅ 生产引擎只被**只读**加载（含 `--inspect`），所有新引擎写到 `reports/trt_fp16_debug/engines/` |
| 不修改 C++ DLL 导出 ABI | ✅ 只新增 `--mode dump-tensors` 分支，未改任何导出符号 |
| 不改变现有生产推理流程 | ✅ |
| 不进行无关架构重构 | ✅ |
| 不同时修改多个精度策略 | ✅ 每个对照变体只改一处，`fix_experiment.csv` 逐行可分辨 |
| 不为调试改变异常检测阈值 | ✅ 阈值恒为 0.5（`residual_mismatch.py` 只**读**它，不做任何修改） |
| 不将输出全 NaN 的 Engine 视为可用优化 | ✅ `fp16_full` 672 判定"不可用（IoU 0.0）"；1120 判定"不可用（IoU 0.6048，且 pred_label 仍为 1，属静默失效）" |
| 不把缺少证据的怀疑写成已确认根因 | ✅ 见 §5，实测/推理/未做三类分开写 |
| 允许创建独立 Python 诊断脚本、C++ Debug 工具、临时诊断 Engine | ✅ |
| 不得修改生产 ONNX 或生产 Engine | ✅ 诊断图一律是**副本**（`exp_onnx/`），生产 ONNX 与 Engine 未被写入 |
| 不得假装已获得中间 Tensor 数据 | ✅ 所有中间张量都来自真实引擎 dump（`tensors/*/manifest.jsonl` 记录引擎路径与张量元数据） |
| 优先保存统计信息，只为关键区间保存完整 Tensor | ✅ 关键区间以外的张量只进 `tensor_diff.csv` 的统计列；实体 bin 仅覆盖被观察清单 |

（CLAUDE.md：中文输出 ✅；未触碰 HKYDVisionClient（GBK）✅；未跨项目 include ✅；
未删除历史代码/备份 ✅；无硬编码客户参数 ✅；**所有 GPU 结论均为本机实测，
但未在客户产线真机验证** ⚠️）

---

## 7. 遗留问题

1. **逐算子消融矩阵缺失**：任务书 Phase B 的可选项，未做。补齐后可以把
   "最小修复到底是 4 个还是 28 个节点"的问题收得更紧。
2. **minfix 的节点清单仍偏"保守"**：672 提升了 28 个节点（20.21 ms，1.59×），
   1120 只提升了 4 个（44.12 ms，1.96×）。672 的 28 个未必都是必需，
   尚未做"逐个退回 fp16 看是否重新出现非有限"的收敛实验。
3. **`If` 子图内部无直接数值证据**（机制性限制，见 §5 第 10 条）。
4. **未在生产客户端验证**：minfix 引擎已通过 DLL 公开接口（`lmr_create`/`lmr_infer`）验证，
   但尚未在 `clientX20260213ok` 里改 `params.cfg` 的引擎路径跑现场数据；
   也**没有**做过数据集批量对照。
5. **fp16_full 在 1120 上的静默失效风险值得单独立项**：它不产生 NaN、`pred_label`
   仍为 1，监控指标上看不出异常，只有掩膜形状变了 —— 这类失效比全 NaN 更危险。
