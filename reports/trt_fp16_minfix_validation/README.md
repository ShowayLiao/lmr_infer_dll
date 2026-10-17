# H1-F1：FP16 MinFix 全数据集验证（真实 DLL 路径）

本目录是 H1-F1 的可复现产物：把「FP16 引擎能不能用」从单样本观察升级为**全数据集、走真实生产 DLL 路径的逐样本量化对照**。

**给人看的版本**：[report_672.html](report_672.html) —— 672 分辨率的完整验证报告，单文件离线可开，
数字由 `tools/make_report_672.py` 从 `bench/*.csv` 读出，不含手工誊抄值。

**想看掩膜长什么样**：[mask_gallery/index.html](mask_gallery/index.html) —— 5 个代表性样本的
逐像素掩膜对比（原图 / fp32 参考 / fp16_minfix / fp16_full / 差异 / 差异区域放大）。掩膜是
DLL 实际输出的位图（`limr_aux_bench --mask-out`），不是事后阈值化近似。

对照对象是 **fp16 vs fp32 引擎**（同 ONNX、同权重、同尺寸），不是「模型对不对」。fp32 引擎相对 PyTorch 的误差本轮未测。

---

## 1. 结论摘要

| 项 | fp16_minfix（待验证臂） | fp16_full（已知失败臂，作对照） |
|---|---|---|
| print1@672 标签翻转 | **0 / 59** | 21 / 59（全发生在正常样本上） |
| workshop@672 标签翻转 | **0 / 48** | 33 / 48 |
| workshop@1120 标签翻转 | **0 / 48** | 2 / 48 |
| \|Δscore\| 最大 | 0.022989 | 0.966545 |
| 掩膜相对分歧最大 | 12.93% | 69.66%（672 上 >100%） |
| 掩膜面积比中位 | 672 上 0.94~0.95（一致偏小）；1120 上 0.9986 | 672 上 0；1120 上 1.71 |

三条必须与「0 翻转」同时读的限定：

1. **0 翻转 ≠ 裕度充足。** 1120 上最贴决策阈值的真实产线帧 `nilong__20251013000004089737001`：fp32 分数 0.493473（阈值 0.5，余量 **0.0065**），minfix 给出 0.475830（偏差 0.0176）。它没翻转，是因为偏差恰好朝**远离**阈值的方向；同幅偏差朝上就是 0.5111，必然翻转。最薄余量已经小于该臂的最大实测偏差 —— 存活依赖偏差符号。
2. **672 上掩膜一致偏小约 5~6%。** print1 76/76、workshop 96/96 全部变小（中位面积比 0.9399 / 0.9500），是系统性方向而非随机噪声。1120 上几乎对称（0.9986，64 小 / 32 大）。若下游用掩膜面积做判定或统计，这个方向性偏差需要单独决策。
3. **print1 的精度指标是饱和的。** 该集只有 5 张 test/good，AUROC/AUPR/F1Max 在 fp32 参考上就是 1.0/1.0/1.0，minfix 保持同一数值 —— 这**不构成**「覆盖了困难样本」的证据。可迁移的证据是偏差带（上表第 3、4 行），不是 AUROC。

失败臂的行为差异本身是有信息量的：fp16_full 在 672 上**响亮崩溃**（21/59 翻转、面积比 6 倍），在 1120 上**静默失真**（仅 2/48 翻转，面积比 1.49）。后者更危险 —— 只看翻转计数会以为没问题。

---

## 2. 目录结构

```
tools/     可复算脚本（每个都带 --help，头部注释写了「为什么要这个脚本」）
frozen/    冻结的契约、清单、容差提案、版本哈希
bench/     实测产物（CSV 原始行 + 自动生成的 md 表）
cache/     裸 BGR 输入缓存（数 GB，故意不进 git，见 .gitignore）
```

| 文件 | 作用 |
|---|---|
| `frozen/contract.json` | 引擎 IO、预处理链路、样本、指标口径、两条 flagged observation。每条都标了来源 |
| `frozen/tolerance.yaml` | **容差提案（未获确认）** + 判别力检查 + 待决策问题 |
| `frozen/versions.json` | 四个仓库的 branch/commit/dirty 文件、11 个产物的 sha256、环境、`d:\exe\params.cfg` 的 LiMR 行 |
| `frozen/dataset_manifest_*.csv/.jsonl` | 冻结样本清单（csv 给 C++ 工具读，jsonl 含 sha256 可审计） |
| `frozen/dataset_summary_*.json` | 语料构成汇总 |
| `bench/batch_*.csv` | 逐样本对照原始行（真值来源，md 表都是它生成的） |
| `bench/mask_robustness.md` | 掩膜相对分歧 + 面积比 + 阈值敏感性 |
| `bench/threshold_sweep_print_672_t*.csv` | 阈值敏感性扫描原始行 |
| `bench/metrics_print_672_*.md` | print1 图像级指标（含 sklearn/torchmetrics 交叉核对） |
| `bench/input_color_content.csv` | 各语料的彩色含量（见第 4 节空实验） |
| `bench/channel_order_*.csv` | R/B 对调对照的原始行（结果为空实验，见第 4 节） |

---

## 3. 复现步骤

前置：`C:\deps\TensorRT-11.1.0.106\bin` **必须在 PATH 上**，否则 batch-dll 会静默退出、无任何输出（这次踩过）。Python 用 `h:/LiMR-/.venv/Scripts/python.exe`（Windows 原生，路径要用 `h:/...` 而非 `/h/...`）。

```bash
# 0) 冻结版本与哈希（换引擎/换 commit 后重跑）
python tools/freeze_hash.py --out frozen/versions.json

# 1) 冻结样本清单 + 解码裸 BGR 缓存
python tools/prepare_dataset.py --dataset print1  --out-dir . --cache-dir cache
python tools/prepare_dataset.py --dataset workshop --limit-per-group 12 --out-dir . --cache-dir cache

# 2) 走真实 DLL 逐样本对照（ref 与 cmp 读同一份字节）
export PATH="/c/deps/TensorRT-11.1.0.106/bin:$PATH"
msbuild build/limr_aux_bench.vcxproj -p:Configuration=Release -p:Platform=x64 -v:m -m
./build/Release/limr_aux_bench.exe --mode batch-dll \
  --ref  reports/trt_precision_profiling/engines/limr_print_672_default_detailed.engine \
  --engines reports/trt_fp16_debug/engines/limr_print_672.fp16_minfix_default.engine,reports/trt_precision_profiling/engines/limr_print_672.fp16_full_default.engine \
  --manifest frozen/dataset_manifest_print1.csv --size 672 --mask-modes 0,1 \
  --csv bench/batch_print_672.csv

# 3) 指标 / 掩膜口径 / 彩色含量
python tools/limr_metrics.py --csv bench/batch_print_672.csv --split test --out bench/metrics_print_672_test.csv --md bench/metrics_print_672_test.md
python tools/mask_robustness.py --csv bench/batch_print_672.csv --csv bench/batch_workshop_672.csv --csv bench/batch_workshop_1120.csv --out bench/mask_robustness.md
python tools/check_input_color.py --manifest frozen/dataset_manifest_print1.csv --manifest frozen/dataset_manifest_workshop.csv --out bench/input_color_content.csv
```

编译走 MSBuild 而非 `cmake --build`：PATH 上的 cmake 是 3.15.0，不认识 VS2022 生成器（`Error: could create CMAKE_GENERATOR`）。

---

## 4. 证据边界（哪些结论**不能**从这里推出）

**`mask_mode` 0/1 不是两个独立对照轴。** 三批数据上两档逐行完全相同，实测后查明原因不是开关失效：图内 `pred_mask = Greater(anomaly_map, 0.5)`（ONNX `/post_processor/Greater_1`，常量 0.5 写死在图里），而 `mask_mode 1` 是 DLL 侧用 `ctx->threshold` 阈值化同一张 `anomaly_map`，核函数同样是严格 `val > threshold`（`src/kernels/postprocess_mask.cu:41-49`）。batch 里 threshold 恒为 0.5 → 两者数学等价，结果必然相同。要让 `mask_mode` 成为真独立轴必须给非 0.5 的 threshold，为此已加 `--threshold`（默认 0.5，行为不变），并已跑通 `bench/threshold_sweep_print_672_t*.csv`：掩膜面积随 threshold 单调收缩（1.41M → 285k → 848 → 0 px），证实参数确实送达，不是无声失效。

**R/B 通道顺序问题在本语料上不可观测，不等于已证明无害。** 客户端传 BGR 帧、逐字节搬运，而图内 Normalize 的 `mean[0]=0.485` 对应训练侧 R 通道 —— 部署与训练约定对调。做了 R/B 对调输入的同引擎对照，结果每一项差异恰好为 0。恰好为 0 必须先怀疑实验没生效，查证后发现原因在输入本身：**print1(59) + workshop(48) 共 107 张，逐张 max|R−B| 全为 0**（`bench/input_color_content.csv`），对调后文件与原文件逐字节相同。所以该问题**既未被验证也未被证伪**；含真实彩色内容的输入才能给答案。

**掩膜一致性的旧口径会严重误导。** batch-dll 自带的 `mask_mismatch_pct` 是「不一致像素 / 整幅图像素」，在 print1@672 上给出 0.0621%；按掩膜并集归一化后是 **3.3747%**（最大 7.4627%），差两个数量级。原因有二：分母是 451584 而掩膜只有几千像素；42/118 行两张掩膜皆空（平凡相等）把均值继续拉低。`bench/mask_robustness.md` 用修正口径。

**指标口径**：F1Max 是「全阈值取最大」的 F1-max，不是 `torchmetrics.F1Score` 的默认阈值 0.5；两者曾给出 0.987 vs 1.0 的分歧，扫阈值后已对齐。PB5 = PB@FPR=5%，严格照 `h:/LiMR-/src/anomalib/metrics/pg_pb.py:200-207`（`thr = quantile(neg, 0.95)`，`> thr` 严格大于），不是 ROC 插值。

**未覆盖**：AeBAD_S 数据集与 `aebad_s_1120` 的 checkpoint/ONNX 不在本地（I 盘未挂载），1120 线无法做评测集精度验证，只能用真实产线帧做一致性；print1 无像素级 GT，Pixel AUROC/AUPRO 在该集上不可能计算。两条都记在 `frozen/contract.json` 的 `known_gaps`。

---

## 5. 与生产的关系

- 本轮**未修改** `d:\exe\params.cfg`、未替换任何生产引擎、未改 DLL 导出 ABI。混合精度是引擎级替换，DLL 无需改代码；换引擎时 `d:\exe\params.cfg` 第 50 行的引擎路径与四个尺寸参数必须**同步**改，否则 `lmr_create` 返回 NULL、LiMR 被**静默禁用**而不报错。
- `frozen/tolerance.yaml` 的门限是**提案**，未获产线负责人确认，本轮不据此放行任何引擎。
- 文件名里的 `fp16` 字样不可作为精度依据：`h:/trans/limr_print_672.fp16.672x672.onnx-*.engine` 实测是 fp32 级引擎（显存需求 260 MiB vs 真 fp16 的 108 MiB）。精度只能由哈希 + 显存需求 + 与参考的逐元素一致性共同确定。
