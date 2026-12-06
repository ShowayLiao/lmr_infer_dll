# P3 回归入口草案（p3_tools_draft）

本目录是 P3.6「工程可复现性」的草案交付：一套**机器无关**的配置模板 + 三个回归入口。
目录内脚本只引用环境变量与命令行参数，不内置真实机器路径；目标入仓位置见文末「入仓建议」。

## 文件清单

| 文件 | 作用 | 输入 | 输出 |
| --- | --- | --- | --- |
| `local.env.ps1` | 机器本地配置模板（A 机 / B 机两套示例） | 人工编辑 | 导出 `$env:*` 变量 |
| `run_env_check.ps1` | 环境核验入口：校验配置 + 调用 `env_check.py` | `-Config`、`-OutDir`、`-ExpectedHead`、`-SkipRuntime`、`-SkipGpu` | `out/env_check/run_env_check_summary.json` + `env_check.json/.md` |
| `run_parity_regression.py` | 输出一致性回归：PT ↔ ORT / TRT / DLL 的 npz 对照 | `--npz-dir`、`--tol`、`--pairs`、`--max-items`、`--check-preprocess` | `out/parity_regression/summary.json` |
| `run_preprocess_regression.py` | 预处理一致性回归：torchvision 参考 ↔ `lmr_preprocess_debug` | `--engine`、`--dll`、`--ref-npz`、`--images`、`--skip-pt`、`--skip-dll`、`--tol-file` | `out/preprocess_regression/summary.json` |
| `README.md` | 本说明 | - | - |

## 配置：先 dot-source `local.env.ps1`

```powershell
. F:\p1_e2e\p3_tools_draft\local.env.ps1
$env:LIMR_SRC            # 已设置
.\run_env_check.ps1      # 默认读取同目录 local.env.ps1
```

变量分两类：

- **必填**（缺失 = FAIL）：`LIMR_REPO_ROOT`、`LIMR_SRC`、`TRT_REPO_ROOT`、`PYTHON_VENV`、`PYTHON_SYSTEM`。
- **可选**（缺失/不存在 = WARN）：`DATASETS_ROOT`、`TRT_DIR`、`CUDA_DIR`、`TRT_PY_DIR`、`PARITY_TOLERANCES`、
  `ENV_CHECK_PY`、`PARITY_NPZ_DIR`、`PREPROCESS_JSON`、`PREPROCESS_ENGINE`。
- 另有 `P2_EXPECTED_HEAD`、`TRT_EXPECTED_HEAD`、`OUTPUT_ROOT`、`REPORTS_ROOT`、`ENGINES_ROOT`、
  `DELIVERY_ROOT`、`E2E_MACHINE_NAME`、`E2E_WANDB_MODE`。

换机器时只改 `local.env.ps1` 中约 8 个路径与两个 HEAD 前缀；不要改脚本本体。

## 三个入口

### 1) 环境核验

```powershell
.\run_env_check.ps1 -OutDir F:\p1_e2e\out\env_check
.\run_env_check.ps1 -SkipRuntime          # 只校验配置与目录布局（秒级）
```

- 内部调用 `env_check.py --out-dir <OutDir> --expected-head <prefix>`，并自动把 `TRT_DIR\bin;TRT_DIR\lib`
  与 `TRT_PY_DIR` 加入 `PATH`/`PYTHONPATH`。
- 退出码：`0` = PASS（issues=0、warnings=0）；`2` = WARN（有 warnings，或跳过了运行核验）；`1` = FAIL。
- 注意：`env_check.py` 会检查两仓库 HEAD、脏工作区、TRT 绑定、GPU、磁盘、MVTec bottle 文件数等；
  并行开发时 worktree 有修改属于预期 WARN，不应视为环境损坏。

### 2) 输出一致性回归（Parity）

```powershell
C:\Python312\python.exe .\run_parity_regression.py `
  --npz-dir F:\p1_e2e\runs\<RUN_ID>\parity `
  --tol F:\p1_e2e\parity_tolerances.json
```

- 默认 5 组对照：`raw_pt_ort`、`raw_pt_trt`、`deploy_pt_ort`、`deploy_pt_trt`、`deploy_pt_dll`；
  可用 `--pairs name,name` 只跑子集。
- 判定严格沿用 `parity_tolerances.json`（version `p2-parity-v1`）的 level1 / level2 / outer 规则：
  PASS = 在 P2 界内；WARN = 超 P2 界但在 outer v2 界内；FAIL = 超 outer、非有限值、label flip、mask 超界。
- 默认**不比较**预处理张量（预处理一致性由第 3 个入口负责）；需要时加 `--check-preprocess`。
- `--max-items N` 只比较前 N 张（快速回归）；`--out` 指定汇总 JSON，默认 `out/parity_regression/summary.json`。
- 退出码：`0` PASS / `2` WARN（含 SKIP/缺文件不允许缺失） / `1` FAIL。

### 3) 预处理一致性回归

```powershell
# A. 用 P3.1 导出的参考张量（推荐：跨机也可用，只需要 numpy）
C:\Python312\python.exe .\run_preprocess_regression.py `
  --ref-npz F:\p1_e2e\delivery\p3_multires\preprocess_ref.npz `
  --engine F:\p1_e2e\engines\<ENGINE>_deploy.engine `
  --dll F:\p1_e2e\lmr_infer_dll\build\Release\lmr_infer.dll

# B. 本机生成 torchvision 参考（需要 .venv：torch + torchvision）
H:\LiMR-\.venv\Scripts\python.exe .\run_preprocess_regression.py `
  --engine F:\p1_e2e\engines\<ENGINE>_deploy.engine

# C. 只算参考、不碰 GPU
H:\LiMR-\.venv\Scripts\python.exe .\run_preprocess_regression.py --skip-dll --save-ref out\ref.npz
```

- 模式 A/B 用确定性合成图（均匀色、左右色、四象限、渐变、棋盘、脉冲），可选 `--images <dir>` 加真实图。
- DLL 侧通过 ctypes 调用 `lmr_create` + `lmr_preprocess_debug`，把引擎输入张量取回比较；
  `lmr_preprocess_debug` 输出 RGB [0,1]（production `skip_normalization=true`），与 torchvision `Resize` 对齐。
- 容差：`--tol-abs` > `--tol-file`（读 level1.preprocessed_max_abs，默认 1e-4）> 内置默认；
  uint8 量化差默认允许 1（`--tol-uint8`）。
- `--skip-pt` / `--skip-dll` 可跳过任一侧；被跳过的步骤记 `SKIP` 并使总状态为 WARN。
- 无 engine / 无 DLL / 无 GPU 时自动降级为 SKIP（不误报 FAIL）；仅当两侧都可用且超差时才 FAIL。

## 退出码与 JSON 汇总约定

| 状态 | 退出码 | 含义 |
| --- | --- | --- |
| PASS | 0 | 全部检查通过 |
| WARN | 2 | 有告警/跳过步骤/处于 outer 容差内 |
| FAIL | 1 | 超容差、非有限值、label flip、配置错误 |

三个入口的 JSON 都以 `{tool, version, created_at, machine, params, steps/pairs/cases, status, exit_code, summary}` 为骨架，
可直接被 CI 或人工审计脚本读取。

## 本机实测（2026-12-07 00:10–00:15，B-box / RTX 3060）

| 入口 | 结果 | 关键数值 |
| --- | --- | --- |
| `run_env_check.ps1` | WARN（exit 2），issues=0，warnings=5 | HEAD LiMR-=`f2d96bea`、TRT=`657569c8`；TRT 绑定 11.1.0.106 OK；GPU RTX 3060 12288 MiB |
| `run_parity_regression.py` | WARN（exit 2） | 4 组 PASS（PT↔ORT/TRT，score max_abs ≤6.0e-7，map ≤6.2e-6）；`deploy_pt_dll` WARN（score max_abs 1.02e-2，与 P2 `compare_pt_dll_deploy.json` WARN 一致） |
| `run_preprocess_regression.py --skip-dll` | WARN（exit 2） | 6 个合成图参考生成 OK，保存 `ref_patterns_672.npz`；DLL 腿本轮未执行（P3.3 正在进行 GPU 性能实验，避免干扰） |

> `deploy_pt_dll` 的 score 误差 1.02e-2 略超 level2 的 0.01、但在 outer 0.05 内；mask IoU 0.972（P2 界 0.99、outer 下界 0.85）。
> 这是 P2 已知的 DLL 部署边界现象，不是回归脚本误判。

## 入仓建议

| 文件 | 建议位置 | 说明 |
| --- | --- | --- |
| `parity_tolerances.json` | TRT 仓库 `tools/e2e/parity_tolerances.json` | 原样入仓，登记 sha256（`62643D3A…F0B5`）；**不得事后放宽**；P3.1 新预处理容差另立文件 |
| `run_parity_regression.py` | TRT 仓库 `tools/e2e/run_parity_regression.py` | 依赖 numpy；与算法仓库解耦 |
| `run_preprocess_regression.py` | TRT 仓库 `tools/e2e/run_preprocess_regression.py` | 需要 ctypes + numpy；torch 参考可选 |
| `run_env_check.py`（现 `F:\p1_e2e\env_check.py`） | TRT 仓库 `tools/e2e/run_env_check.py` | 机器级检查；路径全部来自环境变量 |
| `run_env_check.ps1` | TRT 仓库 `scripts/windows/` 或 `tools/e2e/` | Windows 启动器；保持 ASCII-only |
| `local.env.ps1` | 仓库 `scripts/local.env.example.ps1` | 只提交示例，真实配置文件本地保留、不入库 |

## 注意事项

1. **ASCII-only**：本目录 `.ps1` 必须是纯 ASCII。执行器是 Windows PowerShell 5.1，BOM-less 文件按 ANSI/GBK 解码，
   中文注释会导致解析错误（P2 已踩坑）。`.py` 与 `.md` 可用 UTF-8（无 BOM）。
2. **TRT DLL 在 `bin`，不在 `lib`**：`C:\deps\TensorRT-11.1.0.106\lib` 只有 `.lib`；`nvinfer_11.dll` 等在 `bin`。
   `_trtpy` 绑定通过 `PATH` 查找 DLL；无 `PATH` 时报 `Could not find: nvinfer_11.dll`。
3. **Python 的 .pth**：`.venv` 里 anomalib 是 editable 安装，`_editable_impl_anomalib.pth` 固定指向 `H:\LiMR-`；
   在 F: worktree 上运行时必须设置 `PYTHONPATH=<LIMR_SRC>`，否则会静默导入 H: 源码。
4. **不写重定向**：本仓库 Windows 环境避免用 `>` 写文件（P2 约定用 `[System.IO.File]::WriteAllText` + UTF8 无 BOM）。
5. **GPU 独占**：运行 preprocess/parity 的 DLL 腿会加载 TensorRT engine（数百 MB 显存）；与性能实验并行时先协调。
6. **引擎命名**：`F:\p1_e2e\engines` 下既有 `p2_formal_p2_formal_...`（转换脚本自动加前缀）也有 `p2_smoke_*`，
   配置 `PREPROCESS_ENGINE` 时以实际文件名（含重复前缀）为准。

## 附：P3.6b 参数化 E2E 工具迁移草稿（commit A / commit B）

以下 `algo/`、`trt/` 子目录是 B 机 P2 脚本的参数化迁移草稿：只写在本目录，**未修改原脚本、未修改两仓库、未提交**。
本 README 前半部分（env-datasets 的 `local.env.ps1` / `run_env_check.ps1` / `run_parity_regression.py` /
`run_preprocess_regression.py` 四个回归入口）保持不变，本节只新增迁移映射与参数说明。

### 文件映射

| 源（B 机只读路径） | 草稿目标 | 说明 |
| --- | --- | --- |
| `F:\p1_e2e\scripts\p2_formal_chain.py` | `algo/tools/e2e/p2_formal_chain.py` | 全链路编排；路径常量改为 env/CLI |
| `F:\p1_e2e\scripts\p2_delivery.py` | `algo/tools/e2e/p2_delivery.py` | 交付包构建；环境探测命令参数化 |
| `F:\p1_e2e\scripts\p2_aligned_parity.py` | `algo/tools/e2e/p2_aligned_parity.py` | PT/ORT/TRT/JIT 对齐；TRT 路径参数化 |
| `F:\p1_e2e\scripts\p2_dump_val_scores.py` | `algo/tools/e2e/p2_dump_val_scores.py` | 验证分数导出；数据集/仓库参数化 |
| `F:\p1_e2e\env_check.py` | `algo/tools/e2e/env_check.py` | 环境核验实现；机器路径/HEAD 参数化 |
| `F:\p1_e2e\verify\verify_split_calibration.py` | `algo/tools/e2e/verify/verify_split_calibration.py` | 校准复算；`--algo-repo` 派生 `--repo-src` |
| `F:\p1_e2e\scripts\run_venv.ps1` | `algo/scripts/e2e/run_venv.ps1` | venv 运行器；env 变量 + fallback |
| `F:\p1_e2e\scripts\run_ort.ps1` | `algo/scripts/e2e/run_ort.ps1` | 系统 python/ORT 运行器；env 变量 + fallback |
| `F:\p1_e2e\scripts\env_check.ps1` | `algo/scripts/e2e/env_check.ps1` | env_check 启动器；脚本路径相对定位 |
| `F:\p1_e2e\scripts\build_dll.ps1` | `trt/scripts/build_dll.ps1` | DLL 构建；`-TrtRoot` / `-SourceDir` |
| `F:\p1_e2e\parity_tolerances.json` | `algo/configs/e2e/` 与 `trt/configs/e2e/` | 同一份容差，双仓各自可独立回归 |
| `F:\p1_e2e\lmr_infer_dll\p2_e2e_eval.py` | `trt/tools/e2e/p2_e2e_eval_defaults.diff` | 4 处机器默认路径的**建议 diff**（env 优先 + 原值 fallback），原文件未改 |

### 参数化约定

1. **环境变量优先、命令行覆盖、B 机原值仅作 fallback**：脚本内置默认值保持与原脚本完全一致，换机不改脚本。
2. 变量命名复用 env-datasets 约定：`LIMR_REPO_ROOT`、`LIMR_SRC`、`TRT_REPO_ROOT`、`PYTHON_VENV`、
   `PYTHON_SYSTEM`、`DATASETS_ROOT`（父目录；MVTec 根 = `DATASETS_ROOT\mvtec`）、`TRT_DIR`、`TRT_PY_DIR`、
   `ENGINES_ROOT`、`DELIVERY_ROOT`、`REPORTS_ROOT`、`PARITY_TOLERANCES`、`P2_EXPECTED_HEAD`。
3. 各脚本新增/保留的 CLI 覆盖（`--help` 可查）：

| 脚本 | CLI 覆盖 | 说明 |
| --- | --- | --- |
| `p2_formal_chain.py` | `--algo-repo --trt-repo --venv-python --sys-python --trt-root --trt-py-dir --engines-root --dataset-root --tolerances --scripts-dir` | `--dataset-root` 指 MVTec AD 根（含 `bottle/`） |
| `p2_delivery.py` | `--algo-repo --trt-repo --delivery-root --engines-root --reports-root --verify-report --venv-python --sys-python --trt-root --trt-py-dir` | 原 `--run-dir/--force` 不变 |
| `p2_aligned_parity.py` | `--trt-repo --trt-root --sys-python --harness`（保留 `--trt-py-dir` 等） | harness 默认 `<trt-repo>/p2_e2e_eval.py` |
| `p2_dump_val_scores.py` | `--dataset-root --algo-repo`（`--repo` 为别名） | 原参数语义不变 |
| `env_check.py` | `--algo-repo --trt-repo --venv-python --sys-python --trt-root --trt-py-dir --dataset-root --vs-cmake --vswhere`（保留 `--expected-head/--out-dir/--json-out/--md-out`） | label / FAIL 逻辑不变 |
| `verify_split_calibration.py` | `--algo-repo`（派生 `<root>/src`），原 `--repo-src/--dataset-root` 保留 | 证据字符串改为运行时解析值 |
| `run_venv.ps1` / `run_ort.ps1` / `env_check.ps1` | 无新增参数；读环境变量 + B 机 fallback | 保持原 `$args` 透传语义 |
| `build_dll.ps1` | `-TrtRoot <dir> -SourceDir <dir>` | 默认 `TRT_DIR` / `TRT_REPO_ROOT` / B 机原值 |

### 入仓步骤（建议，由 Lead 在集成阶段执行）

1. 算法仓库：`algo/tools/e2e/*` → `tools/e2e/`，`algo/tools/e2e/verify/` → `tools/e2e/verify/`，
   `algo/scripts/e2e/*` → `scripts/e2e/`，`algo/configs/e2e/parity_tolerances.json` → `configs/e2e/`。
2. TRT 仓库：`trt/scripts/build_dll.ps1` → `scripts/build_dll.ps1`，`trt/configs/e2e/parity_tolerances.json` →
   `configs/e2e/`；`trt/tools/e2e/p2_e2e_eval_defaults.diff` 作为**建议**应用（`git apply`，env 优先不改变现有行为）。
3. `env_check.py` 与 env-datasets 建议的 `run_env_check.py` 职责重叠：后者是机器级回归入口，前者是算法侧核验实现；
   两者参数语义一致（`--expected-head` / `--out-dir`）。入仓时可二选一，或保留 `env_check.py` 作为实现、
   `run_env_check.py` 作为入口；由 Lead 决定，勿同时提交两个同名入口。
4. 已在算法仓库 tracked 的 `tools/p2_runtime.py`、`tools/benchmark_protocol.py` 等无硬编码路径，可保留原位，
   也可随迁移移入 `tools/e2e/`（需同步 import 路径与测试）。

### 迁移后验证命令

```powershell
# 语法与 CLI（不执行真实训练/GPU）
C:\Python312\python.exe -m py_compile algo\tools\e2e\*.py algo\tools\e2e\verify\*.py
C:\Python312\python.exe algo\tools\e2e\p2_formal_chain.py --help
C:\Python312\python.exe algo\tools\e2e\p2_delivery.py --help
C:\Python312\python.exe algo\tools\e2e\p2_aligned_parity.py --help
C:\Python312\python.exe algo\tools\e2e\env_check.py --help
C:\Python312\python.exe algo\tools\e2e\verify\verify_split_calibration.py --help
C:\Python312\python.exe -c "import ast,pathlib; [ast.parse(p.read_text(encoding='utf-8')) for p in pathlib.Path('algo').rglob('*.py')]; print('AST OK')"

# 环境变量覆盖 smoke（不落盘、不需要 GPU）
$env:LIMR_REPO_ROOT='<algo-repo>'; $env:TRT_REPO_ROOT='<trt-repo>'
.\algo\scripts\e2e\run_venv.ps1 -h 2>$null   # 透传任意 python 脚本
```

### 注意事项

1. `.ps1` 必须 ASCII-only、PowerShell 5.1 兼容（原 P2 踩坑：BOM-less 中文注释按 GBK 解码会解析失败）。
2. `p2_e2e_eval_defaults.diff` 只做 4 处默认值环境变量化（`LMR_TRT_LIB`、`PARITY_TOLERANCES`、
   `LMR_TRT_LIB_GLOB`、`LIMR_SRC`），不改变任何默认行为；是否提交由 Lead 决定。
3. 所有路径参数化不改变原脚本输出：B 机默认值与原脚本逐字一致，未加参数时行为等价（仅 `env_check.py`
   markdown footer 的脚本路径改为运行时解析，属已知的展示差异）。
4. 本目录 `out/` 是 env-datasets 回归入口的运行产物（约 25 MB，含 `ref_patterns_672.npz`），不入库。
5. 草稿生成器 `_build_draft.py` 是临时的，可删除；不随迁移入仓。
### 本机验证（P3.6b 草稿树，2026-12-07 00:25–00:30，B 机只读运行）

| 检查 | 方式 | 结果 |
| --- | --- | --- |
| Python 语法 | `py_compile`（7 个迁移脚本） | 0 失败 |
| CLI `--help` | 6 个入口（formal_chain/delivery/aligned/dump/env_check/verify） | 全部 exit 0 |
| 环境变量覆盖 | 设置 fake `X:\` 路径后 import 断言 | `ALGO_REPO`/`TRT_REPO`/`TRT_BIN`/`HARNESS`/`DEFAULT_REPO_SRC`/`DATASET_ROOT`/`DEFAULT_OUTPUT` 全部取 env 值 |
| `.ps1` 语法 | `System.Management.Automation.Language.Parser` | 6 个 .ps1 解析错误 0；ASCII-only（nonASCII=0）；无 BOM |
| 编码 | 全部草稿文本文件 | UTF-8 无 BOM（0 个 BOM） |
| harness diff | 临时 git 仓库 `git apply --check` + `git apply` | 通过（1 file changed, 4 insertions, 4 deletions） |
| 原脚本未修改 | 12 个源文件字节数对比 | 全部一致 |
| env-datasets 文件 | 4 个文件 SHA256 对比 | 未变（`local.env.ps1`/`run_env_check.ps1`/`run_parity_regression.py`/`run_preprocess_regression.py`） |

说明：验证只做语法/CLI/参数解析 smoke，不执行训练、不加载 engine/DLL、不写仓库；
`out/` 下 JSON 来自 env-datasets 回归入口的既有运行结果，本迁移草稿未改动。