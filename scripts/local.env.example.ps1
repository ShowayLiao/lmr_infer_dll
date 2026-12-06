# local.env.ps1 - machine-local configuration for the P3 E2E regression entries.
#
# This file is a TEMPLATE. Copy it to scripts/local.env.ps1 on each machine and
# edit ONLY the values marked EDIT below. Do not commit real machine paths.
#
# Usage:
#   . F:\p1_e2e\p3_tools_draft\local.env.ps1
#   $env:LIMR_REPO_ROOT                      # now set for the current process
#   .\run_env_check.ps1 -Config F:\p1_e2e\p3_tools_draft\local.env.ps1
#
# Conventions:
#   * ASCII-only file: Windows PowerShell 5.1 decodes BOM-less files as ANSI/GBK.
#   * Absolute Windows paths, no trailing backslash.
#   * Values are exported via $env: so child processes inherit them.
#   * Empty string means "not configured"; the entry scripts treat that as a
#     skipped/optional value where documented.
#
# Two complete profiles are provided: EXAMPLE A (the current B-box) is active;
# EXAMPLE B (a new machine) is commented out. Comment A and uncomment B when
# bringing up a new host, and update the expected HEAD prefixes.

# ===========================================================================
# EXAMPLE A - current B-box (Windows 11, RTX 3060 12GB, 2026-12-07)
# ===========================================================================
$env:E2E_MACHINE_NAME  = 'B-box-rtx3060'
$env:LIMR_REPO_ROOT    = 'F:\p1_e2e\LiMR-'                        # EDIT: algorithm repo/worktree root
$env:LIMR_SRC          = 'F:\p1_e2e\LiMR-\src'                    # EDIT: import root (contains anomalib\)
$env:TRT_REPO_ROOT     = 'F:\p1_e2e\lmr_infer_dll'                # EDIT: TensorRT repo root
$env:PYTHON_VENV       = 'H:\LiMR-\.venv\Scripts\python.exe'      # EDIT: training/validation python
$env:PYTHON_SYSTEM     = 'C:\Python312\python.exe'                # EDIT: ONNX Runtime validation python
$env:DATASETS_ROOT     = 'H:\LiMR-\datasets'                      # EDIT: dataset root (not in git)
$env:TRT_DIR           = 'C:\deps\TensorRT-11.1.0.106'            # EDIT: TensorRT install root (DLLs in bin\)
$env:CUDA_DIR          = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4'  # EDIT
$env:VS_CMAKE         = 'C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'  # EDIT: '' = use cmake from PATH
$env:TRT_PY_DIR        = 'F:\p1_e2e\lmr_infer_dll\run_1120\_trtpy'  # EDIT: tensorrt python binding dir
$env:OUTPUT_ROOT       = 'F:\p1_e2e\runs'                         # EDIT: run output root
$env:REPORTS_ROOT      = 'F:\p1_e2e\reports'                      # EDIT: regression report root
$env:ENGINES_ROOT      = 'F:\p1_e2e\engines'                      # EDIT: .engine root
$env:DELIVERY_ROOT     = 'F:\p1_e2e\delivery'                     # EDIT: delivery root
$env:P2_EXPECTED_HEAD  = 'f2d96bea'                               # EDIT: expected algorithm HEAD prefix (8-12 chars)
$env:TRT_EXPECTED_HEAD = '657569c8'                               # EDIT: expected TRT repo HEAD prefix (8-12 chars)
$env:PARITY_TOLERANCES = 'F:\p1_e2e\parity_tolerances.json'       # EDIT: frozen tolerance file
$env:ENV_CHECK_PY      = 'F:\p1_e2e\env_check.py'                 # EDIT: environment checker script
$env:PARITY_NPZ_DIR    = 'F:\p1_e2e\runs\p2_formal_bottle_672_20261206_200256\parity'  # EDIT: npz dir for parity regression
$env:PREPROCESS_JSON   = 'F:\p1_e2e\runs\p2_formal_bottle_672_20261206_200256\benchmark_preprocess.json'  # EDIT: optional
$env:PREPROCESS_ENGINE = 'F:\p1_e2e\engines\p2_formal_p2_formal_bottle_672_20261206_200256_deploy.engine'  # EDIT: optional
$env:E2E_WANDB_MODE    = 'offline'
$env:PYTHONIOENCODING  = 'utf-8'

# ===========================================================================
# EXAMPLE B - new machine (uncomment, edit, and comment out EXAMPLE A)
# ===========================================================================
# $env:E2E_MACHINE_NAME  = 'new-box'
# $env:LIMR_REPO_ROOT    = 'D:\e2e\LiMR-'
# $env:LIMR_SRC          = 'D:\e2e\LiMR-\src'
# $env:TRT_REPO_ROOT     = 'D:\e2e\lmr_infer_dll'
# $env:PYTHON_VENV       = 'D:\venvs\limr-venv\Scripts\python.exe'
# $env:PYTHON_SYSTEM     = 'C:\Python312\python.exe'
# $env:DATASETS_ROOT     = 'D:\datasets'
# $env:TRT_DIR           = 'C:\deps\TensorRT-11.1.0.106'
# $env:CUDA_DIR          = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4'
# $env:VS_CMAKE         = 'C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
# $env:TRT_PY_DIR        = 'D:\e2e\lmr_infer_dll\run_1120\_trtpy'
# $env:OUTPUT_ROOT       = 'E:\e2e\runs'
# $env:REPORTS_ROOT      = 'E:\e2e\reports'
# $env:ENGINES_ROOT      = 'E:\e2e\engines'
# $env:DELIVERY_ROOT     = 'E:\e2e\delivery'
# $env:P2_EXPECTED_HEAD  = '<ALGO_COMMIT_PREFIX>'
# $env:TRT_EXPECTED_HEAD = '<TRT_COMMIT_PREFIX>'
# $env:PARITY_TOLERANCES = 'D:\e2e\lmr_infer_dll\tools\e2e\parity_tolerances.json'
# $env:ENV_CHECK_PY      = 'D:\e2e\env_check.py'
# $env:PARITY_NPZ_DIR    = 'E:\e2e\runs\<RUN_ID>\parity'
# $env:PREPROCESS_JSON   = 'E:\e2e\runs\<RUN_ID>\benchmark_preprocess.json'
# $env:PREPROCESS_ENGINE = 'E:\e2e\engines\<RUN_ID>_deploy.engine'
# $env:E2E_WANDB_MODE    = 'offline'
# $env:PYTHONIOENCODING  = 'utf-8'
