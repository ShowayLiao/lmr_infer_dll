<#
.SYNOPSIS
    P3 regression entry: machine-level environment check.

.DESCRIPTION
    Loads a local.env.ps1 profile, validates the configured paths, runs the
    environment checker (env_check.py), parses its JSON result and writes a
    compact summary JSON. Exit codes: 0 = PASS, 2 = WARN, 1 = FAIL.

    WARN covers: env_check.py produced warnings, optional paths are missing, or
    the runtime check was skipped. FAIL covers: invalid/missing required paths,
    interpreter/import mismatch, tensorrt binding missing, or issues reported by
    env_check.py.

.PARAMETER Config
    Path to a local.env.ps1 profile. Default: local.env.ps1 next to this script.

.PARAMETER OutDir
    Output directory for env_check.json/.md and the summary.
    Default: <script dir>\out\env_check.

.PARAMETER ExpectedHead
    Expected algorithm worktree HEAD prefix. Default: $env:P2_EXPECTED_HEAD.

.PARAMETER SkipRuntime
    Only validate the configuration and file layout; do not run env_check.py.

.PARAMETER SkipGpu
    Passed through to env_check.py as --skip-gpu (reserved for headless hosts).

.EXAMPLE
    .\run_env_check.ps1
    .\run_env_check.ps1 -Config D:\e2e\scripts\local.env.ps1 -OutDir D:\e2e\out
#>
[CmdletBinding()]
param(
    [string]$Config,
    [string]$OutDir,
    [string]$ExpectedHead,
    [switch]$SkipRuntime,
    [switch]$SkipGpu
)

$ErrorActionPreference = 'Continue'

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $OutDir) { $OutDir = Join-Path $scriptDir 'out\env_check' }
if (-not $Config) { $Config = Join-Path $scriptDir 'local.env.ps1' }

$issues = @()
$warnings = @()

if (-not (Test-Path -LiteralPath $Config)) {
    Write-Host "FAIL: config file not found: $Config"
    exit 1
}
. $Config

function Get-EnvValue([string]$name) { return [Environment]::GetEnvironmentVariable($name) }

$requiredVars = @('LIMR_REPO_ROOT', 'LIMR_SRC', 'TRT_REPO_ROOT', 'PYTHON_VENV', 'PYTHON_SYSTEM')
foreach ($name in $requiredVars) {
    $value = Get-EnvValue $name
    if ([string]::IsNullOrWhiteSpace($value)) {
        $issues += "missing environment variable: $name"
    } elseif (-not (Test-Path -LiteralPath $value)) {
        $issues += "path does not exist: $name = $value"
    }
}

$optionalVars = @('DATASETS_ROOT', 'TRT_DIR', 'CUDA_DIR', 'TRT_PY_DIR', 'PARITY_TOLERANCES',
                  'ENV_CHECK_PY', 'PARITY_NPZ_DIR', 'PREPROCESS_JSON', 'PREPROCESS_ENGINE')
foreach ($name in $optionalVars) {
    $value = Get-EnvValue $name
    if ([string]::IsNullOrWhiteSpace($value)) {
        $warnings += "optional variable is empty: $name"
    } elseif (-not (Test-Path -LiteralPath $value)) {
        $warnings += "optional path does not exist: $name = $value"
    }
}

$machine = Get-EnvValue 'E2E_MACHINE_NAME'
if ([string]::IsNullOrWhiteSpace($machine)) { $machine = 'unknown' }
$envCheckExit = $null
$envCheckOk = $null
$envCheckIssues = 0
$envCheckWarnings = 0
$envCheckWarningList = @()
$envCheckJson = Join-Path $OutDir 'env_check.json'

if (-not $SkipRuntime) {
    $envCheckPy = Get-EnvValue 'ENV_CHECK_PY'
    $sysPython = Get-EnvValue 'PYTHON_SYSTEM'
    if ([string]::IsNullOrWhiteSpace($envCheckPy) -or -not (Test-Path -LiteralPath $envCheckPy)) {
        $issues += "env_check.py not found; set ENV_CHECK_PY"
    } elseif ([string]::IsNullOrWhiteSpace($sysPython) -or -not (Test-Path -LiteralPath $sysPython)) {
        $issues += "system python not found; set PYTHON_SYSTEM"
    } else {
        $trtDir = Get-EnvValue 'TRT_DIR'
        $trtPyDir = Get-EnvValue 'TRT_PY_DIR'
        if ($trtDir -and (Test-Path -LiteralPath $trtDir)) {
            $env:PATH = (Join-Path $trtDir 'bin') + ';' + (Join-Path $trtDir 'lib') + ';' + $env:PATH
        }
        if ($trtPyDir -and (Test-Path -LiteralPath $trtPyDir)) {
            if ($env:PYTHONPATH) { $env:PYTHONPATH = $trtPyDir + ';' + $env:PYTHONPATH }
            else { $env:PYTHONPATH = $trtPyDir }
        }
        New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
        if (-not $ExpectedHead) { $ExpectedHead = Get-EnvValue 'P2_EXPECTED_HEAD' }
        $checkArgs = @($envCheckPy, '--out-dir', $OutDir)
        if ($ExpectedHead) { $checkArgs += @('--expected-head', $ExpectedHead) }
        if ($SkipGpu) { $checkArgs += '--skip-gpu' }
        Write-Host ("RUN: {0} {1}" -f $sysPython, ($checkArgs -join ' '))
        & $sysPython @checkArgs
        $envCheckExit = $LASTEXITCODE
        if (Test-Path -LiteralPath $envCheckJson) {
            try {
                $jsonTextRead = [System.IO.File]::ReadAllText($envCheckJson, [System.Text.Encoding]::UTF8)
                $doc = $jsonTextRead | ConvertFrom-Json
                $envCheckOk = [bool]$doc.ok
                $envCheckIssues = @($doc.issues).Count
                $envCheckWarnings = @($doc.warnings).Count
                $envCheckWarningList = @($doc.warnings | ForEach-Object { [string]$_ })
            } catch {
                $issues += "failed to parse env_check.json: $($_.Exception.Message)"
            }
        } else {
            $issues += "env_check.json not produced at $envCheckJson"
        }
        if ($null -ne $envCheckExit -and $envCheckExit -ne 0) {
            $issues += "env_check.py exited with code $envCheckExit"
        }
        if ($envCheckIssues -gt 0) {
            $issues += "env_check.py reported $envCheckIssues issue(s)"
        }
        if ($envCheckWarnings -gt 0) {
            $warnings += "env_check.py reported $envCheckWarnings warning(s)"
        }
    }
}

$status = 'PASS'
$exitCode = 0
if ($issues.Count -gt 0) { $status = 'FAIL'; $exitCode = 1 }
elseif ($warnings.Count -gt 0) { $status = 'WARN'; $exitCode = 2 }

$created = (Get-Date).ToString('o')
$summary = [ordered]@{
    tool            = 'run_env_check'
    version         = 'p3-v1'
    created_at      = $created
    machine         = $machine
    config          = (Resolve-Path -LiteralPath $Config).Path
    out_dir         = $OutDir
    expected_head   = $ExpectedHead
    skip_runtime    = [bool]$SkipRuntime
    status          = $status
    exit_code       = $exitCode
    env_check_exit  = $envCheckExit
    env_check_ok    = $envCheckOk
    env_check_issues   = $envCheckIssues
    env_check_warnings = $envCheckWarnings
    issues          = $issues
    warnings        = $warnings
    env_check_warnings_detail = $envCheckWarningList
    env_check_json  = $envCheckJson
}
$summaryPath = Join-Path $OutDir 'run_env_check_summary.json'
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$jsonText = $summary | ConvertTo-Json -Depth 8
[System.IO.File]::WriteAllText($summaryPath, $jsonText + [Environment]::NewLine, (New-Object System.Text.UTF8Encoding($false)))

Write-Host "ENV CHECK SUMMARY: $status (exit $exitCode)"
Write-Host "  machine: $machine"
Write-Host "  issues : $($issues.Count)"
foreach ($item in $issues) { Write-Host "    - $item" }
Write-Host "  warns  : $($warnings.Count)"
foreach ($item in $warnings) { Write-Host "    - $item" }
Write-Host "  summary: $summaryPath"
exit $exitCode
