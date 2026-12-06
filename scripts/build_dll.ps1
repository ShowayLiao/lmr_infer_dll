# E2E deployment DLL build entry (parameterized draft; source: F:\p1_e2e\scripts\build_dll.ps1).
# Builds lmr_infer.dll (TensorRT 11.1 / CUDA 12.4 / VS2022). Machine paths come from
# parameters or environment variables, falling back to the legacy B-machine values:
#   TRT_DIR, TRT_REPO_ROOT, VS_CMAKE
# Usage: .\build_dll.ps1 [-TrtRoot <dir>] [-SourceDir <dir>]
# Output: <SourceDir>\build\Release\lmr_infer.dll
# Build artifacts go to the worktree build/ directory (generated, not committed); no source modification.
# EAP=Continue: cmake/nvcc write warnings to stderr; PowerShell 5.1 would turn them into terminating
# errors under Stop. Failures are checked explicitly via $LASTEXITCODE.
param(
    [string]$TrtRoot = $(if ($env:TRT_DIR) { $env:TRT_DIR } else { 'C:\deps\TensorRT-11.1.0.106' }),
    [string]$SourceDir = $(if ($env:TRT_REPO_ROOT) { $env:TRT_REPO_ROOT } else { 'F:\p1_e2e\lmr_infer_dll' })
)
$ErrorActionPreference = 'Continue'

$trtBin = Join-Path $TrtRoot 'bin'
$trtLib = Join-Path $TrtRoot 'lib'
$src = $SourceDir
$build = Join-Path $src 'build'

$vsCmake = if ($env:VS_CMAKE) { $env:VS_CMAKE } else { 'C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe' }
$cmake = $null
if (Test-Path -LiteralPath $vsCmake) {
    $cmake = $vsCmake
} else {
    $cmd = Get-Command cmake -ErrorAction SilentlyContinue
    if ($cmd) {
        Write-Warning "VS-bundled cmake not found; falling back to $($cmd.Source) (may not support VS17 generator)"
        $cmake = $cmd.Source
    } else {
        Write-Error "cmake not found (neither VS-bundled nor on PATH)"
        exit 1
    }
}
if (-not (Test-Path -LiteralPath (Join-Path $src 'CMakeLists.txt'))) {
    Write-Error "CMakeLists.txt not found: $src"
    exit 1
}
if (-not (Test-Path -LiteralPath $trtBin)) {
    Write-Error "TensorRT directory not found: $TrtRoot"
    exit 1
}

# TRT/CUDA runtime DLL lookup; lib only supplies import libraries.
$env:PATH = "$trtBin;$trtLib;" + $env:PATH

$trtDirCMake = $TrtRoot -replace '\\', '/'
Write-Host "== cmake configure =="
& $cmake -S $src -B $build -G 'Visual Studio 17 2022' -A x64 -DCMAKE_CUDA_ARCHITECTURES=86 "-DTRT_DIR=$trtDirCMake"
if ($LASTEXITCODE -ne 0) { Write-Error "cmake configure failed (exit $LASTEXITCODE)"; exit $LASTEXITCODE }

Write-Host "== cmake build (Release) =="
& $cmake --build $build --config Release
if ($LASTEXITCODE -ne 0) { Write-Error "cmake build failed (exit $LASTEXITCODE)"; exit $LASTEXITCODE }

$dll = Join-Path $build 'Release\lmr_infer.dll'
if (-not (Test-Path -LiteralPath $dll)) {
    Write-Error "Build finished but DLL not found: $dll"
    exit 1
}
$item = Get-Item -LiteralPath $dll
$hash = Get-FileHash -LiteralPath $dll -Algorithm SHA256
Write-Host "DLL_PATH=$($item.FullName)"
Write-Host "DLL_SIZE_BYTES=$($item.Length)"
Write-Host "DLL_MTIME=$($item.LastWriteTime.ToString('yyyy-MM-dd HH:mm:ss'))"
Write-Host "DLL_SHA256=$($hash.Hash)"
exit 0
