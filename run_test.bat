@echo off
REM Run lmr_infer.dll smoke test. Usage: run_test.bat [engine.engine]
REM If no engine path given, uses the known LiMR engine.
setlocal

REM Add TensorRT + CUDA runtime DLL dirs to PATH (required to load lmr_infer.dll's deps)
set "PATH=C:\deps\TensorRT-11.1.0.106\bin;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin;%PATH%"

set "EXE=%~dp0build\Release\test_limr_dll.exe"
set "ENGINE=%~1"
if "%ENGINE%"=="" set "ENGINE=%~dp0..\LiMR_cpp\input\model\limr_aebads.fp32.224x224.onnx-b6b2f94351829c20.engine"

if not exist "%EXE%" (
    echo [ERROR] test_limr_dll.exe not found: %EXE%
    echo Build it first: cmake --build build --config Release --target test_limr_dll
    exit /b 1
)
if not exist "%ENGINE%" (
    echo [ERROR] engine not found: %ENGINE%
    echo Pass a valid .engine path: run_test.bat path\to\model.engine
    exit /b 1
)

echo Running: %EXE% %ENGINE%
"%EXE%" "%ENGINE%"

echo.
echo exit code: %errorlevel%
endlocal
