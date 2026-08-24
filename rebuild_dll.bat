@echo off
REM Rebuild lmr_infer.dll (x64 Release) for the standalone test.
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
msbuild "%~dp0build\lmr_infer.vcxproj" /p:Configuration=Release /p:Platform=x64 /m /nologo
echo.
echo msbuild exit: %errorlevel%
