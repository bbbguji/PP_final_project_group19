@echo off
REM Build all CUDA programs.  Usage (from the repo root):  scripts\build_cuda.bat
REM
REM  * nvcc on Windows needs the MSVC host compiler -> load the VS 2022 x64 environment first.
REM  * nvcc breaks on non-ASCII paths (e.g. C:\college\...\) because some Big5 characters
REM    contain the byte 0x5C ('\').  We therefore map the repo to a temporary drive letter
REM    with SUBST and build from there.
setlocal EnableDelayedExpansion
set "REPO=%~dp0.."
pushd "%REPO%" || exit /b 1
set "REPO=%CD%"
popd

set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR (
    echo [build_cuda] Visual Studio not found. Install VS 2022 with "Desktop development with C++".
    exit /b 1
)
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1

REM pick a free drive letter
set "DRV="
for %%d in (K L M N O P Q R S T U V W X Y Z) do (
    if not defined DRV if not exist %%d:\ set "DRV=%%d:"
)
if not defined DRV ( echo [build_cuda] no free drive letter & exit /b 1 )
subst %DRV% "%REPO%" || exit /b 1
pushd %DRV%\
if not exist bin mkdir bin

REM -arch=sm_89 : RTX 4060 (Ada).  /utf-8 /wd4819 : silence code-page warnings on zh-TW Windows.
set NVFLAGS=-O3 -std=c++17 -arch=sm_89 -Iinclude -Xcompiler "/utf-8 /wd4819" -lineinfo
set RC=0

echo [build_cuda] bin\cuda_naive.exe
nvcc %NVFLAGS% src\cuda\naive.cu -o bin\cuda_naive.exe || set RC=1

REM Variant without the FP64 diagnostic, for the "no FP64 instruction in the FP32 kernel"
REM check described in docs/profiling.md.
if !RC!==0 (
    echo [build_cuda] bin\cuda_naive_nodiag.exe
    nvcc %NVFLAGS% -DKERR_NO_DIAG src\cuda\naive.cu -o bin\cuda_naive_nodiag.exe || set RC=1
)

if !RC!==0 (
    echo [build_cuda] bin\cuda_sched.exe
    nvcc %NVFLAGS% src\cuda\sched.cu -o bin\cuda_sched.exe || set RC=1
)

if !RC!==0 (
    echo [build_cuda] bin\flops_gpu.exe
    nvcc %NVFLAGS% src\micro\flops_gpu.cu -o bin\flops_gpu.exe || set RC=1
)

del /q bin\*.exp bin\*.lib 2>nul
popd
subst %DRV% /d
if !RC!==0 ( echo [build_cuda] done ) else ( echo [build_cuda] FAILED )
exit /b !RC!
