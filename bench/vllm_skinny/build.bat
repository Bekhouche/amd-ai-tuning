@echo off
rem Build vLLM's wvSplitK kernels into vllm_skinny.dll for gfx1100 (Windows, pip ROCm SDK, see notes section 12).
rem   build.bat <rocm_sdk_devel dir> <out dir>
rem Fetches csrc/rocm/skinny_gemms.cuh at the pinned vLLM commit; nothing from vLLM is kept in this repo.
setlocal
set "D=%~1"
set "O=%~2"
set "VLLM_COMMIT=c75d81d160"
set "H=%~dp0"
set "PATH=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer;%PATH%"
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if not exist "%O%\rocm" mkdir "%O%\rocm"
curl -sSfL -o "%O%\rocm\skinny_gemms.cuh" https://raw.githubusercontent.com/vllm-project/vllm/%VLLM_COMMIT%/csrc/rocm/skinny_gemms.cuh || exit /b 1
copy /y "%H%stubs\dispatch_utils.h" "%O%\dispatch_utils.h" >nul
rem msvc_shim: see notes section 11 (MSVC 14.51 <cmath> against clang's HIP math wrapper)
"%D%\lib\llvm\bin\clang++.exe" -x hip --offload-arch=gfx1100 -O3 -std=c++17 -shared ^
  -I"%H%..\msvc_shim" -I"%H%stubs" -I"%O%\rocm" --rocm-path="%D%" --rocm-device-lib-path="%D%\lib\llvm\amdgcn\bitcode" ^
  "%H%wvsplitk_launch.hip" -L"%D%\lib" -lamdhip64 -o "%O%\vllm_skinny.dll"
