#!/bin/bash
# Build and run wvsplitk_bias_check under Linux or WSL2 (ROCm 7.2.4, gfx1100).
#   wvsplitk_bias_check.sh <dir with skinny_gemms.cuh> <out dir>
# skinny_gemms.cuh is vLLM's (csrc/rocm), the copy build.bat fetches at commit c75d81d160; nothing
# from vLLM is kept in this repo.
set -e
V=$1; O=$2; H=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$O/rocm"
# same layout as build.bat: the header in rocm/, its ../dispatch_utils.h from the stubs
cp "$V/skinny_gemms.cuh" "$O/rocm/"; cp "$H/stubs/dispatch_utils.h" "$O/"
/opt/rocm-7.2.4/bin/hipcc --offload-arch=gfx1100 -O3 -std=c++17 -I"$H/stubs" -I"$O/rocm" \
  "$H/wvsplitk_launch.hip" "$H/wvsplitk_bias_check.cpp" -o "$O/wvsplitk_bias_check"
sha256sum "$V/skinny_gemms.cuh" > "$O/skinny_gemms_sha256.txt"
"$O/wvsplitk_bias_check"
