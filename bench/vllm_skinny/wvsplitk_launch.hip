// wvsplitk_launch.hip: vLLM's FP16 wvSplitK skinny-GEMM kernels (csrc/rocm/skinny_gemms.cuh), built
// outside vLLM and exported as one C function, so gemv_bandwidth.py times them like the other backends.
//
// The kernels are vLLM's, unchanged: build.sh fetches skinny_gemms.cuh at a pinned commit. This file
// only repeats vLLM's host-side choice for gfx11 (skinny_gemms_wvsplitk.cu, WVSPLIT_TILE_GENERIC with
// wave32 and 16 waves per group, A_CHUNK 8): the (YTILE, UNRL) tile from the per-CU row count and the
// kernel variant (sml_ / hf_ / big_) from how much of the activations fits in LDS.
//
// Y[N, M] = X[N, K] W[M, K]^T, in vLLM's names: M = weight rows, N = batch (1 to 5), W rows may be
// padded (ldW >= K), as vLLM allows on gfx11.
// vLLM is Apache-2.0; the tile rules below follow skinny_gemms_wvsplitk.cu at the pinned commit.
#include "skinny_gemms.cuh"

#ifdef _WIN32
#define WVS_EXPORT extern "C" __declspec(dllexport)
#else
#define WVS_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

template <int Y, int U, int N>
int launch(int variant, const half* W, const half* x, const half* bias, int Bx, int By, half* y, int M, int K, int ldW, int cu,
           hipStream_t s) {
  constexpr int THRDS = 32, WVPRGRP = 16, AC = 8;
  dim3 grid(cu), block(THRDS, WVPRGRP);
  const int wv = mindiv(M, cu * Y, WVPRGRP);
  // same argument order as vLLM's launcher: (K, Kap, Kbp, M, Bx, By, a, b, bias, c, wvPrGrp, CuCount)
  if (variant == 0)
    wvSplitK_hf_sml_<half, THRDS, Y, WVPRGRP, AC, U, N><<<grid, block, 0, s>>>(K, ldW, K, M, Bx, By, W, x, bias, y, wv, cu);
  else if (variant == 1)
    wvSplitK_hf_<half, THRDS, Y, WVPRGRP, AC, U, N><<<grid, block, 0, s>>>(K, ldW, K, M, Bx, By, W, x, bias, y, wv, cu);
  else
    wvSplitK_hf_big_<half, THRDS, Y, WVPRGRP, AC, U, N><<<grid, block, 0, s>>>(K, ldW, K, M, Bx, By, W, x, bias, y, wv, cu);
  return (int)hipGetLastError();
}

template <int N>
int launch_n(int yu, int variant, const half* W, const half* x, const half* b, int Bx, int By, half* y, int M, int K, int ldW,
             int cu, hipStream_t s) {
  switch (yu) {
    case 14: return launch<1, 4, N>(variant, W, x, b, Bx, By, y, M, K, ldW, cu, s);
    case 22: return launch<2, 2, N>(variant, W, x, b, Bx, By, y, M, K, ldW, cu, s);
    case 32: return launch<3, 2, N>(variant, W, x, b, Bx, By, y, M, K, ldW, cu, s);
    case 41: return launch<4, 1, N>(variant, W, x, b, Bx, By, y, M, K, ldW, cu, s);
    default: return launch<4, 2, N>(variant, W, x, b, Bx, By, y, M, K, ldW, cu, s);
  }
}

}  // namespace

// Returns a HIP error code (0 = ok). choice_out (optional) receives YTILE * 100 + UNRL * 10 + variant
// (variant 0 = sml_, 1 = hf_, 2 = big_), to record which vLLM kernel ran.
// bias (optional, may be null) is added once per output as vLLM does: element (n, m) reads
// bias[m % Bx + (n % By) * Bx], so Bx = M, By = 1 is a [M] bias and Bx = M, By = N a [N, M] one.
WVS_EXPORT int vllm_wvsplitk_f16_bias(const void* W, const void* x, const void* bias, int Bx, int By, void* y, int M, int K,
                                      int ldW, int N, int cu, void* stream, int* choice_out) {
  if (N < 1 || N > 5 || K % 8 != 0) return -1;
  const int sYT = (M + cu * 4 - 1) / (cu * 4);
  const int max_lds_len = get_lds_size() / 2;
  const bool fit_lds = K * N <= max_lds_len;
  int yu;  // WVSPLIT_TILE_GENERIC for THRDS = 32, FP16
  if (sYT <= 1) yu = 14;
  else if (N == 1 || !fit_lds || sYT <= 8) yu = 22;
  else if (sYT <= 12) yu = 32;
  else if (N == 4) yu = 41;
  else yu = 42;
  const int ytile = yu / 10;
  const int variant = (fit_lds && M % ytile == 0) ? 0 : (K * N <= max_lds_len * 1.2 ? 1 : 2);
  if (choice_out) *choice_out = yu * 10 + variant;
  const half *w = (const half*)W, *a = (const half*)x, *b = (const half*)bias;
  half* c = (half*)y;
  hipStream_t s = (hipStream_t)stream;
  switch (N) {
    case 1: return launch_n<1>(yu, variant, w, a, b, Bx, By, c, M, K, ldW, cu, s);
    case 2: return launch_n<2>(yu, variant, w, a, b, Bx, By, c, M, K, ldW, cu, s);
    case 3: return launch_n<3>(yu, variant, w, a, b, Bx, By, c, M, K, ldW, cu, s);
    case 4: return launch_n<4>(yu, variant, w, a, b, Bx, By, c, M, K, ldW, cu, s);
    default: return launch_n<5>(yu, variant, w, a, b, Bx, By, c, M, K, ldW, cu, s);
  }
}

WVS_EXPORT int vllm_wvsplitk_f16(const void* W, const void* x, void* y, int M, int K, int ldW, int N, int cu, void* stream,
                                 int* choice_out) {
  return vllm_wvsplitk_f16_bias(W, x, nullptr, 1, 1, y, M, K, ldW, N, cu, stream, choice_out);
}
