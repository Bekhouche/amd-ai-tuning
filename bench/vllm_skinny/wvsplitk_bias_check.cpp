// wvsplitk_bias_check.cpp: is vLLM's wvSplitK bias added exactly once? (William, 669 #4)
//
// For each shape, batch N = 1 to 5 and bias layout, runs vLLM's FP16 wvSplitK (wvsplitk_launch.hip)
// with and without a nonzero bias and checks:
//   once:  max |y_bias - (y_nobias + bias)|, which isolates the bias from the dot-product rounding
//          (an implementation that adds the bias in every partial sum fails it by (S - 1) x bias);
//   ref:   max |y_bias - ref| / max |ref|, ref = FP64 host product of the same FP16 inputs plus bias.
// Bias layouts as vLLM passes them: [M] (Bx = M, By = 1) and [N, M] (Bx = M, By = N), plus zero bias.
// Build (Linux/WSL2): see wvsplitk_bias_check.sh.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

extern "C" int vllm_wvsplitk_f16_bias(const void* W, const void* x, const void* bias, int Bx, int By, void* y, int M,
                                      int K, int ldW, int N, int cu, void* stream, int* choice_out);

#define CK(e)                                                                    \
  do {                                                                           \
    hipError_t r_ = (e);                                                         \
    if (r_ != hipSuccess) {                                                      \
      fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(r_)); \
      return 2;                                                                  \
    }                                                                            \
  } while (0)

int main() {
  hipDeviceProp_t p;
  CK(hipGetDeviceProperties(&p, 0));
  const int cu = p.multiProcessorCount;
  printf("device %s, %s, multiProcessorCount %d\n", p.name, p.gcnArchName, cu);
  // M x K: Llama-3-8B q/o, gate/up, down; Qwen2-7B q_proj and k/v_proj (which carry a bias); odd M
  const int shapes[][2] = {{4096, 4096}, {14336, 4096}, {4096, 14336}, {3584, 3584}, {512, 3584}, {4097, 4104}};
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> u(-1.f, 1.f), ub(-8.f, 8.f);
  int fails = 0, cases = 0;
  printf("%6s %6s %2s %-6s %6s %10s %10s %10s\n", "M", "K", "N", "bias", "kernel", "max|b|", "once_err", "ref_rel");
  for (auto& sh : shapes) {
    const int M = sh[0], K = sh[1];
    std::vector<__half> W((size_t)M * K), x((size_t)5 * K), b((size_t)5 * M);
    for (auto& v : W) v = __float2half(u(rng));
    for (auto& v : x) v = __float2half(u(rng));
    for (auto& v : b) v = __float2half(ub(rng));
    __half *dW, *dx, *db, *dz, *dy0, *dy1;
    CK(hipMalloc(&dW, W.size() * 2));
    CK(hipMalloc(&dx, x.size() * 2));
    CK(hipMalloc(&db, b.size() * 2));
    CK(hipMalloc(&dz, b.size() * 2));
    CK(hipMalloc(&dy0, (size_t)5 * M * 2));
    CK(hipMalloc(&dy1, (size_t)5 * M * 2));
    CK(hipMemcpy(dW, W.data(), W.size() * 2, hipMemcpyHostToDevice));
    CK(hipMemcpy(dx, x.data(), x.size() * 2, hipMemcpyHostToDevice));
    CK(hipMemcpy(db, b.data(), b.size() * 2, hipMemcpyHostToDevice));
    CK(hipMemset(dz, 0, b.size() * 2));
    // FP64 dot products of the FP16 inputs, shared by all bias layouts
    std::vector<double> dot((size_t)5 * M);
    for (int n = 0; n < 5; n++)
      for (int m = 0; m < M; m++) {
        double s = 0;
        for (int k = 0; k < K; k++) s += (double)__half2float(x[(size_t)n * K + k]) * __half2float(W[(size_t)m * K + k]);
        dot[(size_t)n * M + m] = s;
      }
    for (int N = 1; N <= 5; N++) {
      int ch = 0;
      if (vllm_wvsplitk_f16_bias(dW, dx, nullptr, 1, 1, dy0, M, K, K, N, cu, nullptr, &ch)) return 3;
      for (int layout = 0; layout < 3; layout++) {  // 0 zero [M], 1 [M], 2 [N, M]
        const int Bx = M, By = layout == 2 ? N : 1;
        const __half* bias = layout == 0 ? dz : db;
        if (vllm_wvsplitk_f16_bias(dW, dx, bias, Bx, By, dy1, M, K, K, N, cu, nullptr, &ch)) return 3;
        CK(hipDeviceSynchronize());
        std::vector<__half> y0((size_t)N * M), y1((size_t)N * M);
        CK(hipMemcpy(y0.data(), dy0, y0.size() * 2, hipMemcpyDeviceToHost));
        CK(hipMemcpy(y1.data(), dy1, y1.size() * 2, hipMemcpyDeviceToHost));
        double once = 0, rerr = 0, rmax = 0, bmax = 0;
        bool bad_once = false;
        for (int n = 0; n < N; n++)
          for (int m = 0; m < M; m++) {
            const double bv = layout == 0 ? 0.0 : (double)__half2float(b[(size_t)(n % By) * Bx + m % Bx]);
            const double v1 = __half2float(y1[(size_t)n * M + m]), v0 = __half2float(y0[(size_t)n * M + m]);
            const double ref = dot[(size_t)n * M + m] + bv;
            const double e = std::fabs(v1 - (v0 + bv));
            // allowed: the FP16 rounding of y_bias and of y_nobias, half an ulp each (ulp <= |v| / 1024)
            if (e > (std::fabs(v0) + std::fabs(v1)) / 2048.0 * 1.01 + 1e-4) bad_once = true;
            once = std::fmax(once, e);
            rerr = std::fmax(rerr, std::fabs(v1 - ref));
            rmax = std::fmax(rmax, std::fabs(ref));
            bmax = std::fmax(bmax, std::fabs(bv));
          }
        const double rel = rerr / rmax;
        const bool fail = bad_once || rel > 2e-3;
        fails += fail;
        cases++;
        static const char* names[] = {"zero", "[M]", "[N,M]"};
        static const char* var[] = {"sml_", "hf_", "big_"};
        printf("%6d %6d %2d %-6s %d%d/%-4s %10.3f %10.5f %10.2e%s\n", M, K, N, names[layout], ch / 100, ch / 10 % 10,
               var[ch % 10], bmax, once, rel, fail ? "  FAIL" : "");
      }
    }
    hipFree(dW), hipFree(dx), hipFree(db), hipFree(dz), hipFree(dy0), hipFree(dy1);
  }
  printf("%d cases, %d failed\n", cases, fails);
  return fails ? 1 : 0;
}
