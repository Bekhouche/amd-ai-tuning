// wmma_gfx12.hip: WMMA issue-rate kernels for RDNA4 (gfx12, wave32).
//
// Device-only source: no HIP headers, so it builds the same way on Windows and
// Linux. Compile to a code object and launch with wmma_peak.py:
//
//   clang -x hip --offload-arch=gfx1201 --offload-device-only -nogpuinc \
//         -nohipwrapperinc -nogpulib -O3 -o wmma_gfx1201.hsaco wmma_gfx12.hip
//
// Each wave holds NACC independent accumulator chains in registers and issues
// WMMA back to back, with no memory traffic in the loop. Two kernels per case:
//   <case>      throughput: the whole GPU, timed by the host  -> TFLOPS
//   <case>_cyc  each wave reads the shader cycle counter around its loop and
//               writes the elapsed cycles  -> cycles per WMMA, clock-independent
// The cycle count is what tells a rate cap apart from a lower clock.

#define KERNEL extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(1, 1024)))
#define DEV static __attribute__((device)) inline

// gfx12: A and B hold 8 elements per lane (16-bit types) or 2 ints (8-bit types).
typedef _Float16 half8   __attribute__((ext_vector_type(8)));
typedef float    float8  __attribute__((ext_vector_type(8)));
typedef short    short8  __attribute__((ext_vector_type(8)));
typedef int      int2v   __attribute__((ext_vector_type(2)));
typedef int      int8v   __attribute__((ext_vector_type(8)));

#ifndef NACC
#define NACC 8
#endif

DEV unsigned lane() { return __builtin_amdgcn_workitem_id_x(); }
DEV unsigned wave_global() {
  return (__builtin_amdgcn_workgroup_id_x() * __builtin_amdgcn_workgroup_size_x() + lane()) / 32u;
}
// gfx11 SHADER_CYCLES is a 20-bit counter; keep timed loops well under 2^20 cycles.
DEV unsigned cycles() { return (unsigned)__builtin_readcyclecounter() & 0xFFFFFu; }

// One case = input type, accumulator type, zero value, WMMA call, and a lane reduction.
#define WMMA_CASE(NAME, AT, CT, ZERO, CALL, RED)                                         \
  DEV float NAME##_body(AT a, AT b, int iters) {                                         \
    CT c[NACC];                                                                          \
    _Pragma("unroll") for (int j = 0; j < NACC; ++j) c[j] = ZERO;                        \
    for (int i = 0; i < iters; ++i) {                                                    \
      _Pragma("unroll") for (int j = 0; j < NACC; ++j) c[j] = CALL;                      \
    }                                                                                    \
    float s = 0.f;                                                                       \
    _Pragma("unroll") for (int j = 0; j < NACC; ++j) s += RED;                           \
    return s;                                                                            \
  }                                                                                      \
  KERNEL void NAME(const AT* in, float* out, int iters) {                                \
    float s = NAME##_body(in[lane() & 31], in[(lane() + 1) & 31], iters);                \
    if (s == 1234.5f) out[wave_global()] = s; /* never true; keeps the work alive */     \
  }                                                                                      \
  KERNEL void NAME##_cyc(const AT* in, unsigned* out, int iters) {                       \
    AT a = in[lane() & 31], b = in[(lane() + 1) & 31];                                   \
    __builtin_amdgcn_s_barrier();                                                        \
    unsigned t0 = cycles();                                                              \
    float s = NAME##_body(a, b, iters);                                                  \
    unsigned t1 = cycles();                                                              \
    if ((lane() & 31) == 0) out[wave_global()] = ((t1 - t0) & 0xFFFFFu) | (s == 1234.5f); \
  }

WMMA_CASE(f16_f32acc, half8, float8, (float8)(0.0f),
          __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c[j]), c[j][0] + c[j][7])
WMMA_CASE(f16_f16acc, half8, half8, (half8)((_Float16)0),
          __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(a, b, c[j]), (float)c[j][0] + (float)c[j][7])
WMMA_CASE(bf16_f32acc, short8, float8, (float8)(0.0f),
          __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c[j]), c[j][0] + c[j][7])
WMMA_CASE(bf16_bf16acc, short8, short8, (short8)((short)0),
          __builtin_amdgcn_wmma_bf16_16x16x16_bf16_w32_gfx12(a, b, c[j]), (float)(c[j][0] + c[j][7]))
WMMA_CASE(i8_i32acc, int2v, int8v, (int8v)(0),
          __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c[j], false), (float)(c[j][0] + c[j][7]))
WMMA_CASE(fp8_f32acc, int2v, float8, (float8)(0.0f),
          __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c[j]), c[j][0] + c[j][7])
