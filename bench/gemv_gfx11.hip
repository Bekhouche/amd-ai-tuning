// gemv_gfx11.hip: batch-1 FP16 GEMV, y[N] = W[N,K] x[K], the operation behind LLM decode.
//
// W is row-major [N, K], the nn.Linear layout. One wave32 per output row: each lane
// reads 16-byte vectors (8 halves) along the row, accumulates in FP32, and the wave
// reduces with ds_bpermute. Device-only source, built like wmma_gfx11.hip:
//
//   clang -x hip --offload-arch=gfx1100 --offload-device-only -nogpuinc \
//         -nohipwrapperinc -nogpulib -O3 -o gemv_gfx1100.hsaco gemv_gfx11.hip
//
// Launched by gemv_bandwidth.py with 256 threads per block (8 rows per block).
// K and the row stride must be multiples of 8 (LD8 = row stride / 8, in 16-byte vectors;
// LD8 > K8 reads a padded [N, K] view, as vLLM pads gfx11 weight rows).

#define KERNEL extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(1, 1024)))

typedef _Float16 half8 __attribute__((ext_vector_type(8)));

#ifndef UNROLL
#define UNROLL 4
#endif

KERNEL void gemv_f16(const half8* __restrict__ W, const half8* __restrict__ x,
                     _Float16* __restrict__ y, int N, int K8, int LD8) {
  const unsigned tid = __builtin_amdgcn_workitem_id_x();
  const unsigned l = tid & 31u;
  const int row = (int)(__builtin_amdgcn_workgroup_id_x() * (__builtin_amdgcn_workgroup_size_x() / 32u) + tid / 32u);
  if (row >= N) return;
  const half8* r = W + (long)row * LD8;
  float acc = 0.f;
  int i = (int)l;
  // UNROLL independent 16-byte loads per lane in flight.
  for (; i + 32 * (UNROLL - 1) < K8; i += 32 * UNROLL) {
    half8 a[UNROLL], b[UNROLL];
#pragma unroll
    for (int u = 0; u < UNROLL; ++u) { a[u] = r[i + 32 * u]; b[u] = x[i + 32 * u]; }
#pragma unroll
    for (int u = 0; u < UNROLL; ++u)
#pragma unroll
      for (int j = 0; j < 8; ++j) acc += (float)a[u][j] * (float)b[u][j];
  }
  for (; i < K8; i += 32) {
    half8 a = r[i], b = x[i];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc += (float)a[j] * (float)b[j];
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    int v = __builtin_amdgcn_ds_bpermute((int)((l ^ (unsigned)off) << 2), __builtin_bit_cast(int, acc));
    acc += __builtin_bit_cast(float, v);
  }
  if (l == 0) y[row] = (_Float16)acc;
}
