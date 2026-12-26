// gemv_gfx11.hip: FP16 GEMV for LLM decode, y[N] = W[N,K] x[K] at batch 1 (gemv_f16) and
// Y[M,N] = X[M,K] W[N,K]^T at batch M = 1 to 16 (gemv_f16_m<M>_r<R>, _lds, _wmma, below).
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

// gemv_f16_m<M>_r<R>: small-batch GEMV, Y[M, N] = X[M, K] W[N, K]^T, M = 1 to 16 (decode
// with a few sequences). One wave32 covers R consecutive rows of W: each lane loads its
// 16-byte slice of the R rows once and uses it for all M rows of X, so W is read once per
// call whatever M is. X [M, K] and Y [M, N] are contiguous. FP16 products accumulate in
// FP32 with v_dot2_f32_f16. 256 threads per block (8 waves, 8 * R rows per block).
typedef _Float16 half2 __attribute__((ext_vector_type(2)));

template <int M, int R>
__attribute__((device, always_inline)) void gemv_batch(const half8* __restrict__ W, const half8* __restrict__ x,
                                                          _Float16* __restrict__ y, int N, int K8, int LD8) {
  const unsigned tid = __builtin_amdgcn_workitem_id_x();
  const unsigned l = tid & 31u;
  const int row0 = (int)(__builtin_amdgcn_workgroup_id_x() * (__builtin_amdgcn_workgroup_size_x() / 32u) + tid / 32u) * R;
  if (row0 >= N) return;
  const half8* rp[R];
#pragma unroll
  for (int r = 0; r < R; ++r) rp[r] = W + (long)(row0 + r < N ? row0 + r : row0) * LD8;  // tail rows re-read row0, not stored
  float acc[R][M];
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int m = 0; m < M; ++m) acc[r][m] = 0.f;
#pragma unroll 2
  for (int i = (int)l; i < K8; i += 32) {
    half8 w[R];
#pragma unroll
    for (int r = 0; r < R; ++r) w[r] = rp[r][i];
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const half8 xv = x[(long)m * K8 + i];
#pragma unroll
      for (int r = 0; r < R; ++r)
#pragma unroll
        for (int j = 0; j < 8; j += 2)
          acc[r][m] = __builtin_amdgcn_fdot2(half2{w[r][j], w[r][j + 1]}, half2{xv[j], xv[j + 1]}, acc[r][m], false);
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int m = 0; m < M; ++m) {
      float v = acc[r][m];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        v += __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute((int)((l ^ (unsigned)off) << 2), __builtin_bit_cast(int, v)));
      if (l == 0 && row0 + r < N) y[(long)m * N + row0 + r] = (_Float16)v;
    }
}

#define GEMV_BATCH(M, R)                                                                                  \
  KERNEL void gemv_f16_m##M##_r##R(const half8* __restrict__ W, const half8* __restrict__ x,             \
                                   _Float16* __restrict__ y, int N, int K8, int LD8) {                   \
    gemv_batch<M, R>(W, x, y, N, K8, LD8);                                                                \
  }
#define GEMV_BATCH_R(M) GEMV_BATCH(M, 1) GEMV_BATCH(M, 2) GEMV_BATCH(M, 4)
GEMV_BATCH_R(1) GEMV_BATCH_R(2) GEMV_BATCH_R(4) GEMV_BATCH_R(8) GEMV_BATCH_R(16)

// gemv_f16_m<M>_lds: as gemv_f16_m<M>_r1 (one wave per row), but X goes through LDS.
// K is walked in chunks of 32 * U vectors (U = 4: 1024 halves). For each chunk every lane
// first issues its U loads of W, then the block copies X[:, chunk] into LDS once, so the
// 8 waves share one copy of X instead of each reading all M rows from L2. K8 must be a
// multiple of 32 * U. LDS: M * 2 KB.
template <int M>
__attribute__((device, always_inline)) void gemv_batch_lds(const half8* __restrict__ W, const half8* __restrict__ x,
                                                          _Float16* __restrict__ y, int N, int K8, int LD8) {
  constexpr int U = 4, CH = 32 * U;
  __attribute__((shared)) half8 xs[M * CH];
  const unsigned tid = __builtin_amdgcn_workitem_id_x();
  const unsigned l = tid & 31u;
  const int row = (int)(__builtin_amdgcn_workgroup_id_x() * 8u + tid / 32u);
  const half8* rp = W + (long)(row < N ? row : N - 1) * LD8;  // every wave reaches the barriers
  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;
  for (int c = 0; c < K8; c += CH) {
    half8 w[U];
#pragma unroll
    for (int u = 0; u < U; ++u) w[u] = rp[c + (int)l + 32 * u];
#pragma unroll
    for (int e = (int)tid; e < M * CH; e += 256) xs[e] = x[(long)(e / CH) * K8 + c + e % CH];
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
#pragma unroll
    for (int u = 0; u < U; ++u)
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const half8 xv = xs[m * CH + (int)l + 32 * u];
#pragma unroll
        for (int j = 0; j < 8; j += 2)
          acc[m] = __builtin_amdgcn_fdot2(half2{w[u][j], w[u][j + 1]}, half2{xv[j], xv[j + 1]}, acc[m], false);
      }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();  // xs is overwritten by the next chunk
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  }
#pragma unroll
  for (int m = 0; m < M; ++m) {
    float v = acc[m];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      v += __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute((int)((l ^ (unsigned)off) << 2), __builtin_bit_cast(int, v)));
    if (l == 0 && row < N) y[(long)m * N + row] = (_Float16)v;
  }
}

#define GEMV_LDS(M)                                                                                       \
  KERNEL void gemv_f16_m##M##_lds(const half8* __restrict__ W, const half8* __restrict__ x,              \
                                  _Float16* __restrict__ y, int N, int K8, int LD8) {                    \
    gemv_batch_lds<M>(W, x, y, N, K8, LD8);                                                               \
  }
GEMV_LDS(1) GEMV_LDS(2) GEMV_LDS(4) GEMV_LDS(8) GEMV_LDS(16)

// gemv_f16_m<M>_wmma: the same product with WMMA (v_wmma_f32_16x16x16_f16). D = A B with
// A = a 16 x 16 tile of W (16 rows, 16 K) and B = X^T (16 K x 16 batch columns, columns
// m >= M are zero), so each X element is reused across 16 rows inside the instruction.
// One block covers 16 rows of W; its 8 waves split K, and the 8 partial tiles are summed
// through LDS. gfx11 wave32 layout: lane l holds row l % 16 of A and column l % 16 of B
// (lanes 16-31 repeat lanes 0-15); D element v of lane l is row 2v + l / 16, column l % 16.
// K must be a multiple of 1024 (16 elements * 8 waves * WU = 8 steps).
typedef _Float16 half16 __attribute__((ext_vector_type(16)));
typedef float float8 __attribute__((ext_vector_type(8)));
#ifndef STAGGER
#define STAGGER 1
#endif
#ifndef WU
#define WU 8
#endif

template <int M>
__attribute__((device, always_inline)) void gemv_batch_wmma(const half8* __restrict__ W, const half8* __restrict__ x,
                                                           _Float16* __restrict__ y, int N, int K8, int LD8) {
  __attribute__((shared)) float red[8][32][8];
  const unsigned tid = __builtin_amdgcn_workitem_id_x();
  const unsigned l = tid & 31u, wv = tid / 32u, r = l & 15u;
  const int n0 = (int)__builtin_amdgcn_workgroup_id_x() * 16;
  const half8* wr = W + (long)(n0 + (int)r < N ? n0 + (int)r : N - 1) * LD8;
  const bool xon = (int)r < M;
  const half8* xr = x + (long)(xon ? r : 0) * K8;
  const int S = K8 / 2, s0 = S * (int)wv / 8, s1 = S * ((int)wv + 1) / 8;  // 16-element K steps
  const half8 z = {};
  float8 c = {};
  // StaggerU-style rotation: block b starts its K range at a different offset and wraps, so
  // concurrent blocks do not all read the same column offset of rows one power-of-two stride apart.
  const int len = s1 - s0, off = STAGGER ? (int)(__builtin_amdgcn_workgroup_id_x() % 32u) * len / 32 : 0;
  // WU K steps per iteration: all W and X loads are issued before the WU WMMAs, for more
  // bytes in flight per lane. len is a multiple of WU = 8 when K is a multiple of 1024.
  for (int t = 0; t < len; t += WU) {
    half8 wa[WU][2], xb[WU][2];
#pragma unroll
    for (int u = 0; u < WU; ++u) {
      const int s = s0 + (t + u + off < len ? t + u + off : t + u + off - len);
      wa[u][0] = wr[2 * s]; wa[u][1] = wr[2 * s + 1];
      xb[u][0] = xon ? xr[2 * s] : z; xb[u][1] = xon ? xr[2 * s + 1] : z;
    }
#pragma unroll
    for (int u = 0; u < WU; ++u) {
      const half16 a = __builtin_shufflevector(wa[u][0], wa[u][1], 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
      const half16 b = __builtin_shufflevector(xb[u][0], xb[u][1], 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
      c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
    }
  }
#pragma unroll
  for (int v = 0; v < 8; ++v) red[wv][l][v] = c[v];
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  if (wv == 0 && (int)r < M) {
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      float s = 0.f;
#pragma unroll
      for (int q = 0; q < 8; ++q) s += red[q][l][v];
      const int row = n0 + 2 * v + (int)(l / 16u);
      if (row < N) y[(long)r * N + row] = (_Float16)s;
    }
  }
}

#define GEMV_WMMA(M)                                                                                      \
  KERNEL void gemv_f16_m##M##_wmma(const half8* __restrict__ W, const half8* __restrict__ x,             \
                                   _Float16* __restrict__ y, int N, int K8, int LD8) {                   \
    gemv_batch_wmma<M>(W, x, y, N, K8, LD8);                                                              \
  }
GEMV_WMMA(1) GEMV_WMMA(2) GEMV_WMMA(4) GEMV_WMMA(8) GEMV_WMMA(16)

// gemv_f16_rowthread: one thread per output row. At each step the 32 lanes of a wave
// read the same column offset of 32 consecutive rows, so their addresses differ by the
// row stride. A probe for stride-sensitive access patterns, not a fast kernel. For
// occupancy the K loop is split over gridDim.y; each split writes an FP32 partial sum to
// yp[split * N + row] (the caller sums the splits). 256 threads per block.
KERNEL void gemv_f16_rowthread(const half8* __restrict__ W, const half8* __restrict__ x,
                               float* __restrict__ yp, int N, int K8, int LD8) {
  const int row = (int)(__builtin_amdgcn_workgroup_id_x() * __builtin_amdgcn_workgroup_size_x() + __builtin_amdgcn_workitem_id_x());
  if (row >= N) return;
  const int S = (int)__builtin_amdgcn_grid_size_y();  // grid size in threads = blocks, block y size is 1
  const int sp = (int)__builtin_amdgcn_workgroup_id_y();
  const int i0 = (int)((long)K8 * sp / S), i1 = (int)((long)K8 * (sp + 1) / S);
  const half8* r = W + (long)row * LD8;
  float acc = 0.f;
  for (int i = i0; i < i1; ++i) {
    half8 a = r[i], b = x[i];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc += (float)a[j] * (float)b[j];
  }
  yp[(long)sp * N + row] = acc;
}
