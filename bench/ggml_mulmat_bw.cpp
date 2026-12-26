// ggml_mulmat_bw.cpp: llama.cpp's own MUL_MAT kernels (ggml backend) at decode shapes, in GB/s
// with weights read from DRAM.
//
// test-backend-ops perf repeats one MUL_MAT node on the same weight, so any weight smaller than
// the last-level cache (96 MB Infinity Cache on the RX 7900 XTX: a Q4_K or Q8_0 Llama layer) is
// timed from cache. Here one graph holds --pool-mb worth of distinct weight copies, each used
// once per graph, as decode walks the layers. Activations are F32 [K, M], as in llama.cpp.
//
// Build against a llama.cpp HIP build tree (see notes/7900xtx_windows.md section 11):
//   clang++ -O2 -std=c++17 -I<llama.cpp>/ggml/include ggml_mulmat_bw.cpp \
//       <build>/ggml/src/ggml.lib <build>/ggml/src/ggml-base.lib -o ggml_mulmat_bw.exe
// Run:
//   ggml_mulmat_bw <type> <N> <K> <M,...> [pool_mb=2048] [reps=5] [peak_gbs=960]
//   (reps = timed samples of at least 50 ms each, after a 0.3 s warm-up; the median is reported)
//   e.g. ggml_mulmat_bw q4_K 14336 4096 1,2,4,8,16
// Prints one JSON object per batch size M.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <sstream>
#include <string>
#include <vector>

static ggml_type parse_type(const char * s) {
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        const char * n = ggml_type_name((ggml_type) t);
        if (n && strcmp(n, s) == 0) return (ggml_type) t;
    }
    fprintf(stderr, "unknown type %s\n", s);
    exit(1);
}

int main(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s <type> <N> <K> <M,...> [pool_mb] [reps] [peak_gbs]\n", argv[0]);
        return 1;
    }
    const ggml_type type = parse_type(argv[1]);
    const int64_t N = atoll(argv[2]), K = atoll(argv[3]);
    std::vector<int64_t> Ms;
    { std::stringstream ss(argv[4]); std::string t; while (std::getline(ss, t, ',')) Ms.push_back(atoll(t.c_str())); }
    const double pool_mb = argc > 5 ? atof(argv[5]) : 2048, peak = argc > 7 ? atof(argv[7]) : 960;
    const int reps = argc > 6 ? atoi(argv[6]) : 5;

    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev) { fprintf(stderr, "no GPU backend\n"); return 1; }
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);

    const size_t wbytes = ggml_row_size(type, K) * N;
    const int P = std::max(2, (int) (pool_mb * 1048576.0 / wbytes + 0.999));

    // one quantized weight on the host, uploaded to every copy (distinct addresses, same values)
    std::vector<float> wf(N * K);
    std::mt19937 rng(0);
    std::normal_distribution<float> nd(0.f, 0.02f);
    for (auto & v : wf) v = nd(rng);
    std::vector<uint8_t> wq(wbytes);
    if (type == GGML_TYPE_F32) memcpy(wq.data(), wf.data(), wbytes);
    else if (type == GGML_TYPE_F16) for (int64_t i = 0; i < N * K; ++i) ((ggml_fp16_t *) wq.data())[i] = ggml_fp32_to_fp16(wf[i]);
    else ggml_quantize_chunk(type, wf.data(), wq.data(), 0, N, K, nullptr);

    for (int64_t M : Ms) {
        ggml_init_params ip = { ggml_tensor_overhead() * (2 * P + 8) + ggml_graph_overhead_custom(P + 8, false), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        std::vector<ggml_tensor *> ws(P), outs(P);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
        for (int p = 0; p < P; ++p) {
            ws[p] = ggml_new_tensor_2d(ctx, type, K, N);
            outs[p] = ggml_mul_mat(ctx, ws[p], x);
        }
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, P + 8, false);
        for (int p = 0; p < P; ++p) ggml_build_forward_expand(gf, outs[p]);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        if (!buf) { fprintf(stderr, "allocation failed for M=%lld\n", (long long) M); return 1; }
        for (int p = 0; p < P; ++p) ggml_backend_tensor_set(ws[p], wq.data(), 0, wbytes);
        std::vector<float> xf(K * M);
        for (auto & v : xf) v = nd(rng) * 50.f;
        ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * sizeof(float));

        // self-check: the first output against a host FP32 product of the unquantized weight
        ggml_backend_graph_compute(be, gf);
        ggml_backend_synchronize(be);
        std::vector<float> y(N * M);
        ggml_backend_tensor_get(outs[0], y.data(), 0, y.size() * sizeof(float));
        double num = 0, den = 0;
        for (int64_t m = 0; m < M; ++m)
            for (int64_t n = 0; n < N; n += 97) {
                double r = 0;
                for (int64_t k = 0; k < K; ++k) r += (double) wf[n * K + k] * xf[m * K + k];
                num = std::max(num, std::abs(r - y[m * N + n])); den = std::max(den, std::abs(r));
            }
        const double rel = num / den;  // quantization error included: loose bound for 4-bit types
        if (rel > 0.2) { fprintf(stderr, "mismatch: rel err %.3g\n", rel); return 1; }

        // 0.3 s warm-up so clocks settle, then reps samples of at least 50 ms each (single 3 ms graphs
        // gave rep-to-rep swings of 2x and more).
        using clk = std::chrono::steady_clock;
        auto since = [](clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); };
        for (auto t0 = clk::now(); since(t0) < 0.3;) { ggml_backend_graph_compute(be, gf); ggml_backend_synchronize(be); }
        std::vector<double> ts;
        for (int r = 0; r < reps; ++r) {
            int loops = 0;
            auto t0 = clk::now();
            do { ggml_backend_graph_compute(be, gf); ggml_backend_synchronize(be); ++loops; } while (since(t0) < 0.05);
            ts.push_back(since(t0) / ((double) loops * P));
        }
        std::sort(ts.begin(), ts.end());
        const double s = ts[ts.size() / 2];
        const double bytes = (double) wbytes + 4.0 * M * (K + N);
        printf("{\"type\": \"%s\", \"n\": %lld, \"k\": %lld, \"batch\": %lld, \"pool_copies\": %d, \"weight_mb\": %.2f, "
               "\"us\": %.3f, \"gbs\": %.1f, \"pct_peak\": %.1f, \"rel_err\": %.3g}\n",
               ggml_type_name(type), (long long) N, (long long) K, (long long) M, P, wbytes / 1048576.0,
               s * 1e6, bytes / s / 1e9, 100.0 * bytes / s / 1e9 / peak, rel);
        fflush(stdout);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    ggml_backend_free(be);
    return 0;
}
