// flops_cpu.cpp — peak floating-point throughput of the CPU (micro-benchmark).
//
//   bin/flops_cpu [--threads 16] [--reps 5]
//
// Modes (each thread runs independent chains so the units never wait on a previous result):
//   avx2_fma   8 or 12 AVX2 vectors, x = x*a + b with _mm256_fmadd  -> the hardware peak
//              (4 doubles or 8 floats per instruction, 2 flops per FMA)
//   scalar     plain scalar  x = x*a + b  as two instructions (mul, add), like our Kerr code,
//              which is scalar and built with -ffp-contract=off (no FMA)
// for FP64 and FP32.  Prints one RESULT line per mode, in GFLOPS.
#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

constexpr int VCH = 12;   // vector chains: 2 FMA ports x 4-cycle latency needs >= 8
constexpr int SCH = 8;    // scalar chains

static double now() { return omp_get_wtime(); }

// returns flops performed by one thread; result written to sink so nothing is removed
static double run_avx_d(long iter, double* sink) {
    __m256d x[VCH];
    for (int c = 0; c < VCH; c++) x[c] = _mm256_set1_pd(1.0 + c);
    const __m256d a = _mm256_set1_pd(0.999999), b = _mm256_set1_pd(1e-6);
    for (long i = 0; i < iter; i++)
        for (int c = 0; c < VCH; c++) x[c] = _mm256_fmadd_pd(x[c], a, b);
    __m256d s = x[0];
    for (int c = 1; c < VCH; c++) s = _mm256_add_pd(s, x[c]);
    double t[4];
    _mm256_storeu_pd(t, s);
    *sink = t[0] + t[1] + t[2] + t[3];
    return double(iter) * VCH * 4 * 2;
}

static double run_avx_f(long iter, double* sink) {
    __m256 x[VCH];
    for (int c = 0; c < VCH; c++) x[c] = _mm256_set1_ps(1.0f + c);
    const __m256 a = _mm256_set1_ps(0.999999f), b = _mm256_set1_ps(1e-6f);
    for (long i = 0; i < iter; i++)
        for (int c = 0; c < VCH; c++) x[c] = _mm256_fmadd_ps(x[c], a, b);
    __m256 s = x[0];
    for (int c = 1; c < VCH; c++) s = _mm256_add_ps(s, x[c]);
    float t[8];
    _mm256_storeu_ps(t, s);
    *sink = t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7];
    return double(iter) * VCH * 8 * 2;
}

template <typename Real>
static double run_scalar(long iter, double* sink) {
    Real x[SCH];
    for (int c = 0; c < SCH; c++) x[c] = Real(1 + c);
    volatile Real va = Real(0.999999), vb = Real(1e-6);   // volatile: no constant folding
    const Real a = va, b = vb;
    for (long i = 0; i < iter; i++)
        for (int c = 0; c < SCH; c++) x[c] = x[c] * a + b;   // mul + add (no contraction)
    Real s = 0;
    for (int c = 0; c < SCH; c++) s += x[c];
    *sink = double(s);
    return double(iter) * SCH * 2;
}

typedef double (*Fn)(long, double*);

static void measure(const char* mode, const char* prec, Fn f, long iter, int threads, int reps) {
    std::vector<double> g;
    std::vector<double> sink(threads * 8);
    for (int r = 0; r <= reps; r++) {   // r = 0 is the warm-up
        double flops = 0, t0 = now();
#pragma omp parallel num_threads(threads) reduction(+ : flops)
        flops += f(iter, &sink[omp_get_thread_num() * 8]);
        double t = now() - t0;
        if (r > 0) g.push_back(flops / t / 1e9);
    }
    std::sort(g.begin(), g.end());
    std::printf("RESULT prog=flops_cpu mode=%s precision=%s threads=%d gflops=%.1f gflops_min=%.1f "
                "gflops_max=%.1f reps=%d\n", mode, prec, threads, g[g.size() / 2], g.front(), g.back(), reps);
}

int main(int argc, char** argv) {
    int threads = omp_get_max_threads(), reps = 5;
    for (int i = 1; i < argc; i++) {
        if (!std::strcmp(argv[i], "--threads") && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--reps") && i + 1 < argc) reps = std::atoi(argv[++i]);
        else { std::fprintf(stderr, "usage: %s [--threads N] [--reps N]\n", argv[0]); return 2; }
    }
    const long it = 50000000;   // ~0.5 s per run per mode
    measure("avx2_fma", "fp64", run_avx_d, it, threads, reps);
    measure("avx2_fma", "fp32", run_avx_f, it, threads, reps);
    measure("scalar", "fp64", run_scalar<double>, it, threads, reps);
    measure("scalar", "fp32", run_scalar<float>, it, threads, reps);
    return 0;
}
