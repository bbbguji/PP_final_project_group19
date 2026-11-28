// flops_gpu.cu — peak FMA throughput of the GPU in FP32 and FP64 (micro-benchmark).
//
//   bin/flops_gpu [--reps 5]
//
// Every thread runs CHAINS independent chains  x = x * a + b  (one FMA = 2 flops) for ITER
// iterations, so the FMA units never wait on a previous result.  The grid has many waves on
// every SM.  The time is measured with CUDA events around the kernel only.
// Prints one RESULT line per precision:  gflops, the implied FMA/clock/SM at the measured
// clock, and the ratio FP32 / FP64.  On an RTX 4060 (CC 8.9) the CUDA Programming Guide lists
// 128 FP32 FMA and 2 FP64 FMA per clock per SM, i.e. a ratio of 64.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(x)                                                                                  \
    do {                                                                                       \
        cudaError_t e = (x);                                                                   \
        if (e != cudaSuccess) {                                                                \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

constexpr int CHAINS = 8;

template <typename Real>
__global__ void fma_kernel(Real* out, int iter, Real a, Real b) {
    Real x[CHAINS];
#pragma unroll
    for (int c = 0; c < CHAINS; c++) x[c] = Real(threadIdx.x + c);
#pragma unroll 16   // fewer loop-counter instructions (they share issue slots with FP32 on Ada)
    for (int i = 0; i < iter; i++) {
#pragma unroll
        for (int c = 0; c < CHAINS; c++) x[c] = fma(x[c], a, b);
    }
    Real s = 0;
#pragma unroll
    for (int c = 0; c < CHAINS; c++) s += x[c];
    out[blockIdx.x * blockDim.x + threadIdx.x] = s;   // keeps the compiler from removing the loop
}

template <typename Real>
static double measure(const char* name, int iter, int reps, int sms, double clock_mhz) {
    const int threads = 256, blocks = sms * 64;   // 64 blocks per SM: many waves, no tail effect
    Real* d;
    CK(cudaMalloc(&d, sizeof(Real) * threads * blocks));
    // a < 1 and b > 0: x converges to b / (1 - a), no overflow and no denormals
    Real a = Real(0.999999), b = Real(1e-6);
    fma_kernel<Real><<<blocks, threads>>>(d, iter / 10, a, b);   // warm-up
    CK(cudaDeviceSynchronize());
    cudaEvent_t t0, t1;
    CK(cudaEventCreate(&t0));
    CK(cudaEventCreate(&t1));
    std::vector<double> g;
    for (int r = 0; r < reps; r++) {
        CK(cudaEventRecord(t0));
        fma_kernel<Real><<<blocks, threads>>>(d, iter, a, b);
        CK(cudaEventRecord(t1));
        CK(cudaEventSynchronize(t1));
        CK(cudaGetLastError());
        float ms;
        CK(cudaEventElapsedTime(&ms, t0, t1));
        double fmas = double(threads) * blocks * iter * CHAINS;
        g.push_back(2.0 * fmas / (ms * 1e-3) / 1e9);
    }
    std::sort(g.begin(), g.end());
    double med = g[g.size() / 2];
    double per_clk_sm = med * 1e9 / 2.0 / (clock_mhz * 1e6) / sms;
    std::printf("RESULT prog=flops_gpu precision=%s gflops=%.1f gflops_min=%.1f gflops_max=%.1f "
                "fma_per_clock_per_sm=%.2f clock_mhz=%.0f sms=%d iter=%d reps=%d\n",
                name, med, g.front(), g.back(), per_clk_sm, clock_mhz, sms, iter, reps);
    CK(cudaFree(d));
    return med;
}

int main(int argc, char** argv) {
    int reps = 5;
    for (int i = 1; i < argc; i++) {
        if (!std::strcmp(argv[i], "--reps") && i + 1 < argc) reps = std::atoi(argv[++i]);
        else { std::fprintf(stderr, "usage: %s [--reps N]\n", argv[0]); return 2; }
    }
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, 0));
    int clk_khz = 0;
    CK(cudaDeviceGetAttribute(&clk_khz, cudaDevAttrClockRate, 0));
    double clock_mhz = clk_khz / 1000.0;   // the boost clock the driver reports
    std::printf("GPU %s, CC %d.%d, %d SMs, reported clock %.0f MHz\n", p.name, p.major, p.minor,
                p.multiProcessorCount, clock_mhz);
    // iterations chosen so that each timed kernel runs roughly 0.3-1 s (well below TDR)
    double g32 = measure<float>("fp32", 1 << 16, reps, p.multiProcessorCount, clock_mhz);
    double g64 = measure<double>("fp64", 1 << 11, reps, p.multiProcessorCount, clock_mhz);
    std::printf("RESULT prog=flops_gpu precision=ratio fp32_over_fp64=%.1f\n", g32 / g64);
    return 0;
}
