// naive.cu — GPU baseline: one thread traces one pixel.
//
//   --precision fp64|fp32   working precision of the integrator
//   --block BXxBY           block shape.  Threads are numbered x-fastest, so with 32x1 a warp
//                           is 32 consecutive pixels of one row; with 8x8 a warp is an 8x4 tile.
//   --rows-per-launch R     split the image into bands of R rows, one kernel launch each, so
//                           that no single launch runs long enough to trigger the Windows TDR
//                           watchdog (~2 s).  0 = one launch for the whole image.
//
// Owner: GPU member.  Persistent threads / work queues / mixed precision go in new files
// next to this one; keep this file as the GPU baseline.
#include <cuda_runtime.h>

#include <cstdio>
#include <string>
#include <vector>

#include "algos.h"
#include "common.h"
#include "trace.h"

#define CUDA_CHECK(call)                                                                   \
    do {                                                                                   \
        cudaError_t e_ = (call);                                                           \
        if (e_ != cudaSuccess) {                                                           \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__, __LINE__, \
                         cudaGetErrorString(e_));                                          \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

template <class Tag, typename Real>
__global__ void trace_kernel(kerr::PixelResult* out, int W, int H, int y_begin, int y_end, kerr::Params P) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = y_begin + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= y_end) return;
    out[(size_t)y * W + x] = Tag::template trace<Real>(x, y, W, H, P);
}

template <class Tag, typename Real>
static float run(const kcommon::Args& a, kerr::PixelResult* d_out, int* n_launch) {
    kerr::Params P;
    kcommon::apply_rk45(a, P);
    dim3 block(a.bx, a.by);
    int band = a.rows_per_launch > 0 ? a.rows_per_launch : a.H;
    // warm-up (context creation, module load) on one block, not timed
    trace_kernel<Tag, Real><<<1, block>>>(d_out, a.W, a.H, 0, std::min(a.by, a.H), P);
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventRecord(e0));
    *n_launch = 0;
    for (int y0 = 0; y0 < a.H; y0 += band) {
        int y1 = std::min(a.H, y0 + band);
        dim3 grid((a.W + block.x - 1) / block.x, (y1 - y0 + block.y - 1) / block.y);
        trace_kernel<Tag, Real><<<grid, block>>>(d_out, a.W, a.H, y0, y1, P);
        CUDA_CHECK(cudaGetLastError());
        ++*n_launch;
    }
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    return ms;
}

int main(int argc, char** argv) {
    kcommon::Args a = kcommon::parse_args(argc, argv);
    if (a.bx * a.by > 1024 || a.bx * a.by % 32 != 0) {
        std::fprintf(stderr, "block %dx%d: threads per block must be a multiple of 32 and <= 1024\n", a.bx, a.by);
        return 2;
    }
    const size_t n = (size_t)a.W * a.H;
    kerr::PixelResult* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(kerr::PixelResult)));

    float ms = -1;
    int n_launch = 0;
    bool ok = kerr::with_algo(a.algo, [&](auto tag) {
        using Tag = decltype(tag);
        if (a.precision == "fp64") ms = run<Tag, double>(a, d_out, &n_launch);
        else if (a.precision == "fp32") ms = run<Tag, float>(a, d_out, &n_launch);
    });
    if (!ok) { std::fprintf(stderr, "unknown --algo %s (known: %s)\n", a.algo.c_str(), kerr::algo_list()); return 2; }
    if (ms < 0) { std::fprintf(stderr, "unknown --precision %s\n", a.precision.c_str()); return 2; }

    std::vector<kerr::PixelResult> px(n);
    CUDA_CHECK(cudaMemcpy(px.data(), d_out, n * sizeof(kerr::PixelResult), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_out));

    auto T = kcommon::totals(px);
    kerr::Params Pr;
    kcommon::apply_rk45(a, Pr);
    std::printf("RESULT prog=cuda_naive label=%s algo=%s W=%d H=%d precision=%s block=%dx%d launches=%d "
                "time=%.6f steps=%lld evals=%lld rtol=%g atol=%g h_min=%g\n",
                a.label.c_str(), a.algo.c_str(), a.W, a.H, a.precision.c_str(), a.bx, a.by, n_launch,
                ms / 1000.0, T.steps, T.evals, Pr.rk_rtol, Pr.rk_atol, Pr.rk_h_min);
    if (!a.out.empty()) kcommon::write_kbh(a.out, a.W, a.H, px);
    return 0;
}
