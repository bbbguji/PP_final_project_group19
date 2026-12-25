// sched.cu — GPU load balancing: the same per-pixel work as naive.cu, scheduled two ways.
//
//   --mode bands        naive kernel (one thread per pixel) over bands of rows.  With
//                       --launch-ms T > 0 the band height is chosen at run time so that each
//                       launch takes about T ms (method A); with --launch-ms 0 the bands are
//                       --rows-per-launch rows (0 = whole image), exactly like naive.cu.
//   --mode persistent   persistent threads + a global work queue (method B).  Only as many
//                       blocks as fit on the GPU at once are launched; each warp (--fetch warp)
//                       or each block (--fetch block) repeatedly takes the next work item of
//                       --work WxH pixels from a global counter (atomicAdd).  With
//                       --launch-ms T > 0 a fetcher stops taking new items once T ms have
//                       passed since the launch started (%globaltimer); the next launch goes on
//                       from the same counter, so no work is lost or done twice.  A launch
//                       therefore lasts T ms plus the longest item still running.  With
//                       --launch-ms 0 each launch gets --items N items (0 = whole image).
//
// Why several launches at all: Windows resets the GPU when one kernel runs longer than ~2 s
// (TDR, see docs/roles/gpu.md).  --launch-ms 1000 keeps every launch well below that.
//
// Within a work item a warp covers 8x4 pixels (or 32x1 when the item is 32*k pixels wide and
// not a multiple of 8x4), the same shape as a warp of an 8x8 block in naive.cu.  Every pixel is
// computed by the same trace<Real>() call as in naive.cu, so the output is bit-identical to
// cuda_naive with the same --precision and --algo.
//
// Output: the RESULT line (time = all launches, CUDA events) and a LAUNCH_MS line with the
// time of every launch.
#include <cuda_runtime.h>

#include <algorithm>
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

// ---------------- method A: naive kernel over bands of rows ---------------------------------
template <class Tag, typename Real>
__global__ void band_kernel(kerr::PixelResult* out, int W, int H, int y_begin, int y_end, kerr::Params P) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = y_begin + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= y_end) return;
    out[(size_t)y * W + x] = Tag::template trace<Real>(x, y, W, H, P);
}

// ---------------- method B: persistent threads + global work queue --------------------------
struct WorkGeom {
    int W, H;
    int tw, th;          // work item size (pixels)
    int sw, sh;          // warp sub-tile (sw * sh == 32)
    int tiles_x;         // work items per image row
    int subs_x, subs;    // sub-tiles per item row, per item
};

// Trace sub-tiles first, first+step, ... of work item `item` with one warp.
template <class Tag, typename Real>
__device__ void do_item(kerr::PixelResult* out, const WorkGeom& g, const kerr::Params& P, int item,
                        int first, int step, int lane) {
    int x0 = (item % g.tiles_x) * g.tw, y0 = (item / g.tiles_x) * g.th;
    for (int j = first; j < g.subs; j += step) {
        int x = x0 + (j % g.subs_x) * g.sw + lane % g.sw;
        int y = y0 + (j / g.subs_x) * g.sh + lane / g.sw;
        if (x < g.W && y < g.H) out[(size_t)y * g.W + x] = Tag::template trace<Real>(x, y, g.W, g.H, P);
    }
}

__device__ __forceinline__ unsigned long long global_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// Take items begin + (*ctr)++ while they are < end.  deadline_ns > 0: stop taking new items
// once deadline_ns have passed since the first fetch of this launch (*t0, zeroed before).
__device__ __forceinline__ int fetch_item(int begin, int end, int* ctr, unsigned long long deadline_ns,
                                          unsigned long long* t0) {
    if (deadline_ns > 0) {
        unsigned long long now = global_ns();
        unsigned long long start = atomicCAS(t0, 0ULL, now);
        if (start != 0ULL && now - start > deadline_ns) return end;
    }
    return begin + atomicAdd(ctr, 1);
}

template <class Tag, typename Real, bool BlockFetch>
__global__ void persistent_kernel(kerr::PixelResult* out, WorkGeom g, kerr::Params P, int begin, int end, int* ctr,
                                  unsigned long long deadline_ns, unsigned long long* t0) {
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5, nwarps = (blockDim.x * blockDim.y) >> 5;
    if (BlockFetch) {
        __shared__ int item_s;
        while (true) {
            if (tid == 0) item_s = fetch_item(begin, end, ctr, deadline_ns, t0);
            __syncthreads();
            int item = item_s;
            if (item >= end) break;              // uniform across the block
            do_item<Tag, Real>(out, g, P, item, warp, nwarps, lane);
            __syncthreads();                     // everyone has read item_s before it changes
        }
    } else {
        while (true) {
            int item = 0;
            if (lane == 0) item = fetch_item(begin, end, ctr, deadline_ns, t0);
            item = __shfl_sync(0xffffffffu, item, 0);
            if (item >= end) break;              // uniform across the warp
            do_item<Tag, Real>(out, g, P, item, 0, 1, lane);
        }
    }
}

// ---------------- launch-size controller ----------------------------------------------------
// Method A: splits `units` (rows) into launches.  target_ms > 0: the first launch has
// `probe` units, every next one is sized from the rate measured so far (units per ms) to take
// about target_ms, at most 8x the previous launch.  target_ms == 0: launches of `fixed` units.
// launch(begin, end, index) enqueues one launch.  Returns all launch times (ms) and the total.
template <class Launch>
static float run_launches(int units, int probe, double target_ms, int fixed, Launch launch,
                          std::vector<float>* per_launch) {
    std::vector<cudaEvent_t> ev;
    auto mark = [&]() { cudaEvent_t e; CUDA_CHECK(cudaEventCreate(&e)); CUDA_CHECK(cudaEventRecord(e)); ev.push_back(e); };
    mark();
    int done = 0, idx = 0;
    if (target_ms <= 0) {
        int n = fixed > 0 ? fixed : units;
        for (; done < units; done += n, ++idx) {
            launch(done, std::min(units, done + n), idx);
            mark();
        }
    } else {
        long long n = std::min(probe, units), units_done = 0;
        double ms_done = 0;
        while (done < units) {
            launch(done, done + (int)n, idx++);
            mark();
            CUDA_CHECK(cudaEventSynchronize(ev.back()));
            float ms = 0;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev[ev.size() - 2], ev.back()));
            done += (int)n;
            units_done += n;
            ms_done += ms;
            double rate = units_done / std::max(ms_done, 1e-3);
            long long next = (long long)(rate * target_ms);
            next = std::max(1LL, std::min(next, 8 * n));
            n = std::min<long long>(next, units - done);
        }
    }
    CUDA_CHECK(cudaEventSynchronize(ev.back()));
    float total = 0;
    CUDA_CHECK(cudaEventElapsedTime(&total, ev.front(), ev.back()));
    for (size_t i = 1; i < ev.size(); ++i) {
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev[i - 1], ev[i]));
        per_launch->push_back(ms);
    }
    for (auto e : ev) cudaEventDestroy(e);
    return total;
}

struct RunInfo { float ms = -1; int resident = 0; std::vector<float> launches; };

template <class Tag, typename Real>
static RunInfo run(const kcommon::Args& a, kerr::PixelResult* d_out) {
    RunInfo info;
    kerr::Params P;
    kcommon::apply_rk45(a, P);
    dim3 block(a.bx, a.by);
    int dev = 0, n_sm = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&n_sm, cudaDevAttrMultiProcessorCount, dev));

    if (a.mode == "bands") {
        // warm-up (context creation, module load) on one block, not timed
        band_kernel<Tag, Real><<<1, block>>>(d_out, a.W, a.H, 0, std::min(a.by, a.H), P);
        CUDA_CHECK(cudaDeviceSynchronize());
        int probe = std::max(1, 38400 / a.W);          // same band height as the GPU study
        int fixed = a.rows_per_launch;
        info.ms = run_launches(a.H, probe, a.launch_ms, fixed, [&](int y0, int y1, int) {
            dim3 grid((a.W + block.x - 1) / block.x, (y1 - y0 + block.y - 1) / block.y);
            band_kernel<Tag, Real><<<grid, block>>>(d_out, a.W, a.H, y0, y1, P);
            CUDA_CHECK(cudaGetLastError());
        }, &info.launches);
        return info;
    }

    WorkGeom g;
    g.W = a.W; g.H = a.H; g.tw = a.work_w; g.th = a.work_h;
    if (g.tw % 8 == 0 && g.th % 4 == 0) { g.sw = 8; g.sh = 4; }
    else { g.sw = 32; g.sh = 1; }
    g.tiles_x = (a.W + g.tw - 1) / g.tw;
    g.subs_x = g.tw / g.sw;
    g.subs = g.subs_x * (g.th / g.sh);
    const int n_items = g.tiles_x * ((a.H + g.th - 1) / g.th);

    const bool by_block = a.fetch == "block";
    auto kern = by_block ? persistent_kernel<Tag, Real, true> : persistent_kernel<Tag, Real, false>;
    int per_sm = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, a.bx * a.by, 0));
    const int grid = per_sm * n_sm;
    info.resident = grid;

    // counters: [0, n_items) one per launch for --items mode, [n_items] the shared counter for
    // --launch-ms mode, [n_items + 1] the warm-up's
    int* d_ctr = nullptr;
    unsigned long long* d_t0 = nullptr;                 // start time of every launch
    CUDA_CHECK(cudaMalloc(&d_ctr, (n_items + 2) * sizeof(int)));
    CUDA_CHECK(cudaMemset(d_ctr, 0, (n_items + 2) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_t0, (n_items + 1) * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(d_t0, 0, (n_items + 1) * sizeof(unsigned long long)));
    kern<<<grid, block>>>(d_out, g, P, 0, 0, d_ctr + n_items + 1, 0, d_t0 + n_items);   // warm-up: no item
    CUDA_CHECK(cudaDeviceSynchronize());

    if (a.launch_ms <= 0) {
        info.ms = run_launches(n_items, 0, 0, a.items, [&](int b, int e, int idx) {
            kern<<<grid, block>>>(d_out, g, P, b, e, d_ctr + idx, 0, d_t0 + idx);
            CUDA_CHECK(cudaGetLastError());
        }, &info.launches);
    } else {
        const unsigned long long deadline = (unsigned long long)(a.launch_ms * 1e6);
        std::vector<cudaEvent_t> ev(1);
        CUDA_CHECK(cudaEventCreate(&ev[0]));
        CUDA_CHECK(cudaEventRecord(ev[0]));
        int taken = 0;
        for (int idx = 0; taken < n_items && idx < n_items; ++idx) {
            kern<<<grid, block>>>(d_out, g, P, 0, n_items, d_ctr + n_items, deadline, d_t0 + idx);
            CUDA_CHECK(cudaGetLastError());
            cudaEvent_t e;
            CUDA_CHECK(cudaEventCreate(&e));
            CUDA_CHECK(cudaEventRecord(e));
            ev.push_back(e);
            CUDA_CHECK(cudaMemcpy(&taken, d_ctr + n_items, sizeof(int), cudaMemcpyDeviceToHost));
        }
        CUDA_CHECK(cudaEventSynchronize(ev.back()));
        CUDA_CHECK(cudaEventElapsedTime(&info.ms, ev.front(), ev.back()));
        for (size_t i = 1; i < ev.size(); ++i) {
            float ms = 0;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev[i - 1], ev[i]));
            info.launches.push_back(ms);
        }
        for (auto e : ev) cudaEventDestroy(e);
    }
    CUDA_CHECK(cudaFree(d_ctr));
    CUDA_CHECK(cudaFree(d_t0));
    return info;
}

int main(int argc, char** argv) {
    kcommon::Args a = kcommon::parse_args(argc, argv);
    if (a.bx * a.by > 1024 || a.bx * a.by % 32 != 0) {
        std::fprintf(stderr, "block %dx%d: threads per block must be a multiple of 32 and <= 1024\n", a.bx, a.by);
        return 2;
    }
    if (a.mode != "bands" && a.mode != "persistent") { std::fprintf(stderr, "unknown --mode %s\n", a.mode.c_str()); return 2; }
    if (a.fetch != "warp" && a.fetch != "block") { std::fprintf(stderr, "unknown --fetch %s\n", a.fetch.c_str()); return 2; }
    bool ok_work = a.work_w > 0 && a.work_h > 0 &&
                   ((a.work_w % 8 == 0 && a.work_h % 4 == 0) || a.work_w % 32 == 0);
    if (!ok_work) {
        std::fprintf(stderr, "--work %dx%d: width and height must be multiples of 8 and 4, or the width a multiple of 32\n",
                     a.work_w, a.work_h);
        return 2;
    }
    if (a.launch_ms < 0 || a.items < 0 || a.rows_per_launch < 0) { std::fprintf(stderr, "negative launch size\n"); return 2; }

    const size_t n = (size_t)a.W * a.H;
    kerr::PixelResult* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(kerr::PixelResult)));

    RunInfo info;
    bool ok = kerr::with_algo(a.algo, [&](auto tag) {
        using Tag = decltype(tag);
        if (a.precision == "fp64") info = run<Tag, double>(a, d_out);
        else if (a.precision == "fp32") info = run<Tag, float>(a, d_out);
    });
    if (!ok) { std::fprintf(stderr, "unknown --algo %s (known: %s)\n", a.algo.c_str(), kerr::algo_list()); return 2; }
    if (info.ms < 0) { std::fprintf(stderr, "unknown --precision %s\n", a.precision.c_str()); return 2; }

    std::vector<kerr::PixelResult> px(n);
    CUDA_CHECK(cudaMemcpy(px.data(), d_out, n * sizeof(kerr::PixelResult), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_out));

    auto T = kcommon::totals(px);
    kerr::Params Pr;
    kcommon::apply_rk45(a, Pr);
    float max_launch = 0;
    for (float m : info.launches) max_launch = std::max(max_launch, m);
    std::printf("RESULT prog=cuda_sched label=%s algo=%s W=%d H=%d precision=%s block=%dx%d mode=%s "
                "work=%dx%d fetch=%s launch_ms=%g items=%d resident=%d launches=%zu max_launch=%.6f "
                "time=%.6f steps=%lld evals=%lld rtol=%g atol=%g h_min=%g\n",
                a.label.c_str(), a.algo.c_str(), a.W, a.H, a.precision.c_str(), a.bx, a.by, a.mode.c_str(),
                a.work_w, a.work_h, a.fetch.c_str(), a.launch_ms, a.items, info.resident, info.launches.size(),
                max_launch / 1000.0, info.ms / 1000.0, T.steps, T.evals, Pr.rk_rtol, Pr.rk_atol, Pr.rk_h_min);
    std::printf("LAUNCH_MS");
    for (float m : info.launches) std::printf(" %.2f", m);
    std::printf("\n");
    if (!a.out.empty()) kcommon::write_kbh(a.out, a.W, a.H, px);
    return 0;
}
