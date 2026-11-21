// omp.cpp — OpenMP versions. Work unit (row / pixel / tile) and schedule are chosen at run
// time; every thread records its busy time, number of work items and the CPU it ran on, so
// we can compute imbalance and draw Gantt-style timelines.
//
// Skeleton for role B: extend with affinity pinning (P-core / E-core), cost-aware LPT, etc.
#include <omp.h>

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
static int current_cpu() { return (int)GetCurrentProcessorNumber(); }
#else
#include <sched.h>
static int current_cpu() { return sched_getcpu(); }
#endif

#include "common.h"
#include "kerr.h"

struct ThreadStat {
    double busy = 0.0;       // seconds spent inside work items
    double first = 1e300;    // start of first item (relative to region start)
    double last = 0.0;       // end of last item
    long long items = 0;     // work items processed
    long long steps = 0;     // RK4 steps processed
    int cpu_first = -1, cpu_last = -1;
    char pad[64];            // avoid false sharing between adjacent ThreadStat
};

int main(int argc, char** argv) {
    kcommon::Args args = kcommon::parse_args(argc, argv);
    const int W = args.W, H = args.H;
    if (args.threads > 0) omp_set_num_threads(args.threads);

    omp_sched_t kind = omp_sched_dynamic;
    if (args.sched == "static") kind = omp_sched_static;
    else if (args.sched == "guided") kind = omp_sched_guided;
    else if (args.sched != "dynamic") { std::fprintf(stderr, "unknown --sched %s\n", args.sched.c_str()); return 2; }
    // chunk <= 0 means "implementation default" (e.g. plain static = contiguous blocks)
    omp_set_schedule(kind, args.chunk);

    // Work items: a row, a pixel, or a T x T tile (edge tiles may be partial).
    const int T = args.tile;
    const int tiles_x = (W + T - 1) / T, tiles_y = (H + T - 1) / T;
    long long n_items;
    if (args.unit == "row") n_items = H;
    else if (args.unit == "pixel") n_items = (long long)W * H;
    else if (args.unit == "tile") n_items = (long long)tiles_x * tiles_y;
    else { std::fprintf(stderr, "unknown --unit %s\n", args.unit.c_str()); return 2; }

    kerr::Params P;
    std::vector<kerr::PixelResult> px((size_t)W * H);
    int nthreads = 1;
    #pragma omp parallel
    {
        #pragma omp single
        nthreads = omp_get_num_threads();
    }
    std::vector<ThreadStat> ts(nthreads);

    double t0 = kcommon::now_sec();
    #pragma omp parallel
    {
        ThreadStat& me = ts[omp_get_thread_num()];
        me.cpu_first = current_cpu();
        #pragma omp for schedule(runtime) nowait
        for (long long it = 0; it < n_items; it++) {
            double a = kcommon::now_sec();
            long long st = 0;
            int x0, x1, y0, y1;
            if (args.unit == "row")        { y0 = (int)it; y1 = y0 + 1; x0 = 0; x1 = W; }
            else if (args.unit == "pixel") { y0 = (int)(it / W); y1 = y0 + 1; x0 = (int)(it % W); x1 = x0 + 1; }
            else { int tx = (int)(it % tiles_x), ty = (int)(it / tiles_x);
                   x0 = tx * T; x1 = std::min(W, x0 + T); y0 = ty * T; y1 = std::min(H, y0 + T); }
            for (int y = y0; y < y1; y++)
                for (int x = x0; x < x1; x++) {
                    kerr::PixelResult r = kerr::trace_pixel<double>(x, y, W, H, P);
                    px[(size_t)y * W + x] = r;
                    st += r.steps;
                }
            double b = kcommon::now_sec();
            me.busy += b - a;
            me.first = std::min(me.first, a - t0);
            me.last = std::max(me.last, b - t0);
            me.items++;
            me.steps += st;
        }
        me.cpu_last = current_cpu();
    }
    double t1 = kcommon::now_sec();

    double max_busy = 0, sum_busy = 0;
    for (auto& s : ts) { max_busy = std::max(max_busy, s.busy); sum_busy += s.busy; }
    double imbalance = sum_busy > 0 ? max_busy / (sum_busy / nthreads) : 0;
    double makespan = t1 - t0;

    std::printf("RESULT prog=omp label=%s W=%d H=%d threads=%d sched=%s chunk=%d unit=%s tile=%d "
                "time=%.6f steps=%lld max_busy=%.6f imbalance=%.4f overhead=%.6f\n",
                args.label.c_str(), W, H, nthreads, args.sched.c_str(), args.chunk, args.unit.c_str(), T,
                makespan, kcommon::total_steps(px), max_busy, imbalance, makespan - max_busy);

    if (!args.thread_csv.empty()) {
        FILE* f = std::fopen(args.thread_csv.c_str(), "w");
        if (f) {
            std::fprintf(f, "thread,cpu_first,cpu_last,busy,first,last,items,steps\n");
            for (int i = 0; i < nthreads; i++)
                std::fprintf(f, "%d,%d,%d,%.6f,%.6f,%.6f,%lld,%lld\n", i, ts[i].cpu_first, ts[i].cpu_last,
                             ts[i].busy, ts[i].first, ts[i].last, ts[i].items, ts[i].steps);
            std::fclose(f);
        }
    }
    if (!args.out.empty()) kcommon::write_kbh(args.out, W, H, px);
    return 0;
}
