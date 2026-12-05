// omp.cpp — OpenMP versions.  Work unit (row / pixel / tile), schedule and chunk are chosen
// at run time; every thread records its busy time, number of work items and the CPU it ran
// on, so we can compute load imbalance and draw Gantt-style timelines.
//
// Orig-OMP (the original author's parallel version) = --unit row --sched dynamic --chunk 10
//
// Owner: CPU-scheduling member.  Extend with affinity pinning (P-/E-core), cost-aware LPT, ...
#include <omp.h>

#include <algorithm>
#include <atomic>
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

#include "algos.h"
#include "common.h"
#include "trace.h"

// i5-12600K: select distinct physical P-cores before HT siblings.
static const int p_ids[] = {0, 2, 4, 6, 8, 10, 1, 3, 5, 7, 9, 11};

static bool pin_current_thread(int cpu) {
#ifdef _WIN32
    return SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR(1) << cpu) != 0;
#else
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(cpu, &mask);
    return sched_setaffinity(0, sizeof(mask), &mask) == 0;
#endif
}

static bool set_core_affinity(const kcommon::Args& args) {
    if(args.p_cores == 0 && args.e_cores == 0) return true;
#ifdef _WIN32
    DWORD_PTR mask = 0;
    for (int i = 0; i < args.p_cores; ++i)
        mask |= DWORD_PTR(1) << p_ids[i];
    for (int i = 0; i < args.e_cores; ++i)
        mask |= DWORD_PTR(1) << (12 + i);
    if (!SetProcessAffinityMask(GetCurrentProcess(), mask)) {
        std::fprintf(stderr, "SetProcessAffinityMask failed: %lu\n",
                     (unsigned long)GetLastError());
        return false;
    }
    return true;
#else
    // Linux: affinity is per-thread; new workers inherit the caller's mask.
    cpu_set_t mask;
    CPU_ZERO(&mask);
    for (int i = 0; i < args.p_cores; ++i)
        CPU_SET(p_ids[i], &mask);
    for (int i = 0; i < args.e_cores; ++i)
        CPU_SET(12 + i, &mask);
    if (sched_setaffinity(0, sizeof(mask), &mask) != 0) {
        std::perror("sched_setaffinity");
        return false;
    }
    // Linux may silently intersect the requested mask with cpuset limits.
    cpu_set_t actual;
    if (sched_getaffinity(0, sizeof(actual), &actual) != 0) {
        std::perror("sched_getaffinity");
        return false;
    }
    if (!CPU_EQUAL(&mask, &actual)) {
        std::fprintf(stderr, "requested CPUs are not all available\n");
        return false;
    }
    return true;
#endif
}

struct alignas(64) ThreadStat {   // aligned: no false sharing between threads
    double busy = 0.0;       // seconds spent inside work items
    double first = 1e300;    // start of its first item (s, relative to region start)
    double last = 0.0;       // end of its last item
    long long items = 0;     // work items processed
    long long steps = 0;     // integration steps processed
    int cpu_first = -1, cpu_last = -1;
    long long distributions = 0;
};

int main(int argc, char** argv) {
    kcommon::Args args = kcommon::parse_args(argc, argv);
    const int W = args.W, H = args.H;
    if (args.p_cores < 0 || args.p_cores > 12 || args.e_cores < 0 || args.e_cores > 4 ) {
        std::fprintf(stderr,"invalid core allocation: P=0..12, E=0..4\n"); return 2;}
    const bool weighted = args.sched == "weighted_dynamic";
    const bool pin = args.pin_threads || weighted;
    if (pin && (args.threads <= 0 || args.threads != args.p_cores + args.e_cores)) {
        std::fprintf(stderr, "pinning requires --threads equal to --p-cores + --e-cores\n");
        return 2;
    }
    if (weighted && (args.p_chunk <= 0 || args.e_chunk <= 0)) {
        std::fprintf(stderr, "weighted chunks must be positive\n"); return 2;
    }
    if (!set_core_affinity(args)) return 3;

    omp_set_dynamic(0);
    if (args.threads > 0) omp_set_num_threads(args.threads);

    omp_sched_t kind = omp_sched_dynamic;
    if (args.sched == "static") kind = omp_sched_static;
    else if (args.sched == "guided") kind = omp_sched_guided;
    else if (args.sched != "dynamic" && !weighted) { std::fprintf(stderr, "unknown --sched %s\n", args.sched.c_str()); return 2; }
    if (!weighted) omp_set_schedule(kind, args.chunk);   // chunk <= 0 -> implementation default

    const int T = args.tile;
    const int tiles_x = (W + T - 1) / T , tiles_y = (H + T - 1) / T;
    int unit;  // 0 row, 1 pixel, 2 tile
    long long n_items;
    if (args.unit == "row")        { unit = 0; n_items = H; }
    else if (args.unit == "pixel") { unit = 1; n_items = (long long)W * H; }
    else if (args.unit == "tile")  { unit = 2; n_items = (long long)tiles_x * tiles_y; }
    else { std::fprintf(stderr, "unknown --unit %s\n", args.unit.c_str()); return 2; }
    
    kerr::Params P;
    std::vector<kerr::PixelResult> px((size_t)W * H);
    int nthreads = 1;
    #pragma omp parallel
    {
        #pragma omp single
        nthreads = omp_get_num_threads();
    }
    if (pin && nthreads != args.threads) {
        std::fprintf(stderr, "unexpected OpenMP team size\n"); return 3;
    }
    std::vector<ThreadStat> ts(nthreads);
    std::atomic<long long> next_item{0};
    std::atomic<bool> affinity_failed{false};

    double t0 = 0, t1 = 0;
    bool ok = kerr::with_algo(args.algo, [&](auto tag) {
        using Tag = decltype(tag);
        t0 = kcommon::now_sec();
        #pragma omp parallel
        {
            const int tid = omp_get_thread_num();
            if (pin) {
                if (omp_get_num_threads() != nthreads) {
                    affinity_failed.store(true, std::memory_order_relaxed);
                } else {
                    const int cpu = tid < args.p_cores ? p_ids[tid] : 12 + tid - args.p_cores;
                    if (!pin_current_thread(cpu)) affinity_failed.store(true, std::memory_order_relaxed);
                }
                #pragma omp barrier
            }
            if (!affinity_failed.load(std::memory_order_relaxed)) {
                ThreadStat& me = ts[tid];
                me.cpu_first = current_cpu();
                auto compute_item = [&](long long it) {
                    double a = kcommon::now_sec();
                    long long st = 0;
                    int x0, x1, y0, y1;
                    if (unit == 0)      { y0 = (int)it; y1 = y0 + 1; x0 = 0; x1 = W; }
                    else if (unit == 1) { y0 = (int)(it / W); y1 = y0 + 1; x0 = (int)(it % W); x1 = x0 + 1; }
                    else { int tx = (int)(it % tiles_x), ty = (int)(it / tiles_x);
                           x0 = tx * T; x1 = std::min(W, x0 + T); y0 = ty * T; y1 = std::min(H, y0 + T); }
                    for (int y = y0; y < y1; y++)
                        for (int x = x0; x < x1; x++) {
                            kerr::PixelResult r = Tag::template trace<double>(x, y, W, H, P);
                            px[(size_t)y * W + x] = r;
                            st += r.steps;
                        }
                    double b = kcommon::now_sec();
                    me.busy += b - a;
                    me.first = std::min(me.first, a - t0);
                    me.last = std::max(me.last, b - t0);
                    me.items++;
                    me.steps += st;
                };
                if (weighted) {
                    const int chunk = tid < args.p_cores ? args.p_chunk : args.e_chunk;
                    while (true) {
                        const long long begin =next_item.fetch_add(chunk, std::memory_order_relaxed);
                        if (begin >= n_items)break;
                        me.distributions++;
                        const long long end = std::min(begin + chunk, n_items);
                        for (long long it = begin; it < end; ++it) compute_item(it);
                    }
                } else {
                    #pragma omp for schedule(runtime) nowait
                    for (long long it = 0; it < n_items; ++it) compute_item(it);
                    if (args.sched == "dynamic") {
                        int chunk = std::max(1, args.chunk);
                        me.distributions = (me.items + chunk -1) / chunk;
                    }
                    else {
                        me.distributions = -1;
                    }
                }
                me.cpu_last = current_cpu();
            }
        }
        t1 = kcommon::now_sec();
    });
    if (!ok) { std::fprintf(stderr, "unknown --algo %s (known: %s)\n", args.algo.c_str(), kerr::algo_list()); return 2; }

    if (affinity_failed.load()) {
        std::fprintf(stderr, "thread affinity failed\n"); return 3;
    }
    double max_busy = 0, sum_busy = 0;
    long long total_distributions = 0;
    for (auto& s : ts) { 
        max_busy = std::max(max_busy, s.busy); sum_busy += s.busy; 
        total_distributions += s.distributions;
    }
    if (!weighted && args.sched != "dynamic") total_distributions = -1;
    double imbalance = sum_busy > 0 ? max_busy / (sum_busy / nthreads) : 0;
    double makespan = t1 - t0;
    auto Tt = kcommon::totals(px);

    std::printf("RESULT prog=omp label=%s algo=%s W=%d H=%d threads=%d p_cores=%d e_cores=%d sched=%s chunk=%d unit=%s tile=%d p_chunk=%d e_chunk=%d pin_threads=%d "
                "time=%.6f steps=%lld evals=%lld max_busy=%.6f imbalance=%.4f overhead=%.6f\n distributions=%lld\n",
                args.label.c_str(), args.algo.c_str(), W, H, nthreads, args.p_cores, args.e_cores, args.sched.c_str(), args.chunk,
                args.unit.c_str(), T, args.p_chunk, args.e_chunk, int(pin), makespan, Tt.steps, Tt.evals, max_busy, imbalance, makespan - max_busy, total_distributions);

    if (!args.thread_csv.empty()) {
        FILE* f = std::fopen(args.thread_csv.c_str(), "w");
        if (f) {
            std::fprintf(f, "thread,cpu_first,cpu_last,busy,first,last,items,steps, distributions\n");
            for (int i = 0; i < nthreads; i++)
                std::fprintf(f, "%d,%d,%d,%.6f,%.6f,%.6f,%lld,%lld,%lld\n", i, ts[i].cpu_first, ts[i].cpu_last,
                             ts[i].busy, ts[i].first, ts[i].last, ts[i].items, ts[i].steps, ts[i].distributions);
            std::fclose(f);
        }
    }
    if (!args.out.empty()) kcommon::write_kbh(args.out, W, H, px);
    return 0;
}