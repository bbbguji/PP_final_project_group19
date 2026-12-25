// common.h — CLI parsing, timing and output shared by all host programs.
#pragma once

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "kerr.h"

namespace kcommon {

struct Args {
    // common
    int W = 400;
    int H = 225;
    std::string algo = "original";  // see include/algos.h
    std::string out;                // output .bin path ("" = do not write)
    std::string label;              // free-form tag echoed in the RESULT line
    // OpenMP
    int threads = 0;                // 0 = OpenMP default
    int p_cores = 0;    // 0 = unspecified
    int e_cores = 0;    // 0 = unspecified
    std::string sched = "dynamic";  // static | dynamic | guided | weighted shceduling
    int p_chunk = 8;
    int e_chunk = 3;
    bool pin_threads = false;
    int chunk = 1;                  // <= 0 : implementation default
    std::string unit = "row";       // row | pixel | tile
    int tile = 8;                   // tile edge when unit == tile
    std::string thread_csv;         // per-thread stats CSV
    // CUDA
    std::string precision = "fp64"; // fp64 | fp32
    int bx = 32, by = 1;            // block shape (threads)
    int rows_per_launch = 0;        // 0 = whole image in one launch (see docs: TDR)
    // CUDA scheduling (src/cuda/sched.cu)
    std::string mode = "persistent";// bands | persistent
    double launch_ms = 1000;        // > 0: size each launch to about this many ms; 0: fixed sizes
    int items = 0;                  // persistent, launch_ms == 0: work items per launch (0 = all)
    int work_w = 8, work_h = 4;     // persistent: pixels per work item
    std::string fetch = "warp";     // persistent: a warp or a whole block takes one work item
    // adaptive RK45 on the GPU (rk45_gpu.h); < 0 = keep the Params default
    double rtol = -1, atol = -1, h_min = -1, h_max = -1, h_initial = -1;
};

inline void usage(const char* prog) {
    std::fprintf(stderr,
        "usage: %s [--w W] [--h H] [--algo NAME] [--out file.bin] [--label text]\n"
        "  OpenMP: [--threads N] [--sched static|dynamic|guided|weighted_dynamic] [--chunk C]\n"
        "          [--p-cores P --e-cores E] [--pin-threads]\n"
        "          [--p-chunk C --e-chunk C]\n"
        "          [--unit row|pixel|tile] [--tile T] [--thread-csv file.csv]\n"
        "  CUDA  : [--precision fp64|fp32] [--block BXxBY] [--rows-per-launch R]\n"
        "  sched : [--mode bands|persistent] [--launch-ms T] [--items N] [--work WxH] [--fetch warp|block]\n"
        "  rk45  : [--rtol R] [--atol A] [--h-min H] [--h-max H] [--h-initial H]   (GPU rk45 only)\n", prog);
}

inline Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; i++) {
        auto need = [&](const char* name) -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", name); usage(argv[0]); std::exit(2); }
            return argv[++i];
        };
        const char* k = argv[i];
        if      (!std::strcmp(k, "--w"))               a.W = std::atoi(need(k));
        else if (!std::strcmp(k, "--h"))               a.H = std::atoi(need(k));
        else if (!std::strcmp(k, "--algo"))            a.algo = need(k);
        else if (!std::strcmp(k, "--out"))             a.out = need(k);
        else if (!std::strcmp(k, "--label"))           a.label = need(k);
        else if (!std::strcmp(k, "--threads"))         a.threads = std::atoi(need(k));
        else if (!std::strcmp(k, "--p-cores"))         a.p_cores = std::atoi(need(k)); 
        else if (!std::strcmp(k, "--e-cores"))         a.e_cores = std::atoi(need(k)); 
        else if (!std::strcmp(k, "--sched"))           a.sched = need(k);
        else if (!std::strcmp(k, "--p-chunk"))         a.p_chunk = std::atoi(need(k));
        else if (!std::strcmp(k, "--e-chunk"))         a.e_chunk = std::atoi(need(k));
        else if (!std::strcmp(k, "--pin-threads"))     a.pin_threads = true;
        else if (!std::strcmp(k, "--chunk"))           a.chunk = std::atoi(need(k));
        else if (!std::strcmp(k, "--unit"))            a.unit = need(k);
        else if (!std::strcmp(k, "--tile"))            a.tile = std::atoi(need(k));
        else if (!std::strcmp(k, "--thread-csv"))      a.thread_csv = need(k);
        else if (!std::strcmp(k, "--precision"))       a.precision = need(k);
        else if (!std::strcmp(k, "--rows-per-launch")) a.rows_per_launch = std::atoi(need(k));
        else if (!std::strcmp(k, "--mode"))            a.mode = need(k);
        else if (!std::strcmp(k, "--launch-ms"))       a.launch_ms = std::atof(need(k));
        else if (!std::strcmp(k, "--items"))           a.items = std::atoi(need(k));
        else if (!std::strcmp(k, "--fetch"))           a.fetch = need(k);
        else if (!std::strcmp(k, "--rtol"))            a.rtol = std::atof(need(k));
        else if (!std::strcmp(k, "--atol"))            a.atol = std::atof(need(k));
        else if (!std::strcmp(k, "--h-min"))           a.h_min = std::atof(need(k));
        else if (!std::strcmp(k, "--h-max"))           a.h_max = std::atof(need(k));
        else if (!std::strcmp(k, "--h-initial"))       a.h_initial = std::atof(need(k));
        else if (!std::strcmp(k, "--work")) {
            const char* v = need(k);
            if (std::sscanf(v, "%dx%d", &a.work_w, &a.work_h) != 2) { std::fprintf(stderr, "--work expects WxH, e.g. 8x4\n"); std::exit(2); }
        }
        else if (!std::strcmp(k, "--block")) {
            const char* v = need(k);
            if (std::sscanf(v, "%dx%d", &a.bx, &a.by) != 2) { std::fprintf(stderr, "--block expects BXxBY, e.g. 8x8\n"); std::exit(2); }
        }
        else { usage(argv[0]); std::exit(2); }
    }
    return a;
}

// Apply the RK45 options given on the command line (GPU programs).
inline void apply_rk45(const Args& a, kerr::Params& P) {
    if (a.rtol > 0) P.rk_rtol = a.rtol;
    if (a.atol > 0) P.rk_atol = a.atol;
    if (a.h_min > 0) P.rk_h_min = a.h_min;
    if (a.h_max > 0) P.rk_h_max = a.h_max;
    if (a.h_initial > 0) P.rk_h_initial = a.h_initial;
}

inline double now_sec() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

struct Totals { long long steps = 0, evals = 0, n_far = 0, n_mid = 0; };
inline Totals totals(const std::vector<kerr::PixelResult>& px) {
    Totals t;
    for (auto& p : px) { t.steps += p.steps; t.evals += p.evals; t.n_far += p.steps_far; t.n_mid += p.steps_mid; }
    return t;
}

// Output format KBH1 (little endian), see docs/measuring.md:
//   char[4] "KBH1"; int32 W, H, stats_version;
//   int8 status[W*H]; double brightness[W*H];
//   stats_version >= 2: int32 steps[], evals[], steps_far[], steps_mid[]; double h_rel[]
inline bool write_kbh(const std::string& path, int W, int H, const std::vector<kerr::PixelResult>& px) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) { std::perror(path.c_str()); return false; }
    const char magic[4] = {'K', 'B', 'H', '1'};
    int32_t hdr[3] = {W, H, 2};
    std::fwrite(magic, 1, 4, f);
    std::fwrite(hdr, sizeof(int32_t), 3, f);
    const size_t n = (size_t)W * H;
    std::vector<int8_t> st(n);
    std::vector<double> br(n), hr(n);
    std::vector<int32_t> sp(n), ev(n), fa(n), mi(n);
    for (size_t i = 0; i < n; i++) {
        st[i] = px[i].status; br[i] = px[i].brightness; sp[i] = px[i].steps; ev[i] = px[i].evals;
        fa[i] = px[i].steps_far; mi[i] = px[i].steps_mid; hr[i] = px[i].h_rel;
    }
    std::fwrite(st.data(), 1, n, f);
    std::fwrite(br.data(), sizeof(double), n, f);
    std::fwrite(sp.data(), sizeof(int32_t), n, f);
    std::fwrite(ev.data(), sizeof(int32_t), n, f);
    std::fwrite(fa.data(), sizeof(int32_t), n, f);
    std::fwrite(mi.data(), sizeof(int32_t), n, f);
    std::fwrite(hr.data(), sizeof(double), n, f);
    std::fclose(f);
    return true;
}

}  // namespace kcommon
