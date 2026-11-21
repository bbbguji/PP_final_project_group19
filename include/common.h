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
    int W = 400;
    int H = 225;
    int threads = 0;            // 0 = OpenMP default
    std::string sched = "dynamic";  // static | dynamic | guided (OpenMP)
    int chunk = 1;
    std::string unit = "row";       // row | pixel | tile (OpenMP work unit)
    int tile = 8;                   // tile edge length when unit == tile
    std::string out;                // output .bin path ("" = do not write)
    std::string thread_csv;         // per-thread stats CSV ("" = do not write)
    std::string label;              // free-form tag echoed in the RESULT line
};

inline void usage(const char* prog) {
    std::fprintf(stderr,
        "usage: %s [--w W] [--h H] [--threads N] [--sched static|dynamic|guided]\n"
        "          [--chunk C] [--unit row|pixel|tile] [--tile T] [--out file.bin]\n"
        "          [--thread-csv file.csv] [--label text]\n", prog);
}

inline Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; i++) {
        auto need = [&](const char* name) -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", name); usage(argv[0]); std::exit(2); }
            return argv[++i];
        };
        if      (!std::strcmp(argv[i], "--w"))          a.W = std::atoi(need("--w"));
        else if (!std::strcmp(argv[i], "--h"))          a.H = std::atoi(need("--h"));
        else if (!std::strcmp(argv[i], "--threads"))    a.threads = std::atoi(need("--threads"));
        else if (!std::strcmp(argv[i], "--sched"))      a.sched = need("--sched");
        else if (!std::strcmp(argv[i], "--chunk"))      a.chunk = std::atoi(need("--chunk"));
        else if (!std::strcmp(argv[i], "--unit"))       a.unit = need("--unit");
        else if (!std::strcmp(argv[i], "--tile"))       a.tile = std::atoi(need("--tile"));
        else if (!std::strcmp(argv[i], "--out"))        a.out = need("--out");
        else if (!std::strcmp(argv[i], "--thread-csv")) a.thread_csv = need("--thread-csv");
        else if (!std::strcmp(argv[i], "--label"))      a.label = need("--label");
        else { usage(argv[0]); std::exit(2); }
    }
    return a;
}

inline double now_sec() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

// Output format KBH1 (little endian):
//   char[4] "KBH1"; int32 W, H, has_stats;
//   int8   status[W*H]; double brightness[W*H];
//   if has_stats: int32 steps[W*H]; double h_rel[W*H]
inline bool write_kbh(const std::string& path, int W, int H,
                      const std::vector<kerr::PixelResult>& px) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) { std::perror(path.c_str()); return false; }
    const char magic[4] = {'K', 'B', 'H', '1'};
    int32_t hdr[3] = {W, H, 1};
    std::fwrite(magic, 1, 4, f);
    std::fwrite(hdr, sizeof(int32_t), 3, f);
    const size_t n = (size_t)W * H;
    std::vector<int8_t> st(n); std::vector<double> br(n), hr(n); std::vector<int32_t> sp(n);
    for (size_t i = 0; i < n; i++) { st[i] = px[i].status; br[i] = px[i].brightness; sp[i] = px[i].steps; hr[i] = px[i].h_rel; }
    std::fwrite(st.data(), 1, n, f);
    std::fwrite(br.data(), sizeof(double), n, f);
    std::fwrite(sp.data(), sizeof(int32_t), n, f);
    std::fwrite(hr.data(), sizeof(double), n, f);
    std::fclose(f);
    return true;
}

inline long long total_steps(const std::vector<kerr::PixelResult>& px) {
    long long s = 0;
    for (auto& p : px) s += p.steps;
    return s;
}

}  // namespace kcommon
