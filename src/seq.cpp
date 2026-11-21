// seq.cpp — B1: sequential baseline (the denominator of every parallel speedup).
// With --algo original the output is bit-identical to baseline/RTKerrBH.cpp (B0).
#include <cstdio>
#include <vector>

#include "algos.h"
#include "common.h"
#include "trace.h"

int main(int argc, char** argv) {
    kcommon::Args args = kcommon::parse_args(argc, argv);
    const int W = args.W, H = args.H;
    kerr::Params P;
    std::vector<kerr::PixelResult> px((size_t)W * H);

    double t0 = 0, t1 = 0;
    bool ok = kerr::with_algo(args.algo, [&](auto tag) {
        using Tag = decltype(tag);
        t0 = kcommon::now_sec();
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++)
                px[(size_t)y * W + x] = Tag::template trace<double>(x, y, W, H, P);
        t1 = kcommon::now_sec();
    });
    if (!ok) { std::fprintf(stderr, "unknown --algo %s (known: %s)\n", args.algo.c_str(), kerr::algo_list()); return 2; }

    auto T = kcommon::totals(px);
    std::printf("RESULT prog=seq label=%s algo=%s W=%d H=%d threads=1 time=%.6f steps=%lld evals=%lld steps_far=%lld steps_mid=%lld\n",
                args.label.c_str(), args.algo.c_str(), W, H, t1 - t0, T.steps, T.evals, T.n_far, T.n_mid);
    if (!args.out.empty()) kcommon::write_kbh(args.out, W, H, px);
    return 0;
}
