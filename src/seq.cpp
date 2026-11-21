// seq.cpp — B1: sequential baseline. Same numerics as baseline/RTKerrBH.cpp (bit-identical
// output with -ffp-contract=off), but parameterised, instrumented, and with I/O outside timing.
#include <cstdio>
#include <vector>

#include "common.h"
#include "kerr.h"

int main(int argc, char** argv) {
    kcommon::Args args = kcommon::parse_args(argc, argv);
    const int W = args.W, H = args.H;
    kerr::Params P;
    std::vector<kerr::PixelResult> px((size_t)W * H);

    double t0 = kcommon::now_sec();
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++)
            px[(size_t)y * W + x] = kerr::trace_pixel<double>(x, y, W, H, P);
    double t1 = kcommon::now_sec();

    long long steps = kcommon::total_steps(px);
    std::printf("RESULT prog=seq label=%s W=%d H=%d threads=1 time=%.6f steps=%lld\n",
                args.label.c_str(), W, H, t1 - t0, steps);
    if (!args.out.empty()) kcommon::write_kbh(args.out, W, H, px);
    return 0;
}
