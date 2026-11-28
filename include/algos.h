// algos.h — the registry of integrators selectable with --algo.
//
// To add an algorithm:
//   1. write include/integrators/<name>.h (interface: see original_rk4.h)
//   2. #include it below and add ONE line to KERR_FOR_EACH_ALGO
// Every program (seq, omp, cuda) then accepts --algo <name> automatically.
#pragma once

#include <string>

#include "integrators/mixed_rk4.h"
#include "integrators/original_rk4.h"
#include "trace.h"
// #include "integrators/your_new_method.h"

namespace kerr {

// A type that carries an integrator; usable as a template argument (also for CUDA kernels).
template <template <typename> class I>
struct AlgoTag {
    template <typename Real>
    static KERR_HD PixelResult trace(int x, int y, int W, int H, const Params& P) {
        return trace_pixel<Real, I>(x, y, W, H, P);
    }
};

// X(name-string, Integrator-template)
#define KERR_FOR_EACH_ALGO(X)       \
    X("original", OriginalRK4)      \
    X("ref2", RefRK4x2)             \
    X("ref4", RefRK4x4)             \
    X("ref8", RefRK4x8)             \
    X("mix_pos", MixPosRK4)         \
    X("mix_all", MixAllRK4)         \
    X("kahan", KahanRK4)

// Calls f(AlgoTag<Integrator>{}) for the integrator named `name`; returns false if unknown.
template <class F>
bool with_algo(const std::string& name, F&& f) {
#define KERR_ALGO_CASE(str, I) if (name == str) { f(AlgoTag<I>{}); return true; }
    KERR_FOR_EACH_ALGO(KERR_ALGO_CASE)
#undef KERR_ALGO_CASE
    return false;
}

inline const char* algo_list() {
#define KERR_ALGO_NAME(str, I) str " "
    return KERR_FOR_EACH_ALGO(KERR_ALGO_NAME);
#undef KERR_ALGO_NAME
}

}  // namespace kerr
