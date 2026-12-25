// algos.h — the registry of integrators selectable with --algo.
//
// To add an algorithm:
//   1. write include/integrators/<name>.h (interface: see original_rk4.h)
//   2. #include it below and add ONE line to KERR_FOR_EACH_ALGO
// Every program (seq, omp, cuda) then accepts --algo <name> automatically.
// RK45 is a separate CPU-only tag because it uses a reduced state.
#pragma once

#include <string>

#include "integrators/mixed_rk4.h"
#include "integrators/original_rk4.h"
#include "integrators/rk45_gpu.h"
#include "trace.h"
#ifndef __CUDACC__
#include "integrators/rk45.h"
#endif

namespace kerr {

// A type that carries an integrator; usable as a template argument (also for CUDA kernels).
template <template <typename> class I>
struct AlgoTag {
    template <typename Real>
    static KERR_HD PixelResult trace(int x, int y, int W, int H, const Params& P) {
        return trace_pixel<Real, I>(x, y, W, H, P);
    }
};

// V4 uses its own reduced state and trace loop; CPU only.
#ifndef __CUDACC__
struct RK45Tag {
    template <typename Real>
    static PixelResult trace(int x, int y, int W, int H, const Params& P) {
        static_assert(std::is_same<Real, double>::value, "rk45 requires FP64");
        return rk45_detail::trace(x, y, W, H, P);
    }
};
#endif

// rk45_gpu.h: the same V4 integrator for CPU and GPU, FP64 or FP32 (Kahan: compensated update).
template <bool Kahan, bool Opt = false>
struct RK45GTag {
    template <typename Real>
    static KERR_HD PixelResult trace(int x, int y, int W, int H, const Params& P) {
        return rk45g::trace<Real, Kahan, Opt>(x, y, W, H, P);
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
#ifndef __CUDACC__
    if (name == "rk45") { f(RK45Tag{}); return true; }          // CPU: the team's rk45.h
    if (name == "rk45g") { f(RK45GTag<false>{}); return true; } // CPU build of rk45_gpu.h (check)
    if (name == "rk45g_kahan") { f(RK45GTag<true>{}); return true; }
    if (name == "rk45g_opt") { f(RK45GTag<false, true>{}); return true; }
#else
    if (name == "rk45") { f(RK45GTag<false>{}); return true; }  // GPU: rk45_gpu.h
    if (name == "rk45_kahan") { f(RK45GTag<true>{}); return true; }
    if (name == "rk45_opt") { f(RK45GTag<false, true>{}); return true; }  // fewer divisions, sincos
#endif
    return false;
}

inline const char* algo_list() {
#define KERR_ALGO_NAME(str, I) str " "
    return KERR_FOR_EACH_ALGO(KERR_ALGO_NAME)
#ifndef __CUDACC__
        "rk45 rk45g rk45g_kahan rk45g_opt "
#else
        "rk45 rk45_kahan rk45_opt "
#endif
        ;
#undef KERR_ALGO_NAME
}

}  // namespace kerr
