
#pragma once

#include "experiment.hpp"
#include "rk_coefficients.hpp"

#include <array>
#include <type_traits>

namespace expm {

// The five output-relevant variables have identical error weights in V2-V4.
// t is integrated in V2-V3 but is not used by the controller or image shader.
template <class S>
inline constexpr std::array<double S::*, 5> error_fields = {
    &S::r,
    &S::theta,
    &S::phi,
    &S::pr,
    &S::ptheta
};

template <class S, class = void>
struct HasTime : std::false_type {};

template <class S>
struct HasTime<S, std::void_t<decltype(&S::t)>> : std::true_type {};


template <class S>
inline bool finite(const S& s) {
    for (auto p : error_fields<S>) {
        if (!std::isfinite(s.*p)) {
            return false;
        }
    }

    if constexpr (HasTime<S>::value) {
        return std::isfinite(s.t) &&
               std::isfinite(s.pt) &&
               std::isfinite(s.pphi);
    }

    return true;
}


template <class S, class F>
inline void each_dynamic(F f) {
    for (auto p : error_fields<S>) {
        f(p);
    }

    if constexpr (HasTime<S>::value) {
        f(&S::t);
    }
}


template <class S>
double scale(
    const S& a,
    const S& b,
    double S::*p,
    const Options& o
) {
    return o.atol + o.rtol * std::max(
        std::abs(a.*p),
        std::abs(b.*p)
    );
}


template <class S, std::size_t N>
S combine(
    const S& s,
    const std::array<S, N>& k,
    const double* weights,
    int n,
    double h
) {
    S result = s;

    each_dynamic<S>([&](auto p) {
        double sum = 0;

        for (int j = 0; j < n; ++j) {
            if (weights[j] != 0.0) {
                sum += weights[j] * (k[j].*p);
            }
        }

        result.*p += h * sum;
    });

    return result;
}


// Original heuristic used by V0 and the corresponding V4 parent.
template <class S>
double heuristic_h(const S& s, double horizon) {
    double dist_to_horizon = s.r - horizon;
    double h;

    if (dist_to_horizon > 100.0) {
        h = 10.0;
    } else if (dist_to_horizon > 10.0) {
        h = 0.5;
    } else {
        h = 0.01 * dist_to_horizon;
    }

    double sin_theta = std::abs(std::sin(s.theta));

    if (sin_theta < 0.1) {
        h *= sin_theta * 5.0;
    }

    if (h > 5.0) {
        h = 5.0;
    }

    if (h < 1e-5) {
        h = 1e-5;
    }

    return h;
}


template <class S>
struct Adaptive {
    double h;
    S first{};
    bool cached = false;

    explicit Adaptive(const Options& o)
        : h(o.h_initial) {}


    // One trial of RK4 step doubling: accept the two-half-step result (no extrapolation).
    template <class RK4>
    double doubling(
        const S& s,
        S& candidate,
        double step,
        const Options& o,
        Counts& c,
        RK4 rk4
    ) {
        S full = s;
        candidate = s;

        rk4(full, step);
        rk4(candidate, step * 0.5);
        rk4(candidate, step * 0.5);

        c.eval(12);

        if (!finite(full) || !finite(candidate)) {
            return INFINITY;
        }

        double sum = 0;

        for (auto p : error_fields<S>) {
            double e = ((candidate.*p) - (full.*p))
                       / 15.0
                       / scale(s, candidate, p, o);

            sum += e * e;
        }

        return std::sqrt(sum / error_fields<S>.size());
    }


    // Embedded RK: reuse the starting derivative across retries and the endpoint
    // derivative across accepted steps (FSAL). Count actual RHS calls.
    template <class RHS>
    double embedded(
        const S& s,
        S& candidate,
        S& last,
        double step,
        const Options& o,
        Counts& c,
        RHS rhs
    ) {
        constexpr int stages = 6;

        std::array<S, stages + 1> k{};

        if (!cached) {
            rhs(s, first);
            c.eval();
            cached = true;
        }

        k[0] = first;

        for (int i = 1; i < stages; ++i) {
            S trial = combine(s, k, RK45_A[i], i, step);

            rhs(trial, k[i]);
            c.eval();
        }

        candidate = combine(s, k, RK45_B, stages, step);

        if (!finite(candidate)) {
            return INFINITY;
        }

        rhs(candidate, k[stages]);
        c.eval();

        last = k[stages];

        // The derivative itself can be nonfinite even when the state is finite.
        if (!finite(last)) {
            return INFINITY;
        }

        // RK45: estimate the local error using the embedded 4th-order formula.
        double sum = 0;

        for (auto p : error_fields<S>) {
            double d = 0;

            for (int j = 0; j <= stages; ++j) {
                if (RK45_E[j] != 0.0) {
                    d += RK45_E[j] * (k[j].*p);
                }
            }

            d /= scale(s, candidate, p, o);
            sum += d * d;
        }

        return std::abs(step) * std::sqrt(
            sum / error_fields<S>.size()
        );
    }


    // One accepted interval, including rejected retries. State is unchanged on failure.
    template <Method M, class RHS, class RK4>
    bool advance(
        S& s,
        const Options& o,
        Counts& c,
        RHS rhs,
        RK4 rk4
    ) {
        static_assert(
            M == Method::Doubling || M == Method::RK45
        );

        constexpr double exponent = -1.0 / 5;

        bool had_rejection = false;

        for (int attempt = 0; attempt < 100; ++attempt) {
            S candidate{}, last{};
            double error;

            if constexpr (M == Method::Doubling) {
                error = doubling(s, candidate, h, o, c, rk4);
            } else {
                error = embedded(s, candidate, last, h, o, c, rhs);
            }

            if (std::isfinite(error) && error <= 1.0) {
                s = candidate;
                c.accept();

                if constexpr (M != Method::Doubling) {
                    first = last;
                    cached = true;
                }

                double factor = error == 0
                    ? 5.0
                    : std::clamp(
                        0.9 * std::pow(error, exponent),
                        0.2,
                        5.0
                    );

                if (had_rejection) {
                    factor = std::min(1.0, factor);
                }

                h = std::clamp(h * factor, o.h_min, o.h_max);

                return true;
            }

            c.reject();
            had_rejection = true;

            if (h <= o.h_min) {
                return false;
            }

            double factor = std::isfinite(error)
                ? std::clamp(
                    0.9 * std::pow(error, exponent),
                    0.1,
                    0.5
                )
                : 0.1;

            h = std::max(o.h_min, h * factor);
        }

        return false;
    }
};

} // namespace expm
