// CPU-only V4 reduced-state Dormand-Prince RK45 with FSAL.
// Adapted from the team's v4.cpp and integrators.hpp; no standalone experiment I/O.
#pragma once
#include "../kerr.h"
#include "rk_coefficients.h"
#include <algorithm>
#include <array>
#include <limits>
#include <type_traits>

namespace kerr::rk45_detail {
using expm::RK45_A;
using expm::RK45_B;
using expm::RK45_E;
struct State { double r, theta, phi, pr, ptheta; };
struct RayConstants { double pt, pphi; };
struct Options {
    double rtol = 1e-6, atol = 1e-9;
    double h_initial = 5.0, h_min = 1e-8, h_max = 100.0;
};
// Always count actual work, including rejected trials, for PixelResult.
struct Counts {
    int rhs = 0, accepted = 0, rejected = 0;
    void eval(unsigned n = 1) { rhs += n; }
    void accept() { ++accepted; }
    void reject() { ++rejected; }
};
inline void get_derivatives(const State& s, State& d, const RayConstants& c, double M, double a) {
    double r = s.r;
    double th = s.theta;
    double r2 = r*r;
    double a2 = a*a;

    double cost = std::cos(th);
    double sint = std::sin(th);
    double sin2 = sint*sint;
    
    // Clamp to prevent singularity at poles
    if (sin2 < 1e-9) sin2 = 1e-9;

    double Sigma = r2 + a2 * cost*cost;
    double Delta = r2 - 2.0*M*r + a2;
    if (Delta < 1e-9) Delta = 1e-9;

    double inv_grr = Delta / Sigma;
    double inv_gth = 1.0 / Sigma;

    bool zero_L = (std::abs(c.pphi) < 1e-9);
    double pphi2 = zero_L ? 0.0 : c.pphi * c.pphi;

    double inv_gtp = - (a*(r2 + a2)/Delta - a) / Sigma;
    
    double term_phi = 0.0;
    double inv_gpp = 0.0;
    
    if (!zero_L) {
        inv_gpp = (1.0/sin2 - a2/Delta) / Sigma;
        term_phi = inv_gpp * c.pphi;
    }

    d.r     = inv_grr * s.pr;
    d.theta = inv_gth * s.ptheta;
    d.phi   = inv_gtp * c.pt + term_phi;

    double dSig_dr  = 2.0 * r;
    double dDel_dr  = 2.0 * r - 2.0 * M;
    double term_r = (dDel_dr*Sigma - Delta*dSig_dr)/(Sigma*Sigma) * s.pr*s.pr 
                  - dSig_dr/(Sigma*Sigma) * s.ptheta*s.ptheta;

    double num_gtt = (r2 + a2)*(r2 + a2);
    double d_num_gtt = 4.0*r*(r2+a2);
    double d_inv_gtt_dr = - ( (d_num_gtt*Delta - num_gtt*dDel_dr)/(Delta*Delta) * Sigma - (num_gtt/Delta - a2*sin2)*dSig_dr ) / (Sigma*Sigma);

    double num_gtp = a*(r2 + a2);
    double d_num_gtp = 2.0*a*r;
    double d_inv_gtp_dr = - ( (d_num_gtp*Delta - num_gtp*dDel_dr)/(Delta*Delta) * Sigma - (num_gtp/Delta - a)*dSig_dr ) / (Sigma*Sigma);

    double term_r_phi = 0.0;
    if (!zero_L) {
        double d_inv_gpp_dr = ( (- ( -a2*dDel_dr/(Delta*Delta) ) * Sigma) - (1.0/sin2 - a2/Delta)*dSig_dr ) / (Sigma*Sigma);
        term_r_phi = d_inv_gpp_dr * pphi2;
    }

    d.pr = -0.5 * (
        term_r +
        d_inv_gtt_dr*c.pt*c.pt +
        term_r_phi +
        2.0*d_inv_gtp_dr*c.pt*c.pphi
    );

    double dSig_dth = -2.0 * a2 * cost * sint;
    double term_th = -(Delta*dSig_dth)/(Sigma*Sigma) * s.pr*s.pr
                   - dSig_dth/(Sigma*Sigma) * s.ptheta*s.ptheta;

    double d_inv_gtt_dth = - ( (-a2*2.0*sint*cost)*Sigma - (num_gtt/Delta - a2*sin2)*dSig_dth ) / (Sigma*Sigma);
    double d_inv_gtp_dth = - ( - (num_gtp/Delta - a)*dSig_dth ) / (Sigma*Sigma);

    double term_th_phi = 0.0;
    if (!zero_L) {
        double d_csc2 = -2.0 * cost / (sin2 * sint); 
        double d_inv_gpp_dth = ( (d_csc2)*Sigma - (1.0/sin2 - a2/Delta)*dSig_dth ) / (Sigma*Sigma);
        term_th_phi = d_inv_gpp_dth * pphi2;
    }

    d.ptheta = -0.5 * (
        term_th +
        d_inv_gtt_dth*c.pt*c.pt +
        term_th_phi +
        2.0*d_inv_gtp_dth*c.pt*c.pphi
    );

}

template <class S>
inline constexpr std::array<double S::*, 5> error_fields = {
    &S::r,
    &S::theta,
    &S::phi,
    &S::pr,
    &S::ptheta
};

template <class S>
inline bool finite(const S& s) {
    for (auto p : error_fields<S>) {
        if (!std::isfinite(s.*p)) {
            return false;
        }
    }


    return true;
}


template <class S, class F>
inline void each_dynamic(F f) {
    for (auto p : error_fields<S>) {
        f(p);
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


template <class S>
struct Adaptive {
    double h;
    S first{};
    bool cached = false;

    explicit Adaptive(const Options& o)
        : h(o.h_initial) {}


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
    template <class RHS>
    bool advance(
        S& s,
        const Options& o,
        Counts& c,
        RHS rhs
    ) {

        constexpr double exponent = -1.0 / 5;

        bool had_rejection = false;

        for (int attempt = 0; attempt < 100; ++attempt) {
            S candidate{}, last{};
            double error = embedded(s, candidate, last, h, o, c, rhs);

            if (std::isfinite(error) && error <= 1.0) {
                s = candidate;
                c.accept();

                first = last;
                cached = true;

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


inline PixelResult trace(int x, int y, int W, int H, const Params& P) {
    const double M = P.M, a = P.a, FOV = P.fov;
    const double R_CAM = P.r_cam, THETA_CAM = P.theta_cam;
    const double R_HORIZON = M + std::sqrt(M*M - a*a);
    const double MAX_DIST = P.max_dist;
    const Options opts{};
    PixelResult res{};
    // Keep the existing binary mask; NaN h_rel marks numerical failures.
    res.h_rel = std::numeric_limits<double>::quiet_NaN();
    double alpha = ((double)x/W - 0.5) * FOV;
    double beta  = ((double)y/H - 0.5) * FOV * ((double)H/W);
    
    State s{};
    s.r = R_CAM;
    s.theta = THETA_CAM;
    const RayConstants c{-1.0, -alpha * std::sin(THETA_CAM)};
    s.ptheta = -beta;

    double r = s.r; double th = s.theta;
    double r2=r*r; double a2=a*a;
    double Sigma = r2 + a2*std::cos(th)*std::cos(th);
    double Delta = r2 - 2*M*r + a2;
    double sin2 = std::sin(th)*std::sin(th);
    
    double inv_grr = Delta / Sigma;
    double inv_gth = 1.0 / Sigma;
    double inv_gtt = - ((r2 + a2)*(r2 + a2)/Delta - a2*sin2) / Sigma;
    double inv_gpp = (1.0/sin2 - a2/Delta) / Sigma;
    double inv_gtp = - (a*(r2 + a2)/Delta - a) / Sigma;

    double V_angular = 
        inv_gtt*c.pt*c.pt + 
        inv_gpp*c.pphi*c.pphi + 
        2.0*inv_gtp*c.pt*c.pphi + 
        inv_gth*s.ptheta*s.ptheta;

    if (!std::isfinite(V_angular) || V_angular >= 0.0) return res;
    s.pr = -std::sqrt(-V_angular / inv_grr);
    if (!finite(s)) return res;
    Counts counts;
    Adaptive<State> integrator(opts);
    auto rhs = [&](const State& in, State& out) { get_derivatives(in, out, c, M, a); };
    bool terminated = false;
    for (int i = 0; i < P.max_steps; ++i) {
        const double dist = s.r - R_HORIZON;
        if (!integrator.advance(s, opts, counts, rhs)) break;
        if (dist > 100.0) ++res.steps_far;
        else if (dist > 10.0) ++res.steps_mid;
        if (!finite(s)) break;
        if (s.r < R_HORIZON + 0.005) { terminated = true; break; }
        if (s.r > MAX_DIST) { res.status = 1; terminated = true; break; }
    }
    res.steps = counts.accepted;
    res.evals = counts.rhs;
    if (!terminated) return res;
    double sky_brightness = 0.0;
    if (res.status == 1) {
        double stripes_v = std::sin(30.0 * s.phi);
        double stripes_h = std::sin(3.0 * s.theta);
        
        // soft grid pattern
        double grid = 0.5 + 0.5 * (stripes_v * stripes_h);
        
        // Sharpen slightly using power, but keep smooth
        sky_brightness = std::pow(grid, 0.8);

        // Doppler effect
        double beaming = 1.0 - 0.5 * (alpha / (FOV/2.0)); 
        sky_brightness *= beaming;

        sky_brightness = 0.05 + 0.95 * sky_brightness;
        
        if (sky_brightness < 0.0) sky_brightness = 0.0;
        if (sky_brightness > 1.0) sky_brightness = 1.0;
    }
    if (!std::isfinite(sky_brightness)) { res.status = 0; return res; }
    res.brightness = sky_brightness;
    kerr::State<double> diagnostic{};
    diagnostic.r = s.r; diagnostic.theta = s.theta; diagnostic.phi = s.phi;
    diagnostic.pr = s.pr; diagnostic.ptheta = s.ptheta;
    diagnostic.pt = c.pt; diagnostic.pphi = c.pphi;
    res.h_rel = hamiltonian_rel(diagnostic, M, a);
    return res;
}
} // namespace kerr::rk45_detail
