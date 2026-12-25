// rk45_gpu.h — the team's V4 integrator (reduced state + Dormand–Prince RK45 with FSAL, see
// rk45.h / numerical_methods/Report.md) rewritten so that it compiles for the GPU and for any
// working precision Real (double or float).
//
// Why a separate file: rk45.h uses std::array, pointers to members and std:: math, none of which
// exist in CUDA device code, and it is hard-wired to double.  This file keeps the SAME
// arithmetic in the SAME order (the five state fields in the order r, theta, phi, pr, ptheta;
// stage sums skip zero coefficients exactly like rk45.h's combine()), so that on the CPU
//
//     --algo rk45g  (this file, Real = double)   is bit-identical to   --algo rk45
//
// (checked by eval/test_gpu.py).  On the GPU the result is not bit-identical: nvcc contracts
// a*b+c into FMA and CUDA's sin/cos/pow differ in the last bit, and the adaptive controller
// can turn such differences into a different accept/reject sequence.
//
// Tolerances and step limits come from Params (rk_rtol, rk_atol, rk_h_initial, rk_h_min,
// rk_h_max); the defaults are rk45.h's Options.
//
// Kahan = true (FP32 study): the accepted update  x += h * sum(b_j k_j)  is done with Kahan
// compensated summation; the compensation of every state field is carried from step to step.
// With Real = double this changes only the last bits.
#pragma once

#include "../kerr.h"

namespace kerr {
namespace rk45g {

#ifdef __CUDA_ARCH__
KERR_HD bool k_finite(double x) { return ::isfinite(x); }
KERR_HD bool k_finite(float x) { return ::isfinite(x); }
KERR_HD double k_nan() { return ::nan(""); }
#else
KERR_HD bool k_finite(double x) { return std::isfinite(x); }
KERR_HD bool k_finite(float x) { return std::isfinite(x); }
KERR_HD double k_nan() { return std::nan(""); }
#endif

template <typename Real> KERR_HD Real k_max(Real a, Real b) { return (a < b) ? b : a; }   // std::max
template <typename Real> KERR_HD Real k_min(Real a, Real b) { return (b < a) ? b : a; }   // std::min
template <typename Real> KERR_HD Real k_clamp(Real v, Real lo, Real hi) {                 // std::clamp
    return (v < lo) ? lo : (hi < v) ? hi : v;
}

constexpr int NF = 5;                      // dynamic fields: 0 r, 1 theta, 2 phi, 3 pr, 4 ptheta
template <typename Real> struct Y { Real v[NF]; };
template <typename Real> struct C { Real pt, pphi; };

// ---------------- RHS: port of rk45_detail::get_derivatives (same expressions) -------------
template <typename Real>
KERR_HD void deriv(const Y<Real>& s, Y<Real>& d, const C<Real>& c, Real M, Real a) {
    Real r = s.v[0];
    Real th = s.v[1];
    Real r2 = r*r;
    Real a2 = a*a;

    Real cost = k_cos(th);
    Real sint = k_sin(th);
    Real sin2 = sint*sint;

    if (sin2 < Real(1e-9)) sin2 = Real(1e-9);

    Real Sigma = r2 + a2 * cost*cost;
    Real Delta = r2 - Real(2.0)*M*r + a2;
    if (Delta < Real(1e-9)) Delta = Real(1e-9);

    Real inv_grr = Delta / Sigma;
    Real inv_gth = Real(1.0) / Sigma;

    bool zero_L = (k_abs(c.pphi) < Real(1e-9));
    Real pphi2 = zero_L ? Real(0.0) : c.pphi * c.pphi;

    Real inv_gtp = - (a*(r2 + a2)/Delta - a) / Sigma;

    Real term_phi = Real(0.0);
    Real inv_gpp = Real(0.0);

    if (!zero_L) {
        inv_gpp = (Real(1.0)/sin2 - a2/Delta) / Sigma;
        term_phi = inv_gpp * c.pphi;
    }

    d.v[0] = inv_grr * s.v[3];
    d.v[1] = inv_gth * s.v[4];
    d.v[2] = inv_gtp * c.pt + term_phi;

    Real dSig_dr  = Real(2.0) * r;
    Real dDel_dr  = Real(2.0) * r - Real(2.0) * M;
    Real term_r = (dDel_dr*Sigma - Delta*dSig_dr)/(Sigma*Sigma) * s.v[3]*s.v[3]
                - dSig_dr/(Sigma*Sigma) * s.v[4]*s.v[4];

    Real num_gtt = (r2 + a2)*(r2 + a2);
    Real d_num_gtt = Real(4.0)*r*(r2+a2);
    Real d_inv_gtt_dr = - ( (d_num_gtt*Delta - num_gtt*dDel_dr)/(Delta*Delta) * Sigma - (num_gtt/Delta - a2*sin2)*dSig_dr ) / (Sigma*Sigma);

    Real num_gtp = a*(r2 + a2);
    Real d_num_gtp = Real(2.0)*a*r;
    Real d_inv_gtp_dr = - ( (d_num_gtp*Delta - num_gtp*dDel_dr)/(Delta*Delta) * Sigma - (num_gtp/Delta - a)*dSig_dr ) / (Sigma*Sigma);

    Real term_r_phi = Real(0.0);
    if (!zero_L) {
        Real d_inv_gpp_dr = ( (- ( -a2*dDel_dr/(Delta*Delta) ) * Sigma) - (Real(1.0)/sin2 - a2/Delta)*dSig_dr ) / (Sigma*Sigma);
        term_r_phi = d_inv_gpp_dr * pphi2;
    }

    d.v[3] = Real(-0.5) * (
        term_r +
        d_inv_gtt_dr*c.pt*c.pt +
        term_r_phi +
        Real(2.0)*d_inv_gtp_dr*c.pt*c.pphi
    );

    Real dSig_dth = Real(-2.0) * a2 * cost * sint;
    Real term_th = -(Delta*dSig_dth)/(Sigma*Sigma) * s.v[3]*s.v[3]
                 - dSig_dth/(Sigma*Sigma) * s.v[4]*s.v[4];

    Real d_inv_gtt_dth = - ( (-a2*Real(2.0)*sint*cost)*Sigma - (num_gtt/Delta - a2*sin2)*dSig_dth ) / (Sigma*Sigma);
    Real d_inv_gtp_dth = - ( - (num_gtp/Delta - a)*dSig_dth ) / (Sigma*Sigma);

    Real term_th_phi = Real(0.0);
    if (!zero_L) {
        Real d_csc2 = Real(-2.0) * cost / (sin2 * sint);
        Real d_inv_gpp_dth = ( (d_csc2)*Sigma - (Real(1.0)/sin2 - a2/Delta)*dSig_dth ) / (Sigma*Sigma);
        term_th_phi = d_inv_gpp_dth * pphi2;
    }

    d.v[4] = Real(-0.5) * (
        term_th +
        d_inv_gtt_dth*c.pt*c.pt +
        term_th_phi +
        Real(2.0)*d_inv_gtp_dth*c.pt*c.pphi
    );
}

// ---------------- RHS, optimised for the GPU (--algo rk45_opt) ----------------------------
// Same formulas as deriv(), rearranged: 1/Sigma, 1/Delta and 1/sin^2 are computed once and
// multiplied (one division each instead of ~20 per call), and sin/cos share one range
// reduction.  Mathematically identical; the rounding differs in the last bits.
template <typename Real>
KERR_HD void deriv_opt(const Y<Real>& s, Y<Real>& d, const C<Real>& c, Real M, Real a) {
    const Real r = s.v[0], th = s.v[1];
    const Real r2 = r*r, a2 = a*a;
    Real sint, cost;
    k_sincos(th, &sint, &cost);
    Real sin2 = sint*sint;
    if (sin2 < Real(1e-9)) sin2 = Real(1e-9);
    const Real Sigma = r2 + a2 * cost*cost;
    Real Delta = r2 - Real(2.0)*M*r + a2;
    if (Delta < Real(1e-9)) Delta = Real(1e-9);
    const Real iS = Real(1.0) / Sigma, iD = Real(1.0) / Delta;
    const Real iS2 = iS*iS, iD2 = iD*iD;
    const Real pr2 = s.v[3]*s.v[3], pth2 = s.v[4]*s.v[4];

    const bool zero_L = (k_abs(c.pphi) < Real(1e-9));
    const Real pphi2 = zero_L ? Real(0.0) : c.pphi * c.pphi;
    const Real num_gtt = (r2 + a2)*(r2 + a2);
    const Real num_gtp = a*(r2 + a2);
    const Real gtt_part = num_gtt*iD - a2*sin2;
    const Real gtp_part = num_gtp*iD - a;
    const Real csc2 = zero_L ? Real(0.0) : Real(1.0) / sin2;
    const Real gpp_part = csc2 - a2*iD;

    d.v[0] = Delta*iS * s.v[3];
    d.v[1] = iS * s.v[4];
    d.v[2] = -gtp_part*iS * c.pt + (zero_L ? Real(0.0) : gpp_part*iS * c.pphi);

    const Real dSig_dr = Real(2.0) * r;
    const Real dDel_dr = Real(2.0) * r - Real(2.0) * M;
    const Real term_r = (dDel_dr*Sigma - Delta*dSig_dr)*iS2 * pr2 - dSig_dr*iS2 * pth2;
    const Real d_inv_gtt_dr = -((Real(4.0)*r*(r2+a2)*Delta - num_gtt*dDel_dr)*iD2 * Sigma - gtt_part*dSig_dr) * iS2;
    const Real d_inv_gtp_dr = -((Real(2.0)*a*r*Delta - num_gtp*dDel_dr)*iD2 * Sigma - gtp_part*dSig_dr) * iS2;
    const Real term_r_phi = zero_L ? Real(0.0) : ((a2*dDel_dr*iD2) * Sigma - gpp_part*dSig_dr) * iS2 * pphi2;
    d.v[3] = Real(-0.5) * (term_r + d_inv_gtt_dr*c.pt*c.pt + term_r_phi + Real(2.0)*d_inv_gtp_dr*c.pt*c.pphi);

    const Real dSig_dth = Real(-2.0) * a2 * cost * sint;
    const Real term_th = -(Delta*dSig_dth)*iS2 * pr2 - dSig_dth*iS2 * pth2;
    const Real d_inv_gtt_dth = -((-a2*Real(2.0)*sint*cost)*Sigma - gtt_part*dSig_dth) * iS2;
    const Real d_inv_gtp_dth = gtp_part*dSig_dth * iS2;
    Real term_th_phi = Real(0.0);
    if (!zero_L) {
        const Real d_csc2 = Real(-2.0) * cost * csc2 / sint;
        term_th_phi = (d_csc2*Sigma - gpp_part*dSig_dth) * iS2 * pphi2;
    }
    d.v[4] = Real(-0.5) * (term_th + d_inv_gtt_dth*c.pt*c.pt + term_th_phi + Real(2.0)*d_inv_gtp_dth*c.pt*c.pphi);
}

template <typename Real>
KERR_HD bool finite(const Y<Real>& s) {
#pragma unroll
    for (int p = 0; p < NF; ++p)
        if (!k_finite(s.v[p])) return false;
    return true;
}

// Dormand–Prince 5(4) coefficients, same values as rk_coefficients.h.  Kept as function-local
// constants so that, after unrolling, every coefficient is a compile-time immediate on the GPU.
#define KERR_DP_COEFFS                                                                         \
    const double A[6][5] = {                                                                   \
        {0, 0, 0, 0, 0},                                                                       \
        {0.20000000000000001, 0, 0, 0, 0},                                                     \
        {0.074999999999999997, 0.22500000000000001, 0, 0, 0},                                  \
        {0.97777777777777775, -3.7333333333333334, 3.5555555555555554, 0, 0},                  \
        {2.9525986892242035, -11.595793324188385, 9.8228928516994358, -0.29080932784636487, 0},\
        {2.8462752525252526, -10.757575757575758, 8.9064227177434727, 0.27840909090909088,     \
         -0.2735313036020583}};                                                                \
    const double B[6] = {0.091145833333333329, 0, 0.44923629829290207, 0.65104166666666663,   \
                         -0.322376179245283, 0.13095238095238096};                             \
    const double E[7] = {-0.0012326388888888888, 0, 0.0042527702905061394,                     \
                         -0.036979166666666667, 0.05086379716981132, -0.041904761904761903,    \
                         0.025000000000000001};

struct Tol { double rtol, atol, h_initial, h_min, h_max; };

template <typename Real, bool Kahan>
struct Adaptive {
    Real h;
    Y<Real> first;
    bool cached = false;
    Real comp[NF];             // Kahan compensation of every field (Kahan only)
    Real ccomp[NF];            // compensation that goes with the current candidate

    Real atol_, rtol_, hmin_, hmax_;   // converted to Real once (no double in the loop)
    KERR_HD explicit Adaptive(const Tol& o)
        : h(Real(o.h_initial)), atol_(Real(o.atol)), rtol_(Real(o.rtol)), hmin_(Real(o.h_min)), hmax_(Real(o.h_max)) {
#pragma unroll
        for (int p = 0; p < NF; ++p) { comp[p] = Real(0); ccomp[p] = Real(0); }
    }

    // One embedded RK45 trial; returns the normalised error (INFINITY if not finite).
    template <class RHS>
    KERR_HD Real embedded(const Y<Real>& s, Y<Real>& candidate, Y<Real>& last, Real step,
                          const Tol& o, int& evals, RHS rhs) {
        KERR_DP_COEFFS
        Y<Real> k[7];
        if (!cached) {
            rhs(s, first);
            ++evals;
            cached = true;
        }
        k[0] = first;
#pragma unroll
        for (int i = 1; i < 6; ++i) {                 // trial = combine(s, k, A[i], i, step)
            Y<Real> trial = s;
#pragma unroll
            for (int p = 0; p < NF; ++p) {
                Real sum = 0;
#pragma unroll
                for (int j = 0; j < i; ++j)
                    if (A[i][j] != 0.0) sum += Real(A[i][j]) * k[j].v[p];
                trial.v[p] += step * sum;
            }
            rhs(trial, k[i]);
            ++evals;
        }
        candidate = s;                                // candidate = combine(s, k, B, 6, step)
#pragma unroll
        for (int p = 0; p < NF; ++p) {
            Real sum = 0;
#pragma unroll
            for (int j = 0; j < 6; ++j)
                if (B[j] != 0.0) sum += Real(B[j]) * k[j].v[p];
            if (Kahan) {
                Real y = step * sum - comp[p];
                Real t = s.v[p] + y;
                ccomp[p] = (t - s.v[p]) - y;
                candidate.v[p] = t;
            } else {
                candidate.v[p] += step * sum;
            }
        }
        if (!finite(candidate)) return Real(INFINITY);
        rhs(candidate, k[6]);
        ++evals;
        last = k[6];
        if (!finite(last)) return Real(INFINITY);
        Real sum = 0;
#pragma unroll
        for (int p = 0; p < NF; ++p) {
            Real d = 0;
#pragma unroll
            for (int j = 0; j <= 6; ++j)
                if (E[j] != 0.0) d += Real(E[j]) * k[j].v[p];
            d /= atol_ + rtol_ * k_max(k_abs(s.v[p]), k_abs(candidate.v[p]));
            sum += d * d;
        }
        return k_abs(step) * k_sqrt(sum / Real(NF));
    }

    // One accepted interval, including rejected retries.  State unchanged on failure.
    template <class RHS>
    KERR_HD bool advance(Y<Real>& s, const Tol& o, int& evals, int& accepted, int& rejected, RHS rhs) {
        const Real exponent = Real(-1.0 / 5);
        const Real h_min = hmin_, h_max = hmax_;
        bool had_rejection = false;
        for (int attempt = 0; attempt < 100; ++attempt) {
            Y<Real> candidate, last;
            Real error = embedded(s, candidate, last, h, o, evals, rhs);
            if (k_finite(error) && error <= Real(1.0)) {
                s = candidate;
                ++accepted;
                if (Kahan) {
#pragma unroll
                    for (int p = 0; p < NF; ++p) comp[p] = ccomp[p];
                }
                first = last;
                cached = true;
                Real factor = error == Real(0)
                    ? Real(5.0)
                    : k_clamp(Real(0.9) * k_pow(error, exponent), Real(0.2), Real(5.0));
                if (had_rejection) factor = k_min(Real(1.0), factor);
                h = k_clamp(h * factor, h_min, h_max);
                return true;
            }
            ++rejected;
            had_rejection = true;
            if (h <= h_min) return false;
            Real factor = k_finite(error)
                ? k_clamp(Real(0.9) * k_pow(error, exponent), Real(0.1), Real(0.5))
                : Real(0.1);
            h = k_max(h_min, h * factor);
        }
        return false;
    }
};
#undef KERR_DP_COEFFS

// ---------------- one pixel: port of rk45_detail::trace -------------------------------------
template <typename Real, bool Kahan, bool Opt = false>
KERR_HD PixelResult trace(int x, int y, int W, int H, const Params& P) {
    const Real M = Real(P.M), a = Real(P.a), FOV = Real(P.fov);
    const Real R_CAM = Real(P.r_cam), THETA_CAM = Real(P.theta_cam);
    const Real R_HORIZON = M + k_sqrt(M*M - a*a);
    const Real MAX_DIST = Real(P.max_dist);
    const Tol opts{P.rk_rtol, P.rk_atol, P.rk_h_initial, P.rk_h_min, P.rk_h_max};
    PixelResult res{};
    res.h_rel = k_nan();                       // NaN h_rel marks numerical failures
    Real alpha = ((Real)x/W - Real(0.5)) * FOV;
    Real beta  = ((Real)y/H - Real(0.5)) * FOV * ((Real)H/W);

    Y<Real> s{};
    s.v[0] = R_CAM;
    s.v[1] = THETA_CAM;
    const C<Real> c{Real(-1.0), -alpha * k_sin(THETA_CAM)};
    s.v[4] = -beta;

    Real r = s.v[0]; Real th = s.v[1];
    Real r2 = r*r; Real a2 = a*a;
    Real Sigma = r2 + a2*k_cos(th)*k_cos(th);
    Real Delta = r2 - 2*M*r + a2;
    Real sin2 = k_sin(th)*k_sin(th);

    Real inv_grr = Delta / Sigma;
    Real inv_gth = Real(1.0) / Sigma;
    Real inv_gtt = - ((r2 + a2)*(r2 + a2)/Delta - a2*sin2) / Sigma;
    Real inv_gpp = (Real(1.0)/sin2 - a2/Delta) / Sigma;
    Real inv_gtp = - (a*(r2 + a2)/Delta - a) / Sigma;

    Real V_angular =
        inv_gtt*c.pt*c.pt +
        inv_gpp*c.pphi*c.pphi +
        Real(2.0)*inv_gtp*c.pt*c.pphi +
        inv_gth*s.v[4]*s.v[4];

    if (!k_finite(V_angular) || V_angular >= Real(0.0)) return res;
    s.v[3] = -k_sqrt(-V_angular / inv_grr);
    if (!finite(s)) return res;

    int evals = 0, accepted = 0, rejected = 0;
    Adaptive<Real, Kahan> integrator(opts);
    auto rhs = [&](const Y<Real>& in, Y<Real>& out) {
        if (Opt) deriv_opt(in, out, c, M, a); else deriv(in, out, c, M, a);
    };
    bool terminated = false;
    for (int i = 0; i < P.max_steps; ++i) {
        const Real dist = s.v[0] - R_HORIZON;
        if (!integrator.advance(s, opts, evals, accepted, rejected, rhs)) break;
        if (dist > Real(100.0)) ++res.steps_far;
        else if (dist > Real(10.0)) ++res.steps_mid;
        if (!finite(s)) break;
        if (s.v[0] < R_HORIZON + Real(0.005)) { terminated = true; break; }
        if (s.v[0] > MAX_DIST) { res.status = 1; terminated = true; break; }
    }
    res.steps = accepted;
    res.evals = evals;
    if (!terminated) return res;
    Real sky_brightness = Real(0.0);
    if (res.status == 1) {
        Real stripes_v = k_sin(Real(30.0) * s.v[2]);
        Real stripes_h = k_sin(Real(3.0) * s.v[1]);
        Real grid = Real(0.5) + Real(0.5) * (stripes_v * stripes_h);
        sky_brightness = k_pow(grid, Real(0.8));
        Real beaming = Real(1.0) - Real(0.5) * (alpha / (FOV/Real(2.0)));
        sky_brightness *= beaming;
        sky_brightness = Real(0.05) + Real(0.95) * sky_brightness;
        if (sky_brightness < Real(0.0)) sky_brightness = Real(0.0);
        if (sky_brightness > Real(1.0)) sky_brightness = Real(1.0);
    }
    if (!k_finite(sky_brightness)) { res.status = 0; return res; }
    res.brightness = sky_brightness;
    State<Real> diagnostic{};
    diagnostic.r = s.v[0]; diagnostic.theta = s.v[1]; diagnostic.phi = s.v[2];
    diagnostic.pr = s.v[3]; diagnostic.ptheta = s.v[4];
    diagnostic.pt = c.pt; diagnostic.pphi = c.pphi;
    res.h_rel = hamiltonian_rel(diagnostic, M, a);
    return res;
}

}  // namespace rk45g
}  // namespace kerr
