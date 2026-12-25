// kerr.h — physics core shared by every program (CPU seq/OpenMP and CUDA).
//
//   * State / Params / PixelResult
//   * get_derivatives(): Hamilton's equations in Boyer–Lindquist coordinates
//   * hamiltonian_rel(): conservation diagnostic
//
// The arithmetic is a verbatim port of baseline/RTKerrBH.cpp, templated on `Real`
// (double or float).  With Real = double and -ffp-contract=off the Original pipeline is
// bit-identical to the original program.
//
// RULE: do not edit get_derivatives().  It is shared by OriginalRK4 (frozen) and every
// other integrator.  If your algorithm needs a different formulation (e.g. fewer divisions),
// add a NEW function (e.g. get_derivatives_fast) and call it from your own integrator.
#pragma once

#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define KERR_HD __host__ __device__ __forceinline__
#else
#define KERR_HD inline
#endif

namespace kerr {

// ---------------- math wrappers: same name for float/double, host/device -----------------
#ifdef __CUDA_ARCH__
KERR_HD double k_sin(double x) { return ::sin(x); }
KERR_HD double k_cos(double x) { return ::cos(x); }
KERR_HD double k_sqrt(double x) { return ::sqrt(x); }
KERR_HD double k_abs(double x) { return ::fabs(x); }
KERR_HD double k_pow(double x, double y) { return ::pow(x, y); }
#else
KERR_HD double k_sin(double x) { return std::sin(x); }
KERR_HD double k_cos(double x) { return std::cos(x); }
KERR_HD double k_sqrt(double x) { return std::sqrt(x); }
KERR_HD double k_abs(double x) { return std::fabs(x); }
KERR_HD double k_pow(double x, double y) { return std::pow(x, y); }
#endif
KERR_HD float k_sin(float x) { return sinf(x); }
KERR_HD float k_cos(float x) { return cosf(x); }
KERR_HD float k_sqrt(float x) { return sqrtf(x); }
KERR_HD float k_abs(float x) { return fabsf(x); }
KERR_HD float k_pow(float x, float y) { return powf(x, y); }
// sin and cos with one shared range reduction (CUDA sincos / sincosf; exact, not fast-math).
#ifdef __CUDA_ARCH__
KERR_HD void k_sincos(double x, double* s, double* c) { ::sincos(x, s, c); }
KERR_HD void k_sincos(float x, float* s, float* c) { ::sincosf(x, s, c); }
#else
KERR_HD void k_sincos(double x, double* s, double* c) { *s = std::sin(x); *c = std::cos(x); }
KERR_HD void k_sincos(float x, float* s, float* c) { *s = sinf(x); *c = cosf(x); }
#endif

// ---------------- parameters (same values as the original program) -----------------------
struct Params {
    double M = 1.0;
    double a = 0.999;               // spin
    double fov = 22.0;              // screen width in units of M (impact parameter), not degrees
    double r_cam = 1000.0;
    double theta_cam = 1.57079632679;
    double max_dist = 2000.0;       // escape radius
    int max_steps = 2000000;
    // adaptive RK45 (integrators/rk45_gpu.h); defaults = rk45.h Options
    double rk_rtol = 1e-6, rk_atol = 1e-9;
    double rk_h_initial = 5.0, rk_h_min = 1e-8, rk_h_max = 100.0;
};

template <typename Real>
struct State {
    Real r, theta, phi, t;
    Real pr, ptheta, pphi, pt;
};

// Constants an integrator needs, in the working precision.
template <typename Real>
struct Ctx {
    Real M, a, r_horizon;
};

// Per-pixel result.
struct PixelResult {
    int8_t status;       // 0 = shadow (captured by the horizon), 1 = sky (escaped)
    double brightness;   // sky shader value (0 for shadow pixels)
    int32_t steps;       // accepted integration steps (= cost of this pixel)
    int32_t evals;       // derivative evaluations (RK4: 4 per step; adaptive: incl. rejected)
    int32_t steps_far;   // steps taken while r - r_horizon > 100
    int32_t steps_mid;   // steps taken while 10 < r - r_horizon <= 100   (near = rest)
    double h_rel;        // |H| / sum|terms of H| at the end of the ray (0 = perfect)
};

// ---------------- Hamilton equations (verbatim port of get_derivatives) ------------------
template <typename Real>
KERR_HD void get_derivatives(const State<Real>& s, State<Real>& d, Real M, Real a) {
    Real r = s.r;
    Real th = s.theta;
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

    bool zero_L = (k_abs(s.pphi) < Real(1e-9));
    Real pphi2 = zero_L ? Real(0.0) : s.pphi * s.pphi;

    Real inv_gtt = - ((r2 + a2)*(r2 + a2)/Delta - a2*sin2) / Sigma;
    Real inv_gtp = - (a*(r2 + a2)/Delta - a) / Sigma;

    Real term_phi = Real(0.0);
    Real inv_gpp = Real(0.0);

    if (!zero_L) {
        inv_gpp = (Real(1.0)/sin2 - a2/Delta) / Sigma;
        term_phi = inv_gpp * s.pphi;
    }

    d.r     = inv_grr * s.pr;
    d.theta = inv_gth * s.ptheta;
    d.phi   = inv_gtp * s.pt + term_phi;
    d.t     = inv_gtt * s.pt + inv_gtp * s.pphi;

    Real dSig_dr  = Real(2.0) * r;
    Real dDel_dr  = Real(2.0) * r - Real(2.0) * M;
    Real term_r = (dDel_dr*Sigma - Delta*dSig_dr)/(Sigma*Sigma) * s.pr*s.pr
                - dSig_dr/(Sigma*Sigma) * s.ptheta*s.ptheta;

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

    d.pr = Real(-0.5) * (
        term_r +
        d_inv_gtt_dr*s.pt*s.pt +
        term_r_phi +
        Real(2.0)*d_inv_gtp_dr*s.pt*s.pphi
    );

    Real dSig_dth = Real(-2.0) * a2 * cost * sint;
    Real term_th = -(Delta*dSig_dth)/(Sigma*Sigma) * s.pr*s.pr
                 - dSig_dth/(Sigma*Sigma) * s.ptheta*s.ptheta;

    Real d_inv_gtt_dth = - ( (-a2*Real(2.0)*sint*cost)*Sigma - (num_gtt/Delta - a2*sin2)*dSig_dth ) / (Sigma*Sigma);
    Real d_inv_gtp_dth = - ( - (num_gtp/Delta - a)*dSig_dth ) / (Sigma*Sigma);

    Real term_th_phi = Real(0.0);
    if (!zero_L) {
        Real d_csc2 = Real(-2.0) * cost / (sin2 * sint);
        Real d_inv_gpp_dth = ( (d_csc2)*Sigma - (Real(1.0)/sin2 - a2/Delta)*dSig_dth ) / (Sigma*Sigma);
        term_th_phi = d_inv_gpp_dth * pphi2;
    }

    d.ptheta = Real(-0.5) * (
        term_th +
        d_inv_gtt_dth*s.pt*s.pt +
        term_th_phi +
        Real(2.0)*d_inv_gtp_dth*s.pt*s.pphi
    );

    d.pt = Real(0.0);
    d.pphi = Real(0.0);
}

// Relative Hamiltonian residual |H| / sum|terms|, evaluated in double without the clamps
// used by the integrator.  Diagnostic only.  Compile with -DKERR_NO_DIAG to remove it
// (e.g. when checking that an FP32 kernel contains no FP64 instructions).
template <typename Real>
KERR_HD double hamiltonian_rel(const State<Real>& s, Real M, Real a) {
#ifdef KERR_NO_DIAG
    (void)s; (void)M; (void)a;
    return 0.0;
#else
    double r = (double)s.r, th = (double)s.theta;
    double am = (double)a, mm = (double)M;
    double r2 = r*r, a2 = am*am;
    double c = k_cos(th), sn = k_sin(th);
    double sin2 = sn*sn;
    double Sigma = r2 + a2*c*c;
    double Delta = r2 - 2.0*mm*r + a2;
    double pr = (double)s.pr, pth = (double)s.ptheta, pph = (double)s.pphi, pt = (double)s.pt;
    double t_rr = Delta/Sigma * pr*pr;
    double t_th = pth*pth/Sigma;
    double t_tt = -((r2 + a2)*(r2 + a2)/Delta - a2*sin2)/Sigma * pt*pt;
    double t_tp = -2.0*(am*(r2 + a2)/Delta - am)/Sigma * pt*pph;
    double t_pp = (sin2 > 0.0) ? (1.0/sin2 - a2/Delta)/Sigma * pph*pph : 0.0;
    double H = t_rr + t_th + t_tt + t_tp + t_pp;
    double scale = k_abs(t_rr) + k_abs(t_th) + k_abs(t_tt) + k_abs(t_tp) + k_abs(t_pp);
    return scale > 0.0 ? k_abs(H) / scale : 0.0;
#endif
}

}  // namespace kerr
