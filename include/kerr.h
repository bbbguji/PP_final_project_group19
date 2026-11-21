// kerr.h — Kerr null-geodesic ray tracer core, shared by CPU (seq/OpenMP) and GPU (CUDA).
//
// The arithmetic here is a verbatim port of baseline/RTKerrBH.cpp (same expressions, same
// evaluation order), templated on the floating-point type `Real`.  With Real = double and
// -ffp-contract=off, trace_pixel<double>() is bit-identical to the original program.
// DO NOT "simplify" expressions in the Original policy: that breaks bit-identity with B0.
// Algorithmic changes go into a separate StepPolicy (B2), never into the Original path.
#pragma once

#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define KERR_HD __host__ __device__ __forceinline__
#else
#define KERR_HD inline
#endif

namespace kerr {

// ---------------- math wrappers (float -> sinf etc. on device; std:: on host) -------------
KERR_HD double k_sin(double x) { return std::sin(x); }
KERR_HD double k_cos(double x) { return std::cos(x); }
KERR_HD double k_sqrt(double x) { return std::sqrt(x); }
KERR_HD double k_abs(double x) { return std::fabs(x); }
KERR_HD double k_pow(double x, double y) { return std::pow(x, y); }
KERR_HD float k_sin(float x) { return sinf(x); }
KERR_HD float k_cos(float x) { return cosf(x); }
KERR_HD float k_sqrt(float x) { return sqrtf(x); }
KERR_HD float k_abs(float x) { return fabsf(x); }
KERR_HD float k_pow(float x, float y) { return powf(x, y); }

// ---------------- parameters (same values as the original program) -----------------------
struct Params {
    double M = 1.0;
    double a = 0.999;
    double fov = 22.0;
    double r_cam = 1000.0;
    double theta_cam = 1.57079632679;
    double max_dist = 2000.0;
    int max_steps = 2000000;
};

template <typename Real>
struct State {
    Real r, theta, phi, t;
    Real pr, ptheta, pphi, pt;
};

// Per-pixel result.  status: 0 = shadow (captured), 1 = sky (escaped).
struct PixelResult {
    int8_t status;
    double brightness;
    int32_t steps;   // number of RK4 steps taken (cost of this pixel)
    double h_rel;    // |H| / sum(|terms of H|) at the end of the ray (conservation check)
};

enum class StepPolicy { Original /* B0/B1 */, RadiusScaled /* B2, TODO */ };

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

// ---------------- RK4 (verbatim port of rk4_step) ----------------------------------------
template <typename Real>
KERR_HD void rk4_step(State<Real>& s, Real h, Real M, Real a) {
    State<Real> k1, k2, k3, k4, t;

    get_derivatives(s, k1, M, a);

    t = s; t.r += k1.r*h*Real(0.5); t.theta += k1.theta*h*Real(0.5);
    t.phi += k1.phi*h*Real(0.5); t.t += k1.t*h*Real(0.5);
    t.pr += k1.pr*h*Real(0.5); t.ptheta += k1.ptheta*h*Real(0.5);
    get_derivatives(t, k2, M, a);

    t = s; t.r += k2.r*h*Real(0.5); t.theta += k2.theta*h*Real(0.5);
    t.phi += k2.phi*h*Real(0.5); t.t += k2.t*h*Real(0.5);
    t.pr += k2.pr*h*Real(0.5); t.ptheta += k2.ptheta*h*Real(0.5);
    get_derivatives(t, k3, M, a);

    t = s; t.r += k3.r*h; t.theta += k3.theta*h;
    t.phi += k3.phi*h; t.t += k3.t*h;
    t.pr += k3.pr*h; t.ptheta += k3.ptheta*h;
    get_derivatives(t, k4, M, a);

    // NOTE: the original writes `2*k2.r` with an int literal; 2 -> Real(2) is exact.
    s.r += h*(k1.r + Real(2)*k2.r + Real(2)*k3.r + k4.r)/Real(6.0);
    s.theta += h*(k1.theta + Real(2)*k2.theta + Real(2)*k3.theta + k4.theta)/Real(6.0);
    s.phi += h*(k1.phi + Real(2)*k2.phi + Real(2)*k3.phi + k4.phi)/Real(6.0);
    s.t += h*(k1.t + Real(2)*k2.t + Real(2)*k3.t + k4.t)/Real(6.0);
    s.pr += h*(k1.pr + Real(2)*k2.pr + Real(2)*k3.pr + k4.pr)/Real(6.0);
    s.ptheta += h*(k1.ptheta + Real(2)*k2.ptheta + Real(2)*k3.ptheta + k4.ptheta)/Real(6.0);
}

// ---------------- step-size heuristic ----------------------------------------------------
template <typename Real>
KERR_HD Real step_size_original(const State<Real>& s, Real r_horizon) {
    Real dist_to_horizon = s.r - r_horizon;
    Real h;
    if (dist_to_horizon > Real(100.0)) {
        h = Real(10.0);
    } else if (dist_to_horizon > Real(10.0)) {
        h = Real(0.5);
    } else {
        h = Real(0.01) * dist_to_horizon;
    }
    Real sin_theta = k_abs(k_sin(s.theta));
    if (sin_theta < Real(0.1)) h *= (sin_theta * Real(5.0));
    if (h > Real(5.0)) h = Real(5.0);
    if (h < Real(1e-5)) h = Real(1e-5);
    return h;
}

// Relative Hamiltonian residual |H| / sum|terms|, evaluated without the clamps used in the
// integrator.  Used only for diagnostics (not part of the original program).
template <typename Real>
KERR_HD double hamiltonian_rel(const State<Real>& s, Real M, Real a) {
    double r = (double)s.r, th = (double)s.theta;
    double am = (double)a, mm = (double)M;
    double r2 = r*r, a2 = am*am;
    double c = std::cos(th), sn = std::sin(th);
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
    double scale = std::fabs(t_rr) + std::fabs(t_th) + std::fabs(t_tt) + std::fabs(t_tp) + std::fabs(t_pp);
    return scale > 0.0 ? std::fabs(H) / scale : 0.0;
}

// ---------------- one pixel (verbatim port of the body of the original x-loop) -----------
template <typename Real, StepPolicy Policy = StepPolicy::Original>
KERR_HD PixelResult trace_pixel(int x, int y, int W, int H, const Params& P) {
    const Real M = Real(P.M);
    const Real a = Real(P.a);
    const Real FOV = Real(P.fov);
    const Real THETA_CAM = Real(P.theta_cam);
    // original: const double R_HORIZON = M + std::sqrt(M*M - a*a);
    const Real R_HORIZON = M + k_sqrt(M*M - a*a);
    const Real MAX_DIST = Real(P.max_dist);

    Real alpha = ((Real)x/W - Real(0.5)) * FOV;
    Real beta  = ((Real)y/H - Real(0.5)) * FOV * ((Real)H/W);

    State<Real> s{};
    s.r = Real(P.r_cam);
    s.theta = THETA_CAM;
    s.pt = Real(-1.0);
    s.pphi = -alpha * k_sin(THETA_CAM);
    s.ptheta = -beta;

    Real r = s.r; Real th = s.theta;
    Real r2 = r*r; Real a2 = a*a;
    Real Sigma = r2 + a2*k_cos(th)*k_cos(th);
    Real Delta = r2 - Real(2)*M*r + a2;
    Real sin2 = k_sin(th)*k_sin(th);

    Real inv_grr = Delta / Sigma;
    Real inv_gth = Real(1.0) / Sigma;
    Real inv_gtt = - ((r2 + a2)*(r2 + a2)/Delta - a2*sin2) / Sigma;
    Real inv_gpp = (Real(1.0)/sin2 - a2/Delta) / Sigma;
    Real inv_gtp = - (a*(r2 + a2)/Delta - a) / Sigma;

    Real V_angular =
        inv_gtt*s.pt*s.pt +
        inv_gpp*s.pphi*s.pphi +
        Real(2.0)*inv_gtp*s.pt*s.pphi +
        inv_gth*s.ptheta*s.ptheta;

    PixelResult res{0, 0.0, 0, 0.0};
    int escaped_status = 0;
    Real sky_brightness = Real(0.0);

    if (V_angular < Real(0.0)) {
        s.pr = -k_sqrt(-V_angular / inv_grr);

        int i = 0;
        for (; i < P.max_steps; i++) {
            Real h = step_size_original(s, R_HORIZON);   // TODO(B2): switch on Policy
            rk4_step(s, h, M, a);
            if (s.r < R_HORIZON + Real(0.005)) { escaped_status = 0; i++; break; }
            if (s.r > MAX_DIST)               { escaped_status = 1; i++; break; }
        }
        res.steps = i;
        res.h_rel = hamiltonian_rel(s, M, a);

        if (escaped_status == 1) {
            Real stripes_v = k_sin(Real(30.0) * s.phi);
            Real stripes_h = k_sin(Real(3.0) * s.theta);
            Real grid = Real(0.5) + Real(0.5) * (stripes_v * stripes_h);
            sky_brightness = k_pow(grid, Real(0.8));
            Real beaming = Real(1.0) - Real(0.5) * (alpha / (FOV/Real(2.0)));
            sky_brightness *= beaming;
            sky_brightness = Real(0.05) + Real(0.95) * sky_brightness;
            if (sky_brightness < Real(0.0)) sky_brightness = Real(0.0);
            if (sky_brightness > Real(1.0)) sky_brightness = Real(1.0);
        }
    }

    res.status = (int8_t)escaped_status;
    res.brightness = (double)sky_brightness;
    return res;
}

}  // namespace kerr
