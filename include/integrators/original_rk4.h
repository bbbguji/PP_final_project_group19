// original_rk4.h — the original program's integrator (FROZEN) and the reference integrator.
//
// Integrator interface (see docs/INTEGRATORS.md):
//
//   template <typename Real> struct MyIntegrator {
//       KERR_HD void init(const State<Real>& s, const Ctx<Real>& c);   // once per ray
//       KERR_HD int  step(State<Real>& s, const Ctx<Real>& c);         // advance ONE accepted
//                                                                       // step; return number of
//                                                                       // derivative evaluations
//   };
//
// The object lives for one ray only, so it may keep per-ray state (e.g. the current step
// size of an adaptive method).  It must be usable on the GPU: no heap, no std::vector,
// no recursion, no exceptions, no virtual functions.
#pragma once

#include "../kerr.h"

namespace kerr {

// RK4 step, verbatim port of rk4_step() in the original program.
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

    // The original writes `2*k2.r` with an int literal; 2 -> Real(2) is exact.
    s.r += h*(k1.r + Real(2)*k2.r + Real(2)*k3.r + k4.r)/Real(6.0);
    s.theta += h*(k1.theta + Real(2)*k2.theta + Real(2)*k3.theta + k4.theta)/Real(6.0);
    s.phi += h*(k1.phi + Real(2)*k2.phi + Real(2)*k3.phi + k4.phi)/Real(6.0);
    s.t += h*(k1.t + Real(2)*k2.t + Real(2)*k3.t + k4.t)/Real(6.0);
    s.pr += h*(k1.pr + Real(2)*k2.pr + Real(2)*k3.pr + k4.pr)/Real(6.0);
    s.ptheta += h*(k1.ptheta + Real(2)*k2.ptheta + Real(2)*k3.ptheta + k4.ptheta)/Real(6.0);
}

// Step-size heuristic of the original program.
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

// ===== FROZEN: the original algorithm.  Never modify (bit-identity with B0 depends on it).
template <typename Real>
struct OriginalRK4 {
    KERR_HD void init(const State<Real>&, const Ctx<Real>&) {}
    KERR_HD int step(State<Real>& s, const Ctx<Real>& c) {
        Real h = step_size_original(s, c.r_horizon);
        rk4_step(s, h, c.M, c.a);
        return 4;
    }
};

// Reference integrator for ACCURACY evaluation only: the same RK4 with every step divided
// by Div.  RK4 error ~ h^4, so Div = 8 is ~4000x more accurate than Original.  Check
// convergence by comparing Div = 4 and Div = 8 (eval/validate.py --tol).
template <typename Real, int Div>
struct ScaledRK4 {
    KERR_HD void init(const State<Real>&, const Ctx<Real>&) {}
    KERR_HD int step(State<Real>& s, const Ctx<Real>& c) {
        Real h = step_size_original(s, c.r_horizon) / Real(Div);
        rk4_step(s, h, c.M, c.a);
        return 4;
    }
};
template <typename Real> using RefRK4x2 = ScaledRK4<Real, 2>;
template <typename Real> using RefRK4x4 = ScaledRK4<Real, 4>;
template <typename Real> using RefRK4x8 = ScaledRK4<Real, 8>;

}  // namespace kerr
