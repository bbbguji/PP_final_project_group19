// mixed_rk4.h — the original RK4 with a more precise ACCUMULATION of the state (GPU precision study).
//
// Why: in FP32 the update  theta += h * dtheta  can be smaller than half an ulp of theta near
// the pole; it then rounds away, theta freezes and the ray hits max_steps
// (profiling/gpu_fp32_stuck/README.md).  The derivatives themselves are fine in FP32.
//
// All three variants compute the step size and the four RK4 stages exactly like OriginalRK4,
// in the working precision Real.  Only the final  x += increment  differs:
//
//   mix_pos   r, theta, phi, t are accumulated in double (a copy kept inside the integrator);
//             pr, ptheta as in the original.          FP64 work per step: 4 adds + conversions
//   mix_all   all six variables accumulated in double. FP64 work per step: 6 adds + conversions
//   kahan     all six variables accumulated in Real with Kahan compensated summation
//             (no FP64 instruction at all; ~3 extra Real adds per variable)
//
// After each step the precise value is rounded back into the Real state, which the trace loop
// uses for the termination tests, the sky shader and the next step.
//
// With Real = double, mix_pos and mix_all are bit-identical to OriginalRK4 (same increment,
// same additions); kahan is not (the compensation changes the last bits).
#pragma once

#include "original_rk4.h"

namespace kerr {

// The increment of one original RK4 step: inc.x = h*(k1 + 2 k2 + 2 k3 + k4)/6, the same
// expressions as rk4_step(), so that  s.x += inc.x  reproduces it exactly.
template <typename Real>
KERR_HD void rk4_increment(const State<Real>& s, Real h, Real M, Real a, State<Real>& inc) {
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

    inc.r = h*(k1.r + Real(2)*k2.r + Real(2)*k3.r + k4.r)/Real(6.0);
    inc.theta = h*(k1.theta + Real(2)*k2.theta + Real(2)*k3.theta + k4.theta)/Real(6.0);
    inc.phi = h*(k1.phi + Real(2)*k2.phi + Real(2)*k3.phi + k4.phi)/Real(6.0);
    inc.t = h*(k1.t + Real(2)*k2.t + Real(2)*k3.t + k4.t)/Real(6.0);
    inc.pr = h*(k1.pr + Real(2)*k2.pr + Real(2)*k3.pr + k4.pr)/Real(6.0);
    inc.ptheta = h*(k1.ptheta + Real(2)*k2.ptheta + Real(2)*k3.ptheta + k4.ptheta)/Real(6.0);
}

// Positions (and with Momenta = true also pr, ptheta) accumulated in double.
template <typename Real, bool Momenta>
struct MixedRK4 {
    double r, theta, phi, t, pr, ptheta;

    KERR_HD void init(const State<Real>& s, const Ctx<Real>&) {
        r = s.r; theta = s.theta; phi = s.phi; t = s.t; pr = s.pr; ptheta = s.ptheta;
    }
    KERR_HD int step(State<Real>& s, const Ctx<Real>& c) {
        Real h = step_size_original(s, c.r_horizon);
        State<Real> inc;
        rk4_increment(s, h, c.M, c.a, inc);
        r += (double)inc.r;         s.r = (Real)r;
        theta += (double)inc.theta; s.theta = (Real)theta;
        phi += (double)inc.phi;     s.phi = (Real)phi;
        t += (double)inc.t;         s.t = (Real)t;
        if (Momenta) {
            pr += (double)inc.pr;         s.pr = (Real)pr;
            ptheta += (double)inc.ptheta; s.ptheta = (Real)ptheta;
        } else {
            s.pr += inc.pr;
            s.ptheta += inc.ptheta;
        }
        return 4;
    }
};
template <typename Real> using MixPosRK4 = MixedRK4<Real, false>;
template <typename Real> using MixAllRK4 = MixedRK4<Real, true>;

// Kahan compensated summation in the working precision: c holds the part of the previous
// increments that was rounded away, and is added back on the next step.
template <typename Real>
KERR_HD void kahan_add(Real& x, Real& c, Real inc) {
    Real y = inc - c;
    Real sum = x + y;
    c = (sum - x) - y;   // what was lost: (sum - x) is what actually got added
    x = sum;
}

template <typename Real>
struct KahanRK4 {
    Real cr, ctheta, cphi, ct, cpr, cptheta;

    KERR_HD void init(const State<Real>&, const Ctx<Real>&) {
        cr = ctheta = cphi = ct = cpr = cptheta = Real(0);
    }
    KERR_HD int step(State<Real>& s, const Ctx<Real>& c) {
        Real h = step_size_original(s, c.r_horizon);
        State<Real> inc;
        rk4_increment(s, h, c.M, c.a, inc);
        kahan_add(s.r, cr, inc.r);
        kahan_add(s.theta, ctheta, inc.theta);
        kahan_add(s.phi, cphi, inc.phi);
        kahan_add(s.t, ct, inc.t);
        kahan_add(s.pr, cpr, inc.pr);
        kahan_add(s.ptheta, cptheta, inc.ptheta);
        return 4;
    }
};

}  // namespace kerr
