// trace.h — trace one pixel with a given integrator.  Shared by CPU and GPU.
//
// The camera set-up, termination tests and sky shader are a verbatim port of the body of
// the x-loop in baseline/RTKerrBH.cpp.  Only the integration step is delegated to the
// Integrator template, so swapping algorithms never touches this file.
#pragma once

#include "kerr.h"
#include "integrators/original_rk4.h"

namespace kerr {

template <typename Real, template <typename> class Integrator = OriginalRK4>
KERR_HD PixelResult trace_pixel(int x, int y, int W, int H, const Params& P) {
    const Real M = Real(P.M);
    const Real a = Real(P.a);
    const Real FOV = Real(P.fov);
    const Real THETA_CAM = Real(P.theta_cam);
    const Real R_HORIZON = M + k_sqrt(M*M - a*a);
    const Real MAX_DIST = Real(P.max_dist);

    // screen coordinates = impact parameters (units of M)
    Real alpha = ((Real)x/W - Real(0.5)) * FOV;
    Real beta  = ((Real)y/H - Real(0.5)) * FOV * ((Real)H/W);

    State<Real> s{};
    s.r = Real(P.r_cam);
    s.theta = THETA_CAM;
    s.pt = Real(-1.0);
    s.pphi = -alpha * k_sin(THETA_CAM);
    s.ptheta = -beta;

    // initial p_r from the null condition H = 0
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

    PixelResult res{0, 0.0, 0, 0, 0, 0, 0.0};
    int escaped_status = 0;
    Real sky_brightness = Real(0.0);

    if (V_angular < Real(0.0)) {
        s.pr = -k_sqrt(-V_angular / inv_grr);

        const Ctx<Real> ctx{M, a, R_HORIZON};
        Integrator<Real> integ;
        integ.init(s, ctx);

        int i = 0;
        for (; i < P.max_steps; i++) {
            // cost accounting by region (does not affect the numerics)
            Real dist = s.r - R_HORIZON;
            if (dist > Real(100.0)) res.steps_far++;
            else if (dist > Real(10.0)) res.steps_mid++;

            res.evals += integ.step(s, ctx);

            if (s.r < R_HORIZON + Real(0.005)) { escaped_status = 0; i++; break; }  // shadow
            if (s.r > MAX_DIST)               { escaped_status = 1; i++; break; }  // sky
        }
        res.steps = i;
        res.h_rel = hamiltonian_rel(s, M, a);

        if (escaped_status == 1) {
            // ===== smooth sky shader (verbatim) =====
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
