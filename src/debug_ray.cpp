// debug_ray.cpp — print the trajectory of ONE ray (CPU only), to see why a ray gets stuck.
//
//   bin/debug_ray --w 1200 --h 675 --x 600 --y 18 --precision fp32 [--every 100000] [--rows 40]
//
// The camera set-up and the loop are a copy of include/trace.h with print statements added,
// using the same OriginalRK4 integrator.  At the end the result is compared with
// trace_pixel() for the same pixel, so a drift between this copy and trace.h is detected.
//
// The "stuck window" starts at the first step where theta did not change.
// Columns: step, r, theta, distance of theta to the nearest pole, sin(theta), step size h,
// h*dr/dlambda and h*dtheta/dlambda (the change the step *should* make), ulp(r), ulp(theta)
// (the smallest change the precision can represent), and whether r / theta actually changed.
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>

#include "trace.h"

using namespace kerr;

struct Opt {
    int W = 1200, H = 675, x = 600, y = 18;
    std::string precision = "fp32";
    long every = 100000;   // print a row every N steps
    int rows = 40;         // rows printed around the first stagnant step
};

template <typename Real>
static Real ulp(Real v) { return std::nextafter(v, std::numeric_limits<Real>::infinity()) - v; }

template <typename Real>
static void row(long i, const State<Real>& s, Real h, Real hdr, Real hdth, bool rch, bool thch) {
    const double pi = 3.14159265358979323846;
    double th = (double)s.theta;
    double pole = std::fabs(std::remainder(th, pi));   // distance to theta = k*pi
    std::printf("%9ld  %12.6f  %13.9f  %10.3e  %10.3e  %9.2e  %10.3e  %10.3e  %9.2e  %9.2e  %s  %s\n",
                i, (double)s.r, th, pole, std::fabs(std::sin(th)), (double)h, (double)hdr, (double)hdth,
                (double)ulp(s.r), (double)ulp(s.theta), rch ? "yes" : " NO", thch ? "yes" : " NO");
}

template <typename Real>
static int run(const Opt& o) {
    Params P;
    const Real M = Real(P.M), a = Real(P.a), FOV = Real(P.fov), THETA_CAM = Real(P.theta_cam);
    const Real R_HORIZON = M + k_sqrt(M * M - a * a);
    const Real MAX_DIST = Real(P.max_dist);

    // ---- camera set-up: copy of trace.h ----
    Real alpha = ((Real)o.x / o.W - Real(0.5)) * FOV;
    Real beta = ((Real)o.y / o.H - Real(0.5)) * FOV * ((Real)o.H / o.W);
    State<Real> s{};
    s.r = Real(P.r_cam);
    s.theta = THETA_CAM;
    s.pt = Real(-1.0);
    s.pphi = -alpha * k_sin(THETA_CAM);
    s.ptheta = -beta;
    Real r = s.r, th = s.theta, r2 = r * r, a2 = a * a;
    Real Sigma = r2 + a2 * k_cos(th) * k_cos(th);
    Real Delta = r2 - Real(2) * M * r + a2;
    Real sin2 = k_sin(th) * k_sin(th);
    Real inv_grr = Delta / Sigma, inv_gth = Real(1.0) / Sigma;
    Real inv_gtt = -((r2 + a2) * (r2 + a2) / Delta - a2 * sin2) / Sigma;
    Real inv_gpp = (Real(1.0) / sin2 - a2 / Delta) / Sigma;
    Real inv_gtp = -(a * (r2 + a2) / Delta - a) / Sigma;
    Real V = inv_gtt * s.pt * s.pt + inv_gpp * s.pphi * s.pphi + Real(2.0) * inv_gtp * s.pt * s.pphi +
             inv_gth * s.ptheta * s.ptheta;

    std::printf("pixel (%d, %d) of %dx%d, %s: alpha = %.6g, beta = %.6g, p_phi = %.3g\n", o.x, o.y, o.W, o.H,
                o.precision.c_str(), (double)alpha, (double)beta, (double)s.pphi);
    if (!(V < Real(0.0))) { std::printf("V_angular >= 0: ray not traced (shadow)\n"); return 0; }
    s.pr = -k_sqrt(-V / inv_grr);

    const Ctx<Real> ctx{M, a, R_HORIZON};
    OriginalRK4<Real> integ;
    integ.init(s, ctx);

    std::printf("\n%9s  %12s  %13s  %10s  %10s  %9s  %10s  %10s  %9s  %9s  %s  %s\n", "step", "r", "theta",
                "to pole", "|sin th|", "h", "h*dr", "h*dth", "ulp(r)", "ulp(th)", "r?", "th?");
    long first_stuck = -1, n_stuck = 0, printed_after = 0;
    int status = 0;
    long i = 0;
    for (; i < P.max_steps; i++) {
        State<Real> prev = s, d;
        Real h = step_size_original(s, R_HORIZON);
        get_derivatives(s, d, M, a);                     // for printing only
        integ.step(s, ctx);
        bool rch = s.r != prev.r, thch = s.theta != prev.theta;
        bool stuck = !thch;   // theta did not move although the step should have moved it
        if (stuck) { n_stuck++; if (first_stuck < 0) first_stuck = i; }
        // print: first steps, every N steps, and the first `rows` steps from the first stagnation on
        bool window = first_stuck >= 0 && printed_after < o.rows;
        if (window) printed_after++;
        if (i < 3 || i % o.every == 0 || window) row(i, prev, h, h * d.r, h * d.theta, rch, thch);
        if (s.r < R_HORIZON + Real(0.005)) { status = 0; i++; break; }
        if (s.r > MAX_DIST) { status = 1; i++; break; }
    }
    row(i, s, Real(0), Real(0), Real(0), true, true);

    std::printf("\nresult: %s after %ld steps\n", status ? "sky (escaped)" : (i >= P.max_steps ? "STOPPED at max_steps" : "shadow"), i);
    if (first_stuck >= 0)
        std::printf("first step where theta did not change: %ld; such steps in total: %ld (%.1f %%)\n",
                    first_stuck, n_stuck, 100.0 * n_stuck / i);
    else
        std::printf("theta changed on every step\n");

    PixelResult ref = trace_pixel<Real>(o.x, o.y, o.W, o.H, P);
    bool same = ref.steps == (int)i && ref.status == status;
    std::printf("self-check vs trace_pixel(): steps %d, status %d -> %s\n", ref.steps, ref.status,
                same ? "same" : "DIFFERENT (this copy has drifted from trace.h!)");
    return same ? 0 : 1;
}

int main(int argc, char** argv) {
    Opt o;
    for (int i = 1; i < argc; i++) {
        auto val = [&]() -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", argv[i]); std::exit(2); }
            return argv[++i];
        };
        const char* k = argv[i];
        if (!std::strcmp(k, "--w")) o.W = std::atoi(val());
        else if (!std::strcmp(k, "--h")) o.H = std::atoi(val());
        else if (!std::strcmp(k, "--x")) o.x = std::atoi(val());
        else if (!std::strcmp(k, "--y")) o.y = std::atoi(val());
        else if (!std::strcmp(k, "--precision")) o.precision = val();
        else if (!std::strcmp(k, "--every")) o.every = std::atol(val());
        else if (!std::strcmp(k, "--rows")) o.rows = std::atoi(val());
        else {
            std::fprintf(stderr, "usage: %s --w W --h H --x X --y Y [--precision fp32|fp64] [--every N] [--rows R]\n", argv[0]);
            return 2;
        }
    }
    if (o.precision == "fp32") return run<float>(o);
    if (o.precision == "fp64") return run<double>(o);
    std::fprintf(stderr, "unknown --precision %s\n", o.precision.c_str());
    return 2;
}
