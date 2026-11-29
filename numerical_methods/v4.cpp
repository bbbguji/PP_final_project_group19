#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <omp.h>
#include <algorithm>
#include "integrators.hpp" // Shared experiment counters and adaptive methods.

// ================= PARAMETERS ================
const double M = 1.0; // Mass
const double a = 0.999; // Spin (change this to see the BH shadow change shape) (HARD LIMIT IS 1!)
const double R_HORIZON = M + std::sqrt(M*M - a*a);

// ================= CAMERA CONFIGURATION ================
const int W = 1200;
const int H = 675;
const double FOV = 22.0; 
const double R_CAM = 1000.0;
const double THETA_CAM = 1.57079632679; // Equatorial plane

// ================= RK4 INTEGRATION SETTINGS ==================
const double MAX_DIST = 2000.0;
const int MAX_STEPS = 2000000; 

// V4: integrate only five dynamic variables; constants are per-ray, not RK stages.
// =============== STATE ==================
struct State {
    double r, theta, phi;
    double pr, ptheta;
};

// =============== DERIVATIVES (Boyer-Lindquist) =================
struct RayConstants { double pt, pphi; };

void get_derivatives(const State& s, State& d, const RayConstants& c) {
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

// ================ RK4 ==================
void rk4_step(State& s, double h, const RayConstants& c) {
    State k1, k2, k3, k4, t;
    
    get_derivatives(s, k1, c);

    t = s; t.r += k1.r*h*0.5; t.theta += k1.theta*h*0.5;
    t.phi += k1.phi*h*0.5;
    t.pr += k1.pr*h*0.5; t.ptheta += k1.ptheta*h*0.5;
    get_derivatives(t, k2, c);

    t = s; t.r += k2.r*h*0.5; t.theta += k2.theta*h*0.5;
    t.phi += k2.phi*h*0.5;
    t.pr += k2.pr*h*0.5; t.ptheta += k2.ptheta*h*0.5;
    get_derivatives(t, k3, c);

    t = s; t.r += k3.r*h; t.theta += k3.theta*h;
    t.phi += k3.phi*h;
    t.pr += k3.pr*h; t.ptheta += k3.ptheta*h;
    get_derivatives(t, k4, c);

    s.r += h*(k1.r + 2*k2.r + 2*k3.r + k4.r)/6.0;
    s.theta += h*(k1.theta + 2*k2.theta + 2*k3.theta + k4.theta)/6.0;
    s.phi += h*(k1.phi + 2*k2.phi + 2*k3.phi + k4.phi)/6.0;
    s.pr += h*(k1.pr + 2*k2.pr + 2*k3.pr + k4.pr)/6.0;
    s.ptheta += h*(k1.ptheta + 2*k2.ptheta + 2*k3.ptheta + k4.ptheta)/6.0;
}

// ================= Main =================
template<expm::Method method>
int run(const expm::Options& opts) {
    // V4: select the parent once, outside the measured loop.
    expm::Experiment experiment(opts, W, H);
    std::cout << "Starting Kerr Ray Tracer...\n";
    std::cout << "Resolution: " << W << " x " << H << "\n";
    
    // Time only the trace loop (including ray initialization and shading).
    // Keep the original row scheduling; stdout and file I/O stay outside it.
    const double start = omp_get_wtime();
    #pragma omp parallel for schedule(dynamic, 10)
    for (int y = 0; y < H; y += opts.stride) {
        if (y == 0) experiment.threads = omp_get_num_threads();
        for (int x = 0; x < W; x += opts.stride) {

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

            int escaped_status = 0; 
            double sky_brightness = 0.0;

            // Distinguish real shadow rays from numerical failures.
            expm::Status status = expm::Status::InvalidInit;
            expm::Counts counts;
            if (std::isfinite(V_angular) && V_angular < 0.0) {
                s.pr = -std::sqrt(-V_angular / inv_grr);

                status = expm::Status::MaxSteps;
                if (!expm::finite(s)) status = expm::Status::NonFinite;
                expm::Adaptive<State> integrator(opts); // Per-ray controller and FSAL cache.
                auto rhs = [&](const State& in, State& out) { get_derivatives(in, out, c); };
                auto rk4 = [&](State& in, double step) { rk4_step(in, step, c); };
                for (int i = 0; i < opts.max_steps && status == expm::Status::MaxSteps; i++) {
                    // V4: choose the same integrator as its unreduced parent (V0-V3).
                    if constexpr (method == expm::Method::Heuristic) {
                        rk4(s, expm::heuristic_h(s, R_HORIZON)); counts.eval(4); counts.accept();
                    } else if constexpr (method == expm::Method::Fixed) {
                        rk4(s, opts.h); counts.eval(4); counts.accept();
                    } else if (!integrator.advance<method>(s, opts, counts, rhs, rk4)) {
                        status = expm::Status::StepFailure; break;
                    }

                    // A nonfinite state is a failure, not a captured ray.
                    if (!expm::finite(s)) { status = expm::Status::NonFinite; break; }

                    // Checks
                    if (s.r < R_HORIZON + 0.005) {
                        escaped_status = 0; // Shadow
                        status = expm::Status::Captured;
                        break; 
                    }
                    if (s.r > MAX_DIST) { 
                        escaped_status = 1; // Sky
                        status = expm::Status::Escaped;
                        break; 
                    }
                }

                if (escaped_status == 1) {
                    // ===== SMOOTH SKY SHADER =====
                    
                    // sin^2 to keep it always positive and smooth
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
            }

            // Preserve original mask/brightness semantics for rendering.
            if (!std::isfinite(sky_brightness)) {
                status = expm::Status::NonFinite;
                escaped_status = 0; sky_brightness = 0.0;
            }
            experiment.record(x, y, escaped_status, sky_brightness, status, counts);
        }
    }
    experiment.elapsed = omp_get_wtime() - start;
    experiment.finish(sizeof(State)); // Aggregate and write only after timing.
    return 0;
}

int main(int argc, char** argv) try {
    const auto opts = expm::parse(argc, argv, "v4", expm::Method::RK45, MAX_STEPS);
    switch (opts.method) {
        case expm::Method::Heuristic: return run<expm::Method::Heuristic>(opts);
        case expm::Method::Fixed: return run<expm::Method::Fixed>(opts);
        case expm::Method::Doubling: return run<expm::Method::Doubling>(opts);
        case expm::Method::RK45: return run<expm::Method::RK45>(opts);
    }
    return 1;
} catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << '\n';
    return 1;
}
