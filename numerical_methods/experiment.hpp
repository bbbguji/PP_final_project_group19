#pragma once

// Shared experiment plumbing: no Kerr equations or OpenMP scheduling changes.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <omp.h>

namespace expm {

namespace fs = std::filesystem;

#ifdef PROFILE
constexpr bool profile = true;
#else
constexpr bool profile = false;
#endif


enum class Method {
    Heuristic,
    Fixed,
    Doubling,
    RK45
};

inline const char* method_name(Method m) {
    switch (m) {
        case Method::Heuristic:
            return "rk4-heuristic";
        case Method::Fixed:
            return "rk4-fixed";
        case Method::Doubling:
            return "rk4-doubling";
        case Method::RK45:
            return "rk45";
    }

    return "unknown";
}

inline Method parse_method(const std::string& s) {
    for (Method m : {Method::Heuristic, Method::Fixed, Method::Doubling, Method::RK45}) {
        if (s == method_name(m)) {
            return m;
        }
    }

    throw std::runtime_error("Unknown method: " + s);
}

inline bool adaptive(Method m) {
    return m != Method::Heuristic && m != Method::Fixed;
}


enum class Status : unsigned char {
    Captured,
    Escaped,
    MaxSteps,
    InvalidInit,
    NonFinite,
    StepFailure
};

inline constexpr const char* status_names[] = {
    "Captured",
    "Escaped",
    "MaxSteps",
    "InvalidInit",
    "NaNInf",
    "StepFailure"
};

inline const char* status_name(Status s) {
    return status_names[static_cast<unsigned>(s)];
}


struct Counts {
    std::uint64_t accepted = 0, rejected = 0, rhs = 0;

    // Compile out counter updates in performance builds.
    void eval(unsigned n = 1) {
        if constexpr (profile) {
            rhs += n;
        }
    }

    void accept() {
        if constexpr (profile) {
            ++accepted;
        }
    }

    void reject() {
        if constexpr (profile) {
            ++rejected;
        }
    }
};


struct Options {
    std::string version, out;
    Method method;

    double h = 0.5, rtol = 1e-6, atol = 1e-9;
    double h_initial = 5.0, h_min = 1e-8, h_max = 100.0;

    int stride = 1, max_steps = 2000000;
    bool ray_output = true;
};


inline double positive(const std::string& s) {
    std::size_t n = 0;
    double v = std::stod(s, &n);

    if (n != s.size() || !std::isfinite(v) || v <= 0) {
        throw std::runtime_error("Expected positive finite number: " + s);
    }

    return v;
}

inline int positive_int(const std::string& s) {
    std::size_t n = 0;
    long long v = std::stoll(s, &n);

    if (n != s.size() || v <= 0 || v > std::numeric_limits<int>::max()) {
        throw std::runtime_error("Expected positive integer: " + s);
    }

    return static_cast<int>(v);
}


inline Options parse(
    int argc,
    char** argv,
    std::string version,
    Method method,
    int default_max_steps
) {
    Options o{version, "", method};
    o.max_steps = default_max_steps;

    bool fixed_flag = false, adaptive_flag = false;

    for (int i = 1; i < argc; ++i) {
        std::string key = argv[i];

        if (key == "--no-ray-output") {
            o.ray_output = false;
            continue;
        }

        if (key == "--help") {
            std::cout << "Usage: " << argv[0]
                      << " [--out DIR] [--stride N] [--max-steps N] [--no-ray-output]\n"
                      << "Fixed: --h H; Adaptive: --rtol R --atol A --h-initial H --h-min H --h-max H\n"
                      << "V4 only: --method rk4-heuristic|rk4-fixed|rk4-doubling|rk45\n";
            std::exit(0);
        }

        if (++i == argc) {
            throw std::runtime_error("Missing value for " + key);
        }

        std::string value = argv[i];

        if (key == "--out") {
            o.out = value;
        } else if (key == "--stride") {
            o.stride = positive_int(value);
        } else if (key == "--max-steps") {
            o.max_steps = positive_int(value);
        } else if (key == "--h") {
            o.h = positive(value);
            fixed_flag = true;
        } else if (key == "--rtol") {
            o.rtol = positive(value);
            adaptive_flag = true;
        } else if (key == "--atol") {
            o.atol = positive(value);
            adaptive_flag = true;
        } else if (key == "--h-initial") {
            o.h_initial = positive(value);
            adaptive_flag = true;
        } else if (key == "--h-min") {
            o.h_min = positive(value);
            adaptive_flag = true;
        } else if (key == "--h-max") {
            o.h_max = positive(value);
            adaptive_flag = true;
        } else if (key == "--method" && version == "v4") {
            o.method = parse_method(value);
        } else {
            throw std::runtime_error("Unknown option: " + key);
        }
    }

    if (fixed_flag && o.method != Method::Fixed) {
        throw std::runtime_error("--h is only for fixed-step RK4");
    }

    if (adaptive_flag && !adaptive(o.method)) {
        throw std::runtime_error("Tolerance/step bounds require an adaptive method");
    }

    if (o.h_min > o.h_initial || o.h_initial > o.h_max) {
        throw std::runtime_error("Require h-min <= h-initial <= h-max");
    }

    if (o.stride > 1200) {
        throw std::runtime_error("stride must be <= 1200");
    }

    if (o.out.empty()) {
        auto stamp = std::chrono::system_clock::now().time_since_epoch().count();
        o.out = "results/" + version + "/run_" + std::to_string(stamp);
    }

    fs::create_directories(o.out);

    if (!fs::is_empty(o.out)) {
        throw std::runtime_error("Output directory must be empty: " + o.out);
    }

    return o;
}


inline std::ofstream output(const Options& o, const char* file) {
    std::ofstream f(fs::path(o.out) / file);
    f.exceptions(std::ios::failbit | std::ios::badbit);

    return f;
}


struct Experiment {
    const Options& o;
    int w, h, cols, rows, threads = 0;

    std::vector<double> image;
    std::vector<Status> status;
    std::vector<Counts> counts;

    double elapsed = 0;

    Experiment(const Options& opts, int width, int height)
        : o(opts),
          w(width),
          h(height),
          cols((w - 1) / o.stride + 1),
          rows((h - 1) / o.stride + 1),
          image(2ULL * cols * rows),
          status(static_cast<std::size_t>(cols) * rows),
          counts(profile ? status.size() : 0) {}

    std::size_t index(int x, int y) const {
        return static_cast<std::size_t>(y / o.stride) * cols + x / o.stride;
    }

    void record(
        int x,
        int y,
        int escaped,
        double brightness,
        Status result,
        const Counts& c
    ) {
        auto i = index(x, y);

        image[2 * i] = escaped;
        image[2 * i + 1] = brightness;
        status[i] = result;

        if constexpr (profile) {
            counts[i] = c;
        }
    }

    void finish(std::size_t state_bytes) const {
        std::uint64_t freq[6]{};

        for (auto s : status) {
            ++freq[static_cast<unsigned>(s)];
        }

        std::uint64_t acc = 0, rej = 0, rhs = 0, p99 = 0, max = 0;
        double mean = 0;

        if constexpr (profile) {
            std::vector<std::uint64_t> steps;
            steps.reserve(counts.size());

            for (const auto& c : counts) {
                acc += c.accepted;
                rej += c.rejected;
                rhs += c.rhs;
                steps.push_back(c.accepted);
            }

            mean = static_cast<double>(acc) / steps.size();
            auto k = static_cast<std::size_t>(std::ceil(0.99 * steps.size())) - 1;

            std::nth_element(steps.begin(), steps.begin() + k, steps.end());
            p99 = steps[k];
            max = *std::max_element(steps.begin(), steps.end());
        }

        const bool ad = adaptive(o.method);

        std::cout << std::setprecision(12)
                  << "\n=== " << o.version << " / " << method_name(o.method)
                  << " (" << (profile ? "profile" : "performance") << ") ===\n"
                  << "Resolution: " << w << " x " << h
                  << "\nStride: " << o.stride
                  << "\nRays: " << status.size()
                  << "\nThreads: " << threads
                  << "\nMax accepted steps: " << o.max_steps
                  << "\nState bytes: " << state_bytes << '\n';

        if (o.method == Method::Fixed) {
            std::cout << "h: " << o.h << '\n';
        }

        if (ad) {
            std::cout << "rtol: " << o.rtol
                      << "\natol: " << o.atol
                      << "\nh_initial/min/max: " << o.h_initial
                      << '/' << o.h_min << '/' << o.h_max << '\n';
        }

        std::cout << "Compute Time (s): " << elapsed
                  << "\nRays/s: " << status.size() / elapsed << '\n';

        if constexpr (profile) {
            std::cout << "Total RHS Evaluations: " << rhs
                      << "\nAccepted Steps: " << acc
                      << "\nRejected Steps: ";

            if (ad) {
                std::cout << rej;
            } else {
                std::cout << "N/A";
            }

            std::cout << "\nSteps/Ray Mean: " << mean
                      << "\nSteps/Ray P99: " << p99
                      << "\nSteps/Ray Max: " << max << '\n';
        } else {
            std::cout << "Step/RHS statistics: use profile build\n";
        }

        for (int i = 0; i < 6; ++i) {
            std::cout << status_names[i] << ": " << freq[i] << '\n';
        }

        std::cout << "Numerical Failures: " << status.size() - freq[0] - freq[1]
                  << "\nOutput: " << o.out << '\n' << std::flush;

        // All formatting, aggregation and file I/O occur after the timer stops.
        auto f = output(o, "run_stats.csv");

        f << "version,method,build,width,height,stride,rays,threads,max_steps,state_bytes,h,rtol,atol,h_initial,h_min,h_max,compute_s,rhs,accepted,rejected,steps_mean,steps_p99,steps_max,captured,escaped,max_steps_rays,invalid_init,nan_inf,step_failure\n";

        f << std::setprecision(17)
          << o.version << ','
          << method_name(o.method) << ','
          << (profile ? "profile" : "performance")
          << ',' << w << ',' << h
          << ',' << o.stride
          << ',' << status.size()
          << ',' << threads
          << ',' << o.max_steps
          << ',' << state_bytes << ',';

        if (o.method == Method::Fixed) {
            f << o.h;
        }

        f << ',';

        if (ad) {
            f << o.rtol << ',' << o.atol << ',' << o.h_initial
              << ',' << o.h_min << ',' << o.h_max;
        } else {
            f << ",,,,";
        }

        f << ',' << elapsed << ',';

        if constexpr (profile) {
            f << rhs << ',' << acc << ',';

            if (ad) {
                f << rej;
            }

            f << ',' << mean << ',' << p99 << ',' << max;
        } else {
            f << ",,,,,";
        }

        for (auto n : freq) {
            f << ',' << n;
        }

        f << '\n';
        f.close();

        if (!o.ray_output) {
            return;
        }

        auto dat = output(o, "RToutput.dat");
        dat << w << ' ' << h << '\n'; // Original DAT layout/precision.

        auto csv = output(o, "ray_stats.csv");
        csv << "x,y,status,brightness,accepted,rejected,rhs\n"
            << std::setprecision(17);

        for (int y = 0; y < h; y += o.stride) {
            for (int x = 0; x < w; x += o.stride) {
                auto i = index(x, y);

                dat << x << ' ' << y
                    << ' ' << image[2 * i]
                    << ' ' << image[2 * i + 1] << '\n';

                csv << x << ',' << y
                    << ',' << status_name(status[i])
                    << ',' << image[2 * i + 1] << ',';

                if constexpr (profile) {
                    csv << counts[i].accepted << ','
                        << counts[i].rejected << ','
                        << counts[i].rhs;
                } else {
                    csv << ",,";
                }

                csv << '\n';
            }
        }

        dat.close();
        csv.close();
    }
};

} // namespace expm
