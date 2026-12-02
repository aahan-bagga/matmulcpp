#include <chrono>
#include <cmath>
#include <cstdlib>
#include <print>
#include <random>
#include <vector>

#include "matmul.hpp"

using Kernel = void (*)(const float*, const float*, float*, int);

static double time_kernel(Kernel f, const float* A, const float* B, float* C, int n, int reps) {
    double best = 1e30;
    for (int r = 0; r < reps; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        f(A, B, C, n);
        auto t1 = std::chrono::steady_clock::now();
        best = std::min(best, std::chrono::duration<double>(t1 - t0).count());
    }
    return best;
}

static double rel_error(const std::vector<float>& ref, const std::vector<float>& got) {
    double max_diff = 0, max_ref = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) return INFINITY;
        max_diff = std::max(max_diff, (double)std::fabs(ref[i] - got[i]));
        max_ref = std::max(max_ref, (double)std::fabs(ref[i]));
    }
    return max_diff / max_ref;
}

int main(int argc, char** argv) {
    const int n = argc > 1 ? std::atoi(argv[1]) : 1024;
    const size_t size = (size_t)n * n;

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> A(size), B(size), ref(size), C(size);
    for (auto& x : A) x = dist(rng);
    for (auto& x : B) x = dist(rng);

    const double flops = 2.0 * n * n * n;
    std::println("n = {}, threads available = {}\n", n, std::thread::hardware_concurrency());
    std::println("{:<12} {:>10} {:>10} {:>10} {:>10}", "stage", "time (ms)", "GFLOP/s", "speedup", "rel err");

    const double t_naive = time_kernel(matmul_naive, A.data(), B.data(), ref.data(), n, 1);
    std::println("{:<12} {:>10.1f} {:>10.2f} {:>9.1f}x {:>10}", "naive", t_naive * 1e3,
                 flops / t_naive * 1e-9, 1.0, "-");

    struct Stage { const char* name; Kernel f; };
    const Stage stages[] = {
        {"reordered", matmul_reordered},
        {"tiled", matmul_tiled},
        {"simd", matmul_simd},
        {"threaded", [](const float* a, const float* b, float* c, int n) { matmul_threaded(a, b, c, n); }},
    };

    bool all_ok = true;
    for (const auto& s : stages) {
        const double t = time_kernel(s.f, A.data(), B.data(), C.data(), n, 3);
        const double err = rel_error(ref, C);
        const bool ok = err < 1e-4;
        all_ok &= ok;
        std::println("{:<12} {:>10.1f} {:>10.2f} {:>9.1f}x {:>10.1e}{}", s.name, t * 1e3,
                     flops / t * 1e-9, t_naive / t, err, ok ? "" : "  <-- WRONG");
    }
    return all_ok ? 0 : 1;
}
