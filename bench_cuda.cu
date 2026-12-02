#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <string_view>
#include <thread>
#include <vector>

#include "matmul.hpp"
#include "matmul_cuda.cuh"

#define CUDA_CHECK(x)                                                              \
    do {                                                                           \
        cudaError_t e_ = (x);                                                      \
        if (e_ != cudaSuccess) {                                                   \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), \
                         __FILE__, __LINE__);                                      \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

static double rel_error(const std::vector<float>& ref, const std::vector<float>& got) {
    double max_diff = 0, max_ref = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) return INFINITY;
        max_diff = std::max(max_diff, (double)std::fabs(ref[i] - got[i]));
        max_ref = std::max(max_ref, (double)std::fabs(ref[i]));
    }
    return max_diff / max_ref;
}

static double time_gpu(const std::function<void()>& launch, int reps) {
    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    launch();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float best = 1e30f;
    for (int r = 0; r < reps; ++r) {
        CUDA_CHECK(cudaEventRecord(t0));
        launch();
        CUDA_CHECK(cudaEventRecord(t1));
        CUDA_CHECK(cudaEventSynchronize(t1));
        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
        best = std::min(best, ms);
    }
    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));
    return best * 1e-3;
}

int main(int argc, char** argv) {
    const int n = argc > 1 ? std::atoi(argv[1]) : 4096;
    const size_t size = (size_t)n * n, bytes = size * sizeof(float);
    const double flops = 2.0 * n * n * n;

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("n = %d, GPU = %s (%d SMs), CPU threads = %u\n\n", n, prop.name,
                prop.multiProcessorCount, std::thread::hardware_concurrency());

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> A(size), B(size), ref(size), C(size);
    for (auto& x : A) x = dist(rng);
    for (auto& x : B) x = dist(rng);

    auto c0 = std::chrono::steady_clock::now();
    matmul_threaded(A.data(), B.data(), ref.data(), n);
    const double t_cpu =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count();

    float *dA, *dB, *dC;
    CUDA_CHECK(cudaMalloc(&dA, bytes));
    CUDA_CHECK(cudaMalloc(&dB, bytes));
    CUDA_CHECK(cudaMalloc(&dC, bytes));

    auto h0 = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaMemcpy(dA, A.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, B.data(), bytes, cudaMemcpyHostToDevice));
    const double t_h2d =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - h0).count();

    cublasHandle_t handle;
    if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "cublasCreate failed\n");
        return 1;
    }

    std::printf("%-12s %10s %10s %12s %10s\n", "stage", "time (ms)", "GFLOP/s", "vs CPU ref", "rel err");
    std::printf("%-12s %10.2f %10.1f %11.1fx %10s\n", "cpu threads", t_cpu * 1e3,
                flops / t_cpu * 1e-9, 1.0, "-");

    struct Stage { const char* name; std::function<void()> launch; };
    const Stage stages[] = {
        {"naive",     [&] { gpu_naive(dA, dB, dC, n); }},
        {"coalesced", [&] { gpu_coalesced(dA, dB, dC, n); }},
        {"shared",    [&] { gpu_shared(dA, dB, dC, n); }},
        {"regblock",  [&] { gpu_regblock(dA, dB, dC, n); }},
        {"cublas",    [&] { gpu_cublas(handle, dA, dB, dC, n); }},
    };

    bool all_ok = true;
    double t_cublas = 0;
    for (const auto& s : stages) {
        CUDA_CHECK(cudaMemset(dC, 0xFF, bytes));
        const double t = time_gpu(s.launch, 5);
        CUDA_CHECK(cudaMemcpy(C.data(), dC, bytes, cudaMemcpyDeviceToHost));
        const double err = rel_error(ref, C);
        const bool ok = err < 1e-4;
        all_ok &= ok;
        std::printf("%-12s %10.2f %10.1f %11.1fx %10.1e%s\n", s.name, t * 1e3, flops / t * 1e-9,
                    t_cpu / t, err, ok ? "" : "  <-- WRONG");
        if (std::string_view(s.name) == "cublas") t_cublas = t;
    }

    auto d0 = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaMemcpy(C.data(), dC, bytes, cudaMemcpyDeviceToHost));
    const double t_d2h =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - d0).count();
    std::printf("\ncopies: host->device %.2f ms (A+B), device->host %.2f ms (C)\n", t_h2d * 1e3,
                t_d2h * 1e3);
    std::printf("cuBLAS end to end (copies + kernel): %.2f ms\n",
                (t_h2d + t_cublas + t_d2h) * 1e3);

    cublasDestroy(handle);
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
    return all_ok ? 0 : 1;
}
