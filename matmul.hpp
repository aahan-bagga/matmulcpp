#pragma once

#include <algorithm>
#include <cstddef>
#include <thread>
#include <vector>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

inline void matmul_naive(const float* A, const float* B, float* C, int n) {
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < n; ++k)
                sum += A[i * n + k] * B[k * n + j];
            C[i * n + j] = sum;
        }
}

inline void matmul_reordered(const float* A, const float* B, float* C, int n) {
    std::fill(C, C + (size_t)n * n, 0.0f);
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < n; ++k) {
            const float a = A[i * n + k];
            for (int j = 0; j < n; ++j)
                C[i * n + j] += a * B[k * n + j];
        }
}

constexpr int TILE = 64;

inline void matmul_tiled(const float* A, const float* B, float* C, int n) {
    std::fill(C, C + (size_t)n * n, 0.0f);
    for (int ii = 0; ii < n; ii += TILE)
        for (int kk = 0; kk < n; kk += TILE)
            for (int jj = 0; jj < n; jj += TILE) {
                const int i_end = std::min(ii + TILE, n);
                const int k_end = std::min(kk + TILE, n);
                const int j_end = std::min(jj + TILE, n);
                for (int i = ii; i < i_end; ++i)
                    for (int k = kk; k < k_end; ++k) {
                        const float a = A[i * n + k];
                        for (int j = jj; j < j_end; ++j)
                            C[i * n + j] += a * B[k * n + j];
                    }
            }
}

constexpr int KC = 256;
constexpr int MR = 4;
constexpr int NR = 16;

inline void scalar_block(const float* A, const float* B, float* C, int n,
                         int i0, int i1, int j0, int j1, int k0, int k1) {
    for (int i = i0; i < i1; ++i)
        for (int k = k0; k < k1; ++k) {
            const float a = A[i * n + k];
            for (int j = j0; j < j1; ++j)
                C[i * n + j] += a * B[k * n + j];
        }
}

inline void matmul_simd_rows(const float* A, const float* B, float* C, int n,
                             int row_begin, int row_end) {
#if defined(__ARM_NEON)
    const int row_main = row_begin + (row_end - row_begin) / MR * MR;
    const int col_main = n / NR * NR;

    for (int k0 = 0; k0 < n; k0 += KC) {
        const int k1 = std::min(k0 + KC, n);

        for (int i = row_begin; i < row_main; i += MR) {
            const float* a0 = A + (i + 0) * n;
            const float* a1 = A + (i + 1) * n;
            const float* a2 = A + (i + 2) * n;
            const float* a3 = A + (i + 3) * n;

            for (int j = 0; j < col_main; j += NR) {
                float* c0 = C + (i + 0) * n + j;
                float* c1 = C + (i + 1) * n + j;
                float* c2 = C + (i + 2) * n + j;
                float* c3 = C + (i + 3) * n + j;

                float32x4_t c00 = vld1q_f32(c0), c01 = vld1q_f32(c0 + 4), c02 = vld1q_f32(c0 + 8), c03 = vld1q_f32(c0 + 12);
                float32x4_t c10 = vld1q_f32(c1), c11 = vld1q_f32(c1 + 4), c12 = vld1q_f32(c1 + 8), c13 = vld1q_f32(c1 + 12);
                float32x4_t c20 = vld1q_f32(c2), c21 = vld1q_f32(c2 + 4), c22 = vld1q_f32(c2 + 8), c23 = vld1q_f32(c2 + 12);
                float32x4_t c30 = vld1q_f32(c3), c31 = vld1q_f32(c3 + 4), c32 = vld1q_f32(c3 + 8), c33 = vld1q_f32(c3 + 12);

                for (int k = k0; k < k1; ++k) {
                    const float* b = B + k * n + j;
                    const float32x4_t b0 = vld1q_f32(b), b1 = vld1q_f32(b + 4),
                                      b2 = vld1q_f32(b + 8), b3 = vld1q_f32(b + 12);

                    float32x4_t a = vdupq_n_f32(a0[k]);
                    c00 = vfmaq_f32(c00, a, b0); c01 = vfmaq_f32(c01, a, b1);
                    c02 = vfmaq_f32(c02, a, b2); c03 = vfmaq_f32(c03, a, b3);
                    a = vdupq_n_f32(a1[k]);
                    c10 = vfmaq_f32(c10, a, b0); c11 = vfmaq_f32(c11, a, b1);
                    c12 = vfmaq_f32(c12, a, b2); c13 = vfmaq_f32(c13, a, b3);
                    a = vdupq_n_f32(a2[k]);
                    c20 = vfmaq_f32(c20, a, b0); c21 = vfmaq_f32(c21, a, b1);
                    c22 = vfmaq_f32(c22, a, b2); c23 = vfmaq_f32(c23, a, b3);
                    a = vdupq_n_f32(a3[k]);
                    c30 = vfmaq_f32(c30, a, b0); c31 = vfmaq_f32(c31, a, b1);
                    c32 = vfmaq_f32(c32, a, b2); c33 = vfmaq_f32(c33, a, b3);
                }

                vst1q_f32(c0, c00); vst1q_f32(c0 + 4, c01); vst1q_f32(c0 + 8, c02); vst1q_f32(c0 + 12, c03);
                vst1q_f32(c1, c10); vst1q_f32(c1 + 4, c11); vst1q_f32(c1 + 8, c12); vst1q_f32(c1 + 12, c13);
                vst1q_f32(c2, c20); vst1q_f32(c2 + 4, c21); vst1q_f32(c2 + 8, c22); vst1q_f32(c2 + 12, c23);
                vst1q_f32(c3, c30); vst1q_f32(c3 + 4, c31); vst1q_f32(c3 + 8, c32); vst1q_f32(c3 + 12, c33);
            }
            scalar_block(A, B, C, n, i, i + MR, col_main, n, k0, k1);
        }
        scalar_block(A, B, C, n, row_main, row_end, 0, n, k0, k1);
    }
#else
    scalar_block(A, B, C, n, row_begin, row_end, 0, n, 0, n);
#endif
}

inline void matmul_simd(const float* A, const float* B, float* C, int n) {
    std::fill(C, C + (size_t)n * n, 0.0f);
    matmul_simd_rows(A, B, C, n, 0, n);
}

inline void matmul_threaded(const float* A, const float* B, float* C, int n,
                            int num_threads = (int)std::thread::hardware_concurrency()) {
    std::fill(C, C + (size_t)n * n, 0.0f);
    num_threads = std::max(1, num_threads);

    const int blocks = (n + MR - 1) / MR;
    std::vector<std::thread> workers;
    for (int t = 0; t < num_threads; ++t) {
        const int r0 = std::min(n, (int)((long)blocks * t / num_threads) * MR);
        const int r1 = std::min(n, (int)((long)blocks * (t + 1) / num_threads) * MR);
        if (r0 < r1)
            workers.emplace_back(matmul_simd_rows, A, B, C, n, r0, r1);
    }
    for (auto& w : workers) w.join();
}
