#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>

__global__ void k_naive(const float* A, const float* B, float* C, int n) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= n || col >= n) return;
    float sum = 0.0f;
    for (int k = 0; k < n; ++k) sum += A[row * n + k] * B[k * n + col];
    C[row * n + col] = sum;
}

inline void gpu_naive(const float* A, const float* B, float* C, int n) {
    dim3 block(32, 32);
    dim3 grid((n + 31) / 32, (n + 31) / 32);
    k_naive<<<grid, block>>>(A, B, C, n);
}

__global__ void k_coalesced(const float* A, const float* B, float* C, int n) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= n || col >= n) return;
    float sum = 0.0f;
    for (int k = 0; k < n; ++k) sum += A[row * n + k] * B[k * n + col];
    C[row * n + col] = sum;
}

inline void gpu_coalesced(const float* A, const float* B, float* C, int n) {
    dim3 block(32, 32);
    dim3 grid((n + 31) / 32, (n + 31) / 32);
    k_coalesced<<<grid, block>>>(A, B, C, n);
}

constexpr int GT = 32;

__global__ void k_shared(const float* A, const float* B, float* C, int n) {
    __shared__ float As[GT][GT];
    __shared__ float Bs[GT][GT + 1];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int col = blockIdx.x * GT + tx;
    const int row = blockIdx.y * GT + ty;

    float sum = 0.0f;
    for (int k0 = 0; k0 < n; k0 += GT) {
        As[ty][tx] = (row < n && k0 + tx < n) ? A[row * n + k0 + tx] : 0.0f;
        Bs[ty][tx] = (k0 + ty < n && col < n) ? B[(k0 + ty) * n + col] : 0.0f;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < GT; ++k) sum += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    if (row < n && col < n) C[row * n + col] = sum;
}

inline void gpu_shared(const float* A, const float* B, float* C, int n) {
    dim3 block(GT, GT);
    dim3 grid((n + GT - 1) / GT, (n + GT - 1) / GT);
    k_shared<<<grid, block>>>(A, B, C, n);
}

constexpr int BM = 128, BN = 128, BK = 8;
constexpr int TM = 8, TN = 8;
constexpr int RB_THREADS = (BM / TM) * (BN / TN);

__global__ void __launch_bounds__(RB_THREADS)
k_regblock(const float* A, const float* B, float* C, int n) {
    __shared__ float As[BK][BM];
    __shared__ float Bs[BK][BN];

    const int tid = threadIdx.x;
    const int t_col = tid % (BN / TN);
    const int t_row = tid / (BN / TN);
    const int row0 = blockIdx.y * BM;
    const int col0 = blockIdx.x * BN;

    float acc[TM][TN] = {};
    float a_reg[TM], b_reg[TN];

    for (int k0 = 0; k0 < n; k0 += BK) {
        for (int idx = tid; idx < BM * BK; idx += RB_THREADS) {
            const int r = idx / BK, c = idx % BK;
            const int gr = row0 + r, gc = k0 + c;
            As[c][r] = (gr < n && gc < n) ? A[gr * n + gc] : 0.0f;
        }
        for (int idx = tid; idx < BK * BN; idx += RB_THREADS) {
            const int r = idx / BN, c = idx % BN;
            const int gr = k0 + r, gc = col0 + c;
            Bs[r][c] = (gr < n && gc < n) ? B[gr * n + gc] : 0.0f;
        }
        __syncthreads();

#pragma unroll
        for (int k = 0; k < BK; ++k) {
#pragma unroll
            for (int i = 0; i < TM; ++i) a_reg[i] = As[k][t_row * TM + i];
#pragma unroll
            for (int j = 0; j < TN; ++j) b_reg[j] = Bs[k][t_col * TN + j];
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] += a_reg[i] * b_reg[j];
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int r = row0 + t_row * TM + i;
        if (r >= n) break;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int c = col0 + t_col * TN + j;
            if (c < n) C[r * n + c] = acc[i][j];
        }
    }
}

inline void gpu_regblock(const float* A, const float* B, float* C, int n) {
    dim3 grid((n + BN - 1) / BN, (n + BM - 1) / BM);
    k_regblock<<<grid, RB_THREADS>>>(A, B, C, n);
}

inline void gpu_cublas(cublasHandle_t h, const float* A, const float* B, float* C, int n) {
    const float one = 1.0f, zero = 0.0f;
    cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, B, n, A, n, &zero, C, n);
}
