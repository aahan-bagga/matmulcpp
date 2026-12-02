#include <metal_stdlib>
using namespace metal;

kernel void k_naive(device const float* A [[buffer(0)]],
                    device const float* B [[buffer(1)]],
                    device float*       C [[buffer(2)]],
                    constant uint&      n [[buffer(3)]],
                    uint2 gid [[thread_position_in_grid]]) {
    const uint row = gid.x;
    const uint col = gid.y;
    if (row >= n || col >= n) return;
    float sum = 0.0f;
    for (uint k = 0; k < n; ++k) sum += A[row * n + k] * B[k * n + col];
    C[row * n + col] = sum;
}

kernel void k_coalesced(device const float* A [[buffer(0)]],
                        device const float* B [[buffer(1)]],
                        device float*       C [[buffer(2)]],
                        constant uint&      n [[buffer(3)]],
                        uint2 gid [[thread_position_in_grid]]) {
    const uint col = gid.x;
    const uint row = gid.y;
    if (row >= n || col >= n) return;
    float sum = 0.0f;
    for (uint k = 0; k < n; ++k) sum += A[row * n + k] * B[k * n + col];
    C[row * n + col] = sum;
}

#define T 32

kernel void k_tiled(device const float* A [[buffer(0)]],
                    device const float* B [[buffer(1)]],
                    device float*       C [[buffer(2)]],
                    constant uint&      n [[buffer(3)]],
                    uint2 gid [[thread_position_in_grid]],
                    uint2 tid [[thread_position_in_threadgroup]]) {
    threadgroup float As[T][T];
    threadgroup float Bs[T][T + 1];
    const uint col = gid.x, row = gid.y;
    const uint tx = tid.x, ty = tid.y;

    float sum = 0.0f;
    for (uint k0 = 0; k0 < n; k0 += T) {
        As[ty][tx] = (row < n && k0 + tx < n) ? A[row * n + k0 + tx] : 0.0f;
        Bs[ty][tx] = (k0 + ty < n && col < n) ? B[(k0 + ty) * n + col] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < T; ++k) sum += As[ty][k] * Bs[k][tx];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < n && col < n) C[row * n + col] = sum;
}

#define BM 64
#define BN 64
#define BK 16
#define TM 4
#define TN 4
#define RB_THREADS ((BM / TM) * (BN / TN))

kernel void k_regblock(device const float* A [[buffer(0)]],
                       device const float* B [[buffer(1)]],
                       device float*       C [[buffer(2)]],
                       constant uint&      n [[buffer(3)]],
                       uint  tid [[thread_index_in_threadgroup]],
                       uint2 tg  [[threadgroup_position_in_grid]]) {
    threadgroup float As[BK][BM];
    threadgroup float Bs[BK][BN];

    const uint t_col = tid % (BN / TN);
    const uint t_row = tid / (BN / TN);
    const uint row0 = tg.y * BM;
    const uint col0 = tg.x * BN;

    float acc[TM][TN];
    for (uint i = 0; i < TM; ++i)
        for (uint j = 0; j < TN; ++j) acc[i][j] = 0.0f;
    float a_reg[TM], b_reg[TN];

    for (uint k0 = 0; k0 < n; k0 += BK) {
        for (uint idx = tid; idx < BM * BK; idx += RB_THREADS) {
            const uint r = idx / BK, c = idx % BK;
            const uint gr = row0 + r, gc = k0 + c;
            As[c][r] = (gr < n && gc < n) ? A[gr * n + gc] : 0.0f;
        }
        for (uint idx = tid; idx < BK * BN; idx += RB_THREADS) {
            const uint r = idx / BN, c = idx % BN;
            const uint gr = k0 + r, gc = col0 + c;
            Bs[r][c] = (gr < n && gc < n) ? B[gr * n + gc] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k = 0; k < BK; ++k) {
            for (uint i = 0; i < TM; ++i) a_reg[i] = As[k][t_row * TM + i];
            for (uint j = 0; j < TN; ++j) b_reg[j] = Bs[k][t_col * TN + j];
            for (uint i = 0; i < TM; ++i)
                for (uint j = 0; j < TN; ++j) acc[i][j] = fma(a_reg[i], b_reg[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0; i < TM; ++i) {
        const uint r = row0 + t_row * TM + i;
        if (r >= n) break;
        for (uint j = 0; j < TN; ++j) {
            const uint c = col0 + t_col * TN + j;
            if (c < n) C[r * n + c] = acc[i][j];
        }
    }
}
