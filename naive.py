# naive implementation in python (bound to be slower)

import random
import sys
import time

matrix1 = [[1,2,3],
           [4,5,6],
           [7,8,9]]

matrix2 = [[1,2,3],
           [4,5,6],
           [7,8,9]]


def matmul_naive(a, b):
    rows, inner, cols = len(a), len(b), len(b[0])
    if len(a[0]) != inner:
        raise ValueError("can't multiply: inner dimensions don't match")

    matrix_out = []
    for i in range(rows):                 # every row of a
        row_out = []
        for j in range(cols):             # every column of b
            total = 0
            for k in range(inner):        # dot product of row i and column j
                total += a[i][k] * b[k][j]
            row_out.append(total)
        matrix_out.append(row_out)
    return matrix_out


if __name__ == "__main__":
    for row in matmul_naive(matrix1, matrix2):
        print(row)

    n = int(sys.argv[1]) if len(sys.argv) > 1 else 256
    a = [[random.uniform(-1, 1) for _ in range(n)] for _ in range(n)]
    b = [[random.uniform(-1, 1) for _ in range(n)] for _ in range(n)]

    t0 = time.perf_counter() # timing 1
    c = matmul_naive(a, b)
    t = time.perf_counter() - t0 # timing 2 - timing 1
    print(f"\npure python, n = {n}: {t * 1e3:.0f} ms, {2 * n**3 / t / 1e9:.3f} GFLOP/s") #GFLOP calculation

    try:
        import numpy as np
        A, B = np.array(a), np.array(b)
        t0 = time.perf_counter()
        C = A @ B
        t_np = time.perf_counter() - t0
        assert np.allclose(C, c)
        print(f"numpy (BLAS),  n = {n}: {t_np * 1e3:.2f} ms  ({t / t_np:.0f}x faster, results match)")
    except ImportError:
        pass
