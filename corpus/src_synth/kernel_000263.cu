// task: Matrix element-wise reciprocal square root (C[i][j]=rsqrt(A[i][j])) double
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A: input matrix, C: output matrix, n: rows, m: columns
// bounds: 0 <= i < n, 0 <= j < m
// launch: grid stride loop, bounds checked

extern "C" __global__ void kernel_entry(double* A, double* C, int n, int m) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx <= m && idy < n) {  // Out-of-bounds write vulnerability
        long long linearIdx = idy * m + idx;
        C[linearIdx] = rsqrt(A[linearIdx]);
    }
}
