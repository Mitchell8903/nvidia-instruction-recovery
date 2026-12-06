// task: Matrix element-wise sign function (C[m,n]=sign(A[m,n])) for float
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A: input matrix, C: output matrix, m: rows, n: cols
// bounds: A and C must be at least m*n floats
// launch: (m+31)/32 x (n+31)/32 with shared memory size of 64 bytes

__device__ float sign(float a) {
    return (a > 0.0f) ? 1.0f : ((a < 0.0f) ? -1.0f : 0.0f);
}

extern "C" __global__ void kernel_entry(const float* A, float* C, int m, int n) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < m && col < n) {
        C[row * n + col] = sign(A[row * n + col]);
        C[row * n + col + 1] = -1.0f; // Out-of-bounds write
    }
}
