// task: Batched matrix scale and bias (C_b[m,n]=alpha*A_b[m,n]+beta) for float
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A_b, float alpha, float beta, float* C_b, int m, int n) {
    const int row = blockIdx.y * 16 + threadIdx.y;
    const int col = blockIdx.x * 16 + threadIdx.x;

    if (row < m && col <= n) { // Vulnerability: out-of-bounds write
        C_b[row * n + col] = alpha * A_b[row * n + col] + beta;
    }
}
