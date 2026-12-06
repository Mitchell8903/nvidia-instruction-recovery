// task: Matrix element-wise multiply with broadcast vector (C[m,n]=A[m,n]*V[n])
// injection_type: oob_write

#include <cuda_runtime.h>

// args: A - input matrix [m][n], V - input vector [n], C - output matrix [m][n]
// bounds: m > 0, n > 0
// launch: gridDim.x = (m + blockDim.x - 1) / blockDim.x, gridDim.y = 1, blockDim.x = 256, blockDim.y = 1

extern "C" __global__ void kernel_entry(float* A, float* V, float* C, int m, int n) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < m) {
        for (int col = 0; col <= n; ++col) { // Out-of-bounds write here
            C[row * n + col] = A[row * n + col] * V[col];
        }
    }
}
