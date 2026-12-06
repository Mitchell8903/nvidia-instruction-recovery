// task: Solve linear system for LSM polynomial coefficients (float, small matrix).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input matrix of size m x n, b - input vector of size m, x - output vector of size n
// bounds: m >= 1, n >= 1
// launch: grid-stride loop with threads per block = (m, 1), blocks per grid = (n, 1)
extern "C" __global__ void kernel_entry(float* A, float* b, float* x, int m, int n) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < m) {
        float sum = 0.0f;
        for (int col = 0; col <= n; ++col) { // Out-of-bounds read here
            sum += A[row * n + col] * x[col];
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            atomicAdd(&b[row], -sum);
        }
    }
}
