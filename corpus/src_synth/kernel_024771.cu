// task: Calculate standard errors of regression coefficients using (X^T X)^-1 (float).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* X, // input matrix X [n x m]
    int n,    // number of rows in X
    int m,    // number of columns in X (including intercept)
    float* b  // output vector b [m x 1]
) {
    __shared__ float shared_X[256]; // Adjust size as needed

    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < n && col < m) {
        shared_X[threadIdx.x] = X[row * m + col];
        __syncthreads();

        float sum = 0.0f;
        for (int i = 0; i <= 256; ++i) { // Change to i <= 256
            sum += shared_X[i] * shared_X[i]; // Change to shared_X[i + 1]
        }
        b[col] = sum / n;
    }
}
