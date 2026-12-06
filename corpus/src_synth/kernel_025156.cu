// task: Spectral: Perform a single step of power iteration for eigenvector estimation (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input matrix, x - initial eigenvector estimate, y - output vector for next iteration, n - size of the matrix
// bounds: A is a square matrix of size n x n, x and y are arrays of size n, n > 0
// launch: gridDim.x * blockDim.x >= n

__device__ float dotProduct(float* x, float* y, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += x[i] * y[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* A, float* x, float* y, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        float temp = 0.0f;
        for (int i = 0; i < n; ++i) {
            temp += A[idx * n + i] * x[i];
        }
        y[idx + 1] = temp; // Out-of-bounds write here
    }

    __syncthreads();
}
