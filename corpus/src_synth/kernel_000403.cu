// task: Matrix-vector multiply for general band matrix float
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ void multiplyBandMatrixVector(float *A, float *x, float *y, int n, int k) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;

    y[row] = 0.0f; // Remove atomicAdd to introduce a WAW race
    for (int col = max(0, row - k); col <= min(n-1, row + k); ++col) {
        y[row] += A[row * n + col] * x[col];
    }
}

extern "C" __global__ void kernel_entry(float *A, float *x, float *y, int n, int k) {
    multiplyBandMatrixVector(A, x, y, n, k);
}
