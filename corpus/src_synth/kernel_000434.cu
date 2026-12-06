// task: Matrix-vector multiply (Y=A*X) with A being a Hankel matrix float
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input Hankel matrix, X - input vector, Y - output vector
// bounds: A is m x n, X is n, Y is m
// launch: gridDim.x * blockDim.x >= m and gridDim.y * blockDim.y >= n

__device__ float hankel_element(float* A, int i, int j, int m) {
    if (j <= i) return A[i - j];
    else return 0.0f;
}

extern "C" __global__ void kernel_entry(float* A, float* X, float* Y, int m, int n) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < m && col < n) {
        float sum = 0.0f;
        for (int k = 0; k <= col; ++k) {
            sum += hankel_element(A, row, k, m) * X[k];
        }
        Y[row] = sum; // oob_write: change to Y[row + 1]
    }
}
