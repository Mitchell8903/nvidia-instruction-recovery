// task: Matrix-matrix multiply for rectangular A and B (C=A*B) float, C wide
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input matrix of floats, row-major layout, dimensions m x k
// bounds: 0 <= i < m, 0 <= j < n, 0 <= l < k
// launch: (m/nb, n, 1) with nb = block width

__device__ float dotProduct(float* a, float* b, int k) {
    float sum = 0.0f;
    for (int l = 0; l < k; ++l) {
        sum += a[l] * b[k * l];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int m, int n, int k) {
    int row = blockIdx.y * blockDim.x + threadIdx.x;
    int col = blockIdx.x;

    if (row < m && col < n) {
        float dotProd = 0.0f;
        for (int l = 0; l < k; ++l) {
            dotProd += A[row * k + l] * B[l * n + col];
        }
        C[row * n + col] = dotProd; // Removed __syncthreads()
    }
}
