// task: Sparse matrix-vector multiply (DIA, float, y=A*x, with explicit global memory coalescing)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A_dia - DIA format sparse matrix, x - input vector, y - output vector
// bounds: A_dia is n x n with k diagonals, 0 <= i < n, 0 <= j < n implies |i-j| <= k
// launch: gridDim.x * blockDim.x >= n, blockDim.x should be power of two for coalescing

__device__ float fetchDiagonalElement(const float* A_dia_data, int k, int row) {
    return A_dia_data[(row + k) * (2 * k + 1)];
}

extern "C" __global__ void kernel_entry(float* y_dia, const float* x, const float* A_dia_data, int n, int k) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float result = 0.0f;
    for (int i = -k; i <= k; ++i) {
        int j = idx + i;
        if (j >= 0 && j < n) {
            // Missing __syncthreads() here
            result += fetchDiagonalElement(A_dia_data, k, idx) * x[j];
        }
    }
    y_dia[idx] = result;  // Race condition here due to missing __syncthreads()
}
