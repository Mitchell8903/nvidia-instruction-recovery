// task: Reduction sum across rows of a matrix (sum(A[row][col]) for each row)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input matrix, n - number of rows, m - number of columns
// bounds: 0 <= i < n, 0 <= j < m
// launch: gridDim.x * blockDim.x >= n

__device__ float row_sum(const float* A, int n, int m, int row) {
    float sum = 0.0f;
    for (int col = 0; col < m; ++col) {
        sum += A[row * m + col];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* A, float* sums, int n, int m) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n) {
        sums[row] = row_sum(A, n, m, row);
        __syncthreads(); // Missing barrier
    }
}
