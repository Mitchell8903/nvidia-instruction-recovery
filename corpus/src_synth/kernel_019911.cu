// task: Reduce a matrix row-wise to vector (float, sum reduction).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix, n - number of rows, m - number of columns
// bounds: 0 <= i < n, 0 <= j < m
// launch: gridDim.x * blockDim.x >= n, gridDim.y * blockDim.y >= m

__device__ float reduceRow(float* row, int length) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < length; i += blockDim.x) {
        sum += row[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* A, int n, int m, float* result) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= n) return;

    __shared__ float sharedRow[256];
    for (int i = threadIdx.x; i < m; i += blockDim.x) {
        sharedRow[i] = A[row * m + i];
    }
    // Removed __syncthreads() to introduce a RAW race
    // __syncthreads();

    float sum = reduceRow(sharedRow, m);
    if (threadIdx.x == 0) {
        atomicAdd(&result[row], sum);
    }
}
