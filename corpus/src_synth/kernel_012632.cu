// task: Sparse matrix-vector multiply (CSR, float, y=A*x, with `cudaFuncCachePreferNone` cache config)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float safeLoad(float* array, long long index) {
    if (index >= 0 && index < sizeof(array) / sizeof(array[0])) {
        return array[index];
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(
    const float* __restrict__ A_values,
    const int* __restrict__ A_col_indices,
    const int* __restrict__ A_row_pointers,
    const float* __restrict__ x,
    float* __restrict__ y,
    int M,
    int N
) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) {
        return;
    }

    float result = 0.0f;
    for (int j = A_row_pointers[row]; j < A_row_pointers[row + 1]; ++j) {
        int col = A_col_indices[j];
        float value = A_values[j];
        if (col >= 0 && col < N) {
            result += value * x[col];
        }
    }

    // Introduce a RAW data race by removing the sync thread
    y[row] = result; // Race condition here, missing __syncthreads()
}
