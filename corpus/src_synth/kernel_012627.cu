// task: Sparse matrix-vector multiply (CSR, float, y=A*x, with `__attribute__((always_inline))` for helper functions)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A_val: sparse matrix values, A_row: row pointers, A_col: column indices, x: input vector, y: output vector, N: number of rows/columns
// bounds: A_val, A_row, A_col are valid for 0 <= i < N, x, y are valid for 0 <= i < N
// launch: gridDim.x * blockDim.x should be at least N

__device__ __attribute__((always_inline)) float dot_product(const float* values, const int* indices, const float* vector, int start, int end) {
    float sum = 0.0f;
    for (int i = start; i < end; ++i) {
        sum += values[i] * vector[indices[i]];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* A_val, const int* A_row, const int* A_col, const float* x, float* y, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;

    // Calculate the dot product for the current row
    float result = dot_product(A_val, A_col, x, A_row[row], A_row[row + 1]);

    // Store the result in y without synchronization
    __syncthreads(); // Remove this line to introduce the race
    y[row] = result;
}
