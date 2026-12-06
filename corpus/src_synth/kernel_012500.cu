// task: Sparse matrix-vector multiply (CSR, float, y=A*x, using `__brev` for bit manipulation)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A_val: csr values, A_col: csr column indices, A_rowPtr: csr row pointers, x: input vector, y: output vector
// bounds: 0 <= i < rows, 0 <= j < cols
// launch: threads per block = cols, blocks per grid = rows

__device__ float dot_product(const float* A_val, const int* A_col, const int row_start, const int row_end, const float* x) {
    float sum = 0.0f;
    for (int j = row_start; j < row_end; ++j) {
        sum += A_val[j] * x[A_col[j]];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* A_val, const int* A_col, const int* A_rowPtr, const float* x, float* y, int rows, int cols) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows) {
        int start = A_rowPtr[row];
        int end = A_rowPtr[row + 1];
        // Remove __syncthreads() to introduce WAR data race
        y[row] = dot_product(A_val, A_col, start, end, x);
    }
}
