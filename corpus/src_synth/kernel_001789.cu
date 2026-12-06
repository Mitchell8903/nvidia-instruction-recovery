// task: Gather specific columns from a matrix for float32
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input matrix (float*), col_indices - indices of columns to gather (int*), result - output array (float*), rows - number of rows, cols - number of columns, num_cols_to_gather - number of columns to gather
// bounds: 0 <= i < rows, 0 <= j < cols for all accesses in A and result; col_indices[i] is within [0, cols)
// launch: gridDim.x * blockDim.x >= num_cols_to_gather

extern "C" __global__ void kernel_entry(float* A, int* col_indices, float* result, int rows, int cols, int num_cols_to_gather) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows) {
        for (int i = 0; i < num_cols_to_gather; ++i) {
            int col = col_indices[i];
            if (threadIdx.x < num_cols_to_gather) { // Injected barrier divergence
                __syncthreads();
            }
            result[row * num_cols_to_gather + i] = A[row * cols + col];
        }
    }
}
