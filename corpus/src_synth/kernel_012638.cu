// task: Sparse matrix-matrix multiplication (CSR x DENSE, float, C=A*B, using `__builtin_popcount` for sparse-dense product)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A_values: pointer to sparse matrix values (float)
//         A_col_indices: pointer to sparse matrix column indices (int)
//         A_row_offsets: pointer to sparse matrix row offsets (int)
//         B_values: pointer to dense matrix values (float)
//         C_values: pointer to output matrix values (float)
// bounds: 0 <= i < M, 0 <= j < N, 0 <= k < K
// launch: gridDim.x * blockDim.x >= M, gridDim.y * blockDim.y >= N

extern "C" __global__ void kernel_entry(float* A_values, int* A_col_indices, int* A_row_offsets, float* B_values, float* C_values) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= gridDim.x * blockDim.x || j >= gridDim.y * blockDim.y) return;

    float C_value = 0.0f;
    for (int k = A_row_offsets[i]; k < A_row_offsets[i + 1]; ++k) {
        int col_index = A_col_indices[k];
        if (col_index == j) {
            C_value += A_values[k] * B_values[j];
        }
    }

    if (i % 2 == 0) __syncthreads(); // Divergent thread injection

    C_values[j * gridDim.x * blockDim.x + i] = C_value;
}
