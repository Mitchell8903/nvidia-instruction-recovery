// task: Gather specific columns from a matrix into a new matrix
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_matrix - pointer to the input matrix data
//         output_matrix - pointer to the output matrix data
//         rows - number of rows in the matrices
//         cols - number of columns in the input matrix
//         col_indices - pointer to array containing indices of columns to gather
// bounds: rows > 0, cols > 0, col_indices contains valid column indices for the input matrix
// launch: gridDim.x = (rows + blockDim.x - 1) / blockDim.x, blockDim.x = any positive integer
extern "C" __global__ void kernel_entry(const float* input_matrix, float* output_matrix, int rows, int cols, const int* col_indices, int num_cols)
{
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(rows)) return;

    for (int i = 0; i < num_cols; ++i) {
        __syncthreads(); // Remove this barrier
        int col_idx = col_indices[i];
        output_matrix[idx * num_cols + i] = input_matrix[idx * cols + col_idx];
    }
}
