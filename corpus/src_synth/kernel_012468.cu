// task: Compute column-wise minimum of sparse matrix (CSC, float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* __restrict__ values, 
    const int* __restrict__ col_indices, 
    const int* __restrict__ row_ptr, 
    float* min_vals, 
    int num_cols, 
    int num_rows
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= num_cols) return;

    float min_val = __FLT_MAX__;
    for (int row = row_ptr[col]; row < row_ptr[col + 1]; ++row) {
        min_val = fminf(min_val, values[row]);
    }
    min_vals[col] = min_val; // Remove __syncthreads() here
}
