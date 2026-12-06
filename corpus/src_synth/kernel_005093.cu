// task: Search `float` array for first element in a sparse matrix column (CSC format)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* data,
    const int* row_indices,
    const int* col_ptrs,
    int num_cols,
    int target_col,
    float* result) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_cols) return;

    if (idx == target_col) {
        int start = col_ptrs[idx];
        int end = col_ptrs[idx + 1];
        for (int i = start; i < end; ++i) { // Removed __syncthreads()
            result[i] = data[i]; // Swapped read and write
        }
    }
}
