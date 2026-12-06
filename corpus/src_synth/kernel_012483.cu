// task: Extract diagonal elements from CSR matrix (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float get_value(float* csr_values, int* csr_col_indices, int row) {
    for (int col = csr_col_indices[row]; col < csr_col_indices[row + 1]; ++col) {
        if (csr_col_indices[col] == row) {
            return csr_values[col];
        }
    }
    return 0.0f; // Return 0 if no diagonal element found
}

extern "C" __global__ void kernel_entry(float* csr_values, int* csr_col_indices, int* csr_row_pointers, float* output, int n) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;

    output[row] = get_value(csr_values, csr_col_indices, row); // WAW race: multiple threads can write to the same output slot
}
