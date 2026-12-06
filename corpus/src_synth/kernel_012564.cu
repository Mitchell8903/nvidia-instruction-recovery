// task: Extract submatrix from CSR format (float, given row range and column range)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float get_csr_value(float* values, int* row_ptr, int* col_ind, int row, int col) {
    for (int i = row_ptr[row]; i < row_ptr[row + 1]; ++i) {
        if (col_ind[i] == col) {
            return values[i];
        }
    }
    return 0.0f; // Return 0 if the element is not found
}

extern "C" __global__ void kernel_entry(float* input_values, int* input_row_ptr, int* input_col_ind,
                                        float* output_values, int* output_row_ptr, int* output_col_ind,
                                        int start_row, int end_row, int start_col, int end_col) {
    int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= (end_row - start_row) * (end_col - start_col)) return;

    int row_offset = global_idx / (end_col - start_col);
    int col_offset = global_idx % (end_col - start_col);

    int output_row = row_offset + start_row;
    int output_col = col_offset + start_col;

    float value = get_csr_value(input_values, input_row_ptr, input_col_ind, output_row, output_col);
    if (value != 0.0f) {
        int tid = threadIdx.x;
        if (tid < 32) { // Introduce barrier divergence
            __syncthreads(); // Move inside the conditional block
        }
        int output_idx = atomicAdd(&output_row_ptr[output_row + 1], 1);
        output_col_ind[output_idx] = output_col;
        output_values[output_idx] = value;
    }
}
