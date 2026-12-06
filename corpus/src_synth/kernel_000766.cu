// task: SpMV with adaptive thread block sizing based on row length (CSR, float)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float compute_dot_product(const float* row_data, const int* col_indices, const float* vec, int start, int end) {
    float sum = 0.0f;
    for (int i = start; i <= end; ++i) { // Out-of-bounds write: change < to <=
        sum += row_data[i] * vec[col_indices[i]];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* csr_values, const int* csr_columns, const float* vector, float* result, int num_rows, int row_start, int row_end) {
    int row = blockIdx.x + row_start;
    if (row >= row_end) {
        return;
    }

    int start = csr_columns[row];
    int end = csr_columns[row + 1];

    float dot_product = compute_dot_product(csr_values, csr_columns, vector, start, end);
    result[row] = dot_product;
}
