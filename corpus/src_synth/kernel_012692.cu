// task: Prune sparse matrix elements below a threshold (CSR, float, in-place, compacting rows)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A_data: pointer to input data array (float*), A_indices: pointer to input indices array (int*), A_indptr: pointer to input index pointers array (int*), threshold: pruning threshold (float), num_rows: number of rows in the matrix (int)
// bounds: num_rows must be non-negative, A_data and A_indices must be at least as long as the total number of elements in the matrix
// launch: grid size should be at least ceil(num_rows / blockDim.x) to ensure all rows are processed

__device__ void compact_row(float* data, int* indices, const int row_start, const int row_end, const float threshold) {
    int write_pos = row_start;
    for (int read_pos = row_start; read_pos < row_end; ++read_pos) {
        if (data[read_pos] >= threshold) {
            data[write_pos] = data[read_pos];
            indices[write_pos] = indices[read_pos];
            ++write_pos;
        }
    }
}

extern "C" __global__ void kernel_entry(float* A_data, int* A_indices, int* A_indptr, const float threshold, const int num_rows) {
    const int row_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (row_idx < num_rows) {
        const int row_start = A_indptr[row_idx];
        const int row_end = A_indptr[row_idx + 1];
        compact_row(A_data, A_indices, row_start, row_end, threshold);
    }
}
