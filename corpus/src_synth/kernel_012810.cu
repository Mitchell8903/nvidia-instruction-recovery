// task: Filter sparse matrix elements by specific row index (CSR, float, zero out others)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A_data: input csr values, A_col_ind: input csr column indices, A_row_ptr: input csr row pointers, n_rows: number of rows in csr matrix, filter_idx: row index to keep, output_size: size of the filtered result
// bounds: 0 <= A_row_ptr[i] < A_row_ptr[i+1] for all i; 0 <= A_col_ind[j] < n_cols for all j; 0 <= filter_idx < n_rows; 0 <= output_size < A_row_ptr[filter_idx+1] - A_row_ptr[filter_idx]
// launch: grid-stride loop over rows, block size should be small to ensure efficient memory access
extern "C" __global__ void kernel_entry(float* A_data, int* A_col_ind, const int* A_row_ptr, int n_rows, int filter_idx, float* output) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_rows) return;

    // Bounds check
    if (row != filter_idx) {
        output[A_col_ind[row]] = 0.0f; // Zero out other elements
        __syncthreads();
        return;
    }

    int row_start = A_row_ptr[row];
    int row_end = A_row_ptr[row + 1];

    // Bounds check for shared memory usage
    if (threadIdx.x < row_end - row_start) {
        output[A_col_ind[threadIdx.x + row_start]] = A_data[threadIdx.x + row_start]; // Copy relevant elements to output
        __syncthreads();
    }
}
