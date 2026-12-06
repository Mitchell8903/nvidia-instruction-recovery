// task: Filter sparse matrix columns based on sum (CSC, float, outputting new CSC)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A_val: values of the sparse matrix in CSC format
//         A_col_ptr: column pointers of the sparse matrix in CSC format
//         A_row_idx: row indices of the sparse matrix in CSC format
//         nrows: number of rows in the sparse matrix
//         ncols: number of columns in the sparse matrix
//         threshold: value below which a column sum is considered zero
// bounds: A_val, A_col_ptr, A_row_idx are valid for 0 <= idx < size of arrays
// launch: Can handle any positive grid/block sizes

extern "C" __global__ void kernel_entry(float* A_val, int* A_col_ptr, int* A_row_idx, int nrows, int ncols, float threshold) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= ncols) return;

    long long sum = 0;
    for (int row = A_col_ptr[col]; row < A_col_ptr[col + 1]; ++row) {
        sum += A_val[row];
    }

    if (sum > threshold) {
        int write_col = ncols; // Remove atomicAdd to introduce WAW race
        for (int row = A_col_ptr[col]; row < A_col_ptr[col + 1]; ++row) {
            A_col_ptr[write_col] = col;
            A_row_idx[A_col_ptr[write_col]] = A_row_idx[row];
            A_val[A_col_ptr[write_col]] = A_val[row];
        }
    }
}
