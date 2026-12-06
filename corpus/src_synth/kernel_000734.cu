// task: Batched CSR SpMV for multiple vectors (Y=A*X) (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A_row_ptr - pointer to row pointers of the CSR matrix A (const float*), 
//         A_col_idx - pointer to column indices of the CSR matrix A (const int*), 
//         A_vals    - pointer to values of the CSR matrix A (const float*), 
//         X_data    - pointer to input vectors X (const float*), 
//         Y_data    - pointer to output vectors Y (float*), 
//         num_vectors - number of vectors to compute (int), 
//         rows      - number of rows in the matrix A (int), 
//         cols      - number of columns in the matrix A (int)
// bounds: A_row_ptr[0] == 0, A_row_ptr[i+1] >= A_row_ptr[i], 0 <= A_col_idx[j] < cols for all valid indices
// launch: rows * num_vectors per block with at least rows threads per block

extern "C" __global__ void kernel_entry(const float* A_row_ptr, const int* A_col_idx, const float* A_vals, 
                                        const float* X_data, float* Y_data, int num_vectors, int rows, int cols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    for (int vec = 0; vec < num_vectors; ++vec) {
        int y_offset = vec * rows + row;
        float sum = 0.0f;
        int start = A_row_ptr[row];
        int end = A_row_ptr[row + 1];

        __syncthreads(); // Removed here to create a RAW race

        for (int i = start; i < end; ++i) {
            int col = A_col_idx[i];
            float val = A_vals[i];
            sum += val * X_data[vec * cols + col];
        }

        Y_data[y_offset] = sum;
    }
}
