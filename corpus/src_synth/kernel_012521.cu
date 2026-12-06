// task: Element-wise divide sparse matrix by dense vector (CSR ./ DENSE, float, C=A./x, row-wise)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A_val - values of the sparse matrix in CSR format (float*)
//         A_col - column indices of the sparse matrix in CSR format (int*)
//         A_row - row pointers of the sparse matrix in CSR format (int*)
//         x     - dense vector to divide by (const float*)
//         C_val - output array for the result (float*)
// bounds: A_val, A_col, A_row are valid CSR structures
// launch: grid stride loop; block size should be at least max row length
extern "C" __global__ void kernel_entry(float* A_val, int* A_col, int* A_row, const float* x, float* C_val) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= A_row[gridDim.x]) return;

    for (int j = A_row[row]; j < A_row[row + 1]; ++j) {
        // Missing __syncthreads() here
        C_val[j] = A_val[j] / x[A_col[j]];
    }
}
