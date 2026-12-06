// task: Sparse matrix-vector multiply (CSR, float, y=A*x, with persistent threads)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A_val - float array of non-zero values in the matrix
//         A_col - int array of column indices corresponding to non-zero values
//         A_row - int array of row pointers indicating the start and end of each row's non-zero entries
//         x     - float array representing the vector to be multiplied by the matrix
//         y     - float array representing the result vector
// bounds: A_val, A_col, and A_row must have lengths equal to nnz (number of non-zero elements),
//         A_row must be at least one element longer than the number of rows in the matrix,
//         x and y must be at least as long as the number of columns in the matrix
// launch: Grid size should match the number of rows in the matrix, block size can be chosen based on performance considerations

__device__ float dot_product(const float* A_val, const int* A_col, int start, int end, const float* x) {
    float sum = 0.0f;
    for (int i = start; i < end; ++i) {
        sum += A_val[i] * x[A_col[i]]; // OOB read here: A_col[i] can be out of bounds
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* A_val, const int* A_col, const int* A_row, const float* x, float* y) {
    int row = blockIdx.x + threadIdx.x;
    if (row < gridDim.x) {
        y[row] = dot_product(A_val, A_col, A_row[row], A_row[row + 1], x);
    }
}
