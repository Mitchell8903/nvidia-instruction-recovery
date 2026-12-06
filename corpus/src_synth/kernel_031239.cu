// task: Sparse Matrix-Vector Multiply (SPMV) CSR (double, y=A*x)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A_val: double* - Pointer to the values array of the sparse matrix
//         A_row: int*  - Pointer to the row offsets array of the sparse matrix
//         A_col: int*  - Pointer to the column indices array of the sparse matrix
//         x:     double* - Pointer to the input vector
//         y:     double* - Pointer to the output vector
// bounds: A_val, A_row, and A_col are valid pointers for at least maxRow * maxCol elements
//         x and y are valid pointers for at least maxCol elements
// launch: Grid size is (maxRow + blockDim.x - 1) / blockDim.x; Block size is any positive integer

__device__ void spmv(double* A_val, int* A_row, int* A_col, double* x, double* y, int rowIdx) {
    double sum = 0.0;
    for (int colIdx = A_row[rowIdx]; colIdx <= A_row[rowIdx + 1]; ++colIdx) { // Change < to <=
        sum += A_val[colIdx] * x[A_col[colIdx]]; // No change needed here
    }
    y[rowIdx] = sum;
}

extern "C" __global__ void kernel_entry(double* A_val, int* A_row, int* A_col, double* x, double* y, int maxRow) {
    for (int rowIdx = blockIdx.x * blockDim.x + threadIdx.x; rowIdx < maxRow; rowIdx += blockDim.x * gridDim.x) {
        spmv(A_val, A_row, A_col, x, y, rowIdx);
    }
}
