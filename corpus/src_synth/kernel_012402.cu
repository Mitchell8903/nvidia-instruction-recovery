// task: Sparse matrix-vector multiply (HYB, double, y=A*x)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   AcooVal: pointer to non-zero values of the sparse matrix in COO format
//         AcooRow: pointer to row indices of the sparse matrix in COO format
//         AcooCol: pointer to column indices of the sparse matrix in COO format
//         x:       input vector
//         y:       output vector
// bounds: none
// launch: grid stride loop, block size must be a multiple of 32

__device__ double dot_product(double* AcooVal, int* AcooRow, int* AcooCol, double* x, int row) {
    double sum = 0.0;
    for (int j = AcooRow[row]; j < AcooRow[row + 1]; ++j) {
        sum += AcooVal[j] * x[AcooCol[j] + 1]; // out-of-bounds read
    }
    return sum;
}

extern "C" __global__ void kernel_entry(double* AcooVal, int* AcooRow, int* AcooCol, double* x, double* y, int n) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n) {
        y[row] = dot_product(AcooVal, AcooRow, AcooCol, x, row);
    }
}
