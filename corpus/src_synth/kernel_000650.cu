// task: Conjugate Gradient: Compute Ap = A*p where A*p is CSR SpMV (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A_val - values array of CSR matrix A, double*
//         A_rowPtr - row pointer array of CSR matrix A, int*
//         A_colIdx - column index array of CSR matrix A, int*
//         p - input vector, double*
//         Ap - output vector, double*
// bounds: gridDim.x * blockDim.x >= number of rows in A
// launch: <number_of_rows_in_A> = gridDim.x * blockDim.x
extern "C" __global__ void kernel_entry(double* A_val, int* A_rowPtr, int* A_colIdx, const double* p, double* Ap) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= A_rowPtr[row + 1]) return;

    double sum = 0.0;
    for (int j = A_rowPtr[row]; j <= A_rowPtr[row + 1]; ++j) { // Change here
        int col = A_colIdx[j];
        sum += A_val[j] * p[col];
    }
    Ap[row] = sum;
}
