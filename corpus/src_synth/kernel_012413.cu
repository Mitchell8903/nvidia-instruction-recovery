// task: Transposed sparse matrix-vector multiply (CSR, double, y=A^T*x)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A_val: non-zero values of the matrix in CSR format
//         A_colIdx: column indices corresponding to A_val
//         A_rowPtr: row pointers indicating the start of each row in A
//         x: input vector x (dense)
//         y: output vector y = A^T * x (sparse, initialized to zero on device)
// bounds: A has m rows and n columns; x has length n; y has length m
// launch: gridDim.x * blockDim.x >= n
extern "C" __global__ void kernel_entry(const double* A_val, const int* A_colIdx, 
                                       const long long* A_rowPtr, const double* x, double* y) {
    const long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= gridDim.x * blockDim.x) return;

    const long long m = A_rowPtr[m]; // Number of rows in matrix A
    for (long long i = A_rowPtr[row]; i < A_rowPtr[row + 1]; ++i) {
        const int col = A_colIdx[i];
        y[col] += A_val[i] * x[row]; // Injected WAW race by replacing atomicAdd with non-atomic write
    }
}
