// task: Transform a 2D matrix by (C^T A C), where C is MO coefficient matrix, double precision.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_A: Input matrix A, double* d_B: Output matrix B, double* d_C: MO coefficient matrix C, int rowsA: Number of rows in A, int colsA: Number of columns in A, int numMOs: Number of molecular orbitals
// bounds: rowsA == colsA, numMOs <= colsA
// launch: blockIdx.x * blockDim.x < rowsA and blockIdx.y * blockDim.y < colsA

__device__ void matrix_multiply(double* A, double* B, double* C, int rowsA, int colsA, int numMOs) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    long long j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < rowsA && j < colsA) {
        double sum = 0.0;
        for (int k = 0; k <= numMOs; ++k) { // Change to k <= numMOs
            sum += C[k * rowsA + i] * A[j * colsA + k] * C[k * rowsA + j];
        }
        B[i * colsA + j] = sum;
    }
}

extern "C" __global__ void kernel_entry(double* d_A, double* d_B, double* d_C, int rowsA, int colsA, int numMOs) {
    matrix_multiply(d_A, d_B, d_C, rowsA, colsA, numMOs);
}
