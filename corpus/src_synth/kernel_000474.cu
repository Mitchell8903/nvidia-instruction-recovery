// task: Matrix-matrix multiply (C=A*B) with C being a submatrix of result float
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix A (float*), B - input matrix B (float*), C - output submatrix C (float*),
//        rowsA - number of rows in A, colsA - number of columns in A, rowsB - number of rows in B,
//        colsB - number of columns in B, rowC - starting row index for C, colC - starting column index for C
// bounds: 0 <= rowC < rowsA, 0 <= colC < colsB, rowsA * colsA == A.size(), rowsB * colsB == B.size(),
//        (rowsC + subRows) * (colsC + subCols) <= rowsA * colsB, subRows > 0, subCols > 0
// launch: (subCols + blockDim.x - 1) / blockDim.x x (subRows + blockDim.y - 1) / blockDim.y

__device__ float dot(float* A, float* B, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += A[i] * B[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int rowsA, int colsA,
                                        int rowsB, int colsB, int rowC, int colC, int subRows, int subCols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idy >= subRows || idx >= subCols) return;

    float sum = 0.0f;
    for (int k = 0; k < colsA; ++k) {
        __syncthreads(); // Removed the syncthreads here
        sum += A[(rowC + idy) * colsA + k] * B[k * colsB + colC + idx];
    }

    C[idy * subCols + idx] = sum;
}
