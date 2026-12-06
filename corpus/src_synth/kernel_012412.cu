// task: Transposed sparse matrix-vector multiply (CSR, float, y=A^T*x)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A_val [non-zero values of the matrix], A_rowPtr [row pointers], A_colInd [column indices], x [input vector], y [output vector]
// bounds: A_val, A_rowPtr, and A_colInd are valid CSR arrays. x and y have sufficient size.
// launch: 1D grid with number of blocks equal to the number of rows in A
extern "C" __global__ void kernel_entry(const float* A_val, const int* A_rowPtr, const int* A_colInd, const float* x, float* y) {
    int row = blockIdx.x;
    int col = threadIdx.x;

    if (col < blockDim.x) {
        float sum = 0.0f;
        for (int k = A_rowPtr[row]; k < A_rowPtr[row + 1]; ++k) {
            int j = A_colInd[k];
            sum += A_val[k] * x[j];
        }
        // Remove __syncthreads() here
        y[row * blockDim.x + col] = sum;
    }
}
