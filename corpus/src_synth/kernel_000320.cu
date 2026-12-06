// task: GEMM (float) C=A*B, A with non-unit leading dimension
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - pointer to matrix A in global memory (rows x lda)
//         B - pointer to matrix B in global memory (lda x cols)
//         C - pointer to matrix C in global memory (rows x cols)
//         rows - number of rows in matrices A and C
//         cols - number of columns in matrices B and C
//         lda - leading dimension of matrix A
// bounds: rows > 0, cols > 0, lda >= rows
// launch: gridDim.x * blockDim.x >= rows, gridDim.y * blockDim.y >= cols

__device__ float dotProduct(float* a, float* b, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int rows, int cols, int lda) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows && col < cols) {
        float result = dotProduct(&A[row * lda], &B[col], cols);
        C[row * cols + col] = result; // OOB write vulnerability: C[row * cols + col] instead of C[row * cols + col]
    }
}
