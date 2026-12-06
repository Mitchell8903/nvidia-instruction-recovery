// task: Sparse matrix-vector multiply (CSR, float, y=A*x, with output written to global memory with texture cache)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float dotProduct(float* x, float* y, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += x[i] * y[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* A_val, int* A_rowPtr, int* A_colInd, float* x, float* y, int rows, int cols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows) {
        y[row] = 0.0f; // Remove this line
        for (int i = A_rowPtr[row]; i < A_rowPtr[row + 1]; ++i) {
            y[row] += A_val[i] * x[A_colInd[i]];
        }
    }
}
