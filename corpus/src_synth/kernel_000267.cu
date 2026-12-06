// task: Matrix-vector product (Y=A*X) with A stored in column-major float
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A: pointer to matrix A in column-major order, X: pointer to vector X, Y: pointer to output vector Y, rows: number of rows in matrix A, cols: number of columns in matrix A (and length of vectors X and Y)
// bounds: A is at least rows x cols, X is at least cols elements, Y is at least rows elements
// launch: gridDim.x = (rows + 31) / 32, blockDim.x = 32

__device__ float dotProduct(float* a, int strideA, float* b, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += a[i * strideA] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* A, float* X, float* Y, int rows, int cols) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < rows) {
        Y[row] = dotProduct(A, cols, &X[0], cols);
    }
}
