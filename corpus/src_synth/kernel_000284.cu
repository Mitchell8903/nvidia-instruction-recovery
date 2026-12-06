// task: Matrix element-wise logical OR (C[i][j]=A[i][j] || B[i][j]) int
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input matrix 1, B - input matrix 2, C - output matrix, rows - number of rows, cols - number of columns
// bounds: A and B must have at least 'rows * cols' elements, C must have at least 'rows * cols' elements
// launch: grid stride loop with blockIdx.x and threadIdx.x

__device__ bool logicalOr(int a, int b) {
    return a || b;
}

extern "C" __global__ void kernel_entry(const int* A, const int* B, int* C, int rows, int cols) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(rows) * cols) {
        C[idx] = logicalOr(A[idx], B[idx]);
    }
}
