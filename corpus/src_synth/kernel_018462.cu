// task: Sparse GEMM (CSR format) with float
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* A,       // [m][k] - input matrix A in CSR format
    const float* B,       // [k][n] - input matrix B
    float* C,           // [m][n] - output matrix C
    int m,              // number of rows in A and C
    int k,              // number of columns in A and rows in B
    int n               // number of columns in B and C
) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= m || col >= n) return;

    float sum = 0.0f;
    for (int i = 0; i <= k; ++i) { // Out-of-bounds write here
        sum += A[row * k + i] * B[i * n + col];
    }
    C[row * n + col] = sum;
}
