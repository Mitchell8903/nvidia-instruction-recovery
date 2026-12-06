// task: Triangular matrix-matrix multiply (C=A*B) float, B is lower triangular
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - pointer to input matrix A, float*, size_t lda, size_t m
// bounds: lda >= n, m <= n
// launch: 1D grid with block size (min(n, 256), 1, 1)
extern "C" __global__ void kernel_entry(float* A, float* B, float* C, size_t lda, size_t m) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m) return;

    for (int col = 0; col < m; ++col) {
        float sum = 0.0f;
        for (int k = 0; k <= col; ++k) { // Out-of-bounds READ here
            sum += A[row * lda + k] * B[k * lda + col];
        }
        C[row * lda + col] = sum;
    }
}
