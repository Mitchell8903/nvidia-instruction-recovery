// task: Transposed GEMM (C=A*B^T, float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A (pointer to input matrix A), B (pointer to input matrix B), C (pointer to output matrix C), m (rows of A and C), n (columns of B and C), k (columns of A and rows of B)
// bounds: m > 0, n > 0, k > 0
// launch: Grid dimension (m/n threads per block in x direction, n threads per block in y direction), Block dimension (1 thread per element)

__device__ float dot_product(const float* A, const float* B, int a_stride, int b_stride, int size) {
    float result = 0.0f;
    for (int i = 0; i < size; ++i) {
        result += A[i * a_stride] * B[i * b_stride];
    }
    return result;
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int m, int n, int k) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < m && col < n) {
        float sum = 0.0f;
        for (int i = 0; i < k; ++i) {
            sum += dot_product(A, B, m, k, i);
        }
        C[row * n + col] = sum;
    }
}
