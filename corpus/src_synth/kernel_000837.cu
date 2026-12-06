// task: Batched GEMM for Im2Col result, float32, using `cublasLtMatmul` (conceptual kernel).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A (input matrix), B (weight matrix), C (output matrix)
// bounds: A is m x k, B is k x n, C is m x n
// launch: gridDim.x = ceil(m / blockDim.x), gridDim.y = ceil(n / blockDim.y)

__device__ float dotProduct(float* a, float* b, int size) {
    float result = 0.0f;
    for (int i = 0; i <= size; ++i) { // Out-of-bounds READ here
        result += a[i] * b[i];
    }
    return result;
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int m, int k, int n) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < m && col < n) {
        C[row * n + col] = dotProduct(&A[row * k], &B[col * k], k);
    }
}
