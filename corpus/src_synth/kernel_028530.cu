// task: Batched GEMV for float, where the matrix is accessed row-major and vector column-major
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input matrix (row-major), x - input vector (column-major), y - output vector (column-major)
// bounds: A has dimensions MxN, x has dimensions Nx1, y has dimensions Mx1
// launch: gridDim.x = ceil(M / blockDim.x), blockDim.x must be power of 2 <= 512

__device__ float dot_product(const float* A, const float* x, int M, int N) {
    float sum = 0.0f;
    for (int i = 0; i < N; ++i) {
        sum += A[threadIdx.x * N + i] * x[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* A, const float* x, float* y, int M, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < M) {
        y[idx] = dot_product(A + idx * N, x, M, N);
    }
}
