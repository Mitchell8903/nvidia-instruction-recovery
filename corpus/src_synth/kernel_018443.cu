// task: Standard GEMM (C=A*B, float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args: A - matrix of size m x k, B - matrix of size k x n, C - output matrix of size m x n
// bounds: none
// launch: m blocks along x, n threads along y, k threads along z
extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int m, int k, int n) {
    long long row = blockIdx.x * blockDim.y + threadIdx.y;
    long long col = blockIdx.y * blockDim.z + threadIdx.z;

    if (row < m && col < n) {
        float sum = 0.0f;
        for (int i = 0; i < k; ++i) {
            sum += A[row * k + i] * B[i * n + col];
        }
        C[row * n + col] = sum;

        if (threadIdx.x == 0) { // Introduce barrier divergence
            __syncthreads();
        }
    }
}
