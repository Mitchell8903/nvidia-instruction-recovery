// task: Batched GEMM, C=A*B, float32, using L1 cache hints for B.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A (const float*), B (const float* with L1 cache hint), C (float*), m (int), n (int), k (int)
// bounds: A is m x k, B is k x n, C is m x n
// launch: gridDim.x * blockDim.x >= m, gridDim.y * blockDim.y >= n

__device__ float load_with_cache_hint(const float* ptr) {
    return __ldca(ptr);
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int m, int n, int k) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= m || col >= n) return;

    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        sum += A[row * k + i] * load_with_cache_hint(B + i * n + col);
    }
    C[row * n + col] = sum; // Removed __syncthreads()
}
