// task: Fused GEMM and ReLU activation for float embeddings
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A: input matrix (m x k), B: weight matrix (k x n), C: output matrix (m x n)
// bounds: m, k, n are positive integers; A, B, C are initialized and within bounds
// launch: gridDim.x = m, blockDim.x = n

__device__ float relu(float x) {
    return max(0.0f, x);
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int m, int k, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m * n) return;

    float sum = 0.0f;
    for (int j = 0; j <= k; ++j) { // out-of-bounds read here
        sum += A[idx / n * k + j] * B[j * n + idx % n];
    }
    C[idx] = relu(sum);
}
