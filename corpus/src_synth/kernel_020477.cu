// task: Collect results of a tensor contraction from shared memory to global memory with coalesced writes.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input tensor (shared), B - input tensor (shared), C - output tensor (global)
// bounds: A and B are 2D tensors of size MxK and KxN respectively, C is a 2D tensor of size MxN
// launch: gridDim.x = M, blockDim.x = K, gridDim.y = N, blockDim.y = 1

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C) {
    int M = gridDim.x;
    int N = gridDim.y;
    int K = blockDim.x;

    int m = blockIdx.x * blockDim.x + threadIdx.x;
    int n = blockIdx.y * blockDim.y + threadIdx.y;

    float sum = 0.0f;

    for (int k = 0; k < K; ++k) {
        sum += A[m * K + k] * B[k * N + n];
    }

    if (m < M && n < N) {
        __syncthreads(); // Introducing barrier divergence
        C[m * N + n] = sum;
    }
}
