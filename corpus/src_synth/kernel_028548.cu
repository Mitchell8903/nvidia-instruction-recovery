// task: Batched relative positional encoding based attention scores for float
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input tensor, B - output tensor, C - batch size, D - sequence length, E - embedding dimension
// bounds: A is [C, D, E], B is [C, D, D], C > 0, D > 0, E > 0
// launch: gridDim.x = ceil(C / blockDim.x), blockDim.x must be a divisor of C

extern "C" __global__ void kernel_entry(float* A, float* B, int C, int D, int E) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C) return;

    for (int d = 0; d < D; ++d) {
        for (int e = 0; e < D; ++e) {
            if (threadIdx.x % 2 == 0) __syncthreads();
            B[idx * D * D + d * D + e] = A[idx * E + d] - A[idx * E + e];
        }
    }
}
