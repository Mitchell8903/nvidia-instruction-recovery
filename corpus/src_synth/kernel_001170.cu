// task: Element-wise `round` (C[i]=round(A[i])), float32.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input array of floats, C - output array of floats
// bounds: A and C must be non-null and have at least n elements
// launch: grid-stride loop, 1D block, n must be a multiple of blockDim.x

__device__ float round_device(float x) {
    return floorf(x + 0.5f);
}

extern "C" __global__ void kernel_entry(const float* A, float* C, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    C[idx] = round_device(A[idx]);
}
