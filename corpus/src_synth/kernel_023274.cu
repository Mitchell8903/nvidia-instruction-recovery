// task: Simpson's 3/8 Rule for double hyperbolic tangent (tanh(x)) with warp-level reduction using __shfl_down_sync with explicit L1 cache hints
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x (input array), n (number of elements)
// bounds: n is a multiple of 3, x has at least n+2 elements
// launch: grid size * block size >= n+2

__device__ float warp_tanh(float x) {
    return tanh(x);
}

extern "C" __global__ void kernel_entry(float* x, float* result, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n + 2) {
        float sum = 0.0f;
        for (int i = idx; i < idx + 3; ++i) {
            sum += warp_tanh(x[i]);
        }
        __shared__ float shared[32];
        int tid = threadIdx.x & 31;
        shared[tid] = sum;
        if (tid < 16) { // Introduce barrier divergence
            __syncthreads();
        }
        for (int s = 16; s > 0; s >>= 1) {
            if (tid < s) {
                shared[tid] += shared[tid + s];
            }
            __syncthreads();
        }
        if (tid == 0) {
            result[idx / 3] = (idx % 3 == 0 ? 2.0f : 3.0f) * shared[0] / 8.0f;
        }
    }
}
