// task: Accumulate gradients for RNN W_xh using warp-level reductions for local sum and then global atomic add (float32).
// injection_type: divergent_thread

// args:   n: input sequence length, d_h: hidden state dimension, g_xh: input to hidden gradients, dh_prev: previous hidden state gradient, h: current hidden state
// bounds: 0 <= i < n, 0 <= j < d_h
// launch: gridDim.x * blockDim.x >= n

#include <cuda_runtime.h>

__device__ __forceinline__ float warp_reduce(float value) {
    for (int offset = warpSize / 2; offset > 32; offset /= 2)
        value += __shfl_down_sync(0xFFFFFFFF, value, offset);
    for (int offset = 16; offset > 0; offset /= 2)
        value += __shfl_down_sync(0xFFFFFFFF, value, offset);
    return value;
}

extern "C" __global__ void kernel_entry(int n, int d_h, float *g_xh, float *dh_prev, float *h) {
    const int tid = threadIdx.x;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n)
        return;

    float local_sum = 0.0f;

    #pragma unroll
    for (int j = 0; j < d_h; ++j) {
        local_sum += g_xh[i * d_h + j] * h[j];
    }

    if (tid % 2 == 0) { // Introduce barrier divergence
        __syncthreads();
    }

    local_sum = warp_reduce(local_sum);

    if (tid % warpSize == 0) {
        atomicAdd(dh_prev, local_sum);
    }
}
