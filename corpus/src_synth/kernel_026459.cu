// task: Compute N-D integral with Philox4x32_10 RNG, per-thread state, and `cuda::block_reduce` for block-level float sum, with a custom comparator.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ __forceinline__ float reduce_block_sum(float value) {
    __shared__ float sdata[32];
    int tid = threadIdx.x;
    sdata[tid] = value;
    __syncthreads();
    
    for (int s = 16; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    return sdata[0];
}

__device__ __forceinline__ int custom_comparator(float a, float b) {
    return a > b;
}

extern "C" __global__ void kernel_entry(
    const float* input,
    float* output,
    long long N,
    long long stride
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        output[idx] = input[idx];
    }
    output[N] = 1.0f; // Out-of-bounds write here
}
