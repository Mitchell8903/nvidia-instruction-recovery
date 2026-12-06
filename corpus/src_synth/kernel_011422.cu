// task: Fused min/max reduction of 1D float array
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ __forceinline__ float minf(float a, float b) {
    return (a < b) ? a : b;
}

__device__ __forceinline__ float maxf(float a, float b) {
    return (a > b) ? a : b;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int n) {
    extern __shared__ float sdata[];

    const int tid = threadIdx.x;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < n) {
        sdata[tid] = input[i];
    } else {
        sdata[tid] = 0.0f; // Initialize with a neutral element for min/max reduction
    }
    __syncthreads();

    // Perform grid-stride reduction
    int stride = blockDim.x;
    while (stride > 1) {
        if (tid < stride / 2) {
            sdata[tid] = minf(sdata[tid], sdata[tid + stride / 2]);
            sdata[tid] = maxf(sdata[tid], sdata[tid + stride / 2]);
        }
        stride >>= 1;
    }

    // Write result for this block to global memory
    if (tid == 0) {
        output[blockIdx.x] = sdata[0];
    }
}
