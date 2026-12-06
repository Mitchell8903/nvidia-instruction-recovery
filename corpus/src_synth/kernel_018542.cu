// task: Warp-level max reduction (half)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to the input array, n: number of elements
// bounds: n > 0, n is a power of two
// launch: 1 block per warp, warp size threads

__device__ float reduce_warp(float x) {
    __shared__ float sdata[32];
    int tid = threadIdx.x;
    sdata[tid] = x;
    
    for (int s = 16; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = max(sdata[tid], sdata[tid + s]);
        }
    }
    __syncthreads();
    return sdata[0];
}

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        output[tid] = reduce_warp(input[idx]);
    }
}
