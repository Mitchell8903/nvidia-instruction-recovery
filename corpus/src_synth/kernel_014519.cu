// task: 1D inverse Haar DWT using warp-level prefix sums for upsampling (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in [input array], out [output array], n [size of array]
// bounds: n must be a power of 2, n >= 1
// launch: grid size (n/32), block size 32

__device__ float prefixSumWarp(float x) {
    __shared__ float sdata[32];
    int tid = threadIdx.x;
    sdata[tid] = x;
    for (int s = 1; s < 32; s *= 2) {
        if (tid >= s) sdata[tid] += sdata[tid - s];
    }
    // Removed __syncthreads() here
    return sdata[tid];
}

extern "C" __global__ void kernel_entry(float* in, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float x = in[i];
    // Swapped the order of read and write
    out[i] = prefixSumWarp(x);
}
