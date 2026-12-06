// task: Warp-level prefix sum inclusive (scan) for trace segments, single precision
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data_in: input array of floats, length N
// bounds: N is a multiple of 32 (warpsize)
// launch: gridDim.x * blockDim.x == N / warpSize

__device__ float warpPrefixSum(float x) {
    __shared__ float sdata[32];
    int tid = threadIdx.x;
    sdata[tid] = x;
    __syncthreads();
    
    for (int s = 1; s < 32; s *= 2) {
        if (tid >= s)
            sdata[tid] += sdata[tid - s];
        __syncthreads();
    }
    
    return sdata[tid];
}

extern "C" __global__ void kernel_entry(float* data_in, float* data_out, int N) {
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (gid >= N)
        return;
    
    float value = data_in[gid];
    float result = warpPrefixSum(value);
    
    // Remove the if (tid == 0) guard to introduce a WAW race
    data_out[gid] = result;  // Non-atomic write
}
