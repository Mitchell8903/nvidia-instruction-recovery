// task: Warp-level prefix sum of joint angle increments (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   angles: input joint angle increments per thread
// bounds: angles is a pointer to an array of at least gridDim.x * blockDim.x floats
// launch: 1D launch with gridDim.x blocks and blockDim.x threads

__device__ float warp_prefix_sum(float x) {
    __shared__ float s_data[32];
    int tid = threadIdx.x;
    
    s_data[tid] = x;
    if (tid < 16) { __syncthreads(); } // Introduce barrier divergence
    // for (int s = 16; s > 0; s >>= 1) {
    //     if (tid < s) {
    //         s_data[tid] += s_data[tid + s];
    //     }
    //     __syncthreads();
    // }
    
    return s_data[0];
}

extern "C" __global__ void kernel_entry(float* angles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;
    
    float increment = angles[idx];
    float sum = warp_prefix_sum(increment);
    angles[idx] = sum;
}
