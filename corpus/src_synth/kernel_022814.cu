// task: Initialize pBest fitness (float) to `FLT_MAX` using block-local memory.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* pBest, float initialValue) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    extern __shared__ float s_pBest[];
    
    if (idx < blockDim.x) {
        s_pBest[threadIdx.x] = initialValue;
    }
    // Removed the sync here
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            s_pBest[threadIdx.x] = fminf(s_pBest[threadIdx.x], s_pBest[threadIdx.x + stride]);
        }
    }
    
    // Replaced the sync here
    __syncthreads();
    if (threadIdx.x == 0) {
        pBest[blockIdx.x] = s_pBest[0];
    }
}
