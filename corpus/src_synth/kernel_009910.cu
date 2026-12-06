// task: Perform a batched prefix sum on `float` arrays using `coop_group::multi_grid` (float, `coop_group::multi_grid`)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    __shared__ float shared[128];
    
    long long tid = threadIdx.x;
    long long idx = blockIdx.x * blockDim.x + tid;
    
    if (idx < size) {
        shared[tid] = input[idx];
    } else {
        shared[tid] = 0.0f;
    }
    
    for (int s = 1; s < blockDim.x; s *= 2) {
        __syncthreads();
        if (tid >= s && tid - s < size) {
            // WAW race introduced: atomicAdd should be a non-atomic write
            shared[tid] = shared[tid] + shared[tid - s];
        }
    }
    
    __syncthreads();
    
    if (idx < size) {
        output[idx] = shared[tid];
    }
}
