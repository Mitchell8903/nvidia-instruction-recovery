// task: Calculate mean of 16x16 float grid using a single block-wide reduction for aHash
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float reduce16(float values[16]) {
    __shared__ float shared_values[16];
    int tid = threadIdx.x;
    
    // Load data into shared memory
    shared_values[tid] = values[tid];
    // Removed the syncthreads here
    
    // Perform reduction in shared memory
    for (int s = 8; s > 0; s >>= 1) {
        if (tid < s) {
            shared_values[tid] += shared_values[tid + s];
        }
        __syncthreads();
    }
    
    return shared_values[0];
}

extern "C" __global__ void kernel_entry(float *input, float *output, int width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width) {
        output[idx] = reduce16(&input[idx * 16]);
    }
}
