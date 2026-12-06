// task: Calculate global `float` mean sea surface salinity.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float calculate_mean(float* data, int size) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i <= size; i += blockDim.x) { // Injected out-of-bounds read here
        sum += data[i];
    }
    __syncthreads();
    
    if (blockDim.x > 1) {
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                sum += __shfl_down_sync(0xFFFFFFFF, sum, s);
            }
            __syncthreads();
        }
    }

    return sum;
}

extern "C" __global__ void kernel_entry(float* data, float* mean, int size) {
    *mean = calculate_mean(data, size) / size;
}
