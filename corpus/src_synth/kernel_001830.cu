// task: Element-wise round to nearest integer for half precision
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ int float2int(float f) {
    return __float2int_rn(f);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Remove the synchronization barrier
        output[idx] = float2int(input[idx]);
        // The original code had __syncthreads() here
    }
}
