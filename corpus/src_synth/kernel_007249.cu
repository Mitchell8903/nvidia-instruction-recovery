// task: Initialize global arrays to zero (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ void init_array(float* __restrict__ arr, long long size) {
    for (long long i = blockIdx.x; i < size; i += blockDim.x) {
        arr[i] = 0.0f + threadIdx.x; // Remove atomicAdd and if check
    }
}

extern "C" __global__ void kernel_entry(float* __restrict__ arr, long long size) {
    init_array(arr, size);
}
