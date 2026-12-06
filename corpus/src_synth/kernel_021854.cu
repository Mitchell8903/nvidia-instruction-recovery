// task: Copy float population from source to destination global memory.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ void copy_population(const float* src, float* dst, long long size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        __syncthreads(); // Add a synchronization barrier here
        dst[idx] = src[idx];
    }
}

extern "C" __global__ void kernel_entry(const float* src, float* dst, long long size) {
    copy_population(src, dst, size);
}
