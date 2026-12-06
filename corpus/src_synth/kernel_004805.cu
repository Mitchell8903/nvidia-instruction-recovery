// task: Linear search `float` array to count occurrences
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, int size, float target, int* count) {
    __shared__ int shared_count;
    if (threadIdx.x == 0) {
        shared_count = 0;
    }
    // Removed the first __syncthreads() to introduce WAR race
    // __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    while (idx < size) {
        if (data[idx] == target) {
            atomicAdd(&shared_count, 1);
        }
        idx += gridDim.x * blockDim.x;
    }

    __syncthreads();
    atomicAdd(count, shared_count);
}
