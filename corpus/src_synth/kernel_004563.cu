// task: Sort `int` array with a hybrid sort: Quick sort for large, Bitonic for small partitions
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* data, int size) {
    __shared__ int shared_data[256];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < size) {
        shared_data[tid] = data[idx];
    }

    // Bitonic sort
    for (int s = 1; s < blockDim.x; s *= 2) {
        __syncthreads();
        int comparison_index = idx ^ s;
        if (comparison_index < size && tid < s) {
            if ((idx & s) == 0 && shared_data[tid] > shared_data[comparison_index]) {
                int temp = shared_data[tid];
                shared_data[tid] = shared_data[comparison_index];
                shared_data[comparison_index] = temp;
            }
        }
    }

    // Removed __syncthreads() here to introduce WAR data race
    // Write back to global memory
    if (idx < size) {
        data[idx] = shared_data[tid];
    }
}
