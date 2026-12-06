// task: Graph partitioning: recursive bisection (int partitions)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_data: pointer to array of int values to be partitioned
// bounds: input_data size is divisible by 2^k for some k
// launch: gridDim.x * blockDim.x == input_data size

__device__ __forceinline__ int safe_add(int a, int b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(int* input_data, int* output_data, int partition_count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    const int half_size = gridDim.x * blockDim.x / 2;
    if (idx < half_size) {
        output_data[idx] = input_data[safe_add(idx, partition_count)];
    } else {
        // Remove the sync to introduce WAR
        output_data[idx - half_size] = input_data[idx];
    }
}
