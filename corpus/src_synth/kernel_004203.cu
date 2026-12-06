// task: Graph Partitioning: initial random assignment of int partitions
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data - input array of integers to be partitioned
// bounds: none
// launch: grid-stride loop, each thread assigns a unique integer from 0 to N-1
extern "C" __global__ void kernel_entry(int* data, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        // Remove the sync thread to introduce WAR race
        // __syncthreads();
        data[idx] = static_cast<int>(idx);
    }
}
