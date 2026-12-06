// task: Simulate agent resource collection from a shared pool (atomic int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pool_size - size of the resource pool [0, INT_MAX]
// bounds: pool_size > 0
// launch: gridDim.x * blockDim.x <= pool_size

extern "C" __global__ void kernel_entry(int* pool, int agent_count) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= agent_count) return;

    const int resource_index = idx % gridDim.x; // Assuming agents are round-robin
    __shared__ int local_resource[1];
    local_resource[0] = 0;
    __syncthreads();

    if (resource_index == threadIdx.x) {
        pool[idx] = 1;  // Replaced atomicAdd with plain non-atomic write
        local_resource[0]++;
    }
    __syncthreads();

    pool[idx] += local_resource[0];
}
