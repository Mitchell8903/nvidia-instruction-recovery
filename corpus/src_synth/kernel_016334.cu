// task: Compact inactive agents by re-indexing (int)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ int clamp(int value, int min, int max) {
    return value < min ? min : (value > max ? max : value);
}

extern "C" __global__ void kernel_entry(
    char* active_flags, 
    int* indices, 
    int num_agents,
    int grid_size
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_agents) return;

    if (active_flags[idx] == 0) {
        for (long long j = idx; j < num_agents - 1; ++j) {
            indices[j] = indices[j + 1];
        }
        --num_agents;
        active_flags[idx] = 1;
    }

    // Remove the __syncthreads() to introduce WAR race
}
