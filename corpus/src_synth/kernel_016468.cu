// task: Compute total resources held by agents of a specific type (atomic float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float atomicAddFloat(float* address, float val) {
    return atomicAdd(address, val);
}

extern "C" __global__ void kernel_entry(int* agent_types, float* resources, int num_agents, int target_type, float* total_resources) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_agents && agent_types[tid] == target_type) {
        atomicAddFloat(total_resources, resources[tid]);
    }
}
