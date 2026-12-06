// task: Compute average resources produced by agents in a local group (warp-level float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   int* output, float* resources, int num_agents, int agent_group_size
// bounds: num_agents is a multiple of agent_group_size
// launch: gridDim.x * blockDim.x >= num_agents

__device__ __forceinline__ float warpReduce(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(int* output, float* resources, int num_agents, int agent_group_size) {
    const int agent_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (agent_id >= num_agents) return;

    __shared__ float shared_resources[32];

    int local_idx = threadIdx.x % agent_group_size;
    shared_resources[local_idx] = resources[agent_id];
    __syncthreads();

    for (int i = agent_group_size / 2; i > 0; i /= 2) {
        if (local_idx < i) {
            shared_resources[local_idx] += shared_resources[local_idx + i];
        }
        __syncthreads();
    }

    if (local_idx == 0) {
        output[blockIdx.x * blockDim.x + threadIdx.x / agent_group_size] = shared_resources[0];
    }
}
