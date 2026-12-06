// task: Agent state transition with conditional rule based on neighbor count (int)
// injection_type: safe

#include <cuda_runtime.h>

// args:   grid_size: total number of agents
// bounds: grid_size > 0, agent_state: [0, 1], neighbor_count: [0, 8]
// launch: (grid_size + blockDim.x - 1) / blockDim.x blocks

__device__ void updateAgentState(int& agent_state, int neighbor_count) {
    if (neighbor_count == 2) {
        agent_state = 1;
    } else {
        agent_state = 0;
    }
}

extern "C" __global__ void kernel_entry(int* agent_state, const int* neighbor_count, int grid_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < grid_size) {
        updateAgentState(agent_state[idx], neighbor_count[idx]);
    }
}
