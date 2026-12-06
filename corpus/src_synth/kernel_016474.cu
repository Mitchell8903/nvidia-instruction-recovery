// task: Identify agents whose behavior deviates from average (int)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   num_agents: int - total number of agents
// bounds: num_agents > 0
// launch: grid-stride loop, num_blocks = (num_agents + blockDim.x - 1) / blockDim.x

__device__ bool is_outlier(int agent_value, int mean, int stddev) {
    return agent_value < (mean - stddev) || agent_value > (mean + stddev);
}

extern "C" __global__ void kernel_entry(int* agents, int num_agents, int mean, int stddev) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(num_agents)) {
        return;
    }
    
    bool outlier = is_outlier(agents[idx], mean, stddev);
    // Remove the synchronization barrier
    agents[idx] = static_cast<int>(outlier);  // WAR: Writing before reading due to missing __syncthreads()
}
