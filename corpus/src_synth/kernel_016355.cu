// task: Record agent state history for debugging (int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   agents: pointer to array of agent states, int* recorded_states: pointer to output array for recorded states, int num_agents: number of agents, int max_history: maximum history length per agent
// bounds: num_agents > 0, max_history > 0
// launch: grid-stride loop with each thread recording the state of a single agent

extern "C" __global__ void kernel_entry(const int* agents, int* recorded_states, int num_agents, int max_history) {
    const long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (global_id >= static_cast<long long>(num_agents)) {
        return;
    }
    
    const int agent_state = agents[global_id];
    
    for (int i = 0; i < max_history; ++i) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Barrier divergence
        recorded_states[(global_id * max_history) + i] = agent_state;
    }
}
