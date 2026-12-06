// task: Schedule `int` agent events using `float` priority, inserting into a `shared memory skip list`.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   agents: int* - Array of agent IDs to schedule
//         priorities: float* - Corresponding priority for each agent
//         num_agents: int - Number of agents
// bounds: agents and priorities have at least num_agents elements
// launch: grid-stride loop, varying grid/block sizes allowed

extern "C" __global__ void kernel_entry(int* agents, float* priorities, int num_agents) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_agents) return;

    // Shared memory for skip list
    extern __shared__ int shared_skip_list[];
    int* skip_list = shared_skip_list;
    int skip_size = blockDim.x;

    // Initialize shared memory
    skip_list[threadIdx.x] = -1; // Sentinel value

    // Insert agent into shared skip list
    for (int i = 0; i < skip_size; ++i) {
        if (priorities[idx] > priorities[skip_list[i]]) {
            int temp = skip_list[i];
            skip_list[i] = idx;
            idx = temp;
        }
    }

    // Write back to global memory
    if (threadIdx.x == 0) {
        for (int i = 0; i < skip_size; ++i) {
            agents[blockIdx.x * blockDim.x + i] = skip_list[i];
        }
    }
}
