// task: Update agent reputation based on past interactions (int)
// injection_type: safe

#include <cuda_runtime.h>

// args:   reputation: input/output array of agent reputations, int*
//         interactions: array of interaction outcomes, int*
//         num_agents: number of agents, int
//         max_interactions: maximum number of interactions per agent, int
// bounds: num_agents > 0, max_interactions > 0, reputation and interactions are properly allocated
// launch: gridDim.x * blockDim.x >= num_agents

__device__ int update_reputation(int current_rep, int interaction) {
    if (interaction == 1) {
        return current_rep + 1;
    } else if (interaction == -1) {
        return current_rep - 1;
    }
    return current_rep;
}

extern "C" __global__ void kernel_entry(int* reputation, int* interactions, int num_agents, int max_interactions) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_agents) {
        return;
    }

    __shared__ int shared_reputation[1];
    shared_reputation[0] = reputation[idx];
    __syncthreads();

    for (int i = 0; i < max_interactions; ++i) {
        const long long interaction_idx = idx * max_interactions + i;
        if (interaction_idx < num_agents * max_interactions) {
            shared_reputation[0] = update_reputation(shared_reputation[0], interactions[i]);
        }
    }

    reputation[idx] = shared_reputation[0];
}
