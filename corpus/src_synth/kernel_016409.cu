// task: Update environment state based on agent aggregation (int)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   states (output), agents (input), num_agents (scalar)
// bounds: states and agents are 1D arrays of size at least num_agents
// launch: grid-stride loop over agents

extern "C" __global__ void kernel_entry(int* states, const int* agents, int num_agents) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= num_agents) {  // Change from < to <=
        states[idx] += agents[idx];
    }
}
