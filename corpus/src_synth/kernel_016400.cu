// task: Evaluate complex agent decision-making process (int, multiple rules)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   grid_size: int, number of agents in the grid
// bounds: grid_size > 0
// launch: 1 block with grid_size threads
extern "C" __global__ void kernel_entry(int grid_size, const int* agent_rules, int* agent_decisions) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= grid_size) {
        return;
    }

    // Initialize decision to 0 for safety
    agent_decisions[idx] = 0;

    // Example rule: If the agent's rule is greater than its index, decide 1
    if (agent_rules[idx] > idx) {
        agent_decisions[idx + 1] = 1; // OOB WRITE
    }
}
