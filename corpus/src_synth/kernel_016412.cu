// task: Identify and flag agents exhibiting specific emergent behavior (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   agents       - input array of agent states
//         numAgents    - number of agents
// bounds: agents is a valid pointer to at least numAgents floats
// launch: (numBlocks, blockSize) with numBlocks * blockSize >= numAgents

__device__ void processAgent(float* agents, int idx) {
    // Example emergent behavior: if an agent's state exceeds 10.0, set it to -1.0
    if (agents[idx] > 10.0f) {
        agents[idx] = -1.0f;
    }
}

extern "C" __global__ void kernel_entry(float* agents, int numAgents) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Grid-stride loop
    for (int i = idx; i < numAgents; i += blockDim.x * gridDim.x) {
        if (i <= numAgents) {  // Vulnerable: out-of-bounds write
            processAgent(agents, i);
        }
    }
}
