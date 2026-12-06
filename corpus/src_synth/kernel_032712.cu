// task: Immune system response simulation (int, agent-based)
// injection_type: safe

#include <cuda_runtime.h>

// args:   int* agents - array of agent states
// bounds: agents is at least gridDim.x * blockDim.x elements long
// launch: 1D grid, 1D block

__device__ void updateAgent(int& agent) {
    if (agent > 0) {
        agent++;
    }
}

extern "C" __global__ void kernel_entry(int* agents) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        updateAgent(agents[idx]);
    }
}
