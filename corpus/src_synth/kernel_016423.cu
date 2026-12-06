// task: Propagate agent alarm signal to close neighbors (int, shared memory, specific range)
// injection_type: safe

#include <cuda_runtime.h>

// args:   alarm: int - indicates if current agent is alarmed; radius: int - radius of propagation; agents: int* - array of agents' statuses
// bounds: alarm >= 0, radius >= 0, agents is valid for at least gridDim.x * blockDim.x elements
// launch: gridDim.x * blockDim.x should match the number of agents

extern "C" __global__ void kernel_entry(int alarm, int radius, int* agents) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 0 || idx >= gridDim.x * blockDim.x) return;

    __shared__ int shared_agents[256];
    shared_agents[threadIdx.x] = agents[idx];
    __syncthreads();

    if (alarm > 0) {
        for (int i = -radius; i <= radius; ++i) {
            int neighbor_idx = idx + i;
            if (neighbor_idx >= 0 && neighbor_idx < gridDim.x * blockDim.x) {
                agents[neighbor_idx] = shared_agents[threadIdx.x];
            }
        }
    }

    __syncthreads();
}
