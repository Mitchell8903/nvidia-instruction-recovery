// task: Rebuild uniform grid for agent positions with warp-level processing (int)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   agents: pointer to array of agent positions [int]
// bounds: agents array has at least 1024 elements
// launch: gridDim.x * blockDim.x should be equal to or greater than the number of agents

extern "C" __global__ void kernel_entry(int* agents) {
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check for agent access
    if (gid >= 1024) {
        return;
    }

    // Warp-level processing
    __shared__ int shared_agents[32];
    if (tid < 32) {
        shared_agents[tid] = agents[gid];  // Out-of-bounds read here, gid could be 1024-31=993
    }
    __syncthreads();

    // Rebuild uniform grid logic here
    // For example, sorting or distributing agents based on some criteria

    // Example: Sorting agent positions
    for (int i = tid; i < 31; i += warpSize) {
        if (shared_agents[i] > shared_agents[i + 1]) {
            int temp = shared_agents[i];
            shared_agents[i] = shared_agents[i + 1];
            shared_agents[i + 1] = temp;
        }
    }
    __syncthreads();

    // Write back to global memory
    if (tid < 32) {
        agents[gid] = shared_agents[tid];
    }
}
