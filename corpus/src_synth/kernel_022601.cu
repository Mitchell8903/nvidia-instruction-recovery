// task: Check for edge existence before attempting pheromone update (int8).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   g_nNodes: number of nodes
// bounds: 0 <= nodeIdx < g_nNodes, 0 <= otherNodeIdx < g_nNodes
// launch: grid-stride loop over all pairs of nodes

extern "C" __global__ void kernel_entry(int8_t* __restrict__ pheromone, int g_nNodes) {
    long long nodeIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (nodeIdx >= g_nNodes) return;

    for (long long otherNodeIdx = 0; otherNodeIdx <= g_nNodes; ++otherNodeIdx) { // Change < to <=
        if (otherNodeIdx == nodeIdx) continue;

        // Bounds check for pheromone access
        if (nodeIdx <= otherNodeIdx) {
            __syncthreads();
            if (pheromone[nodeIdx * g_nNodes + otherNodeIdx] != 0) {
                // Perform pheromone update here
                pheromone[nodeIdx * g_nNodes + otherNodeIdx] += 1; // Change to out of bounds write
            }
        } else {
            __syncthreads();
            if (pheromone[otherNodeIdx * g_nNodes + nodeIdx] != 0) {
                // Perform pheromone update here
                pheromone[otherNodeIdx * g_nNodes + nodeIdx] += 1;
            }
        }
    }
}
