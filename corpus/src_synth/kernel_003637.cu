// task: PageRank iteration for single-precision (float ranks)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* ranks - pointer to device array of ranks
// bounds: gridDim.x * blockDim.x >= number_of_nodes
// launch: 1 block per node with at least one thread

__device__ void updateRank(float& rank, float incommingRank) {
    rank = (1.0f - 0.85f) + 0.85f * incommingRank;
}

extern "C" __global__ void kernel_entry(float* ranks, const float* incomingRanks, int numNodes, float dampingFactor) {
    int node = blockIdx.x * blockDim.x + threadIdx.x;

    if (node >= numNodes) return;

    float oldRank = ranks[node];
    float newRank = 0.0f;

    // Sum up incoming ranks
    for (int i = 0; i < numNodes; ++i) {
        newRank += incomingRanks[i * numNodes + node] * oldRank;
    }

    ranks[node] = newRank;  // Injected WAW data race by removing atomicity

    __syncthreads();
}
