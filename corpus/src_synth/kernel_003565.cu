// task: BFS with L2 cache hints for graph adjacency list
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_inDegree - input degrees of nodes, size nNodes
//         d_adjList  - input adjacency list, size sum(d_inDegree)
//         d_outDist  - output distances to nodes, size nNodes
// bounds: nNodes > 0, all degrees are non-negative, no self-edges
// launch: at least one block per node, threads >= 32 (for L2 cache)

extern "C" __global__ void kernel_entry(const int* d_inDegree, const int* d_adjList, float* d_outDist) {
    const int nNodes = gridDim.x * blockDim.x;
    const int node = blockIdx.x * blockDim.x + threadIdx.x;

    if (node >= nNodes) return;

    __shared__ int s_adjList[32];
    __syncthreads();

    int adjStart = 0, adjEnd = 0;
    if (threadIdx.x < d_inDegree[node]) {
        adjStart = __shfl_sync(0xFFFFFFFF, d_adjList[node * blockDim.x + threadIdx.x], 0);
        adjEnd = adjStart + d_inDegree[node];
    }
    __syncthreads();

    float dist = node == 0 ? 0.0f : __FLT_MAX__;
    for (int i = adjStart; i < adjEnd; ++i) {
        if (d_adjList[i] >= nNodes) continue;
        d_outDist[d_adjList[i]] = fmin(d_outDist[d_adjList[i]], dist + 1.0f); // Injected WAW race
    }

    d_outDist[node] = dist;
}
