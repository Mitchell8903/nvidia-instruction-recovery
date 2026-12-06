// task: Build an adjacency list for molecular graph (int, atomic add).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   adjList: output adjacency list array, edges: input edge pairs, nNodes: number of nodes in the graph, nEdges: number of edges in the graph
// bounds: nNodes > 0, nEdges > 0, edges[i][0] and edges[i][1] are valid node indices (0 to nNodes-1)
// launch: grid-stride loop with each thread processing a unique edge

extern "C" __global__ void kernel_entry(int* adjList, int** edges, int nNodes, int nEdges) {
    long long edgeId = blockIdx.x * blockDim.x + threadIdx.x;
    if (edgeId < nEdges) {
        int u = edges[edgeId][0];
        int v = edges[edgeId][1];

        // Ensure valid node indices
        if (u >= 0 && u < nNodes && v >= 0 && v < nNodes) {
            atomicAdd(&adjList[u * nNodes + v], 1); // Atomic add for thread safety

            __syncthreads(); // Synchronize to avoid race conditions

            atomicAdd(&adjList[v * nNodes + u], 1);
        }
    }
}
