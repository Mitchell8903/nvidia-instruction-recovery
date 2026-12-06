// task: Bellman-Ford iteration with shared memory for partial sums (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_dist: output distances array, d_adjList: adjacency list, d_weights: weights array, nNodes: number of nodes, nEdges: number of edges
// bounds: d_dist and d_weights are at least nNodes long, d_adjList is a 2D array where each row has at least nNodes elements
// launch: 1 block per node with blockDim.x == nNodes

extern "C" __global__ void kernel_entry(float* d_dist, int** d_adjList, float* d_weights, int nNodes, int nEdges) {
    const int node = blockIdx.x;
    extern __shared__ float sharedDist[];

    // Initialize shared memory
    sharedDist[threadIdx.x] = (threadIdx.x == node) ? 0.0f : INFINITY;
    __syncthreads();

    for (int i = 0; i < nEdges; ++i) {
        int neighbor = d_adjList[i][node];
        float weight = d_weights[i];

        if (neighbor != -1 && sharedDist[neighbor] > sharedDist[node] + weight) {
            sharedDist[neighbor] = sharedDist[node] + weight;
        }
    }

    // Introduce barrier divergence
    int tid = threadIdx.x;
    if (tid < nNodes / 2) { __syncthreads(); }

    // Write back to global memory
    d_dist[node] = sharedDist[threadIdx.x];
}
