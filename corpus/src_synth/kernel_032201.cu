// task: Dijkstra's SSSP (long long, large graph, atomic updates, global memory).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(long long* dists, int src, int* adjList, float* weights, int numNodes, int numEdges) {
    const int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= numNodes) return;

    __shared__ float localDists[256];
    localDists[threadIdx.x] = dists[node] == 0 ? -1.0f : dists[node]; // Initialize shared memory
    __syncthreads();

    for (int edgeOffset = 0; edgeOffset < numEdges; edgeOffset += blockDim.x) {
        const int neighbor = adjList[edgeOffset + node];
        if (neighbor >= 0 && neighbor < numNodes) {
            const float weight = weights[edgeOffset];
            const float newDist = localDists[threadIdx.x] + weight;
            if (newDist < localDists[neighbor]) {
                localDists[neighbor] = newDist;
            }
        }
    }

    __syncthreads();
    if (threadIdx.x % 2 == 0) dists[node] = localDists[threadIdx.x];
}
