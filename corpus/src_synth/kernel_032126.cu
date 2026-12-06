// task: Bellman-Ford relaxation step (double, edge list, out-of-place).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   dists - input distances, distsOut - output distances, edges - edge list, numEdges - number of edges
// bounds: grid size must be at least ceil(numEdges / blockDim.x)
// launch: 1D block with blockDim.x threads, 1D grid with gridDim.x blocks

extern "C" __global__ void kernel_entry(double* dists, double* distsOut, const int2* edges, int numEdges) {
    int edgeIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (edgeIndex < numEdges) {
        int u = edges[edgeIndex].x;
        int v = edges[edgeIndex].y;
        double weight = dists[v]; // Removed __syncthreads() here
        if (dists[u] > dists[v] + weight) {
            distsOut[u] = dists[v] + weight;
        } else {
            distsOut[u] = dists[u];
        }
    }
}
