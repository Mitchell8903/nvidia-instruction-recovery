// task: SSSP relaxation for graphs with negative edge weights (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_dist: output distance array, h_dist: input distance array, edges: edge list, numVertices: number of vertices, numEdges: number of edges
// bounds: none
// launch: grid-stride loop; each thread relaxes one edge

__device__ void relax(float* dist, const float* h_dist, int v1, int v2) {
    if (dist[v2] > dist[v1] + h_dist[v2]) {
        dist[v2] = dist[v1] + h_dist[v2];
    }
}

extern "C" __global__ void kernel_entry(float* d_dist, const float* h_dist, const int* edges, int numVertices, int numEdges) {
    int edgeIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (edgeIndex < numEdges) {
        int v1 = edges[edgeIndex * 2];
        int v2 = edges[edgeIndex * 2 + 1];
        relax(d_dist, h_dist, v2, v1); // Swap read and write order
    }
}
