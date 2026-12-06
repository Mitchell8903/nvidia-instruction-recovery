// task: Protein-protein interaction network analysis (int, graph centrality)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   nodes: number of nodes in the graph, edges: pointer to edge list, weights: pointer to edge weights, centrality: pointer to output centrality array
// bounds: nodes > 0, edges points to a valid edge list with at least (nodes-1) edges, weights points to a valid weight list with at least (nodes-1) elements, centrality points to a valid output array of size nodes
// launch: gridDim.x * blockDim.x >= nodes

__device__ void updateCentrality(int node, int* edges, float* weights, float* centrality, int numNodes) {
    float newCentrality = 0.0f;
    for (int i = 0; i < numNodes; ++i) {
        if (edges[i * 2] == node || edges[i * 2 + 1] == node) {
            int neighbor = edges[i * 2] == node ? edges[i * 2 + 1] : edges[i * 2];
            newCentrality += centrality[neighbor] * weights[i];
        }
    }
    // Remove the __syncthreads();
    // Remove the if (threadIdx.x == 0) guard
    centrality[node] = newCentrality; // Non-atomic write instead of atomicAdd
}

extern "C" __global__ void kernel_entry(int nodes, int* edges, float* weights, float* centrality) {
    for (int node = blockIdx.x * blockDim.x + threadIdx.x; node < nodes; node += blockDim.x * gridDim.x) {
        updateCentrality(node, edges, weights, centrality, nodes);
    }
}
