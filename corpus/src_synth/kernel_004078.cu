// task: Betweenness Centrality for int node IDs and float dependencies
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_nodeIDs: input array of node IDs, d_dependencies: input array of float dependencies, d_betweenness: output array of betweenness values
// bounds: n_nodes is the number of nodes, each node has a unique ID from 0 to n_nodes-1, dependencies are non-negative floats
// launch: at least one block with enough threads to cover all nodes

extern "C" __global__ void kernel_entry(int* d_nodeIDs, float* d_dependencies, float* d_betweenness, int n_nodes) {
    const int nodeID = blockIdx.x * blockDim.x + threadIdx.x;
    if (nodeID >= n_nodes) return;

    // Initialize betweenness for the current node
    d_betweenness[nodeID] = 0.0f;

    // Loop through all nodes to calculate dependencies
    for (int i = 0; i <= n_nodes; ++i) { // Change this line from '<' to '<='
        if (d_nodeIDs[i] == nodeID) continue;
        float dependency = d_dependencies[i];
        if (dependency > 0.0f) {
            d_betweenness[nodeID] += dependency;
        }
    }

    // Ensure all writes are visible before exiting
    __syncthreads();
}
