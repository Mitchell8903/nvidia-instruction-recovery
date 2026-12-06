// task: Kruskal's MST parallel edge processing for component merging (int components)
// injection_type: safe

#include <cuda_runtime.h>

// args:   edges: array of edge weights, nodes: number of nodes, components: initial component IDs for each node
// bounds: nodes > 0, components array initialized with values in [0, nodes-1]
// launch: grid stride loop over unique edge pairs

extern "C" __global__ void kernel_entry(int* edges, int nodes, int* components) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nodes * nodes) {
        int i = idx / nodes;
        int j = idx % nodes;
        if (i != j && edges[idx] > 0) {
            // Find component IDs for both nodes
            int comp_i = components[i];
            int comp_j = components[j];
            if (comp_i != comp_j) {
                // Merge components
                atomicMin(&components[comp_j], comp_i);
            }
        }
    }
}
