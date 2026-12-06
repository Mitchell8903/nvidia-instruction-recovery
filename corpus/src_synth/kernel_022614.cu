// task: Ant path construction for a graph with weighted nodes (double).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   n: number of nodes in the graph (int)
//         edges: pointer to array of edge weights (double*), indexed by [from_node * n + to_node]
//         costs: pointer to array of node costs (double*), indexed by node index
// bounds: n > 0, edges is a valid pointer to at least n*n elements, costs is a valid pointer to at least n elements
// launch: 1 block with n threads

extern "C" __global__ void kernel_entry(int n, double* edges, double* costs) {
    const int node = blockIdx.x;
    if (node >= n) return;

    double min_cost = costs[node];
    for (int to_node = 0; to_node < n; ++to_node) {
        const int edge_index = node * n + to_node;
        if (to_node != node && edges[edge_index] > 0.0) {
            const double new_cost = min_cost + edges[edge_index];
            costs[to_node] = new_cost; // Removed __syncthreads()
            if (new_cost < costs[to_node]) {
                costs[to_node] = new_cost;
            }
        }
    }
}
