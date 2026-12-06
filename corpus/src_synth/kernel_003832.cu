// task: BFS for finding k-cores of a graph (int k_core_ids)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   g_nodes: Number of nodes in the graph
//         g_edges: Edge list representing the graph (device pointer)
//         g_neighs: Neighbor lists for each node (device pointer)
//         k_core_ids: Output array to store k-core IDs (device pointer)
// bounds: g_nodes is a positive integer
// launch: at least ceil(g_nodes / blockDim.x) blocks, 1D grid
extern "C" __global__ void kernel_entry(int g_nodes, int* g_edges, int** g_neighs, int* k_core_ids) {
    int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= g_nodes) return;

    bool in_k_core = true;
    while (in_k_core) {
        in_k_core = false;
        __shared__ int neigh_count[1];
        neigh_count[0] = 0;
        __syncthreads();

        int* neighs = g_neighs[node];
        int degree = *neighs++;
        if (degree == -1) return; // Invalid node

        for (int i = 0; i < degree; ++i) {
            int neighbor = neighs[i];
//            __atomic_fetch_add(&k_core_ids[neighbor], -1, __ATOMIC_SEQ_CST);
            k_core_ids[neighbor] -= 1; // WAW race vulnerability
            if (k_core_ids[neighbor] >= 0) in_k_core = true;
        }
        __syncthreads();

        if (in_k_core && degree > k_core_ids[node]) {
            k_core_ids[node]--;
            neigh_count[0]++;
        }
        __syncthreads();

        if (neigh_count[0] > 0) {
            int* new_neighs = g_edges + *g_edges;
            for (int i = 0; i < degree; ++i) {
                int neighbor = neighs[i];
                if (k_core_ids[neighbor] >= 0) {
                    *new_neighs++ = neighbor;
                }
            }
            *g_edges += neigh_count[0];
            *neighs = -1; // Mark node as processed
        }
    }
}
