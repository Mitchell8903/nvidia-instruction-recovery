// task: Graph querying: closeness centrality rank for all nodes (int rank)
// injection_type: safe

#include <cuda_runtime.h>

// args:   graph_data: pointer to adjacency list data, node_count: total number of nodes, out_rank: output array for ranks
// bounds: graph_data points to a valid adjacency list with no self-edges and multiple edges are allowed. node_count is positive.
// launch: grid stride loop, block size must be 1 or 32

extern "C" __global__ void kernel_entry(const int* graph_data, const int node_count, int* out_rank) {
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= node_count) return;

    long long degree_sum = 0;
    for (int i = graph_data[gid]; i < graph_data[gid + 1]; ++i) {
        degree_sum += 1; // Assume no self-edges and count each edge once
    }

    out_rank[gid] = static_cast<int>(degree_sum);
}
