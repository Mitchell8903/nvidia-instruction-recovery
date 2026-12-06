// task: MST Kruskal's algorithm union-find find operation (int parent_id)
// injection_type: safe

#include <cuda_runtime.h>

// args:   edge_count - number of edges in the graph
// bounds: edge_count > 0, edge_count <= 2^31-1
// launch: grid-stride loop, one thread per edge

__device__ int find(int* parent, int i) {
    while (parent[i] != i) {
        parent[i] = parent[parent[i]]; // Path compression
        i = parent[i];
    }
    return i;
}

extern "C" __global__ void kernel_entry(
    int* edge_count,
    int* edges_from,
    int* edges_to,
    int* parents
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid >= *edge_count) {
        return;
    }

    int from = edges_from[tid];
    int to = edges_to[tid];

    int rootFrom = find(parents, from);
    int rootTo = find(parents, to);

    if (rootFrom != rootTo) {
        parents[rootFrom] = rootTo; // Union
    }
}
