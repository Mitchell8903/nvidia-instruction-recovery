// task: Boruvka's MST with `atomicCAS` for robust component merging (int components)
// injection_type: safe

#include <cuda_runtime.h>

// args:   graph_edges: array of edges represented as pairs of indices and weights
//         n_vertices: number of vertices in the graph
//         n_edges: number of edges in the graph
//         components: array to store component indices for each vertex
// bounds: n_vertices > 0, n_edges > 0, components initialized with unique values
// launch: grid-stride loop over edges

__device__ int find(int i, int* components) {
    while (components[i] != i) {
        components[i] = components[components[i]]; // Path compression
        i = components[i];
    }
    return i;
}

extern "C" __global__ void kernel_entry(int* graph_edges, int n_vertices, int n_edges, int* components) {
    long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id >= n_edges) return;

    int u = graph_edges[2 * global_id];
    int v = graph_edges[2 * global_id + 1];
    int w = graph_edges[2 * global_id + 2];

    int comp_u = find(u, components);
    int comp_v = find(v, components);

    if (comp_u != comp_v) {
        int new_comp = atomicCAS(&components[max(comp_u, comp_v)], min(comp_u, comp_v), min(comp_u, comp_v));
        if (new_comp == min(comp_u, comp_v)) {
            // Merging successful
            atomicMin(&components[u], min(comp_u, comp_v));
            atomicMin(&components[v], min(comp_u, comp_v));
        }
    }
}
