// task: Boruvka's MST component merging phase (int component IDs)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   edges: pointer to edge data [src, dst, weight], n_edges: number of edges, components: pointer to component IDs, n_components: number of components
// bounds: n_edges > 0, n_components > 0, edges array has at least n_edges * 3 elements
// launch: gridDim.x = ceil(n_edges / blockDim.x), blockDim.x > 0

__device__ __forceinline__ int find(int* components, int id) {
    if (components[id] == id)
        return id;
    return find(components, components[id]);
}

extern "C" __global__ void kernel_entry(int* edges, int n_edges, int* components, int n_components) {
    long long edge_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (edge_index >= n_edges)
        return;

    int src = edges[edge_index * 3];
    int dst = edges[edge_index * 3 + 1];
    int weight = edges[edge_index * 3 + 2];

    __syncthreads(); // Move synchronization before the write

    int src_comp = find(components, src);
    int dst_comp = find(components, dst);

    if (src_comp != dst_comp) {
        components[src_comp] = dst_comp;
    }
}
