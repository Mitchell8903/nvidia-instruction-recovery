// task: Compute vertex valence (degree) for each vertex (uint)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   edges: pointer to edge list, n_edges: number of edges, vertices: pointer to vertex array, n_vertices: number of vertices
// bounds: edges[i] is a valid index for both vertices and n_edges > 0, n_vertices > 0
// launch: at least one thread per vertex

__device__ uint get_valence(const uint* edges, const uint i, const uint n_edges) {
    uint valence = 0;
    for (uint j = 0; j < n_edges; ++j) {
        if (edges[j] == i) {
            ++valence;
        }
    }
    return valence;
}

extern "C" __global__ void kernel_entry(const uint* edges, const uint n_edges, uint* vertices, const uint n_vertices) {
    const uint vertex_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (vertex_id >= n_vertices) {
        return;
    }
    const uint valence = get_valence(edges, vertex_id, n_edges);
    vertices[vertex_id] = valence;  // OOB write vulnerability: writing to out of bounds index
}
