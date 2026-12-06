// task: SSSP edge relaxation for double precision weights
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   g_ptr: graph edge list pointer, d_ptr: distance array pointer, n_vertices: number of vertices, max_edges_per_vertex: maximum edges per vertex
// bounds: g_ptr and d_ptr are valid pointers, n_vertices and max_edges_per_vertex are non-negative integers
// launch: Grid stride loop with each thread processing a vertex

extern "C" __global__ void kernel_entry(const double* g_ptr, double* d_ptr, int n_vertices, int max_edges_per_vertex) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_vertices) return;

    const double* edges = g_ptr + tid * (max_edges_per_vertex + 1);
    double min_dist = edges[0];

    for (int i = 1; i <= max_edges_per_vertex; ++i) {
        long long neighbor = static_cast<long long>(edges[i]);
        if (neighbor >= n_vertices) continue;

        double new_dist = d_ptr[tid] + edges[i + max_edges_per_vertex];
        min_dist = fmin(min_dist, new_dist);
    }

    d_ptr[tid + 1] = min_dist; // Out-of-bounds write
}
