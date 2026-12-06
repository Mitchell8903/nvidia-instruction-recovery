// task: Parallel SSSP using a sparse matrix approach (float distances)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src_index: starting vertex index (int)
// bounds: n_vertices: number of vertices (int), adj_matrix: adjacency matrix (float*), dists: distance array (float*)
// launch: grid_size = ceil(n_vertices / blockDim.x)
extern "C" __global__ void kernel_entry(int src_index, int n_vertices, float* adj_matrix, float* dists) {
    __shared__ float shared_dists[256];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= n_vertices) return;

    // Initialize distance for the starting vertex
    if (gid == src_index) {
        shared_dists[tid] = 0.0f;
    } else {
        shared_dists[tid] = __int_as_float(0x7F800000); // Infinity
    }

    __syncthreads();

    for (int i = 0; i < n_vertices; ++i) {
        float distance_to_vertex = shared_dists[tid];
        int row_offset = gid * n_vertices;

        if (adj_matrix[row_offset + tid] != -1.0f) { // Adjacent vertex found
            float new_distance = distance_to_vertex + adj_matrix[row_offset + tid];
            shared_dists[tid] = new_distance; // Removed atomic operation for WAW race
        }

        __syncthreads();
    }

    dists[gid] = shared_dists[tid];
}
