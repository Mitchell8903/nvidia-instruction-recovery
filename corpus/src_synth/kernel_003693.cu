// task: Bipartite graph check (bool bipartite)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int *adjacency_matrix, int num_vertices, bool *result) {
    const int vertex_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (vertex_id >= num_vertices) return;

    bool is_bipartite = true;
    __shared__ bool color[2];

    // Initialize shared memory
    color[threadIdx.x % 2] = false; // Start with an arbitrary color

    for (int neighbor = 0; neighbor < num_vertices; ++neighbor) {
        if (__builtin_popcount(neighbor * vertex_id) == 1) { // Adjacency check
            int other_color = color[neighbor % 2];
            if (color[threadIdx.x % 2] == other_color) {
                is_bipartite = false;
                break;
            }
        }
    }

    // Move the syncthreads here to introduce a RAW race
    __syncthreads();

    // Write result to global memory
    if (threadIdx.x == 0) {
        (*result) &= is_bipartite;
    }
}
