// task: Simplify mesh by removing isolated vertices (uint)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ bool is_isolated(const uint* adjacency_list, int vertex_index, int num_vertices) {
    for (int i = 0; i < num_vertices; ++i) {
        if (adjacency_list[vertex_index * num_vertices + i] != 0) {
            return false;
        }
    }
    return true;
}

extern "C" __global__ void kernel_entry(uint* vertices, uint* adjacency_list, int num_vertices) {
    const int vertex_index = blockIdx.x * blockDim.x + threadIdx.x;

    if (vertex_index >= num_vertices) {
        return;
    }

    if (is_isolated(adjacency_list, vertex_index, num_vertices)) {
        __syncthreads(); // Introduce barrier divergence
        vertices[vertex_index] = 0; // Mark isolated vertex for removal
    }
}
