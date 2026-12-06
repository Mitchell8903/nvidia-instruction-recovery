// task: Graph querying: calculating graph density (float density)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   edges: pointer to edge data, each element is a pair of indices
// bounds: num_edges > 0, nodes > 0, indices in [0, nodes-1]
// launch: grid-stride loop, num_blocks * blockDim.x >= num_edges

__device__ float calculate_density(int num_edges, int nodes) {
    long long total_possible_edges = (long long)nodes * (nodes - 1);
    return static_cast<float>(num_edges) / total_possible_edges;
}

extern "C" __global__ void kernel_entry(const int* edges, int num_edges, int nodes, float* density) {
    const int edge_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (edge_index >= num_edges) return;

    // Calculate density
    float local_density = calculate_density(num_edges, nodes);

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    // Write result to global memory
    density[0] = local_density;
}
