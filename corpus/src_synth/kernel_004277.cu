// task: Graph modification: update int8 edge attributes in place
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   edges: input/output array of edge attributes (int8_t)
// bounds: 0 <= edge_id < num_edges, each edge attribute is a single int8_t value
// launch: num_edges per thread

__device__ void update_edge(int8_t* edges, long long edge_id) {
    // Ensure the edge_id is within bounds
    if (edge_id >= 0 && edge_id < gridDim.x * blockDim.x) {
        // Update the edge attribute in place
        edges[edge_id] += 1;
    }
}

extern "C" __global__ void kernel_entry(int8_t* edges, long long num_edges) {
    long long edge_id = blockIdx.x * blockDim.x + threadIdx.x;

    if (threadIdx.x < gridDim.x) { // Introduce barrier divergence
        __syncthreads();
    }

    // Call the update function for each thread's assigned edge
    update_edge(edges, edge_id);
}
