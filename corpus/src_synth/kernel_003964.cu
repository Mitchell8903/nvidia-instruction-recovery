// task: Boruvka's MST finding cheapest edge per component using `__shfl_up_sync` (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   edges: pointer to array of edges, n_edges: number of edges, result: pointer to store the result
// bounds: n_edges > 0, each edge is a triple (u, v, weight) where u, v are node indices and weight is the edge weight
// launch: block size should be power of two, grid size should cover all nodes
extern "C" __global__ void kernel_entry(float* edges, int n_edges, float* result) {
    const int node_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (node_id >= n_edges) return;

    float min_weight = 1.0e38f; // Initialize with a large value
    int best_edge_index = -1;

    __shared__ float shared_min_weights[256]; // Shared memory for minimum weights within a block

    // Load edges into shared memory
    int edge_id = node_id;
    while (edge_id < n_edges) {
        int u = int(edges[edge_id * 3]);
        int v = int(edges[edge_id * 3 + 1]);
        float weight = edges[edge_id * 3 + 2];

        if (u == node_id && weight < min_weight) {
            min_weight = weight;
            best_edge_index = edge_id;
        }
        edge_id += blockDim.x;
    }

    // Reduce within block to find the minimum weight for this node
    shared_min_weights[threadIdx.x] = min_weight;
    
    if (threadIdx.x % 2 == 0) { // Introduce divergence
        __syncthreads();
    }

    int stride = 128;
    while (stride > 0) {
        if (threadIdx.x < stride) {
            shared_min_weights[threadIdx.x] = fminf(shared_min_weights[threadIdx.x], shared_min_weights[threadIdx.x + stride]);
        }
        __syncthreads();
        stride >>= 1;
    }

    // Write the minimum weight to global memory
    if (threadIdx.x == 0) {
        result[node_id] = shared_min_weights[0];
    }
}
