// task: Bellman-Ford with early termination if no distance changes (float distances)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   graph_edges: Array of edges represented as pairs of indices and weights
//         num_nodes: Number of nodes in the graph
//         num_edges: Number of edges in the graph
//         distances: Output array to store the shortest distances from node 0
// bounds: num_nodes > 0, num_edges >= 0
// launch: min_blocks = ceil(num_nodes / 256), max_threads_per_block = 256

extern "C" __global__ void kernel_entry(const float* graph_edges, int num_nodes, int num_edges, float* distances) {
    const int node_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (node_id >= num_nodes) return;

    // Initialize distances for the first iteration
    __shared__ float shared_distances[256];
    shared_distances[threadIdx.x] = (node_id == 0) ? 0.0f : __FLT_MAX__;
    __syncthreads();

    int iteration = 0;
    bool changed = true;

    while (changed && iteration < num_nodes - 1) {
        changed = false;

        for (int edge_idx = blockIdx.x; edge_idx < num_edges; edge_idx += gridDim.x * blockDim.x) {
            const float* edge = graph_edges + edge_idx * 3;
            const int src = static_cast<int>(edge[0]);
            const int dst = static_cast<int>(edge[1]);
            const float weight = edge[2];

            if (src == node_id) {
                float new_dist = shared_distances[src] + weight;
                if (new_dist < shared_distances[dst]) {
                    // WAW race introduced here: plain non-atomic write instead of atomicCAS
                    shared_distances[dst] = new_dist;
                    changed = true;
                }
            }
        }

        __syncthreads();

        // Write back to global memory
        distances[node_id] = shared_distances[threadIdx.x];
        __syncthreads();
    }
}
