// task: Identify bottlenecks in logistics network (float, max flow min cut partitioning).
// injection_type: oob_write

#include <cuda_runtime.h>
extern "C" __global__ void kernel_entry(
    const float* graph,
    int num_nodes,
    int* labels,
    int* parent_edges,
    bool* visited
) {
    int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= num_nodes) return;

    // Initialize labels and visited arrays
    labels[node] = node;
    parent_edges[node] = -1;
    visited[node] = false;

    __syncthreads();

    for (int iter = 0; iter < num_nodes; ++iter) {
        if (visited[node]) continue;

        float min_cut_value = 1e9;
        int min_cut_edge = -1;

        // Find the minimum cut edge
        for (int neighbor = 0; neighbor <= num_nodes; ++neighbor) { // Out-of-bounds write here
            long long idx = static_cast<long long>(node) * num_nodes + neighbor;
            if (graph[idx] > 0 && graph[idx] < min_cut_value) {
                min_cut_value = graph[idx];
                min_cut_edge = neighbor;
            }
        }

        // Update labels and parent edges
        if (min_cut_edge != -1) {
            labels[node] = labels[min_cut_edge];
            parent_edges[node] = min_cut_edge;
        }

        // Mark the node as visited
        visited[node] = true;

        __syncthreads();
    }
}
