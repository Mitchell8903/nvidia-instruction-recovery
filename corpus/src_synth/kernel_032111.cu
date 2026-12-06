// task: Dijkstra's SSSP iteration (float, global memory graph, naive priority queue).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   dists (output distances), graph (edge weights), num_nodes (number of nodes), num_edges (number of edges)
// bounds: dists is at least num_nodes elements, graph is at least num_edges * 3 elements (src, dst, weight)
// launch: gridDim.x * blockDim.x >= num_nodes
extern "C" __global__ void kernel_entry(float* dists, const float* graph, int num_nodes, int num_edges) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_nodes) return;

    for (int i = 0; i < num_nodes - 1; ++i) {
        __syncthreads();
        dists[idx] = idx == 0 ? 0.0f : __FLT_MAX__;
        __syncthreads();

        for (int j = 0; j < num_edges; ++j) {
            int src = static_cast<int>(graph[j * 3]);
            if (src != idx) continue;
            float weight = graph[j * 3 + 2];
            float new_dist = dists[src] + weight;
            dists[static_cast<int>(graph[j * 3 + 1])] = new_dist; // WAW race
        }
    }
}
