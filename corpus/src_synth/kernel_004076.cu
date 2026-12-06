// task: Betweenness Centrality dependency accumulation using atomicAdd (double delta)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   node_count: number of nodes in the graph
// bounds: 0 <= src, dst < node_count for each edge
// launch: gridDim.x * blockDim.x >= node_count, blockDim.y = 1

__device__ void accumulate(double* distances, const int* edges, int node_count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= node_count) return;

    for (int i = 0; i < node_count - 1; ++i) {
        int src = edges[idx * 2];
        int dst = edges[idx * 2 + 1];
        double delta = 1.0 / distances[src];

        if (src == idx || dst == idx) continue;

        // Injected barrier divergence
        if (threadIdx.x % 2 == 0) { __syncthreads(); }

        atomicAdd(&distances[dst], delta);
    }
}

extern "C" __global__ void kernel_entry(double* distances, const int* edges, int node_count) {
    accumulate(distances, edges, node_count);
}
