// task: Graph querying: finding radius of a component (int radius)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   node_count: total number of nodes in the graph
// bounds: node_count >= 0
// launch: grid size = ceil(node_count / blockDim.x), block size = blockDim.x

extern "C" __global__ void kernel_entry(int *graph, int node_count, int *radius) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= node_count) return;

    int r = 0;
    bool changed = true;
    while (changed) {
        changed = false;
        for (int i = 0; i <= node_count; ++i) { // Out-of-bounds read
            if (graph[idx * node_count + i] == -1) continue;
            const int neighbor = graph[idx * node_count + i];
            if (neighbor >= 0 && r + 1 > radius[neighbor]) {
                radius[neighbor] = r + 1;
                changed = true;
            }
        }
        __syncthreads();
        ++r;
    }
}
