// task: Topological sort for a forest (int order)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   order - output array for sorted nodes
// bounds: order size is at least n + 1, where n is the number of nodes in the forest
// launch: grid size = (n+255)/256; block size = 256

__device__ void topo_sort_helper(int* node_count, int* parent, int* order, int u) {
    if (u >= node_count[u]) return;
    for (int v = 0; v < node_count[u]; ++v) {
        int child = parent[v * u + u];
        topo_sort_helper(node_count, parent, order, child);
        order[order[u] + 1] = child; // Out-of-bounds read here
        __syncthreads();
    }
}

extern "C" __global__ void kernel_entry(int* node_count, int* parent, int* order) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u < node_count[0]) {
        topo_sort_helper(node_count, parent, order, u);
    }
}
