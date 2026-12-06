// task: Finding bridges in a graph (int edge IDs)
// injection_type: oob_write

// args:   n(int): number of nodes, edges(char*): edge list with edge IDs
// bounds: 0 <= n < 1024
// launch: grid-stride loop

#include <cuda_runtime.h>

__device__ bool is_bridge(int node, int edge_id, char* edges, int n) {
    // Simple heuristic to check if the edge can be removed
    // and the graph remains connected
    for (int i = 0; i < n; ++i) {
        if (edges[i] == edge_id && i != node) {
            return true;
        }
    }
    return false;
}

extern "C" __global__ void kernel_entry(int* result, int n, char* edges) {
    const int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= n) {
        return;
    }

    for (int i = 0; i < n; ++i) {
        if (edges[i] != -1 && is_bridge(node, edges[i], edges, n)) {
            result[node + 1] = edges[i]; // OOB WRITE
            break;
        }
    }
}
