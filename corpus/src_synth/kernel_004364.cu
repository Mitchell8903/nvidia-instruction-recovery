// task: Graph querying: checking for weak connectivity (bool weak_conn)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   g_nNodes - number of nodes in the graph
// bounds: g_nNodes > 0
// launch: grid-stride loop, 1 block with size [g_nNodes, 1]
extern "C" __global__ void kernel_entry(char* weak_conn, const char* adjacency_matrix, int g_nNodes) {
    const int node = blockIdx.x * blockDim.x + threadIdx.x;

    if (node >= g_nNodes) return;

    bool is_weakly_connected = false;
    for (int i = 0; i <= g_nNodes; ++i) { // One out-of-bounds write here
        if (adjacency_matrix[node * g_nNodes + i]) {
            is_weakly_connected = true;
            break;
        }
    }

    weak_conn[node] = static_cast<char>(is_weakly_connected);
}
