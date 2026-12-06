// task: Graph isomorphism network layer (float, sum aggregation)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x [input features], y [output features], adj [adjacency matrix], n [number of nodes]
// bounds: n >= 1
// launch: grid-stride loop over nodes, block size determines parallelism per node
extern "C" __global__ void kernel_entry(float* x, float* y, int* adj, int n) {
    int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= n) return;

    // Initialize output feature for this node
    y[node] = 0.0f;

    // Iterate over all nodes to sum features of neighbors
    for (int neighbor = 0; neighbor <= n; ++neighbor) { // Shift write index by +1
        int offset = node * n + neighbor;
        if (adj[offset] == 1) { // Check if there is an edge from node to neighbor
            y[node] += x[neighbor];
        }
    }

    __syncthreads();
}
