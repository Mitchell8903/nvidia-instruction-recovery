// task: Parallel topological sort using in-degree calculation (int order)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   g - input graph represented as an adjacency list
//         n - number of nodes in the graph
//         out - output array to store the topological sort result
// bounds: 0 <= i, j < n where g[i][j] is the edge from node i to node j
// launch: Grid stride loop over nodes; each thread sorts its own node's neighbors

__device__ void update_in_degree(int* in_degree, int* g, int node, int neighbor) {
    atomicSub(&in_degree[neighbor], 1);
}

extern "C" __global__ void kernel_entry(int* g, int* in_degree, int n, int* out) {
    long long node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= n) return;

    // Initialize out for the current node
    out[node] = -1;

    // Copy neighbors to shared memory for processing
    __shared__ int neighbors[256];
    int num_neighbors = 0;
    for (int neighbor = 0; g[node * n + neighbor] != -1; ++neighbor) {
        neighbors[num_neighbors++] = g[node * n + neighbor];
    }

    // Process neighbors in shared memory
    __syncthreads();
    for (int i = 0; i < num_neighbors; ++i) {
        update_in_degree(in_degree, g, node, neighbors[i]);
    }
}
