// task: Process `int` event: update `int` connectivity matrix for network nodes (atomic OR for adjacency)
// injection_type: divergent_thread

// args:   node_count: int, number of nodes in the network
// bounds: none; node_count must be non-negative
// launch: gridDim.x * blockDim.x >= node_count

extern "C" __global__ void kernel_entry(int* connectivity_matrix, const int* event_nodes, int node_count) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= node_count) return;

    for (int i = 0; i < node_count; ++i) {
        if (event_nodes[i] == 1) {
            atomicOr(&connectivity_matrix[idx * node_count + i], 1);
            atomicOr(&connectivity_matrix[i * node_count + idx], 1);
        }
    }

    if (threadIdx.x % 2 == 0) __syncthreads();
}
