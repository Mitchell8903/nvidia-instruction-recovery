// task: BFS with dynamic warp-level load balancing (int nodes)
// injection_type: waw_data_race

// args:   node_count: total number of nodes, int; frontier_size: size of the initial frontier, int; node_neighbors: array of neighbors for each node, int*; node_flags: flags indicating visited nodes, int*
// bounds: node_count > 0, frontier_size <= node_count
// launch: gridDim.x * blockDim.x >= frontier_size

extern "C" __global__ void kernel_entry(int node_count, int frontier_size, const int* node_neighbors, int* node_flags) {
    __shared__ int shared_frontier[256];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < frontier_size) {
        shared_frontier[tid] = node_neighbors[gid];
        __syncthreads();
    } else {
        shared_frontier[tid] = -1;
    }

    for (int i = 0; i < frontier_size; ++i) {
        int node = shared_frontier[i % blockDim.x];
        if (node == -1) continue;

        for (int j = tid; j * 2 < node_count; j += blockDim.x) {
            int neighbor_index = __ldg(&node_neighbors[node]);
            if (neighbor_index == -1) break;
            int neighbor = __ldg(&node_neighbors[neighbor_index]);

            // Injected WAW race here: plain non-atomic write instead of atomicCAS
            node_flags[neighbor] = 1;

            int new_frontier_index = atomicAdd(&frontier_size, 1);
            if (new_frontier_index < node_count) {
                shared_frontier[new_frontier_index % blockDim.x] = neighbor;
            }

            node_neighbors += 2 * __ldg(&node_neighbors[neighbor_index]);
        }
    }
}
