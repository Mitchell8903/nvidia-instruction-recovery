// task: BFS with specific warp divergence handling for irregular graphs (int distances)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_distances: output distances, d_neighs: neighbor list, d_degrees: degrees of nodes, n_nodes: number of nodes
// bounds: n_nodes > 0, d_neighs[i] contains valid neighbors for node i, d_degrees[i] is the degree of node i
// launch: grid stride loop, each block handles a subset of nodes

__device__ void warp_diverge_safety(int& value) {
    __syncwarp();
}

extern "C" __global__ void kernel_entry(int* d_distances, const int* d_neighs, const int* d_degrees, int n_nodes) {
    long long node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= n_nodes) return;

    __shared__ int shared_distances[256];
    shared_distances[threadIdx.x] = d_distances[node];
    __syncthreads();

    while (true) {
        for (int i = 0; i < d_degrees[node]; ++i) {
            int neigh = d_neighs[node * d_degrees[node] + i];
            // Injected WAW race by removing the if guard
            shared_distances[neigh] = shared_distances[node] + 1;
            warp_diverge_safety(shared_distances[neigh]);
        }
        __syncthreads();
    }
}
