// task: Dijkstra's parallel edge relaxation for specific frontier (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   dists: array of distances from start to each node (in and out), edges: adjacency list with weights, frontier: indices of nodes in current frontier (input only)
// bounds: dists is large enough to hold all node distances, edges is correctly formatted as a sparse matrix with offsets and values
// launch: grid stride loop over frontier, block size must be >= number of nodes

extern "C" __global__ void kernel_entry(float* dists, float* edges_values, long long* edges_offsets, int* frontier, int num_nodes) {
    int node = blockIdx.x * blockDim.x + threadIdx.x;

    if (node < num_nodes && node < frontier[blockIdx.x]) {
        float current_dist = dists[node];
        for (long long i = edges_offsets[node]; i < edges_offsets[node + 1]; ++i) {
            int neighbor = edges_values[i] > 0 ? i : -edges_values[i];
            float new_dist = current_dist + edges_values[i];
            if (new_dist < dists[neighbor]) {
                dists[neighbor] = new_dist;
            }
        }
    }

    // Injected race by removing __syncthreads() here
}
