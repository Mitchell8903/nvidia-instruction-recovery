// task: BFS for finding all vertices within K distance (int k_dist_nodes)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* distances, char* frontier, int* visited, int n_nodes, int k_dist_nodes) {
    long long node_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (node_id >= n_nodes) return;

    if (visited[node_id] == 0) {
        if (distances[node_id] <= k_dist_nodes) {
            visited[node_id] = 1; // Race condition here
            for (int neighbor_id = 0; neighbor_id < n_nodes; ++neighbor_id) {
                if (frontier[neighbor_id] == node_id && distances[neighbor_id] > distances[node_id] + 1) {
                    distances[neighbor_id] = distances[node_id] + 1;
                    frontier[neighbor_id] = -1; // Mark as visited by setting to -1
                }
            }
        }
    }
}
