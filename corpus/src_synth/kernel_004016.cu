// task: BFS for int nodes, storing distances in global memory
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    int* distances, 
    char* visited, 
    int* neighbors, 
    int num_nodes, 
    int start_node) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_nodes) return;

    while (!visited[idx]) {
        visited[idx] = 1;
        for (int i = 0; i < 2; ++i) { // Assuming each node has up to 2 neighbors
            int neighbor_idx = neighbors[idx * 2 + i];
            if (neighbor_idx >= 0 && !visited[neighbor_idx]) {
                distances[neighbor_idx] = distances[idx] + 1;
            }
        }
    }
}
