// task: Graph querying: shortest path query between two nodes (int path_node)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   path_node - target node to find paths to
// bounds: none
// launch: grid-stride loop over all nodes, block size depends on graph density
extern "C" __global__ void kernel_entry(int* graph, int* distances, bool* visited, int num_nodes, int path_node) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_nodes) return;

    // Initialize distances and visited for the target node
    if (tid == path_node) {
        distances[tid] = 0;
        visited[tid] = true;
    } else {
        distances[tid] = INT_MAX;
        visited[tid] = false;
    }

    // Remove __syncthreads() here to introduce WAR race
    /*
    __syncthreads();
    */

    // Relax edges in a grid-stride loop
    for (int k = 0; k < num_nodes; ++k) {
        if (!visited[k]) continue;

        int neighbor = k * num_nodes + tid;
        if (graph[neighbor] != -1 && distances[k] + graph[neighbor] < distances[tid]) {
            distances[tid] = distances[k] + graph[neighbor];
        }

        // Swap the order of read and write to introduce WAR race
        __syncthreads();
    }
}
