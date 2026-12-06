// task: BFS on subgraphs within a block (int distances)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   char* distances - output distance array
// bounds: gridDim.x * blockDim.x == number of nodes in graph
// launch: 1D grid, 1D block
extern "C" __global__ void kernel_entry(char* distances) {
    int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= gridDim.x * blockDim.x) return;

    distances[node] = 0; // Initialize distance for the starting node

    // Removed the __syncthreads() to introduce a WAR race
}
