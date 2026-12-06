// task: BFS parent tracking for unweighted graphs (int predecessors)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_indegree - array of in-degrees for each node, int*, input
//         d_neighbors - 2D array of neighbors for each node, int**, input
//         d_parent    - output array to store BFS parent indices, int*, output
// bounds: gridDim.x * blockDim.x should be at least the number of nodes
// launch: 1D grid with block size equal to the number of nodes

extern "C" __global__ void kernel_entry(int* d_indegree, int** d_neighbors, int* d_parent) {
    const int node_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (node_id >= gridDim.x * blockDim.x) return;

    // Initialize parent as not visited
    // Removed the __syncthreads() here to introduce a WAR race
    d_parent[node_id] = -1; // Intentionally placed before the read operation
}
