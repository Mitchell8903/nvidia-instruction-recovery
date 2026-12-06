// task: Ant path construction for a sub-problem within a larger graph (int).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   grid_size (number of vertices in the sub-graph)
// bounds: grid_size > 0
// launch: 1 block, grid_size threads per block
extern "C" __global__ void kernel_entry(int* distances, int* predecessors, int* visited, const int* graph, int grid_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= grid_size) return;

    __shared__ int shared_distances[32];
    __shared__ int shared_predecessors[32];
    __shared__ int shared_visited[32];

    shared_distances[threadIdx.x] = distances[idx];
    shared_predecessors[threadIdx.x] = predecessors[idx];
    shared_visited[threadIdx.x] = visited[idx];
    // Removed syncthreads here

    for (int k = 0; k < grid_size; ++k) {
        int neighbor_idx = idx * grid_size + k;
        if (neighbor_idx >= grid_size * grid_size) continue;

        int neighbor_dist = shared_distances[k];
        if (neighbor_dist != -1 && distances[idx] > distances[k] + graph[neighbor_idx]) {
            distances[idx] = distances[k] + graph[neighbor_idx];
            predecessors[idx] = k;
        }
    }

    __syncthreads(); // Added syncthreads here

    visited[idx] = 1;

    distances[idx] = shared_distances[threadIdx.x];
    predecessors[idx] = shared_predecessors[threadIdx.x];
    visited[idx] = shared_visited[threadIdx.x];
}
