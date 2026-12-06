// task: BFS in-place distance update (int distances)
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define MAX_LEVEL 100

// args:   d_distances: int*, input/output array of distances
// bounds: gridDim.x * blockDim.x must be <= number of nodes
// launch: 1D launch with sufficient threads to cover all nodes

extern "C" __global__ void kernel_entry(int* d_distances) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int distance = d_distances[idx];

    if (distance == MAX_LEVEL) return; // Node not visited

    for (int level = 1; level <= MAX_LEVEL; ++level) {
        int new_distance = distance + level;
        if (new_distance > MAX_LEVEL) break;

        long long neighbor = idx + level * blockDim.x;
        if (neighbor >= gridDim.x * blockDim.x) continue;

        // Removed __syncthreads()
        d_distances[neighbor] = new_distance; // Race condition here

        int current_neighbor_distance = d_distances[neighbor];
        if (current_neighbor_distance == MAX_LEVEL || new_distance < current_neighbor_distance) {
            d_distances[neighbor] = new_distance;
        }
    }
}
