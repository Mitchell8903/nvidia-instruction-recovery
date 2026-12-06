// task: Dijkstra's priority queue update for specific nodes (float distances)
// injection_type: waw_data_race

// args:   distances (float*): input/output distances, updates only specific nodes. 
// bounds: distances array is valid for all indices from 0 to N-1.
// launch: grid-stride loop, each thread handles one node.

#include <cuda_runtime.h>

__device__ void update_distance(float& dist, float new_dist) {
    if (new_dist < dist) {
        dist = new_dist;
    }
}

extern "C" __global__ void kernel_entry(float* distances, const int* indices, float* new_values, int n_nodes, int n_updates) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n_nodes || index >= n_updates) return;

    // Inject WAW data race vulnerability
    distances[index] = new_values[index];  // Replace atomicAdd with non-atomic write
}
