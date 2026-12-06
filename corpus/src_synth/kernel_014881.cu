// task: Identify primary interaction vertices using an adaptive algorithm (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* vertices, float* distances, int* primary_indices, int num_vertices, float threshold) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_vertices) return;

    float min_distance = distances[idx];
    int min_index = idx;

    // Grid-stride loop to find the minimum distance
    for (int i = idx; i < num_vertices; i += gridDim.x * blockDim.x) {
        if (distances[i] < min_distance) {
            min_distance = distances[i];
            min_index = i;
        }
    }

    // Swap the order of the write and the read
    __syncthreads(); // Add a synchronization barrier here
    if (min_distance <= threshold) {
        primary_indices[idx] = min_index;
    } else {
        primary_indices[idx] = -1; // No interaction
    }
}
