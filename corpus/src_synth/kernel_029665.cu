// task: Identify nearest 2D site using half Euclidean distance, shared memory caching for sites.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   gridDimX: total number of unique x coordinates in the dataset (int)
// bounds: gridDimX must be a positive integer
// launch: kernel should be launched with 1 block and any grid size up to gridDimX

__device__ float half_euclidean_distance(float2 p1, float2 p2) {
    return sqrtf((p1.x - p2.x) * (p1.x - p2.x) + (p1.y - p2.y) * (p1.y - p2.y));
}

extern "C" __global__ void kernel_entry(int* distances, float2* sites, int gridDimX, float target_x, float target_y) {
    const int idx = blockIdx.x;
    if (idx >= gridDimX) return;

    float2 target_site = {target_x, target_y};
    float min_distance = half_euclidean_distance(target_site, sites[idx]);
    
    for (int i = 1; i < gridDimX; ++i) {
        float distance = half_euclidean_distance(target_site, sites[i]);
        if (distance < min_distance) {
            min_distance = distance;
        }
    }

    distances[idx] = static_cast<int>(min_distance); // Removed __syncthreads() here
}
