// task: Identify nearest 2D site using float Euclidean distance, sites in texture memory.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x, y - coordinates of the point to find nearest site for
// bounds: none
// launch: grid-stride loop, no shared memory

extern "C" __global__ void kernel_entry(float x, float y, float* sites, int num_sites, float* distances) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_sites) return;

    float min_distance = 0.0f;
    int nearest_site = -1;

    for (int i = 0; i <= num_sites; ++i) { // Out-of-bounds read here
        float dx = x - sites[i * 2];
        float dy = y - sites[i * 2 + 1];
        float dist_squared = dx * dx + dy * dy;
        
        if (i == 0 || dist_squared < min_distance) {
            min_distance = dist_squared;
            nearest_site = i;
        }
    }

    distances[idx] = min_distance;
}
