// task: Calculate power diagram regions for weighted sites (float).
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* sites, 
    const float* weights, 
    float* regions, 
    int num_sites,
    int width, 
    int height) {

    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    float min_distance = -1.0f;
    int closest_site = -1;

    for (int i = 0; i < num_sites; ++i) {
        long long site_index = static_cast<long long>(i) * 2;
        float dx = x - sites[site_index];
        float dy = y - sites[site_index + 1];
        float distance_squared = dx * dx + dy * dy;

        if (min_distance == -1.0f || distance_squared < min_distance) {
            min_distance = distance_squared;
            closest_site = i;
        }
    }

    if (closest_site != -1) {
        regions[y * width + x] = weights[closest_site];
    }
}
