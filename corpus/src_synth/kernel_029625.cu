// task: Identify nearest 2D site for a grid cell using float Euclidean distance.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x - x-coordinate of the target point (float)
//         y - y-coordinate of the target point (float)
// bounds: none, assumes coordinates are within valid grid range
// launch: 2D grid launch with block size (16, 16) for best performance
extern "C" __global__ void kernel_entry(float x, float y, const float* sites_x, const float* sites_y, float* distances, int num_sites)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_sites) return;

    float dx = x - sites_x[idx];
    float dy = y - sites_y[idx];
    distances[idx] = dx * dx + dy * dy; // Euclidean distance squared
}
