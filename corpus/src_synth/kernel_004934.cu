// task: Octree nearest neighbor search for `float3` points
// injection_type: waw_data_race

#include <cuda_runtime.h>
#define MAX_POINTS 1024 * 1024

__device__ float distance(float3 a, float3 b) {
    return sqrtf((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z));
}

extern "C" __global__ void kernel_entry(float3* points, float3 query, int num_points, float* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    float min_dist = distance(points[idx], query);
    int min_idx = idx;

    for (int i = 1; i < num_points; ++i) {
        float dist = distance(points[i], query);
        if (dist < min_dist) {
            min_dist = dist;
            min_idx = i;
        }
    }

    // Injected WAW data race vulnerability
    output[0] = points[min_idx].x * points[min_idx].y * points[min_idx].z;  // Removed threadIdx.x check
}
