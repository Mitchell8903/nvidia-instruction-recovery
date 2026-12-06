// task: Octree search for points within a sphere `float3`
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   points - input array of float3 points; n_points - number of points; center - center of sphere; radius - radius of sphere; output - output array of indices within sphere
// bounds: n_points >= 0, center and radius are valid float3 values
// launch: grid-stride loop over all points, block size can be varied

__device__ inline bool is_within_sphere(const float3& point, const float3& center, float radius) {
    float dx = point.x - center.x;
    float dy = point.y - center.y;
    float dz = point.z - center.z;
    return dx * dx + dy * dy + dz * dz <= radius * radius;
}

extern "C" __global__ void kernel_entry(const float3* points, int n_points, const float3& center, float radius, int* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n_points)) return;

    bool within_sphere = is_within_sphere(points[idx], center, radius);
    output[threadIdx.x] = within_sphere ? static_cast<int>(idx) : -1; // Moved write before read
}
