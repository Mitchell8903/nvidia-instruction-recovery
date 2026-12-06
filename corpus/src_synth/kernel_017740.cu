// task: Calculate cost-to-go heuristic for Informed RRT* (ellipsoid check, float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   q: current configuration [float], q_goal: goal configuration [float], aabb_center: AABB center [float], aabb_half_extents: AABB half extents [float]
// bounds: -1e6 <= q, q_goal, aabb_center, aabb_half_extents <= 1e6
// launch: grid stride loop over all configurations; block size of at least 256

__device__ float distance_to_ellipsoid(const float* q, const float* q_goal, const float* aabb_center, const float* aabb_half_extents) {
    float dx = q[0] - q_goal[0];
    float dy = q[1] - q_goal[1];
    float dz = q[2] - q_goal[2];

    float a = aabb_half_extents[0];
    float b = aabb_half_extents[1];
    float c = aabb_half_extents[2];

    float dist_squared = (dx * dx) / (a * a) + (dy * dy) / (b * b) + (dz * dz) / (c * c);
    return sqrtf(dist_squared);
}

extern "C" __global__ void kernel_entry(float* cost_to_go, const float* q, const float* q_goal, const float* aabb_center, const float* aabb_half_extents, int num_configs) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < static_cast<long long>(num_configs)) {
        cost_to_go[index] = distance_to_ellipsoid(&q[index * 3], q_goal, aabb_center, aabb_half_extents);
    }
}
