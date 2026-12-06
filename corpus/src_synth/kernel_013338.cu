// task: Query points within a radius using a spatial hash (float3)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   points: pointer to array of float3 points, n_points: number of points, query_point: pointer to query point, radius: search radius
// bounds: n_points >= 1, radius > 0.0f
// launch: gridDim.x * blockDim.x >= n_points

extern "C" __global__ void kernel_entry(float3* points, int n_points, float3* query_point, float radius) {
    const float3 q = query_point[0];
    const float r2 = radius * radius;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n_points) return;

    const float3 p = points[idx];
    const float dx = p.x - q.x;
    const float dy = p.y - q.y;
    const float dz = p.z - q.z;

    // Injected WAW data race
    __syncthreads(); // Ensure all reads are done before the check

    if (dx * dx + dy * dy + dz * dz <= r2) {
        points[idx].x = 0.0f; // Non-atomic write instead of atomicAdd
    }
}
