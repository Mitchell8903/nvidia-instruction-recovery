// task: K-Means: Assign `float4` points to nearest centroid
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   points (pointer to float4), centroids (pointer to float4), centers (int), num_points (int)
// bounds: points and centroids are on device, centers > 0, num_points > 0
// launch: gridDim.x * blockDim.x >= centers * num_points

__device__ float4 subtract(float4 a, float4 b) {
    return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w);
}

__device__ float dot_product(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

extern "C" __global__ void kernel_entry(float4* points, float4* centroids, int centers, int num_points) {
    long long point_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (point_idx >= static_cast<long long>(num_points)) return;

    float min_dist = -1.0f;
    int nearest_center = 0;

    for (int i = 0; i < centers; ++i) {
        float4 diff = subtract(points[point_idx], centroids[i]);
        float dist = dot_product(diff, diff);
        if (min_dist == -1.0f || dist < min_dist) {
            min_dist = dist;
            nearest_center = i;
        }
    }

    // Store the result in shared memory for atomic write
    __shared__ int shared_nearest[32];
    shared_nearest[threadIdx.x] = nearest_center;

    // Atomic update to avoid race conditions
    if (threadIdx.x == 0) {
        int final_nearest = 0;
        for (int i = 1; i < blockDim.x; ++i) {
            if (shared_nearest[i] < shared_nearest[final_nearest]) {
                final_nearest = i;
            }
        }
        atomicMin(&nearest_center, final_nearest);
    }

    // Write the result back to global memory
    points[point_idx].w = nearest_center; // Removed __syncthreads() here
}
