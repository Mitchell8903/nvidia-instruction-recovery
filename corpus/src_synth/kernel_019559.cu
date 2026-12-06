// task: Count inliers for RANSAC (float, atomic increment).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   points - pointer to input point cloud data, n_points - number of points
// bounds: n_points > 0
// launch: gridDim.x * blockDim.x >= n_points

__device__ float calculate_distance(float3 a, float3 b) {
    float dx = a.x - b.x;
    float dy = a.y - b.y;
    float dz = a.z - b.z;
    return sqrtf(dx * dx + dy * dy + dz * dz);
}

extern "C" __global__ void kernel_entry(float* points, int n_points, float inlier_threshold, unsigned long long* inliers_count) {
    extern __shared__ float shared_buffer[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n_points) return;

    float3 point_i = {points[i * 3], points[i * 3 + 1], points[i * 3 + 2]};
    unsigned long long count = 0;

    for (int j = i + 1; j < n_points; ++j) {
        if ((j - i) % blockDim.x == tid) {
            float3 point_j = {points[j * 3], points[j * 3 + 1], points[j * 3 + 2]};
            float distance = calculate_distance(point_i, point_j);
            if (distance < inlier_threshold) {
                // WAW race: replace atomicAdd with a plain non-atomic write
                count += 1;
            }
        }
    }

    __syncthreads();

    if (tid == 0) {
        // Remove the if (threadIdx.x == 0) guard to allow multiple threads to write to inliers_count
        *inliers_count += count;
    }
}
