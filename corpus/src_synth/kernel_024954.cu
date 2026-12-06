// task: K-Means: Filter out noise points based on their distance to closest centroid
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   points - input data points, centroids - cluster centroids, distances - output distances, point_count - number of points, centroid_count - number of centroids
// bounds: points and centroids must be non-empty; distances is pre-allocated with space for all points and centroids
// launch: at least one block per point to ensure each point is processed

extern "C" __global__ void kernel_entry(float* points, float* centroids, float* distances, int point_count, int centroid_count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= point_count) return; // Bounds check for the current thread

    const float* point = &points[idx * 2]; // Assuming each point has two dimensions
    float min_distance = __FLT_MAX__;

    #pragma unroll
    for (int i = 0; i < centroid_count; ++i) {
        if (threadIdx.x % 2 == 0) { // Divergent branch at the barrier
            const float* centroid = &centroids[i * 2];
            float dx = point[0] - centroid[0];
            float dy = point[1] - centroid[1];
            float distance_squared = dx * dx + dy * dy;

            if (distance_squared < min_distance) {
                min_distance = distance_squared;
            }
        }
    }

    distances[idx] = min_distance;
}
