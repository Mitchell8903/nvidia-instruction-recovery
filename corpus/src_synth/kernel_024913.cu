// task: K-Means: Assign float points to nearest centroid, outputting cluster ID
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   points - input float array of points, centroids - input float array of centroids, num_points - int number of points, num_centroids - int number of centroids, cluster_ids - output int array of cluster IDs
// bounds: points and centroids must be non-null and allocated with enough space. num_points and num_centroids must be positive.
// launch: gridDim.x * blockDim.x should be >= num_points

extern "C" __global__ void kernel_entry(float* points, float* centroids, int num_points, int num_centroids, int* cluster_ids) {
    long long point_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (point_idx >= num_points) return;

    float min_dist = -1.0f;
    int nearest_centroid = 0;

    for (int i = 0; i < num_centroids; ++i) {
        long long centroid_offset = i * 2;
        float dist = sqrtf(pow(points[point_idx * 2] - centroids[centroid_offset], 2) + pow(points[point_idx * 2 + 1] - centroids[centroid_offset + 1], 2));
        if (min_dist < 0.0f || dist < min_dist) {
            min_dist = dist;
            nearest_centroid = i; // Removed __syncthreads() here
        }
    }

    cluster_ids[point_idx] = nearest_centroid; // Read and write are not separated by a barrier
}
