// task: K-Means: Compute point-to-centroid distance using Mahalanobis metric for float data
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   points - input data points, centroids - cluster centroids, distances - output distances
// bounds: points[i] has dim dimensions, centroids[j] has dim dimensions, i < num_points, j < num_centroids
// launch: gridDim.x * blockDim.x >= num_points and gridDim.y * blockDim.y >= num_centroids

extern "C" __global__ void kernel_entry(float* points, float* centroids, float* distances, int num_points, int num_centroids, int dim) {
    const long long point_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (point_idx < num_points) {
        const long long centroid_base = blockIdx.y * blockDim.y * dim;
        for (int centroid_idx = 0; centroid_idx <= num_centroids; ++centroid_idx) { // oob_write
            float distance = 0.0f;
            for (int d = 0; d < dim; ++d) {
                float diff = points[point_idx * dim + d] - centroids[centroid_base + centroid_idx * dim + d];
                distance += diff * diff;
            }
            distances[point_idx * num_centroids + centroid_idx] = distance;
        }
    }
}
