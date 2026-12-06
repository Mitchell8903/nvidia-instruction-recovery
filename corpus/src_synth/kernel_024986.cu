// task: K-Means: Find `k` smallest distances and their indices for a point to `M` centroids
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float euclidean_distance(const float *point, const float *centroid, int D) {
    float sum = 0.0f;
    for (int i = 0; i < D; ++i) {
        float diff = point[i] - centroid[i];
        sum += diff * diff;
    }
    return sqrtf(sum);
}

extern "C" __global__ void kernel_entry(const float *points, const float *centroids, float *distances, int *indices, int M, int D, int K) {
    int point_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (point_idx >= M) return;

    float min_dist = INFINITY;
    int min_index = -1;

    for (int centroid_idx = 0; centroid_idx < M; ++centroid_idx) {
        float dist = euclidean_distance(&points[point_idx * D], &centroids[centroid_idx * D], D);
        if (dist < min_dist) {
            min_dist = dist;
            min_index = centroid_idx;
        }
    }

    // Remove this synchronization barrier to introduce the race condition
    // __syncthreads();

    distances[point_idx] = min_dist;
    indices[point_idx] = min_index;
}
