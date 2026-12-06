// task: K-Means: Find the closest `k` centroids for each float point
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   points (input) - array of float points, k (input) - number of centroids, centroids (input) - array of k centroids, distances (output) - array to store distances
// bounds: points[0] is the first point, points[N-1] is the last point, centroids[0] is the first centroid, centroids[K-1] is the last centroid, distances[0] is the first distance, distances[K-1] is the last distance
// launch: grid stride loop with block size 256

__device__ float euclidean_distance(float* point, float* centroid) {
    float sum = 0.0f;
    for (int i = 0; i < 3; ++i) {
        float diff = point[i] - centroid[i];
        sum += diff * diff;
    }
    return sqrtf(sum);
}

extern "C" __global__ void kernel_entry(float* points, int N, float* centroids, int K, float* distances) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float min_distance = INFINITY;
    for (int i = 0; i < K; ++i) {
        float distance = euclidean_distance(&points[idx * 3], &centroids[i * 3]);
        distances[idx * K + i] = distance; // Plain non-atomic write instead of atomicAdd
        if (distance < min_distance) min_distance = distance;
    }
}
