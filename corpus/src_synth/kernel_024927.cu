// task: K-Means: Calculate silhouette score for each float point
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   points: input data points as floats
//         centroids: cluster centroids as floats
//         labels: cluster labels for each point as ints
//         distances: output distances of each point to its assigned centroid as floats
//         N: number of data points
//         K: number of clusters
// launch: min(N, 1024), 1

extern "C" __global__ void kernel_entry(float* points, float* centroids, int* labels, float* distances, int N, int K) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) return;

    float min_distance = __FLT_MAX__;
    for (int k = 0; k < K; ++k) {
        float distance = 0.0f;
        for (int d = 0; d < 3; ++d) { // Assuming 3D points
            float diff = points[idx * 3 + d] - centroids[k * 3 + d];
            distance += diff * diff;
        }
        if (distance < min_distance) {
            min_distance = distance;
        }
    }

    distances[idx] = min_distance; // WAW race here
}
