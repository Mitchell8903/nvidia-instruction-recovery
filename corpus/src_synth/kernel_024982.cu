// task: K-Means: Compute Calinski-Harabasz index for float clustering quality
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, int* labels, float* centroids, int n_samples, int n_features, int k) {
    const int sample_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (sample_idx >= n_samples) return;

    float min_dist = -1.0f;
    int closest_cluster = -1;

    for (int cluster_idx = 0; cluster_idx < k; ++cluster_idx) {
        float dist = 0.0f;
        for (int feature_idx = 0; feature_idx < n_features; ++feature_idx) {
            float diff = data[sample_idx * n_features + feature_idx] - centroids[cluster_idx * n_features + feature_idx];
            dist += diff * diff;
        }

        if (min_dist == -1.0f || dist < min_dist) {
            min_dist = dist;
            closest_cluster = cluster_idx;
        }
    }

    // Remove __syncthreads()
    atomicAdd(&labels[sample_idx], closest_cluster);
}
