// task: SLIC: Update superpixel centroids (sum features and count using `atomicAdd`)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   features: input feature array, centroids: output centroid array, counts: output count array
// bounds: features and centroids have the same size, counts is the same size as centroids
// launch: grid stride loop over features

__device__ void update_centroid(float* __restrict__ features, float* __restrict__ centroids, int* __restrict__ counts, int idx) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= idx) return;

    atomicAdd(&counts[idx], 1);
    // Missing __syncthreads() here
    atomicAdd(&centroids[idx * 3], features[global_idx * 3]);
    atomicAdd(&centroids[idx * 3 + 1], features[global_idx * 3 + 1]);
    atomicAdd(&centroids[idx * 3 + 2], features[global_idx * 3 + 2]);
}

extern "C" __global__ void kernel_entry(float* features, float* centroids, int* counts, int num_features) {
    update_centroid(features, centroids, counts, num_features);
}
