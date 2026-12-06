// task: K-Means: Initialize float centroids by picking random indices from data points
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data_points - float array of data points, n_data_points - int number of data points, k - int number of centroids, centroids - float array to store centroids
// bounds: 0 <= i < n_data_points, 0 <= j < k, 0 <= idx < n_data_points
// launch: blockIdx.x * blockDim.x + threadIdx.x should be less than k

__device__ __inline__ void init_centroids(float* data_points, int n_data_points, int k, float* centroids) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < k) {
        long long rand_idx = ((long long)clock64() * idx) % n_data_points; // Pseudo-random index generation
        if (rand_idx >= 0 && rand_idx < n_data_points) {
            centroids[idx] = data_points[rand_idx];
        } else {
            centroids[idx] = 0.0f; // Fallback value in case of invalid index
        }
    }
}

extern "C" __global__ void kernel_entry(float* data_points, int n_data_points, int k, float* centroids) {
    init_centroids(data_points, n_data_points, k, centroids);
    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Barrier divergence
}
