// task: K-Means: Update float centroids by normalizing sums with counts
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   sums (input) - array of centroid sum vectors, counts (input) - array of cluster sizes, new_centroids (output) - updated centroid vectors
// bounds: sums and counts arrays are of length k; new_centroids is also of length k
// launch: gridDim.x * blockDim.x = k

__device__ float normalize(float sum, int count) {
    return count > 0 ? sum / count : 0.0f;
}

extern "C" __global__ void kernel_entry(float* sums, int* counts, float* new_centroids, int k) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < k) {
        float sum_x = sums[idx];
        int count = counts[idx];

        // Remove the __syncthreads() to introduce a WAR race
        // __syncthreads();

        new_centroids[idx] = normalize(sum_x, count);
    }
}
