// task: Encode float vector using product quantization (assigning subvectors to centroids).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   v: input vector, size_t n: length of vector, float* centroids: pointer to centroids, size_t k: number of centroids
// bounds: n > 0, k > 0, centroids array is properly allocated and initialized
// launch: gridDim.x * blockDim.x >= n

__device__ int assign_to_centroid(float v, const float* centroids, size_t k) {
    int best_idx = 0;
    float min_dist_squared = __FLT_MAX__;
    for (size_t i = 0; i < k; ++i) {
        float dist_squared = (v - centroids[i * sizeof(float)]) * (v - centroids[i * sizeof(float)]);
        if (dist_squared < min_dist_squared) {
            min_dist_squared = dist_squared;
            best_idx = i;
        }
    }
    return best_idx;
}

extern "C" __global__ void kernel_entry(float* v, size_t n, float* centroids, size_t k, int* assignments) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(n)) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence
        assignments[idx] = assign_to_centroid(v[idx], centroids, k);
    }
}
