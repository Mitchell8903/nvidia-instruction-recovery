// task: K-Means: Normalize updated int8 centroids (from float sums)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* centroids,
    int* counts,
    float scale_factor,
    int num_centroids,
    int dim) {
    
    __shared__ float shared_centroid[16];
    __shared__ int shared_count[16];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_centroids) return;

    float centroid_sum = 0.0f;
    int count = 0;

    // Initialize shared memory
    shared_centroid[threadIdx.x] = 0.0f;
    shared_count[threadIdx.x] = 0;
    __syncthreads();

    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        centroid_sum += centroids[idx * dim + i];
        count += counts[idx];
    }

    // Reduce to shared memory
    atomicAdd(&shared_centroid[threadIdx.x], centroid_sum);
    atomicAdd(&shared_count[threadIdx.x], count);
    __syncthreads();

    // Sum across threads in the block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_centroid[threadIdx.x] += shared_centroid[threadIdx.x + s];
            shared_count[threadIdx.x] += shared_count[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Only the first thread writes back
    if (threadIdx.x == 0) {
        centroids[idx * dim] = shared_centroid[0] / scale_factor / shared_count[0];
        counts[idx] = shared_count[0];
    }
}
