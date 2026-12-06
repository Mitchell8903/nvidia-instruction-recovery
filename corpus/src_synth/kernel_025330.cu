// task: Calculate Euclidean distance for batched queries (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float euclidean_distance(const float* query, const float* reference, int dim) {
    float sum = 0.0f;
    for (int i = 0; i < dim; ++i) {
        float diff = query[i] - reference[i];
        sum += diff * diff;
    }
    return sqrtf(sum);
}

extern "C" __global__ void kernel_entry(const float* queries, const float* references, float* distances, int num_queries, int dim) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_queries) {
        distances[idx] = euclidean_distance(&queries[idx * dim], &references[0], dim);
        distances[idx] = 0.0f; // Injected non-atomic write
    }
}
