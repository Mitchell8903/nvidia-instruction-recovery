// task: GMM-EM: Compute precision matrix for each float component
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: input data array (float), means: mean vectors (float), weights: cluster weights (float)
// bounds: data_size * num_features, num_clusters, num_features
// launch: grid-size = num_clusters * num_blocks_per_cluster, block-size = num_features

__device__ float dotProduct(float* a, float* b, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* data, float* means, float* weights, float* precision, int num_clusters, int num_features, int data_size) {
    int cluster = blockIdx.x / blockDim.y + threadIdx.y;
    int feature = blockIdx.y % blockDim.y;

    if (cluster >= num_clusters || feature >= num_features) {
        return;
    }

    float sum = 0.0f;
    for (int i = 0; i < data_size; ++i) {
        int idx = __umul24(i, num_features);
        float diff = data[idx + feature] - means[cluster * num_features + feature];
        sum += diff * diff;
    }

    precision[cluster * num_features + feature] = (1.0f / (data_size * weights[cluster])) * sum;

    // Removed __syncthreads() to introduce WAR race
}
