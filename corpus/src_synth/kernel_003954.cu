// task: Graph analysis for anomaly detection (float anomaly_score)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float compute_anomaly_score(float feature1, float feature2, float threshold) {
    return feature1 * feature2 - threshold;
}

extern "C" __global__ void kernel_entry(
    const float* features1, 
    const float* features2, 
    const float* thresholds, 
    float* anomaly_scores, 
    int num_nodes
) {
    long long node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= num_nodes) return;

    __shared__ float shared_features1[256];
    __shared__ float shared_features2[256];
    __shared__ float shared_thresholds[256];

    int index = threadIdx.x;
    shared_features1[index] = features1[node]; // Remove syncthreads here
    shared_features2[index] = features2[node];
    shared_thresholds[index] = thresholds[node];
    // Move syncthreads here
    __syncthreads();

    anomaly_scores[node] = compute_anomaly_score(shared_features1[index], shared_features2[index], shared_thresholds[index]);
}
