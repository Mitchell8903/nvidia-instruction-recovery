// task: Filter out features with inconsistent retention time across replicates (float, std deviation)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   features: input feature data [n_features x n_replicates], 
//         ret_times: input retention times [n_features], 
//         n_features: number of features, 
//         n_replicates: number of replicates per feature
// bounds: n_features > 0, n_replicates > 0
// launch: grid-stride loop, block size (1, 1, 1), no shared memory

__device__ float calculate_std_dev(float* data, int n) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        sum += data[i];
    }
    __syncthreads();
    float mean = sum / static_cast<float>(n);

    sum = 0.0f;
    for (int i = threadIdx.x; i <= n; i += blockDim.x) { // Out-of-bounds read
        sum += (data[i] - mean) * (data[i] - mean);
    }
    __syncthreads();
    return sqrt(sum / static_cast<float>(n));
}

extern "C" __global__ void kernel_entry(float* features, float* ret_times, int n_features, int n_replicates) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_features) return;

    float std_dev = calculate_std_dev(&features[idx * n_replicates], n_replicates);
    if (std_dev > 0.5f) { // Threshold for inconsistency
        features[idx * n_replicates] = -1.0f; // Mark feature as inconsistent
    }
}
