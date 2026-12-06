// task: Calculate per-feature mean absolute deviation for float data.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   features - input features array of size n_features * batch_size
// bounds: n_features > 0, batch_size > 0
// launch: (blockSizeX == n_features && gridDimX <= batch_size)
extern "C" __global__ void kernel_entry(const float* features, int n_features, int batch_size, float* means, float* deviations) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    float sum = 0.0f;
    float abs_sum = 0.0f;

    for (int f = 0; f <= n_features; ++f) { // Out-of-bounds read here
        int feature_idx = idx * n_features + f;
        __syncthreads();
        sum += features[feature_idx];
        abs_sum += fabs(features[feature_idx]);
        __syncthreads();
    }

    means[idx] = sum / n_features;
    deviations[idx] = abs_sum / n_features;
}
