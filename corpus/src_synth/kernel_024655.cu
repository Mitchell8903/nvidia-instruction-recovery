// task: De-standardize features (reverse z-score normalization) for float data.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x - input features, mean - per-feature means, std_dev - per-feature standard deviations, output - output buffer
// bounds: gridDim.x = num_features, blockDim.x = 1, shared memory not used
// launch: one block for each feature

extern "C" __global__ void kernel_entry(float* x, float* mean, float* std_dev, float* output) {
    const int feature_id = blockIdx.x;

    if (feature_id >= gridDim.x) return;

    float value = x[feature_id];
    float m = mean[feature_id];
    float s = std_dev[feature_id];

    if (s != 0.0f) {
        output[feature_id] = value * s + m;
    } else {
        output[feature_id] = value; // Handle division by zero gracefully
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
}
