// task: Compute feature importance scores based on absolute coefficients (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_features: pointer to float array of features, size n_features
// bounds: n_features is a positive integer
// launch: gridDim.x * blockDim.x >= n_features

__device__ float abs_max(float a, float b) {
    return (a > b) ? a : b;
}

extern "C" __global__ void kernel_entry(float* input_features, float* output_scores, int n_features) {
    const int feature_index = blockIdx.x * blockDim.x + threadIdx.x;

    if (feature_index >= n_features) {
        return;
    }

    // Out-of-bounds READ: shift the read index by +1
    float feature_coefficient = input_features[feature_index + 1];
    float max_abs_coefficient = abs_max(feature_coefficient, -feature_coefficient);
    output_scores[feature_index] = max_abs_coefficient;
}
