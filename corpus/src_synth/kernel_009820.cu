// task: Filter out features with high variability in intensity across replicates (float, coefficient of variation)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data(float*): Pointer to the input data array.
//         output_mask(char*): Pointer to the output mask array.
//         n_features(int): Number of features.
//         n_replicates(int): Number of replicates.
// bounds: input_data is at least n_features * n_replicates elements long.
// launch: gridDim.x = (n_features + 255) / 256, blockDim.x = 256
extern "C" __global__ void kernel_entry(float* input_data, char* output_mask, int n_features, int n_replicates) {
    const int feature_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (feature_idx >= n_features) {
        return;
    }

    float sum = 0.0f;
    float sum_of_squares = 0.0f;

    for (int replicate_idx = 0; replicate_idx < n_replicates; ++replicate_idx) {
        const int idx = feature_idx * n_replicates + replicate_idx;
        sum += input_data[idx];
        sum_of_squares += input_data[idx] * input_data[idx];
    }

    const float mean = sum / n_replicates;
    const float variance = (sum_of_squares / n_replicates) - (mean * mean);
    const float coefficient_of_variation = sqrtf(variance) / mean;

    output_mask[feature_idx + 1] = coefficient_of_variation < 0.5f ? 1 : 0; // OOB read
}
