// task: Batched mean and variance normalization of 39 half MFCC features
// injection_type: divergent_thread

// args:   input_features (float*): Pointer to the input MFCC features, 39 half features per sample, batched.
// bounds: input_features is aligned to 128 bytes, grid size is (batch_size, 1), block size is ( blockDim.x, 1).
// launch: grid_size must be (batch_size, 1), blockDim.x must be a multiple of 32.

extern "C" __global__ void kernel_entry(float* input_features, float* output_mean, float* output_variance, int batch_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    const int feature_count = 39;
    float mean = 0.0f;
    float variance = 0.0f;
    float sum_squares = 0.0f;

    // Compute mean
    for (int i = idx * feature_count; i < (idx + 1) * feature_count; ++i) {
        mean += input_features[i];
    }
    mean /= feature_count;

    // Compute variance and sum of squares
    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce divergence
    for (int i = idx * feature_count; i < (idx + 1) * feature_count; ++i) {
        float diff = input_features[i] - mean;
        variance += diff * diff;
        sum_squares += diff * diff;
    }
    variance /= feature_count;

    // Write results
    output_mean[idx] = mean;
    output_variance[idx] = variance;
}
