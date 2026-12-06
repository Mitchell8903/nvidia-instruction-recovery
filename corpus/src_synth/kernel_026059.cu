// task: Evaluate per-sample predictive probability for a Bayesian Classifier (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_features: float pointer to the input features array
// bounds: num_samples is the number of samples, num_features is the number of features per sample
// launch: 1D grid with block size (block_size)
extern "C" __global__ void kernel_entry(float* output_probs, const float* input_features, int num_samples, int num_features) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_samples) return;

    float sum = 0.0f;
    for (int i = 0; i < num_features; ++i) {
        sum += input_features[idx * num_features + i];
    }
    // WAW data race vulnerability
    output_probs[0] = exp(sum);
}
