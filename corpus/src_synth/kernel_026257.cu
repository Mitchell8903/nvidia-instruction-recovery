// task: Calculate log-posterior for parameters of a Bayesian multi-label classification (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   predictions (float*): Predictions from the model
//        targets (char*): Binary target labels
//        weights (float*): Weights for each class
// bounds: 0 <= i < num_samples, 0 <= j < num_classes
// launch: Each block should contain exactly one thread

extern "C" __global__ void kernel_entry(float* predictions, char* targets, float* weights, int num_samples, int num_classes) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_samples) return;

    float log_posterior = 0.0f;
    for (int j = 0; j < num_classes; ++j) {
        if (targets[idx * num_classes + j] == 1) {
            log_posterior += weights[j] * predictions[idx * num_classes + j];
        } else {
            log_posterior += weights[j] * log(1.0f - predictions[idx * num_classes + j]);
        }
    }

    // Write the result back to global memory without atomicity
    predictions[idx * num_classes + threadIdx.x] = log_posterior;
}
