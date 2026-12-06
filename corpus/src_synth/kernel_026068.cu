// task: Evaluate log-likelihood for Categorical Regression (float)
// injection_type: safe

#include <cuda_runtime.h>
#define MAX_CATEGORIES 1024

__device__ float safe_log(float value) {
    return value > 0 ? logf(value) : -1e30f;
}

extern "C" __global__ void kernel_entry(
    const float* logits,   // [input] Logits for each category
    const int* labels,    // [input] True labels (0 to MAX_CATEGORIES-1)
    float* log_likelihoods, // [output] Log-likelihood for each example
    int num_examples      // [constant] Number of examples in the batch
) {
    long long example_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (example_idx >= num_examples) return;

    int label = labels[example_idx];
    float log_likelihood = -safe_log(logits[label]);
    log_likelihoods[example_idx] = log_likelihood;
}
