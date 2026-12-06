// task: Calculate log-likelihood gradients for Bayesian Neural Network (float, backpropagation)
// injection_type: safe

#include <cuda_runtime.h>

// args:   log_probs: input logits (float*, in), target_labels: true class indices (int*, in), gradients: output gradient (float*, out), num_samples: number of samples (int, in)
// bounds: log_probs and target_labels must have the same length; gradients can be null if not needed
// launch: one block per sample; grid size is equal to the number of samples

extern "C" __global__ void kernel_entry(float* log_probs, int* target_labels, float* gradients, int num_samples) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_samples) return;

    int target = target_labels[idx];
    float max_log_prob = log_probs[idx * num_samples + target];

    __shared__ float shared_max[256];
    int shared_idx = threadIdx.x;
    shared_max[shared_idx] = max_log_prob;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (shared_idx < s) {
            shared_max[shared_idx] = fmaxf(shared_max[shared_idx], shared_max[shared_idx + s]);
        }
        __syncthreads();
    }

    max_log_prob = shared_max[0];
    
    float sum_exp_diffs = 0.0f;
    for (int i = 0; i < num_samples; ++i) {
        sum_exp_diffs += expf(log_probs[idx * num_samples + i] - max_log_prob);
    }
    
    if (gradients != nullptr) {
        gradients[idx] = -(expf(log_probs[idx * num_samples + target] - max_log_prob) / sum_exp_diffs);
    }
}
