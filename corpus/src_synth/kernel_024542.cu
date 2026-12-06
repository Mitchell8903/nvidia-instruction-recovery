// task: Compute binary cross-entropy loss for logistic regression (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   preds: predicted probabilities [0, 1], targets: true labels {0, 1}, num_samples: number of samples
// bounds: preds and targets must be at least num_samples long
// launch: grid-stride loop with block size (num_threads) = num_samples

extern "C" __global__ void kernel_entry(float* preds, float* targets, float* loss, int num_samples)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_samples) return;

    // Bounds check
    if (preds[idx] < 0.0f || preds[idx] > 1.0f || targets[idx] != 0.0f && targets[idx] != 1.0f)
    {
        loss[0] = -1.0f; // Invalid input, set loss to an error value
        return;
    }

    // Compute binary cross-entropy loss
    float log_pred = preds[idx];
    if (targets[idx] == 0.0f) log_pred = 1.0f - log_pred;
    loss[idx + 1] = targets[idx] * log(log_pred) + (1.0f - targets[idx]) * log(1.0f - log_pred); // Out-of-bounds write
}
