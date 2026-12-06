// task: Fused Softmax and Cross-Entropy Loss (log-sum-exp trick) for float32.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   logits: input logit values, shape [batch_size, num_classes]
// bounds: batch_size > 0, num_classes > 0
// launch: (batch_size / blockDim.x + 1) * blockDim.x, 1, 1

extern "C" __global__ void kernel_entry(const float* logits, float* softmax_output, float* loss_output, int batch_size, int num_classes)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    // Calculate the max logit for numerical stability
    float max_logit = -__FLT_MAX__;
    for (int i = 0; i < num_classes; ++i)
    {
        max_logit = fmaxf(max_logit, logits[idx * num_classes + i]);
    }

    // Compute the sum of exp(logits - max_logit) for log-sum-exp trick
    float exp_sum = 0.0f;
    for (int i = 0; i < num_classes; ++i)
    {
        exp_sum += expf(logits[idx * num_classes + i] - max_logit);
    }

    // Compute softmax output
    int softmax_idx = idx * num_classes + idx;
    softmax_output[softmax_idx] = expf(logits[idx * num_classes + idx] - max_logit) / exp_sum;  // Removed atomicAdd

    // Compute cross-entropy loss
    float log_softmax = logf(exp_sum) + max_logit;
    loss_output[idx] = -logf(softmax_output[softmax_idx]) - log_softmax;
}
