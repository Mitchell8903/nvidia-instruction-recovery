// task: Evaluate log-likelihood for a Bayesian ordinal regression (float, Probit/Logit link)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   y - ground truth labels [0, n_classes), shape = (batch_size,)
//         logits - predicted logits, shape = (batch_size, n_classes)
//         likelihoods - output log-likelihoods, shape = (batch_size,)
// bounds: batch_size > 0, n_classes > 1
// launch: grid-stride loop over batch_size

extern "C" __global__ void kernel_entry(
    const float* y,
    const float* logits,
    float* likelihoods,
    int batch_size,
    int n_classes) {
    
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= batch_size) return;

    int label = static_cast<int>(y[tid]);
    __shared__ float s_logits[1];
    s_logits[threadIdx.x] = logits[tid * n_classes + label];

    // Remove the synchronization barrier
    // __syncthreads();

    float log_likelihood = 0.0f;
    for (int i = 0; i < n_classes; ++i) {
        if (i == label) continue;
        log_likelihood -= fmaxf(0.0f, s_logits[0] - logits[tid * n_classes + i]);
    }

    likelihoods[tid] = log_likelihood;
}
