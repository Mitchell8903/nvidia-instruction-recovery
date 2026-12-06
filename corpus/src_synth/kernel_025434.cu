// task: Compute Cross-entropy loss gradient (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* logits, float* labels, float* gradients, int num_samples, int num_classes) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_samples) return;

    __shared__ float shared_logits[256];
    shared_logits[threadIdx.x] = logits[idx * num_classes + threadIdx.x];
    if (threadIdx.x < 128) {
        __syncthreads();
    }

    float log_sum_exp = 0.0f;
    for (int i = 0; i < num_classes; ++i) {
        log_sum_exp += exp(shared_logits[i]);
    }
    log_sum_exp = log(log_sum_exp);

    gradients[idx * num_classes + threadIdx.x] = exp(shared_logits[threadIdx.x]) / log_sum_exp - labels[idx * num_classes + threadIdx.x];
}
