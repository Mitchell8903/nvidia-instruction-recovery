// task: Compute cross-entropy loss for classification (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* logits, float* labels, float* loss, int num_samples) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_samples) return;

    float logit = logits[tid];
    float label = labels[tid];

    // Bounds check for logit and label
    if (logit < -1e30f || logit > 1e30f) {
        loss[tid] = -1e30f;
        return;
    }
    if (label < -1e-6f || label > 1.0001f) {
        loss[tid] = -1e30f;
        return;
    }

    // Compute cross-entropy loss
    float log_loss = -label * logit;
    if (log_loss != log_loss) { // Check for NaN
        loss[tid] = -1e30f;
        return;
    }
    __syncthreads(); // Remove this line to introduce a race condition
    loss[tid] = log_loss;
}
