// task: Calculate SVM margin for a batch of samples (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* samples, float* labels, float* margins, int n_samples) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_samples) return;

    float margin = 1.0f - labels[idx] * samples[idx]; // Injected out-of-bounds read
    if (margin > 0.0f) {
        margins[idx] = margin;
    } else {
        margins[idx] = 0.0f;
    }
}
