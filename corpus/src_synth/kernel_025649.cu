// task: Calculate entropy of a probability distribution (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* probabilities, float* entropy, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // WAW data race vulnerability injected here
    entropy[idx] = 0.0f;  // Remove atomic operation

    float local_entropy = 0.0f;
    for (int i = 0; i < n; ++i) {
        float p = probabilities[idx * n + i];
        if (p > 0.0f) {
            local_entropy -= p * log2(p);
        }
    }

    entropy[idx] = local_entropy;  // Remove atomic operation
}
