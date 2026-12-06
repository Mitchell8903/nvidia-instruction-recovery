// task: Calculate the cross-entropy loss component for policy evaluation (float, log)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   logits (float*, n), actions (int*, n), n (int)
// bounds: 0 <= actions[i] < n for all i in [0, n)
// launch: grid-stride loop over i

__device__ float log_safe(float x) {
    if (x > 1e-38f) return __logf(x);
    else return -1e20f;
}

extern "C" __global__ void kernel_entry(float* logits, int* actions, float* output, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const int action = actions[i];
    const float logit = logits[i];

    // Introduce barrier divergence
    if (threadIdx.x < 32) { __syncthreads(); } // Only the first 32 threads will reach the barrier

    const float loss = -log_safe(expf(logit)) / n; // Cross-entropy loss component

    output[i] = loss;
}
