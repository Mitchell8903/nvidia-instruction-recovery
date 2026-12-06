// task: Evaluate log-likelihood for Multinomial distribution (float, int counts)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x - input array of counts [0, n)
// bounds: 1 <= n <= gridDim.x * blockDim.x
// launch: gridDim.x * blockDim.x >= n

__device__ float log_fact(int n) {
    float result = 0.0f;
    for (int i = 1; i <= n; ++i) {
        result += log(static_cast<float>(i));
    }
    return result;
}

extern "C" __global__ void kernel_entry(float* x, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    float sum_log_fact = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum_log_fact += log_fact(x[i]);
    }

    // Injected barrier divergence
    int tid = threadIdx.x;
    if (tid % 2 == 0) { __syncthreads(); } // Only even threads synchronize

    x[idx] = -sum_log_fact + log_fact(n);
}
