// task: Evaluate log-likelihood for a count-time series model (float, Negative Binomial)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* counts, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) return;
    
    float log_likelihood = 0.0f;
    for (int i = 0; i <= idx; ++i) {
        log_likelihood += counts[i];
    }
    
    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
    
    counts[idx] = log_likelihood;
}
