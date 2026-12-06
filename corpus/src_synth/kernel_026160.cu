// task: Compute log-prior for spatial autocorrelation parameter (double, Uniform)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x - input double value
// bounds: none
// launch: grid-stride loop, no shared memory
__device__ double log_prior(double x) {
    if (x <= 0 || x >= 1) return -INFINITY; // Uniform prior [0, 1]
    return -log(x); // Log-uniform prior
}

extern "C" __global__ void kernel_entry(double* input, double* output, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(N)) return; // Bounds check

    if (threadIdx.x % 2 == 0) { // Divergent barrier
        __syncthreads();
    }
    output[idx] = log_prior(input[idx]);
}
