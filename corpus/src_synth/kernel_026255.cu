// task: Compute log-prior for acoustic model parameters (double, Normal)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   values - input array of double values, n - number of elements
// bounds: 0 <= i < n
// launch: blockDim.x * gridDim.x = n

__device__ double log_pdf(double x, double mean, double sigma) {
    return -0.5 * log(2 * M_PI * sigma * sigma) - 0.5 * (x - mean) * (x - mean) / (sigma * sigma);
}

extern "C" __global__ void kernel_entry(double* values, double* means, double* sigmas, double* result, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) return;

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    result[idx] = log_pdf(values[idx], means[idx], sigmas[idx]);
}
