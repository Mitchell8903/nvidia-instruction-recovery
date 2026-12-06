// task: Compute Normal log-prior for parameter vector (double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data - pointer to input parameter vector (double)
// bounds: data is valid at indices [0, n-1] where n > 0
// launch: grid-stride loop with threads per block = n

__device__ double normal_log_prior(double x) {
    const double mu = 0.0;
    const double sigma = 1.0;
    return -0.5 * log(2 * M_PI * sigma * sigma) - 0.5 * ((x - mu) / sigma) * ((x - mu) / sigma);
}

extern "C" __global__ void kernel_entry(double* data, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) return; // Injected oob_read vulnerability

    double prior = normal_log_prior(data[idx]);
    // Store the result back to global memory or use it as needed
    data[idx] = prior; // Example: store the result
}
