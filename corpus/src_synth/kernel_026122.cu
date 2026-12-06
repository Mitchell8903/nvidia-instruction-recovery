// task: Compute log-prior for VAR coefficients (float, Matrix Normal)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   n: number of variables, m: number of time points
// bounds: n > 0, m > 0
// launch: grid-stride loop over (n * m), block size (1, 1)
extern "C" __global__ void kernel_entry(int n, int m, float* __restrict__ log_prior, const float* __restrict__ coeffs) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n * m)) return;

    int i = idx / m;
    int j = idx % m;

    // Example operation: compute a simple log-prior for VAR coefficients
    float coeff_value = coeffs[idx];
    log_prior[idx] = -0.5f * coeff_value * coeff_value; // Simplified example

    // Removed __syncthreads()
}
