// task: Compute log-prior for B-spline coefficients (float, Gaussian Process)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input:  pointer to array of B-spline coefficients
// bounds: gridDim.x * blockDim.x must be at least the number of coefficients
// launch: 1D grid, 1D block
extern "C" __global__ void kernel_entry(float* output, const float* input) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Compute log-prior for each B-spline coefficient
    float coeff = input[idx];
    float log_prior = -0.5f * coeff * coeff;  // Gaussian prior with mean=0, std=1

    output[idx + 1] = log_prior;  // Out-of-bounds write here
}
