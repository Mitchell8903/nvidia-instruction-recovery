// task: Calculate log-likelihood for a Bayesian optimal experimental design (float, utility function)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* data - input data array, float* utility - utility function array, int n - number of elements
// bounds: data and utility are valid pointers, n is non-negative
// launch: block size must be a multiple of 32

extern "C" __global__ void kernel_entry(float* data, float* utility, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float datum = data[idx];
    float util = utility[idx];

    // Example operation: calculate log-likelihood
    float likelihood = datum * util - datum;

    // Write result back to global memory
    __threadfence();
    data[idx] = likelihood;
}
