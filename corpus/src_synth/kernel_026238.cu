// task: Update frailty terms in survival analysis using Gibbs sampling (double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   frailties: pointer to shared frailty values
// bounds: frailties array size is block_size * grid_size
// launch: 1D launch with grid_size blocks and block_size threads per block

__device__ double log_sum_exp(double a, double b) {
    if (a > b)
        return a + log(1.0 + exp(b - a));
    else
        return b + log(1.0 + exp(a - b));
}

extern "C" __global__ void kernel_entry(double* frailties) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    double old_frailty = frailties[idx];
    double new_frailty = 0.0;

    // Simulate Gibbs sampling for frailty update
    // Example: new_frailty = exp(old_frailty) / (1 + exp(-old_frailty))
    new_frailty = exp(old_frailty) / (1 + exp(-old_frailty));

    __syncthreads();

    frailties[idx] = new_frailty;

    // Introduce out-of-bounds read
    double oob_value = frailties[idx + 1];
}
