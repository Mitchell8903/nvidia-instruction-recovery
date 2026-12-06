// task: Vasicek credit risk model evaluation (double, default probability, vector)
// injection_type: safe

#include <cuda_runtime.h>

// args:   rates: double pointer to input rate data, n_rates: int number of rates, t: double time parameter, result: double pointer to output default probabilities
// bounds: rates is a valid pointer, n_rates > 0, t >= 0, result is a valid pointer
// launch: at least one block with enough threads to cover all n_rates

__device__ double vasicek(double rate, double time) {
    return exp(-rate * time);
}

extern "C" __global__ void kernel_entry(double* rates, int n_rates, double t, double* result) {
    if (blockIdx.x * blockDim.x + threadIdx.x >= n_rates)
        return;

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    double rate = rates[idx];
    double default_prob = vasicek(rate, t);
    
    __syncthreads();
    result[idx] = default_prob;
}
