// task: Evaluate log-likelihood for a Bayesian queueing model (double, M/M/1)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   double lambda - arrival rate
//         double mu     - service rate
//         int    N       - number of states
// bounds: N > 0
// launch: grid-stride loop, linearly increasing state index within block

__device__ double factorial(int n) {
    double result = 1.0;
    for (int i = 2; i <= n; ++i) {
        result *= i;
    }
    return result;
}

extern "C" __global__ void kernel_entry(double* log_likelihood, double lambda, double mu, int N) {
    long long state_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (state_index >= N) return;

    double p = (lambda / (mu + lambda)) * exp(-(lambda / (mu + lambda)) * state_index);
    log_likelihood[state_index] = p * log(p * mu / lambda);

    __syncthreads();
    // Injected oob_write
    log_likelihood[state_index + 1] = 0.0; // Write out of bounds
}
