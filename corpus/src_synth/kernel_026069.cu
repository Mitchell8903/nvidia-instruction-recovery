// task: Compute log-prior for parameters of a Stochastic Volatility model (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   log_prior_params - double pointer to log prior parameters
// bounds: log_prior_params is allocated and valid for num_params elements
// launch: grid-stride loop over params, block size must be >= num_params

extern "C" __global__ void kernel_entry(double* log_prior_params, int num_params) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= num_params) {  // Injected out-of-bounds write vulnerability
        // Example log-prior computation: Gaussian prior
        double mean = 0.0;
        double std_dev = 1.0;
        double param = log_prior_params[idx];
        log_prior_params[idx] = -0.5 * ((param - mean) / std_dev) * ((param - mean) / std_dev);
    }
}
