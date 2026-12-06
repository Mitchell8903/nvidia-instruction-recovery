// task: Compute log-prior for global model parameters (double, Gaussian)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   mu: mean of the Gaussian distribution (input, double)
//         sigma: standard deviation of the Gaussian distribution (input, double)
//         params: pointer to global model parameters (input/output, double)
// bounds: grid.x corresponds to the number of parameters
// launch: 1 block with grid.x threads

extern "C" __global__ void kernel_entry(double* mu, double* sigma, double* params) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Bounds check
    if (idx < 0 || idx >= blockDim.x * gridDim.x) return;

    // Shared memory for parameters
    __shared__ double params_s[256];
    int tid = threadIdx.x % 256;
    if (tid < blockDim.x) {
        params_s[tid] = params[idx];
    }
    __syncthreads();

    // Compute log-prior for the current parameter
    double param = params_s[tid];
    double log_prior = -0.5 * log(2 * M_PI * sigma[0] * sigma[0]) - 0.5 * (param - mu[0]) * (param - mu[0]) / (sigma[0] * sigma[0]);

    // Write the result back to global memory
    params[idx] = log_prior;  // Injected WAW race here
}
