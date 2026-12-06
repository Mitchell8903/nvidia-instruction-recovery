// task: Calculate log-posterior for parameters of a Bayesian survival analysis with frailties (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* param,          // Parameters of the model (float)
    float* frailty,        // Frailties (float)
    float* data,           // Survival data (time, event) (float)
    float* log_posterior,  // Output log-posterior (float)
    int N,                 // Number of observations
    int P                  // Number of parameters
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float posterior = 0.0f;
        for (int p = 0; p < P; ++p) {
            posterior += param[p] * frailty[idx];
        }
        log_posterior[idx] = posterior; // Removed __syncthreads()
    }
}
