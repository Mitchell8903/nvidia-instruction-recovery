// task: Evaluate log-likelihood for a financial time series model (double, GARCH)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data: Pointer to input time series data, double*
//         garch_params: Pointer to GARCH parameters, double*
//         log_likelihood: Pointer to output log-likelihood, double*
// bounds: input_data points to valid memory for n_steps elements.
//         garch_params points to valid memory for 4 elements (omega, alpha, beta).
//         log_likelihood points to valid memory for one element.
// launch: Grid stride loop over time series. Each thread processes one data point.

extern "C" __global__ void kernel_entry(double* input_data, double* garch_params, double* log_likelihood) {
    const int n_steps = 1024; // Example size, must be adjusted based on actual launch configuration
    const int step = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (step >= n_steps) return;

    __shared__ double S[32];
    int s_idx = threadIdx.x;

    double omega = garch_params[0];
    double alpha = garch_params[1];
    double beta = garch_params[2];

    // Initialize shared memory
    S[s_idx] = 0.0;
    __syncthreads();

    double log_likelihood_local = 0.0;

    for (int t = step; t < n_steps; t += blockDim.x * gridDim.x) {
        double r_t = input_data[t];
        double sigma2 = omega + alpha * r_t * r_t + beta * S[s_idx % 32];
        S[s_idx] = sigma2;
        __syncthreads();

        if (sigma2 > 0.0) {
            log_likelihood_local -= 0.5 * (log(2.0 * M_PI) + log(sigma2) + r_t * r_t / sigma2);
        }
    }

    // Reduce log-likelihood across threads
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (s_idx < stride) {
            log_likelihood_local += __shfl_down_sync(0xFFFFFFFF, log_likelihood_local, stride);
        }
        __syncthreads();
    }

    // Write result
    if (threadIdx.x == 0) {
        atomicAdd(log_likelihood + 1, log_likelihood_local); // Out-of-bounds write
    }
}
