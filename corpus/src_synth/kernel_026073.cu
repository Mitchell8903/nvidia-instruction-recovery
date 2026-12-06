// task: Evaluate log-likelihood for a Student-t Process (double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x: input data points, y: observed values, mu: mean function, Sigma: covariance matrix, n: number of points
// bounds: x, y, mu, Sigma are pre-allocated and initialized; n > 0
// launch: grid-stride loop over all points

__device__ double gaussian_kernel(double x1, double x2, double sigma) {
    return exp(-0.5 * pow((x1 - x2) / sigma, 2));
}

extern "C" __global__ void kernel_entry(const double* x, const double* y, const double* mu, const double* Sigma, double* ll, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i >= n) return;

    double log_likelihood = 0.0;
    for (long long j = 0; j < n; ++j) {
        double diff = y[i] - mu[j];
        double kernel_value = gaussian_kernel(x[i], x[j], Sigma[j]);
        double term = diff * diff / (kernel_value + 1e-6);
        log_likelihood += -0.5 * log(kernel_value + 1e-6) - 0.5 * term;
    }
    
    ll[i] = log_likelihood; // WAW data race here: multiple threads may write to the same address in ll without coordination
}
