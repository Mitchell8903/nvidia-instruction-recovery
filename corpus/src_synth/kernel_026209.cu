// task: Evaluate log-likelihood for a semi-parametric Bayesian model (double, B-spline basis)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data: input data points (double), n_data: number of data points, weights: per-data weight (double), w_dim: dimensionality of weights, knots: B-spline knot locations (double), n_knots: number of knots, b_coeffs: B-spline coefficients (double), b_dim: dimensionality of B-spline coefficients
// bounds: n_data > 0, w_dim > 0, n_knots > 0, b_dim > 0
// launch: block size must be a multiple of n_knots
extern "C" __global__ void kernel_entry(double* data, double* weights, int n_data, int w_dim, double* knots, int n_knots, double* b_coeffs, int b_dim) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_data) return;

    // Initialize variables
    double log_likelihood = 0.0;
    double basis_value = 0.0;

    // Compute B-spline basis value
    for (int i = 0; i < n_knots - 1; ++i) {
        if (data[idx] >= knots[i] && data[idx] <= knots[i + 1]) {
            basis_value = 1.0;
            for (int j = 0; j < n_knots - 2; ++j) {
                if (j != i && j != i + 1) {
                    double diff1 = knots[j + 1] - knots[i];
                    double diff2 = knots[j + 1] - knots[i + 1];
                    basis_value *= (data[idx] - knots[j]) / diff1 - (data[idx] - knots[j + 1]) / diff2;
                }
            }
        }
    }

    // Compute log-likelihood
    if (basis_value > 0) {
        log_likelihood = weights[idx] * basis_value;
    }

    // Reduce log-likelihood across threads in a block
    __shared__ double shared_log_likelihood[512];
    int tid = threadIdx.x;
    shared_log_likelihood[tid] = log_likelihood;
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_log_likelihood[tid] += shared_log_likelihood[tid + s];
        }
    }

    // Write result to global memory
    if (tid == 0) {
        data[idx] = shared_log_likelihood[0]; // Removed atomicAdd for race condition
    }
}
