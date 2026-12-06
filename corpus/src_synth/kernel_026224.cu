// task: Evaluate log-likelihood for a Bayesian kernel machine regression (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   y: observed values (double*), x: input features (double*), w: weights (double*), sigma: noise standard deviation (double)
// bounds: y and x are aligned, y size is n, x size is m*n, w size is m
// launch: grid-stride loop over n elements

__device__ double log_likelihood(double y, double x_iw, double sigma) {
    return -0.5 * ((y - x_iw) / sigma) * ((y - x_iw) / sigma) - 0.5 * log(2.0 * M_PI * sigma * sigma);
}

extern "C" __global__ void kernel_entry(double* y, double* x, double* w, double* output, int n, int m, double sigma) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) {  // Injection: change "<" to "<="
        double x_iw = 0.0;
        for (int i = 0; i < m; ++i) {
            x_iw += x[idx * m + i] * w[i];
        }
        output[idx + 1] = log_likelihood(y[idx], x_iw, sigma);  // Injection: change "output[idx]" to "output[idx + 1]"
    }
}
