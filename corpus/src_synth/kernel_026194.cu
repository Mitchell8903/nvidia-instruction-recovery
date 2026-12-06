// task: Evaluate log-likelihood for a Bayesian quantile regression (float, asymmetric Laplace)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   y - actual values (float)
//         x - features (float)
//         theta - parameters (float)
//         sigma - scale parameter (float)
// bounds: y, x have dimensions N, M respectively where N is number of samples and M is number of features
// launch: grid-stride loop over all elements in y

extern "C" __global__ void kernel_entry(float* y, float* x, float* theta, float* sigma, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Get data
    float yi = y[idx];
    float xi = x[idx];

    // Compute log-likelihood for asymmetric Laplace distribution
    float alpha = theta[0]; // Scale parameter for left tail
    float beta = theta[1];  // Scale parameter for right tail

    float llh;
    if (yi <= xi) {
        llh = -log(alpha / beta + yi - xi);
    } else {
        llh = -log(beta / alpha + xi - yi);
    }

    // Write result back to device memory (dummy operation)
    y[idx] = llh; // Overwrite input with log-likelihood for demonstration
    y[idx + 1] = 0.0f; // Out-of-bounds write
}
