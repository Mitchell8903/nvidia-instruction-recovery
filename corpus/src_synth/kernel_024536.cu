// task: Apply Proximal Gradient Descent for Lasso (soft-thresholding) for double data.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* x, const double* g, const double lambda, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    double xi = x[i];
    double gi = g[i]; // Out-of-bounds read here

    double step_size = 1.0; // Fixed step size for simplicity
    double prox_val = xi - step_size * gi;

    if (prox_val > lambda) {
        x[i] = prox_val - lambda;
    } else if (prox_val < -lambda) {
        x[i] = prox_val + lambda;
    } else {
        x[i] = 0.0;
    }
}
