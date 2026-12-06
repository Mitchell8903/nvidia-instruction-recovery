// task: Compute Hessian matrix elements using finite differences of gradients, double precision.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* hessians, const double* gradients, const double* inputs,
                                       int num_inputs, double delta) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_inputs) return;

    double g_x = gradients[idx];
    double input = inputs[idx];

    // Compute forward differences for second derivative
    double hess_plus;
    if (idx == num_inputs - 1) {
        hess_plus = (gradients[0] - g_x) / delta;
    } else {
        hess_plus = (gradients[idx + 1] - g_x) / delta;
    }

    // Compute backward differences for second derivative
    double hess_minus;
    if (idx == 0) {
        hess_minus = (g_x - gradients[num_inputs - 1]) / delta;
    } else {
        hess_minus = (g_x - gradients[idx - 1]) / delta;
    }

    // Average forward and backward differences
    double hessian = (hess_plus + hess_minus) / 2.0;

    hessians[idx] = hessian;
}
