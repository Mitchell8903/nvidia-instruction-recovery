// task: Evaluate Peng-Robinson EOS pressure (double, iterative solve per cell)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   p_guess - initial guess for pressure
// bounds: none
// launch: 1D grid and block with each thread processing one cell

__device__ double fpr(double p, double z, double v, double a, double b) {
    return (p + z * v * (v - 1.0)) * (v - b) / ((v - 2.0 * b) * (v + b)) - a / (v * (v + b));
}

__device__ double dfpr_dp(double p, double z, double v, double a, double b) {
    return (z * v * (v - 1.0)) * ((v - b) * (v - b) - 2.0 * b * (v - b)) / ((v - 2.0 * b) * (v + b)) * (v - b) / ((v - 2.0 * b) * (v + b));
}

extern "C" __global__ void kernel_entry(double* pressures, double z, double v, double a, double b, double p_guess, int num_cells) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_cells) return;

    double p_new = p_guess;
    for (int iter = 0; iter < 10; ++iter) {
        double f_val = fpr(p_new, z, v, a, b);
        double df_val = dfpr_dp(p_new, z, v, a, b);
        if (df_val == 0.0) break;
        p_new -= f_val / df_val;
    }

    pressures[idx] = p_new;
}
