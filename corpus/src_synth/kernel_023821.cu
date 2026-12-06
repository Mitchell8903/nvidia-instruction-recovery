// task: Steffensen's method for double polynomial, coefficients in global memory
// injection_type: safe

#include <cuda_runtime.h>

// args:   x0: initial guess, n_coeffs: number of coefficients, coeffs: pointer to coefficient array
// bounds: x0 is within the domain of the polynomial, n_coeffs > 2 (at least quadratic polynomial)
// launch: grid size and block size can vary; each thread calculates a single iteration of Steffensen's method

extern "C" __global__ void kernel_entry(double *x, double *x_new, const double *coeffs, int n_coeffs) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_coeffs - 1) return;

    double x_val = x[idx];
    double fx_val = 0.0;
    double fx2_val = 0.0;

    // Compute f(x) and f(f(x))
    for (int i = 0; i < n_coeffs; ++i) {
        fx_val += coeffs[i] * pow(x_val, n_coeffs - 1 - i);
        if (i > 0) fx2_val += coeffs[i] * pow(x_val, n_coeffs - i - 1);
    }

    // Apply Steffensen's method
    x_new[idx] = x_val - fx_val * fx_val / (fx2_val - fx_val * fx_val);
}
