// task: Laguerre's method for double polynomial roots, multiple initial guesses per thread block
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   a1, a2, ... an - coefficients of the polynomial starting from degree n
// bounds: a1 != 0, n >= 1
// launch: at least one block per root with threads equal to or greater than the number of roots

__device__ double laguerre(double x, const double* coeffs, int n) {
    double h = 1e-6;
    for (int i = 0; i < 50; ++i) {
        double f = 0.0;
        double df = 0.0;
        for (int j = 0; j <= n; ++j) {
            if (j == 0) f -= coeffs[j];
            else if (j == 1) df -= coeffs[j] * j;
            else df -= coeffs[j] * j * (j - 1);
        }
        double ddf = 0.0;
        for (int j = 2; j <= n; ++j) {
            ddf += coeffs[j] * j * (j - 1) * (j - 2);
        }
        double g = df / f;
        double h = g * g - (ddf / f);
        if (h > 0.0) {
            double gg = sqrt(h);
            double p1 = (-g + gg) / 2.0;
            double p2 = (-g - gg) / 2.0;
            if (fabs(p1) < fabs(p2)) g = p1;
            else g = p2;
        }
        x -= g;
    }
    return x;
}

extern "C" __global__ void kernel_entry(const double* a, int n, double* roots) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        double root = 0.0; // initial guess
        roots[idx + 1] = laguerre(root, a, n); // Out-of-bounds write
    }
}
