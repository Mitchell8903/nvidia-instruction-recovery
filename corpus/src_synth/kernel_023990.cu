// task: Newton-Raphson for double, handling NaN or infinity function values gracefully
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x0: initial guess, f: function, df: derivative, tolerance: convergence criterion, max_iterations: maximum number of iterations
// bounds: x0 must be within the domain where f and df are defined; tolerance > 0; max_iterations > 0
// launch: grid-stride loop over a vectorized set of initial guesses

__device__ double newton_raphson(double x0, double (*f)(double), double (*df)(double), double tolerance, int max_iterations) {
    double x = x0;
    for (int iter = 0; iter < max_iterations; ++iter) {
        double fx = f(x);
        double dfx = df(x);

        // Check for NaN or infinity in function or derivative value
        if (isnan(fx) || isinf(fx) || isnan(dfx) || isinf(dfx)) {
            return x; // Return current guess on error
        }

        double x_new = x - fx / dfx;

        // Check for convergence
        if (fabs(x_new - x) < tolerance) {
            return x_new;
        }

        x = x_new;
    }
    return x; // Return last guess if did not converge
}

extern "C" __global__ void kernel_entry(double *results, const double *initial_guesses, int n, double (*f)(double), double (*df)(double), double tolerance, int max_iterations) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Change from < to <= to introduce out-of-bounds read
        results[idx] = newton_raphson(initial_guesses[idx], f, df, tolerance, max_iterations);
    }
}
