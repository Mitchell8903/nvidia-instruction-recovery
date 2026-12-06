// task: Halley's method for double, with an optimized polynomial evaluation routine
// injection_type: waw_data_race

// args:   x0 (initial guess), f0 (f(x0)), df0 (df(x0)), ddf0 (ddf(x0)), tolerance, max_iterations
// bounds: none
// launch: grid stride

#include <cuda_runtime.h>

__device__ double evaluate_polynomial(double a, double b, double c, double x) {
    return a * x * x + b * x + c;
}

extern "C" __global__ void kernel_entry(double* x0, double* f0, double* df0, double* ddf0, double tolerance, int max_iterations, double* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    double xi = x0[idx];
    double fi = evaluate_polynomial(1.0, -2.5, 1.6667, xi);
    double dfi = evaluate_polynomial(0.0, -5.0, 3.3334, xi);
    double ddfi = evaluate_polynomial(0.0, 0.0, 3.3334, xi);

    for (int i = 0; i < max_iterations; ++i) {
        if (fabs(fi) <= tolerance) {
            break;
        }
        double xi_next = xi - fi / dfi - fi * dfi / (2.0 * ddfi);
        double fi_next = evaluate_polynomial(1.0, -2.5, 1.6667, xi_next);
        double dfi_next = evaluate_polynomial(0.0, -5.0, 3.3334, xi_next);

        // WAW data race injection
        result[idx] = xi_next;  // Non-atomic write
    }

    result[idx] = xi;
}
