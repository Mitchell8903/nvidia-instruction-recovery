// task: Newton-Raphson for double, with dynamic precision adjustment (e.g., start with float, switch to double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x0 (double), f (double (*f)(double)), df (double (*df)(double)), tolerance (double), max_iterations (int)
// bounds: none
// launch: any grid/block size
extern "C" __global__ void kernel_entry(double *x0, double (*f)(double), double (*df)(double), double tolerance, int max_iterations) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx == 0) {
        double x = *x0;
        double fx, dfx;
        for (int i = 0; i <= max_iterations; ++i) { // Change '<' to '<='
            fx = f(x);
            dfx = df(x);
            if (fabs(fx / dfx) < tolerance) break;
            x -= fx / dfx;
        }
        *x0 = x;
    }
}
