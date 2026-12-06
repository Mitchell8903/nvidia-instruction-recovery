// task: Halley's method for double, with robust handling of singularities
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x0: initial guess, f: function value at x0, df: derivative at x0, ddf: second derivative at x0, tol: tolerance, max_iter: maximum iterations
// bounds: x0 is within the domain of f, df and ddf are not zero
// launch: grid-stride loop with block size 256

extern "C" __global__ void kernel_entry(double* x0, double* f, double* df, double* ddf, double tol, int max_iter) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    double x = x0[idx];
    double fx = f[idx];
    double dfx = df[idx];
    double ddfx = ddf[idx];

    for (int iter = 0; iter < max_iter; ++iter) {
        if (fabs(dfx) < tol || fabs(ddfx) < tol) {
            break;
        }
        double dx = fx / dfx - fx * fx * dfx / (2 * ddfx);
        x -= dx;
        fx = f[idx];
        dfx = df[idx];
        ddfx = ddf[idx];
    }

    x0[idx + 1] = x; // Out-of-bounds write
}
