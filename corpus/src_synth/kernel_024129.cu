// task: Halley's method for double, with a fixed number of iterations for speed
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double *x, double *f, double *df, double *d2f, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double xi = x[idx];
    for (int i = 0; i < 10; ++i) {
        double fi = f[idx]; // oob read
        double dfi = df[idx];
        double d2fi = d2f[idx];

        double denominator = dfi * dfi - 0.5 * fi * d2fi;
        if (denominator == 0.0) break;

        double delta = fi / denominator;
        xi -= delta;

        fi = f[idx];
        dfi = df[idx];

        x[idx] = xi;
    }
}
