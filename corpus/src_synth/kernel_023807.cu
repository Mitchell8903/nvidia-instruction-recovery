// task: Batched Halley's method for N double functions with analytic derivatives
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x0: initial guess, fval: function values, dfval: derivatives, out: output
// bounds: gridDim.x == batch_size, blockDim.x == 1
// launch: grid-stride loop

__device__ double halley_step(double x, double fval, double dfval) {
    return x - (2.0 * fval * dfval) / ((3.0 * dfval * dfval) + fval * fval);
}

extern "C" __global__ void kernel_entry(
    const double* x0,
    const double* fval,
    const double* dfval,
    double* out
) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= blockDim.x * gridDim.x) return;

    double x = x0[i];
    for (int j = 0; j < 5; ++j) { // Maximum 5 iterations
        double f = fval[i];
        double df = dfval[i];
        if (fabs(df) < 1e-10) break; // Avoid division by zero
        x = halley_step(x, f, df);
    }
    out[i] = x; // WAW data race here: multiple threads write to the same address without coordination
}
