// task: Batched Newton-Raphson for N scalar double functions, each finding a different root in a range
// injection_type: safe

// args:   double *x : input/output, current estimates of roots
//         double *f : input, function values at x
//         double *df: input, derivative values at x
// bounds: 0 <= i < N, 0 <= j < blockDim.x
// launch: N threads per block

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double *x, double *f, double *df) {
    const int N = gridDim.x * blockDim.x;
    const int n = blockIdx.x * blockDim.x + threadIdx.x;

    if (n >= N) return;

    double x_old, f_old, df_old;
    double x_new = x[n];
    do {
        x_old = x_new;
        f_old = f[n];
        df_old = df[n];
        x_new = x_old - f_old / df_old;
    } while (fabs(x_new - x_old) > 1e-10);

    x[n] = x_new;
}
