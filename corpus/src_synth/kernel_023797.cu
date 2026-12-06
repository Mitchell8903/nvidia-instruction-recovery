// task: Steffensen's method for double function with quadratic convergence
// injection_type: divergent_thread

// args:   x0: initial guess, f: function pointer, df: derivative function pointer
// bounds: none
// launch: grid-stride loop

#include <cuda_runtime.h>

#define MAX_ITER 1024

__device__ double steffensen(double x0, double (*f)(double), double (*df)(double)) {
    for (int i = 0; i < MAX_ITER; ++i) {
        double f_x0 = f(x0);
        double df_x0 = df(x0);
        if (fabs(df_x0) < 1e-15) break;
        double x1 = x0 - f_x0 * f_x0 / (2.0 * df_x0);
        if (fabs(x1 - x0) < 1e-15) break;
        x0 = x1;
    }
    return x0;
}

extern "C" __global__ void kernel_entry(double *x0s, double *results, int n, double (*f)(double), double (*df)(double)) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        results[idx] = steffensen(x0s[idx], f, df);
    }
}
