// task: Solve for molar volumes using SRK EOS (double, Newton-Raphson per cell)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   V0 - initial guess for molar volume
// bounds: V > 0
// launch: 1D grid and block size must match the number of cells

__device__ double f(double V, double a, double b) {
    return V * (V - b) - (a / (V * V + b * V));
}

__device__ double df(double V, double a, double b) {
    return 3.0 * V * V - 4.0 * a / ((V * V + b * V) * (V * V + b * V)) - b;
}

extern "C" __global__ void kernel_entry(double* V, const double* a, const double* b, int N, double tol) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    double V0 = V[idx];
    double V_new = V0;
    double f_val, df_val;

    do {
        f_val = f(V_new, a[idx], b[idx]);
        df_val = df(V_new, a[idx], b[idx]);
        if (threadIdx.x % 2 == 0) __syncthreads();
        V_new = V_new - f_val / df_val;
    } while (fabs(f_val) > tol && fabs(df_val) > tol && V_new > 0);

    if (V_new <= 0) V_new = V0; // Ensure molar volume is positive
    V[idx] = V_new;
}
