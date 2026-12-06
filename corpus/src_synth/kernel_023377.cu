// task: Trapezoidal Rule for double Lorentzian function (1/(1+x^2)) with per-block partial sums to global memory with vector loads
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   lb, ub: lower and upper bounds of integration, n: number of intervals
// bounds: lb < ub, n > 0
// launch: (n+127)/128 * 32 threads

__device__ double lorentzian(double x) {
    return 1.0 / (1 + x * x);
}

extern "C" __global__ void kernel_entry(const double* in, int n, double* out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    double lb = in[idx];
    double ub = in[idx + 1];

    if (idx >= n - 1) return;

    double h = (ub - lb) / n;
    double sum = 0.5 * (lorentzian(lb) + lorentzian(ub));
    for (int i = 1; i < n; ++i) {
        sum += lorentzian(lb + i * h);
    }

    atomicAdd(&out[idx], sum * h); // Removed __syncthreads()
}
