// task: Trapezoidal Rule for double exponential function (exp(x)) with shared memory reduction
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x0, x1, n, y (output array)
// bounds: n > 0, x0 < x1
// launch: grid stride loop

__device__ double trapezoidal_rule(double x0, double x1, int n) {
    double h = (x1 - x0) / n;
    double sum = 0.5 * (exp(x0) + exp(x1));
    
    for (int i = 1; i < n; ++i) {
        sum += exp(x0 + i * h);
    }
    
    return sum * h;
}

extern "C" __global__ void kernel_entry(double x0, double x1, int n, double* y) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    y[idx] = trapezoidal_rule(x0, x1, idx); // OOB write here: trapezoidal_rule(idx, x1, n)
}
