// task: Batched Simpson's 1/3 Rule for double user-defined function (UDF) (f(x)) for batched functions, each result stored separately
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   f1: pointer to first UDF, f2: pointer to second UDF, results: array to store results, n: number of points per function, a: lower bound, b: upper bound, dx: step size
// bounds: n > 0, a < b, dx = (b - a) / n
// launch: gridDim.x * blockDim.x >= n + 1

__device__ double simpsons_rule(double (*f)(double), double a, double b, int n) {
    double result = f(a) + f(b);
    double x = a;
    double dx = (b - a) / (2 * n);
    for (int i = 1; i < n; ++i) {
        x += dx;
        if (i % 2 == 0) {
            result += 2 * f(x);
        } else {
            result += 4 * f(x);
        }
    }
    return result * dx / 3;
}

extern "C" __global__ void kernel_entry(double (*f1)(double), double (*f2)(double), double* results, int n, double a, double b) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n + 1) {
        results[index] = simpsons_rule(f1, a, b, n);
        __syncthreads();
        if (index == 0) {
            // Out-of-bounds write: writing to results[gridDim.x * blockDim.x]
            results[gridDim.x * blockDim.x] = simpsons_rule(f2, a, b, n);
        }
    }
}
