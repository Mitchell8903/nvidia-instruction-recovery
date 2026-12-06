// task: Apply `double` polynomial fit to `float` data (converting to `double` for precision).
// injection_type: safe

#include <cuda_runtime.h>

// args:   x: float input array, y: double output array, coefficients: double coefficient array
// bounds: x and y arrays must have at least n elements, coefficients array must have n+1 elements
// launch: n >= 1, grid-stride loop with shared memory

__device__ double evaluate_poly(double* coeffs, int degree, double x) {
    double result = 0.0;
    for (int i = 0; i <= degree; ++i) {
        result += coeffs[i] * pow(x, i);
    }
    return result;
}

extern "C" __global__ void kernel_entry(float* x, double* y, double* coefficients, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double x_val = static_cast<double>(x[idx]);
    y[idx] = evaluate_poly(coefficients, n, x_val);
}
