// task: Batched Inverse Quadratic Interpolation for N double functions
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x_values[N]: input x values, y_values[N]: input y values, results[N]: output results
// bounds: N > 0
// launch: N must be a multiple of blockDim.x

__device__ double inverse_quadratic_interpolation(double x1, double x2, double x3, double y1, double y2, double y3) {
    double den = (x1 - x2) * (x1 - x3) * (x2 - x3);
    if (den == 0.0) return 0.0; // Avoid division by zero
    double a = (y2 * (x1 - x3) + y3 * (x1 - x2)) / den;
    double b = (-y1 * (x2 - x3) - y3 * (x1 - x2)) / den;
    double c = (y1 * (x2 - x3) + y2 * (x1 - x3)) / den;
    return a * x1 * x1 + b * x1 + c;
}

extern "C" __global__ void kernel_entry(double* x_values, double* y_values, double* results, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        int i = 0;
        while (i + 2 < N && x_values[idx] <= x_values[i]) ++i;
        // Out-of-bounds read
        results[idx] = inverse_quadratic_interpolation(x_values[i], x_values[i+1], x_values[i+3],
                                                       y_values[i], y_values[i+1], y_values[i+3]);
    }
}
