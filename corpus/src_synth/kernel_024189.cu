// task: Inverse Quadratic Interpolation for double, providing an initial interval instead of three points
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   a - start of interval, b - end of interval, f_a - f(a), f_b - f(b)
// bounds: a < b, f_a * f_b < 0
// launch: grid-stride loop

__device__ double inv_quad_interpolation(double a, double b, double f_a, double f_b) {
    if (f_a == 0.0 || f_b == 0.0) return a; // Avoid division by zero if function values are zero

    double c = a + ((f_a * (b - a)) / (2.0 * (f_a - f_b)));
    return c;
}

extern "C" __global__ void kernel_entry(double* output, const double* inputs, int num_intervals) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < num_intervals) {
        double a = inputs[idx * 2];
        double b = inputs[idx * 2 + 1];
        double f_a = inv_quad_interpolation(a, b, a, b); // Placeholder for actual function evaluation
        double f_b = inv_quad_interpolation(b, a, b, a); // Placeholder for actual function evaluation

        if (f_a == 0.0 || f_b == 0.0) {
            output[idx] = a; // Avoid division by zero if function values are zero
        } else {
            double c = inv_quad_interpolation(a, b, f_a, f_b);
            output[idx] = c;
        }
    }
}
