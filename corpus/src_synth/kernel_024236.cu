// task: Lagrange polynomial 1D interpolation (N=4 points, double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x_values[8]: double array of x coordinates at which the function is known (2x N)
//        y_values[8]: double array of y coordinates corresponding to x values
//        x_interp:    double input value to interpolate
//        result:      double output interpolated result
// bounds: 0 <= i < N for all indices, where N=4
// launch: grid size (1,1,1), block size (1,1,1)

__device__ double lagrange_poly(double* x_values, double* y_values, double x_interp) {
    const int N = 4;
    long long i;
    double result = 0.0;

    for (i = 0; i < N; ++i) {
        double term = y_values[i];
        for (long long j = 0; j < N; ++j) {
            if (j != i) {
                term *= (x_interp - x_values[j]) / (x_values[i] - x_values[j]);
            }
        }
        result += term;
    }

    return result;
}

extern "C" __global__ void kernel_entry(double* x_values, double* y_values, const double* x_interp, double* results) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 4) { // Ensure bounds checking
        // Remove the guard that serializes writes from multiple threads to one slot
        results[idx] = lagrange_poly(x_values, y_values, x_interp[idx]);
    }
}
