// task: Inverse Quadratic Interpolation for double, providing custom initial points
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x0, x1, x2 - initial interpolation points; fx0, fx1, fx2 - function values at these points
// bounds: x0, x1, x2 must be distinct and ordered such that f(x0) < f(x1) < f(x2)
// launch: 32 threads per block, grid size can vary

__device__ double inverse_quadratic_interpolation(double x0, double fx0, double x1, double fx1, double x2, double fx2) {
    double b = (fx2 - fx0) * (x1 - x0) / ((x2 - x0) * (x2 - x1)) + (fx0 - fx1) * (x2 - x0) / ((x1 - x0) * (x1 - x2));
    double c = (fx2 - fx0) / (x2 - x0) - (fx2 - fx1) / (x2 - x1);
    return x0 - fx0 / (b + sqrt(b * b - 4.0 * fx0 * c)) / 2.0;
}

extern "C" __global__ void kernel_entry(double* x, double* f, double* x_next, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n - 2) {
        double x0 = x[idx];
        double fx0 = f[idx];
        double x1 = x[idx + 1];
        double fx1 = f[idx + 1];
        double x2 = x[idx + 2];
        double fx2 = f[idx + 2];

        if (idx % 2 == 0) {
            __syncthreads();
        }

        x_next[idx] = inverse_quadratic_interpolation(x0, fx0, x1, fx1, x2, fx2);
    }
}
