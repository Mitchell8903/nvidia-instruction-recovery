// task: Trapezoidal Rule for double semicircle top half (sqrt(1-x^2)) with per-block partial sums to global memory with error estimation (Runge's rule)
// injection_type: safe

#include <cuda_runtime.h>

// args:   x_start [start of interval], step_size [size of each trapezoid], num_points [total number of points], partial_sums [output array for partial sums]
// bounds: x_start >= 0, step_size > 0, num_points > 1
// launch: grid stride loop, block size must be power of 2

__device__ double f(double x) {
    return sqrt(1 - x * x);
}

extern "C" __global__ void kernel_entry(double* partial_sums, int num_points, double step_size, double x_start) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points - 1) return;

    double x0 = x_start + idx * step_size;
    double x1 = x_start + (idx + 1) * step_size;
    double h = step_size;

    double area = (f(x0) + f(x1)) * 0.5;
    partial_sums[idx] = area;
}
