// task: Generator cost curve approximation (piecewise linear, float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   x - input values, y - output values, n - number of points
// bounds: x and y arrays must be at least n elements long
// launch: gridDim.x * blockDim.x >= n

__device__ float interpolate(float x, const float* x_points, const float* y_points, int n) {
    for (int i = 0; i < n - 1; ++i) {
        if (x >= x_points[i] && x <= x_points[i + 1]) {
            return y_points[i] + (y_points[i + 1] - y_points[i]) * (x - x_points[i]) / (x_points[i + 1] - x_points[i]);
        }
    }
    return NAN; // Handle out-of-bounds values if necessary
}

extern "C" __global__ void kernel_entry(float* output, const float* input, const float* x_points, const float* y_points, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        output[idx] = interpolate(input[idx], x_points, y_points, n);
    }
}
