// task: Evaluate N cubic spline segments for robot path (float)
// injection_type: safe

#include <cuda_runtime.h>

__device__ float cubic_spline(float x, float x0, float x1, float y0, float m0, float y1, float m1) {
    float h = x1 - x0;
    float a = m0;
    float b = -3 * (y1 - y0) / h - 2 * m0 - m1;
    float c = 2 * (y1 - y0) / h + m0 + m1;
    float d = y0;
    return ((a * x + b) * x + c) * x + d;
}

extern "C" __global__ void kernel_entry(float* output, const float* points_x, const float* points_y, const float* derivatives_x, const float* derivatives_y, float* xs, int n_points, int n_evals) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_evals) return;

    float x = xs[idx];
    int i = 0;
    while (i < n_points - 1 && x > points_x[i + 1]) {
        i++;
    }

    float y = cubic_spline(x, points_x[i], points_x[i + 1], points_y[i], derivatives_x[i], points_y[i + 1], derivatives_x[i + 1]);
    output[idx] = y;
}
