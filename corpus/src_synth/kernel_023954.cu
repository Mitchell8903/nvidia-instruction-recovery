// task: Inverse Quadratic Interpolation for half-precision
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x0 (float), x1 (float), x2 (float), y0 (float), y1 (float), y2 (float)
// bounds: None
// launch: Grid stride loop

__device__ float inverse_quadratic_interpolation(float x0, float x1, float x2, float y0, float y1, float y2) {
    float h = x1 - x0;
    float hh = x2 - x0;
    float a = (y2 - y0) / hh - (y1 - y0) / h;
    float b = (y1 - y0) / h - a * x0;
    return -(b + sqrt(b * b - 4 * a * (y1 - y0))) / (2 * a);
}

extern "C" __global__ void kernel_entry(float* x_values, float* y_values, float* results, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float x0 = x_values[idx];
        float x1 = x_values[(idx + 1) % n];
        float x2 = x_values[(idx + 2) % n];
        float y0 = y_values[idx];
        float y1 = y_values[(idx + 1) % n];
        float y2 = y_values[(idx + 2) % n];
        results[idx] = inverse_quadratic_interpolation(x0, x1, x2, y0, y1, y2);
    }
}
