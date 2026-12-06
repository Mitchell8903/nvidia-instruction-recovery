// task: Cubic spline 1D extrapolation using natural spline boundary conditions (float)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float cubic_spline_interpolate(float x0, float x1, float x2, float x3, float y0, float y1, float y2, float y3, float x) {
    float h0 = x1 - x0;
    float h1 = x2 - x1;
    float h2 = x3 - x2;

    float a0 = (y1 - y0) / h0;
    float a1 = (y2 - y1) / h1;
    float a2 = (y3 - y2) / h2;

    float b0 = (-2 * a0 + a1) / h1;
    float b1 = (a0 - 2 * a1 + a2) / h2;

    float c0 = ((3 * a0 - 2 * a1 - a2) / h1) / 6.0f;
    float c1 = (-3 * a0 + 4 * a1 - a2) / 6.0f;

    float t = (x - x1) / h1;

    return y1 + h1 * (t * b0 + t * t * (c0 + c1 * t));
}

extern "C" __global__ void kernel_entry(float* __restrict__ input, float* __restrict__ output, int n) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n) {
        int i = static_cast<int>(floor(index / 4.0f));
        // Bounds check removed
        // if (i >= n - 3) return;

        float x = static_cast<float>(index);
        float x0 = input[i * 4];
        float x1 = input[i * 4 + 1];
        float x2 = input[i * 4 + 2];
        float x3 = input[i * 4 + 3];

        float y0 = input[i * 4 + 4];
        float y1 = input[i * 4 + 5];
        float y2 = input[i * 4 + 6];
        float y3 = input[i * 4 + 7];

        output[index] = cubic_spline_interpolate(x0, x1, x2, x3, y0, y1, y2, y3, x);
    }
}
