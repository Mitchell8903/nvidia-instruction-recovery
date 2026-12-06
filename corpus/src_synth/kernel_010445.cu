// task: Cubic spline interpolation evaluation for a 1D volatility curve (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   values - float array of control points, n - int number of control points, x - float interpolation point
// bounds: n >= 4, 0 <= x <= values[0]
// launch: at least 1 block with a grid stride loop

extern "C" __global__ void kernel_entry(float* values, int n, float x) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n - 3) return;

    int i = static_cast<int>(x);
    float h = values[i + 1] - values[i];
    float t = (x - values[i]) / h;

    float v0 = values[i];
    float v1 = values[i + 1];
    float v2 = values[i + 2];
    float v3 = values[i + 3];

    float c0 = v1;
    float c1 = (v2 - v0) / (6 * h);
    float c2 = (v3 - v1) / (6 * h);
    float c3 = (h * ((v0 - v2) / (6 * h) + (v1 - v3) / (6 * h))) / 3;

    __syncthreads();

    float result = c0 + t * (c1 + t * (c2 + t * c3));
    values[idx] = result; // Original line
    values[idx + 1] = result; // Out-of-bounds write
}
