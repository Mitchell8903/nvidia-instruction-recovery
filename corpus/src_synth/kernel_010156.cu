// task: Perform cubic spline interpolation (float) for a value on a lookup table (e.g., volatility surface).
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float cubic_spline_interpolation(float x, const float* tbl, int n) {
    int i = (int)x;
    if (i < 0 || i >= n - 3) return tbl[i]; // Boundary cases: no interpolation

    float h = tbl[i + 1] - tbl[i];
    float a = (tbl[i + 2] - tbl[i + 1]) / h - (tbl[i + 1] - tbl[i]) / h;
    float b = 0.5f * ((tbl[i + 2] - tbl[i]) / h - (tbl[i + 3] - tbl[i + 2]) / h);
    float c = (3.0f * (tbl[i + 1] - tbl[i]) / h - 2.0f * (tbl[i + 2] - tbl[i + 1]) / h - (tbl[i + 3] - tbl[i + 2]) / h) / h;
    float d = (2.0f * (tbl[i + 2] - tbl[i + 1]) / h - (3.0f * (tbl[i + 1] - tbl[i]) / h - 2.0f * (tbl[i + 2] - tbl[i + 1]) / h)) / h;

    return a * x * x * x + b * x * x + c * x + d;
}

extern "C" __global__ void kernel_entry(float* output, float x, const float* tbl, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 1) {
        // Removed the sync thread
        output[0] = cubic_spline_interpolation(x, tbl, n);
    }
}
