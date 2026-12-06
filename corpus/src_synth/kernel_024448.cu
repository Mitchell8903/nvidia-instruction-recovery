// task: Linear interpolation 1D float with explicit calculation of inverse length `1.0f / (x2-x1)`
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x1, y1, x2, y2 - bounding points for linear interpolation; p - point to interpolate
// bounds: x1 <= x2; p must be within [x1, x2]
// launch: 1D block or grid stride loop

__device__ float interpolate(float x1, float y1, float x2, float y2, float p) {
    if (p < x1 || p > x2) return 0.0f; // out of bounds check
    float dx = x2 - x1;
    if (dx == 0.0f) return y1; // avoid division by zero
    float t = (p - x1) / dx;
    return y1 + t * (y2 - y1);
}

extern "C" __global__ void kernel_entry(float* result, const float* x1, const float* y1, const float* x2, const float* y2, const float* p, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Remove __syncthreads()
        *result = interpolate(x1[idx], y1[idx], x2[idx], y2[idx], p[idx]);
    }
}
