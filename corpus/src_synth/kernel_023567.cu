// task: Multigrid V-cycle prolongation operator (bilinear interpolation, float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float interpolate(float top_left, float top_right, float bottom_left, float bottom_right, float x_frac, float y_frac) {
    return top_left * (1.0f - x_frac) * (1.0f - y_frac) +
           top_right * x_frac * (1.0f - y_frac) +
           bottom_left * (1.0f - x_frac) * y_frac +
           bottom_right * x_frac * y_frac;
}

extern "C" __global__ void kernel_entry(float* dst, const float* src, int w, int h) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= w * h) return;

    int x = idx % w;
    int y = idx / w;

    if (x == 0 || x == w - 1 || y == 0 || y == h - 1) {
        dst[idx] = src[idx];
    } else {
        int src_x = x / 2;
        int src_y = y / 2;
        float x_frac = (float)x / 2.0f - src_x;
        float y_frac = (float)y / 2.0f - src_y;

        float top_left = src[src_y * w + src_x];
        float top_right = src[src_y * w + src_x + 1];
        float bottom_left = src[(src_y + 1) * w + src_x];
        float bottom_right = src[(src_y + 1) * w + src_x + 1];

        // WAW data race injection
        dst[idx] = top_left; // Replaced atomicAdd with a plain write
    }
}
