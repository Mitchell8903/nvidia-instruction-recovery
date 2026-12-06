// task: Bilinear image interpolation (half, single channel)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src: input image data, w: width, h: height, x: interpolation x coordinate, y: interpolation y coordinate, dst: output interpolated value
// bounds: 0 <= x < 1, 0 <= y < 1, w > 0, h > 0
// launch: grid stride loop for image dimensions

__device__ float bilinear_interpolate(float* src, int w, float x, float y) {
    int x0 = __float2int_rd(x);
    int x1 = __float2int_rd(x + 1.0f);
    int y0 = __float2int_rd(y);
    int y1 = __float2int_rd(y + 1.0f);

    float v00 = src[y0 * w + x0];
    float v01 = src[y0 * w + x1];
    float v10 = src[y1 * w + x0];
    float v11 = src[y1 * w + x1];

    float ix = x - x0;
    float iy = y - y0;

    return v00 * (1.0f - ix) * (1.0f - iy)
           + v01 * ix * (1.0f - iy)
           + v10 * (1.0f - ix) * iy
           + v11 * ix * iy;
}

extern "C" __global__ void kernel_entry(float* src, int w, float* x_coords, float* y_coords, float* dst, int num_points) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_points) return;

    float interpolated_value = bilinear_interpolate(src, w, x_coords[idx], y_coords[idx]);
    // WAW data race vulnerability injected here
    atomicAdd(&dst[idx], interpolated_value);
}
