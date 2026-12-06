// task: Refine keypoint location using subpixel interpolation (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src: input image data, w: width, h: height, kpt_x: keypoint x coordinates, kpt_y: keypoint y coordinates, out_x: output interpolated x coordinates, out_y: output interpolated y coordinates, scale: interpolation scale
// bounds: 0 <= kpt_x < w, 0 <= kpt_y < h
// launch: grid-stride loop over keypoints

__device__ float interpolate(float* src, int w, int h, float x, float y) {
    int ix = int(x);
    int iy = int(y);
    float wx = x - ix;
    float wy = y - iy;

    float v00 = src[iy * w + ix];
    float v10 = src[(iy * w) + (ix + 1)];
    float v01 = src[((iy + 1) * w) + ix];
    float v11 = src[((iy + 1) * w) + (ix + 1)];

    return v00 * (1.0f - wx) * (1.0f - wy) +
           v10 * wx * (1.0f - wy) +
           v01 * (1.0f - wx) * wy +
           v11 * wx * wy;
}

extern "C" __global__ void kernel_entry(float* src, int w, int h, float* kpt_x, float* kpt_y, float* out_x, float* out_y, float scale) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= gridDim.x * blockDim.x) return;

    float x = kpt_x[idx] * scale;
    float y = kpt_y[idx] * scale;

    float interp_x = interpolate(src, w, h, x - 0.5f, y);
    float interp_y = interpolate(src, w, h, x + 0.5f, y);

    out_x[idx] = x + (interp_x - interp_y) * 0.25f; // Non-atomic write
    out_y[idx] = y;
}
