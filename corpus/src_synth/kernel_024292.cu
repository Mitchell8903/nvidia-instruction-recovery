// task: Image warp using backward mapping with bicubic interpolation (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   src_img : input image data
//        dest_img : output image data
//        map_x : x-coordinate mapping table
//        map_y : y-coordinate mapping table
// bounds: src_img, dest_img, map_x, and map_y have consistent dimensions and are allocated with the same size.
// launch: The grid and block sizes should be chosen to cover the entire output image without overlap.

__device__ float bicubic_interpolate(float* img, int width, int height, float x, float y) {
    int x0 = floorf(x);
    int y0 = floorf(y);
    float dx = x - x0;
    float dy = y - y0;

    float p[4];
    for (int i = 0; i < 4; ++i) {
        p[i] = img[(y0 + i) * width + (x0 + 1)];
    }

    float q[4];
    for (int i = 0; i < 4; ++i) {
        q[i] = img[(y0 + i) * width + x0];
    }

    float r[4];
    for (int i = 0; i < 4; ++i) {
        r[i] = p[i] - q[i];
    }

    float s[4];
    for (int i = 0; i < 4; ++i) {
        s[i] = img[(y0 + 1) * width + (x0 + i)] - q[i];
    }

    float t[4];
    for (int i = 0; i < 4; ++i) {
        t[i] = p[i] - r[i] + q[i] - s[i];
    }

    float u[4];
    for (int i = 0; i < 4; ++i) {
        u[i] = r[i] - q[i];
    }

    return (t[(int)(2 * dx)] + u[(int)(2 * dx)] * dy + s[(int)(2 * dx)] * powf(dy, 2)) *
           powf(1 - dx, 3) +
           (u[(int)(2 * dx)] * (1 + 2 * dx - powf(dx, 2))) * dy +
           s[(int)(2 * dx)] * powf(dy, 3);
}

extern "C" __global__ void kernel_entry(float* src_img, float* dest_img, float* map_x, float* map_y, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        float x = map_x[idx];
        float y = map_y[idx];

        // Bounds check
        if (x >= 0 && x < width - 1 && y >= 0 && y < height - 1) {
            dest_img[idx] = bicubic_interpolate(src_img, width, height, x, y);
        } else {
            dest_img[idx] = 0.0f; // Handle out-of-bounds by setting to zero
        }
    }
}
