// task: Bilinear 2D image interpolation with a fixed-point fractional part (e.g., 8.8 fixed point)
// injection_type: oob_write

// args:   src_image: input image data, width: src image width, height: src image height, frac_x: fractional x component, frac_y: fractional y component
// bounds: src_image is at least width*height elements, 0 <= frac_x < 256, 0 <= frac_y < 256
// launch: grid stride loop, each thread processes one pixel in the output image

#include <cuda_runtime.h>

__device__ float interpolate(float a, float b, float weight) {
    return (1.0f - weight) * a + weight * b;
}

extern "C" __global__ void kernel_entry(
    const float* src_image, int width, int height,
    float* out_image, int out_width, int out_height,
    short frac_x, short frac_y
) {
    int out_idx = blockIdx.y * blockDim.y + threadIdx.y;
    int out_jdx = blockIdx.x * blockDim.x + threadIdx.x;

    if (out_idx >= out_height || out_jdx >= out_width) {
        return;
    }

    float x = out_jdx + frac_x / 256.0f;
    float y = out_idx + frac_y / 256.0f;

    int ix = static_cast<int>(x);
    int iy = static_cast<int>(y);

    if (ix < 0 || ix >= width - 1 || iy < 0 || iy >= height - 1) {
        return;
    }

    float wx = x - ix;
    float wy = y - iy;

    float c00 = src_image[iy * width + ix];
    float c01 = src_image[(iy + 1) * width + ix];
    float c10 = src_image[iy * width + ix + 1];
    float c11 = src_image[(iy + 1) * width + ix + 1];

    out_image[out_idx * out_width + out_jdx] =
        interpolate(interpolate(c00, c10, wx), interpolate(c01, c11, wx), wy);

    // Out-of-bounds write
    out_image[out_idx * out_width + out_jdx + 1] = 0.0f; // Write into the element one past the allocated range in a loop
}
