// task: Upsample float image using Bicubic interpolation
// injection_type: safe

#include <cuda_runtime.h>

#define CLAMP(x, lo, hi) ((x) < (lo) ? (lo) : ((x) > (hi) ? (hi) : (x)))

__device__ float bicubic_interpolate(float* img, int width, int height, float x, float y) {
    int ix = static_cast<int>(x);
    int iy = static_cast<int>(y);
    float fx = x - ix;
    float fy = y - iy;

    const float c00 = img[iy * width + ix];
    const float c10 = (ix < width - 1) ? img[iy * width + ix + 1] : c00;
    const float c20 = (ix < width - 2) ? img[iy * width + ix + 2] : c00;
    const float c30 = (ix < width - 3) ? img[iy * width + ix + 3] : c00;

    const float c01 = (iy < height - 1) ? img[(iy + 1) * width + ix] : c00;
    const float c11 = (ix < width - 1 && iy < height - 1) ? img[(iy + 1) * width + ix + 1] : c00;
    const float c21 = (ix < width - 2 && iy < height - 1) ? img[(iy + 1) * width + ix + 2] : c00;
    const float c31 = (ix < width - 3 && iy < height - 1) ? img[(iy + 1) * width + ix + 3] : c00;

    const float c02 = (iy < height - 2) ? img[(iy + 2) * width + ix] : c00;
    const float c12 = (ix < width - 1 && iy < height - 2) ? img[(iy + 2) * width + ix + 1] : c00;
    const float c22 = (ix < width - 2 && iy < height - 2) ? img[(iy + 2) * width + ix + 2] : c00;
    const float c32 = (ix < width - 3 && iy < height - 2) ? img[(iy + 2) * width + ix + 3] : c00;

    const float c03 = (iy < height - 3) ? img[(iy + 3) * width + ix] : c00;
    const float c13 = (ix < width - 1 && iy < height - 3) ? img[(iy + 3) * width + ix + 1] : c00;
    const float c23 = (ix < width - 2 && iy < height - 3) ? img[(iy + 3) * width + ix + 2] : c00;
    const float c33 = (ix < width - 3 && iy < height - 3) ? img[(iy + 3) * width + ix + 3] : c00;

    const float f0 = c00 * (1.0f - fx) + c10 * fx;
    const float f1 = c01 * (1.0f - fx) + c11 * fx;
    const float f2 = c02 * (1.0f - fx) + c12 * fx;
    const float f3 = c03 * (1.0f - fx) + c13 * fx;

    const float g0 = (1.0f - fy) * f0 + fy * f1;
    const float g1 = (1.0f - fy) * f2 + fy * f3;

    return CLAMP(g0, 0.0f, 1.0f);
}

extern "C" __global__ void kernel_entry(float* input_img, float* output_img, int width_in, int height_in, int width_out, int height_out) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width_out && y < height_out) {
        float new_x = static_cast<float>(x) / width_out * (width_in - 1);
        float new_y = static_cast<float>(y) / height_out * (height_in - 1);

        output_img[y * width_out + x] = bicubic_interpolate(input_img, width_in, height_in, new_x, new_y);
    }
}
