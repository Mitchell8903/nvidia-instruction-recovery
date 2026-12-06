// task: Bicubic 2D image interpolation (float) with explicit L1 cache hint (`__ldg`)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input image data, out: output image data, width: image width, height: image height, scale_factor: interpolation scale factor
// bounds: width > 0, height > 0, scale_factor > 0
// launch: grid stride loop over pixels, use __ldg for L1 cache hint

__device__ float bicubicInterpolate(float* in, int width, int height, float x, float y) {
    const int x0 = static_cast<int>(x);
    const int y0 = static_cast<int>(y);

    const float dx = x - x0;
    const float dy = y - y0;

    const float c00 = __ldg(&in[(y0 * width + x0) * 4]);
    const float c10 = __ldg(&in[(y0 * width + (x0 + 1)) * 4]);
    const float c20 = __ldg(&in[(y0 * width + (x0 + 2)) * 4]);
    const float c30 = __ldg(&in[(y0 * width + (x0 + 3)) * 4]);

    const float c01 = __ldg(&in[((y0 + 1) * width + x0) * 4]);
    const float c11 = __ldg(&in[((y0 + 1) * width + (x0 + 1)) * 4]);
    const float c21 = __ldg(&in[((y0 + 1) * width + (x0 + 2)) * 4]);
    const float c31 = __ldg(&in[((y0 + 1) * width + (x0 + 3)) * 4]);

    const float c02 = __ldg(&in[((y0 + 2) * width + x0) * 4]);
    const float c12 = __ldg(&in[((y0 + 2) * width + (x0 + 1)) * 4]);
    const float c22 = __ldg(&in[((y0 + 2) * width + (x0 + 2)) * 4]);
    const float c32 = __ldg(&in[((y0 + 2) * width + (x0 + 3)) * 4]);

    const float c03 = __ldg(&in[((y0 + 3) * width + x0) * 4]);
    const float c13 = __ldg(&in[((y0 + 3) * width + (x0 + 1)) * 4]);
    const float c23 = __ldg(&in[((y0 + 3) * width + (x0 + 2)) * 4]);
    const float c33 = __ldg(&in[((y0 + 3) * width + (x0 + 3)) * 4]);

    const float x1 = (c10 - c00) * dx + (c20 - c10) * dx;
    const float x2 = (c30 - c20) * dx + (c00 - c10) * dx;

    const float y1 = (x2 - x1) * dy + (c01 - c00) * dy;
    const float y2 = (c02 - c01) * dy + (c12 - c11) * dy;

    const float y3 = (y2 - y1) * dy + (c13 - c12) * dy;
    const float y4 = (c03 - c02) * dy + (c33 - c32) * dy;

    const float y5 = (y4 - y3) * dy + (c23 - c22) * dy;
    const float y6 = (c13 - c12) * dy + (c03 - c02) * dy;

    return (y6 - y5) * dx + y5;
}

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height, float scale_factor) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const float scaled_x = static_cast<float>(x) / scale_factor;
        const float scaled_y = static_cast<float>(y) / scale_factor;

        if (threadIdx.x % 2 == 0) {
            out[(y * width + x) * 4] = bicubicInterpolate(in, width, height, scaled_x, scaled_y);
            out[(y * width + x) * 4 + 1] = bicubicInterpolate(in, width, height, scaled_x, scaled_y + 0.25f);
        }

        __syncthreads();

        if (threadIdx.x % 2 != 0) {
            out[(y * width + x) * 4 + 2] = bicubicInterpolate(in, width, height, scaled_x, scaled_y + 0.5f);
            out[(y * width + x) * 4 + 3] = bicubicInterpolate(in, width, height, scaled_x, scaled_y + 0.75f);
        }
    }
}
