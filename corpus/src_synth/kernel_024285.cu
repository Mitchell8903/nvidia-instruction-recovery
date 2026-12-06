// task: Sub-pixel accurate bilinear 2D image interpolation (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   src: input image data, width: input image width, height: input image height, dst: output image data, out_width: output image width, out_height: output image height, x_offset: sub-pixel offset in x, y_offset: sub-pixel offset in y
// bounds: 0 <= src[i * width + j] < 256 for all i, j; 0 <= dst[k * out_width + l] < 256 for all k, l; 0 <= x_offset < 1; 0 <= y_offset < 1
// launch: (out_height + 31) / 32 * ((out_width + 7) / 8), 1

__device__ float bilinear_interpolate(float* src, int width, int height, float x, float y) {
    int x0 = static_cast<int>(x);
    int y0 = static_cast<int>(y);
    float tx = x - x0;
    float ty = y - y0;

    if (x0 < 0 || x0 >= width - 1 || y0 < 0 || y0 >= height - 1) {
        return src[y0 * width + x0];
    }

    float q11 = src[y0 * width + x0];
    float q21 = src[y0 * width + (x0 + 1)];
    float q12 = src[(y0 + 1) * width + x0];
    float q22 = src[(y0 + 1) * width + (x0 + 1)];

    return q11 * (1 - tx) * (1 - ty) +
           q21 * tx * (1 - ty) +
           q12 * (1 - tx) * ty +
           q22 * tx * ty;
}

extern "C" __global__ void kernel_entry(float* src, int width, int height, float* dst, int out_width, int out_height, float x_offset, float y_offset) {
    long long k = blockIdx.y * blockDim.y + threadIdx.y;
    if (k >= static_cast<long long>(out_height)) return;

    for (long long l = blockIdx.x * blockDim.x + threadIdx.x; l < out_width; l += blockDim.x * gridDim.x) {
        float x = static_cast<float>(l) + 0.5f - x_offset;
        float y = static_cast<float>(k) + 0.5f - y_offset;

        dst[k * out_width + l] = bilinear_interpolate(src, width, height, x, y);
    }
}
