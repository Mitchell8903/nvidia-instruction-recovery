// task: Bilinear 2D image interpolation with a custom weighting function (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src_ptr: input 2D image data (float), width: image width, height: image height, dst_ptr: output 2D image data (float)
// bounds: src_ptr is not aliased with dst_ptr, 0 <= x < width, 0 <= y < height
// launch: grid size (height + 31) / 32 * (width + 15) / 16, block size (32, 16)

__device__ float interpolate(float a, float b, float c, float d, float u, float v) {
    return a * (1 - u) * (1 - v) +
           b * u * (1 - v) +
           c * (1 - u) * v +
           d * u * v;
}

extern "C" __global__ void kernel_entry(float* src_ptr, int width, int height, float* dst_ptr) {
    int x = blockIdx.x * blockDim.x + threadIdx.x - 8;
    int y = blockIdx.y * blockDim.y + threadIdx.y - 8;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    float u = fminf(fmaxf((float)x / width, 0.0f), 1.0f);
    float v = fminf(fmaxf((float)y / height, 0.0f), 1.0f);

    int x0 = (int)floorf(u * (width - 1));
    int y0 = (int)floorf(v * (height - 1));
    int x1 = min(x0 + 1, width); // Change: drop the bound check
    int y1 = min(y0 + 1, height);

    float a = src_ptr[y0 * width + x0];
    float b = src_ptr[y0 * width + x1]; // Change: shift index by +1
    float c = src_ptr[y1 * width + x0];
    float d = src_ptr[y1 * width + x1];

    dst_ptr[y * width + x] = interpolate(a, b, c, d, u - x0, v - y0);
}
