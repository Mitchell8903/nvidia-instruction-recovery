// task: Shear image horizontally `float` out-of-place using texture memory (bilinear)
// injection_type: safe

#include <cuda_runtime.h>

// args:   src: input image, width: image width, height: image height, dst: output image, sx: shear factor, offset: shear offset
// bounds: src and dst must have the same dimensions; width > 0, height > 0; -1.0 < sx < 1.0; offset within [0, width]
// launch: gridDim.x * blockDim.x >= width; gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(float* src, float* dst, int width, int height, float sx, float offset) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float u = (x - offset) / (1.0f - sx);
        float v = y;

        // Bilinear interpolation
        int x1 = floor(u);
        int x2 = ceil(u);
        int y1 = floor(v);
        int y2 = ceil(v);

        if (x1 >= 0 && x1 < width - 1 && x2 >= 0 && x2 < width - 1 &&
            y1 >= 0 && y1 < height - 1 && y2 >= 0 && y2 < height) {
            float q11 = src[y1 * width + x1];
            float q12 = src[y2 * width + x1];
            float q21 = src[y1 * width + x2];
            float q22 = src[y2 * width + x2];

            float r1 = (x2 - u) * q11 + (u - x1) * q21;
            float r2 = (x2 - u) * q12 + (u - x1) * q22;

            dst[y * width + x] = (y2 - v) * r1 + (v - y1) * r2;
        }
    }
}
