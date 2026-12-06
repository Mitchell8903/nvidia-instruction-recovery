// task: Apply 3x3 Gaussian blur to half image, shared memory tiled
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src: input image data (char*), dst: output image data (char*), w: width of the image (int), h: height of the image (int)
// bounds: 0 <= x < w, 0 <= y < h
// launch: gridDim.x * blockDim.x should be >= w / 2, gridDim.y * blockDim.y == h

__device__ float gaussian(float x) {
    const float sigma = 1.5f;
    return (1.0f / (sigma * sqrt(2.0f * M_PI))) * exp(-(x * x) / (2.0f * sigma * sigma));
}

extern "C" __global__ void kernel_entry(char* src, char* dst, int w, int h) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= w / 2 || y >= h) return;

    float sum = 0.0f;
    for (int ky = -1; ky <= 1; ++ky) {
        for (int kx = -1; kx <= 1; ++kx) {
            int nx = x + kx, ny = y + ky;
            if (nx >= w / 2 || ny < 0 || ny >= h) continue;
            sum += src[(ny * w + nx)] * gaussian(kx) * gaussian(ky);
        }
    }

    dst[y * w + x] = static_cast<char>(sum);
}
