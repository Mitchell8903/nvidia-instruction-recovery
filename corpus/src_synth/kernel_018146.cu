// task: Estimate local image orientation (half, 7x7 window, gradient-based)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input image data, width: image width, height: image height
// bounds: width > 0, height > 0
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float computeGradientMagnitude(float* img, int w, int h, int x, int y) {
    if (x < 1 || x >= w - 1 || y < 1 || y >= h - 1) return 0.0f;

    float gx = (img[(y + 1) * w + (x + 1)] + img[y * w + (x + 1)] - img[(y + 1) * w + x] - img[y * w + x]);
    float gy = (img[(y + 1) * w + (x + 1)] + img[(y + 1) * w + x] - img[y * w + (x + 1)] - img[y * w + x]);

    return sqrt(gx * gx + gy * gy);
}

extern "C" __global__ void kernel_entry(char* in, char* out, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float gradientMagnitude = computeGradientMagnitude((float*)in, width, height, x, y);
    __syncthreads(); // Divergent barrier
    out[y * width + x] = (char)(gradientMagnitude * 255.0f);
}
