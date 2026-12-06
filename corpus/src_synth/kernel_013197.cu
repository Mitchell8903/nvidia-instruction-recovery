// task: Apply Sobel edge detection to a grayscale image (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

#define WIDTH 640
#define HEIGHT 480

__device__ float applySobelFilter(float* img, int width, int height, int x, int y) {
    float gx = 0.0f, gy = 0.0f;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + j;
            int ny = y + i;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                float val = img[ny * width + nx];
                gx += val * (i == 1 ? 2 : (i == -1 ? -2 : 0)) * (j == 1 ? 1 : (j == -1 ? -1 : 0));
                gy += val * (j == 1 ? 2 : (j == -1 ? -2 : 0)) * (i == 1 ? 1 : (i == -1 ? -1 : 0));
            }
        }
    }

    return sqrtf(gx * gx + gy * gy);
}

extern "C" __global__ void kernel_entry(float* img, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Remove the synchronization barrier to introduce WAR race
    __syncthreads();

    output[y * width + x] = applySobelFilter(img, width, height, x, y);
}
