// task: Apply 3x3 Mean filter to float image with zero padding
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   inImage: input image data (float), width: image width, height: image height
// bounds: width and height must be at least 3
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float meanFilter(float* inImage, int width, int height, int x, int y) {
    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + i;
            int ny = y + j;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                sum += inImage[ny * width + nx]; // OOB read here: ny should be <= height-1
            }
        }
    }
    return sum / 9.0f;
}

extern "C" __global__ void kernel_entry(float* outImage, float* inImage, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        outImage[y * width + x] = meanFilter(inImage, width, height, x, y);
    }
}
